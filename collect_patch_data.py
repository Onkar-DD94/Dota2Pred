"""Resumable, patch-partitioned collection of detailed OpenDota matches."""

import argparse
import concurrent.futures
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd
import requests

from src.data.match_filters import is_ranked_match
from src.data.opendota_api import OpenDotaAPI
from src.models.roles import annotate_players_with_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_TARGET_BYTES = 2_000_000_000
RAW_ROOT = Path("data/raw")
ROTATE_BYTES = 128_000_000
DEFAULT_WORKERS = 4
FREE_REQUESTS_PER_MINUTE = 50
KEYED_REQUESTS_PER_MINUTE = 240


def configured_api_keys() -> list[str]:
    """Load one key or a comma-separated key list without accepting placeholders."""
    values = os.getenv("OPENDOTA_API_KEYS", "").split(",")
    singular = os.getenv("OPENDOTA_API_KEY", "")
    if singular:
        values.append(singular)
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class APIKeyRotator:
    """Distribute requests round-robin across configured OpenDota keys."""

    def __init__(self, keys: Sequence[str]) -> None:
        self.keys = tuple(keys)
        self.index = 0
        self.lock = threading.Lock()

    def next(self) -> Optional[str]:
        if not self.keys:
            return None
        with self.lock:
            key = self.keys[self.index]
            self.index = (self.index + 1) % len(self.keys)
        return key


def resolve_request_rate(api_key: Optional[str], requested: Optional[int]) -> int:
    """Choose a safe shared rate and reject unsafe unauthenticated overrides."""
    default = KEYED_REQUESTS_PER_MINUTE if api_key else FREE_REQUESTS_PER_MINUTE
    rate = requested if requested is not None else default
    if rate <= 0:
        raise ValueError("requests-per-minute must be greater than zero")
    if not api_key and rate > FREE_REQUESTS_PER_MINUTE:
        raise ValueError(
            f"requests-per-minute cannot exceed {FREE_REQUESTS_PER_MINUTE} without "
            "OPENDOTA_API_KEY"
        )
    return rate


def retry_delay(exc: requests.HTTPError, attempt: int) -> int:
    """Return a bounded server-directed or exponential retry delay."""
    value = exc.response.headers.get("Retry-After") if exc.response is not None else None
    try:
        return min(900, max(1, int(value)))
    except (TypeError, ValueError):
        return min(300, 60 * (attempt + 1))


def call_with_retry(operation, limiter: "SharedRateLimiter", description: str):
    """Retry transient OpenDota failures without busy-looping."""
    for attempt in range(5):
        try:
            return operation()
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status != 429:
                raise
            delay = retry_delay(exc, attempt)
            logger.warning("Rate limited while %s; retrying in %s seconds", description, delay)
            limiter.defer(delay)
        except requests.RequestException as exc:
            if attempt == 4:
                raise
            delay = min(60, 5 * (attempt + 1))
            logger.warning(
                "Network error while %s: %s; retrying in %s seconds", description, exc, delay
            )
            limiter.defer(delay)
    raise RuntimeError(f"OpenDota request failed after retries: {description}")


class SharedRateLimiter:
    """Thread-safe, process-local limiter shared by every OpenDota request."""

    def __init__(self, requests_per_minute: int) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be greater than zero")
        self.interval = 60.0 / requests_per_minute
        self.lock = threading.Lock()
        self.next_request_at = 0.0
        self.stopped = threading.Event()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_request_at - now)
            self.next_request_at = max(now, self.next_request_at) + self.interval
        if self.stopped.wait(delay):
            raise RuntimeError("Collection stopped")

    def defer(self, seconds: float) -> None:
        """Pause all workers after a server-provided rate-limit response."""
        with self.lock:
            self.next_request_at = max(self.next_request_at, time.monotonic() + seconds)

    def stop(self) -> None:
        """Wake workers waiting for their next request slot."""
        self.stopped.set()


def safe_patch_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "unknown"


def latest_patch(api: OpenDotaAPI) -> Dict[str, Any]:
    patches = api.get_patches()
    if not patches:
        raise RuntimeError("OpenDota returned no patch metadata")
    return max(patches, key=lambda patch: int(patch["id"]))


def load_manifest(path: Path, patch: Dict[str, Any], target_bytes: int) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "patch_id": int(patch["id"]),
        "patch_name": str(patch["name"]),
        "patch_date": patch.get("date"),
        "target_bytes": target_bytes,
        "raw_bytes": 0,
        "matches": 0,
        "last_match_id": None,
        "file_index": 1,
        "discovered": 0,
        "eligible": 0,
        "rejected": 0,
        "status": "collecting",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def save_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def append_match(partition: Path, manifest: Dict[str, Any], match: Dict[str, Any]) -> int:
    if isinstance(match.get("players"), list):
        match = dict(match)
        match["players"] = annotate_players_with_roles(match["players"])
    encoded = (json.dumps(match, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    output = partition / f"matches_{int(manifest['file_index']):05d}.jsonl"
    if output.exists() and output.stat().st_size + len(encoded) > ROTATE_BYTES:
        manifest["file_index"] = int(manifest["file_index"]) + 1
        output = partition / f"matches_{int(manifest['file_index']):05d}.jsonl"
    with output.open("ab") as stream:
        stream.write(encoded)
    return len(encoded)


def eligible_summary(summary: Dict[str, Any], min_rank_tier: int) -> bool:
    """Apply filters available in the cheap publicMatches response."""
    if not is_ranked_match(summary):
        return False
    duration = int(summary.get("duration") or 0)
    if not 300 <= duration <= 7200:
        return False
    if summary.get("radiant_win") is None:
        return False
    rank = int(summary.get("avg_rank_tier") or 0)
    if min_rank_tier and rank < min_rank_tier:
        return False
    radiant = summary.get("radiant_team") or []
    dire = summary.get("dire_team") or []
    return len(radiant) == 5 and len(dire) == 5 and all(radiant) and all(dire)


def save_discovery_page(partition: Path, summaries: list[Dict[str, Any]]) -> tuple[Path, bool]:
    """Persist an immutable, compact Parquet shard of discovery metadata."""
    discovery_dir = partition / "discovery"
    discovery_dir.mkdir(exist_ok=True)
    ids = [int(item["match_id"]) for item in summaries]
    output = discovery_dir / f"public_matches_{max(ids)}_{min(ids)}.parquet"
    if output.exists():
        return output, False
    frame = pd.DataFrame(summaries)
    for column in frame.columns:
        if frame[column].map(lambda value: isinstance(value, (dict, list))).any():
            frame[column] = frame[column].map(
                lambda value: (
                    json.dumps(value, separators=(",", ":"))
                    if isinstance(value, (dict, list))
                    else value
                )
            )
    temporary = output.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False)
    temporary.replace(output)
    return output, True


def get_with_retry(
    api: OpenDotaAPI,
    match_id: int,
    limiter: Optional[SharedRateLimiter] = None,
    stop_event: Optional[threading.Event] = None,
) -> Optional[Dict[str, Any]]:
    for attempt in range(5):
        try:
            return api.get_match_details(match_id)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 429:
                delay = retry_delay(exc, attempt)
                logger.warning("Rate limited; waiting %s seconds", delay)
                if limiter is not None:
                    limiter.defer(delay)
                else:
                    if stop_event and stop_event.wait(delay):
                        return None
                    time.sleep(delay) if stop_event is None else None
                continue
            if status in (404, 422):
                return None
            if status is not None and 500 <= status <= 599:
                if attempt == 4:
                    logger.warning(
                        "Giving up on match %s after repeated OpenDota %s errors",
                        match_id,
                        status,
                    )
                    return None
                delay = min(60, 5 * (attempt + 1))
                logger.warning(
                    "OpenDota returned %s for match %s; retrying in %s seconds",
                    status,
                    match_id,
                    delay,
                )
                if stop_event and stop_event.wait(delay):
                    return None
                time.sleep(delay) if stop_event is None else None
                continue
            raise
        except requests.RequestException:
            if attempt == 4:
                logger.warning("Giving up on match %s after repeated network errors", match_id)
                return None
            delay = 5 * (attempt + 1)
            if stop_event and stop_event.wait(delay):
                return None
            time.sleep(delay) if stop_event is None else None
    return None


def collect(
    target_bytes: int,
    max_matches: Optional[int] = None,
    workers: int = DEFAULT_WORKERS,
    requests_per_minute: Optional[int] = None,
    min_rank_tier: int = 0,
) -> Path:
    if workers <= 0:
        raise ValueError("workers must be greater than zero")
    api_keys = configured_api_keys()
    key_rotator = APIKeyRotator(api_keys)
    total_rpm = resolve_request_rate(api_keys[0] if api_keys else None, requests_per_minute)
    limiter = SharedRateLimiter(total_rpm)
    api = OpenDotaAPI(
        cache_dir="data/cache",
        api_key_provider=key_rotator.next,
        rate_limiter=limiter.wait,
    )
    patch = call_with_retry(lambda: latest_patch(api), limiter, "loading patch metadata")
    partition = RAW_ROOT / f"patch_{int(patch['id'])}_{safe_patch_name(str(patch['name']))}"
    partition.mkdir(parents=True, exist_ok=True)
    manifest_path = partition / "manifest.json"
    manifest = load_manifest(manifest_path, patch, target_bytes)
    manifest["target_bytes"] = target_bytes
    # Legacy partitions were collected without a rank filter, which is
    # equivalent to zero. Do not silently mix stricter criteria into them.
    previous_rank_filter = int(manifest.get("min_rank_tier", 0))
    if manifest.get("last_match_id") is not None and previous_rank_filter != min_rank_tier:
        raise ValueError(
            "min-rank-tier differs from this partition's existing checkpoint "
            f"({previous_rank_filter}); resume with the same value"
        )
    manifest["min_rank_tier"] = min_rank_tier
    if int(manifest.get("matches", 0)) and "ranked_only" not in manifest:
        manifest["contains_legacy_unranked_raw"] = True
    manifest["ranked_only"] = True
    save_manifest(manifest_path, manifest)
    logger.info(
        "Collecting patch %s (ID %s): %.3f/%.3f GB with %s workers at %s total requests/minute",
        patch["name"],
        patch["id"],
        manifest["raw_bytes"] / 1e9,
        target_bytes / 1e9,
        workers,
        total_rpm,
    )

    collected_this_run = 0
    less_than = manifest.get("last_match_id")
    stop_event = threading.Event()

    def download(match_id: int) -> tuple[int, Optional[Dict[str, Any]]]:
        worker_api = OpenDotaAPI(
            cache_dir="data/cache",
            api_key_provider=key_rotator.next,
            rate_limiter=limiter.wait,
        )
        return match_id, get_with_retry(worker_api, match_id, limiter, stop_event)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    interrupted = False
    try:
        while int(manifest["raw_bytes"]) < target_bytes:
            summaries = call_with_retry(
                lambda: api.get_matches(limit=100, less_than_match_id=less_than),
                limiter,
                "discovering public matches",
            )
            if not summaries:
                logger.warning("No additional public matches returned")
                break
            _, new_discovery_page = save_discovery_page(partition, summaries)
            eligible = [item for item in summaries if eligible_summary(item, min_rank_tier)]
            if new_discovery_page:
                manifest["discovered"] = int(manifest.get("discovered", 0)) + len(summaries)
                manifest["eligible"] = int(manifest.get("eligible", 0)) + len(eligible)
                manifest["rejected"] = (
                    int(manifest.get("rejected", 0)) + len(summaries) - len(eligible)
                )
            page_cursor = min(int(summary["match_id"]) for summary in summaries)
            if not eligible:
                less_than = page_cursor
                manifest["last_match_id"] = less_than
                save_manifest(manifest_path, manifest)
                continue
            match_ids = list(dict.fromkeys(int(summary["match_id"]) for summary in eligible))
            if max_matches:
                remaining = max_matches - collected_this_run
                match_ids = match_ids[:remaining]
            less_than = page_cursor
            futures = {executor.submit(download, match_id): match_id for match_id in match_ids}
            for future in concurrent.futures.as_completed(futures):
                expected_match_id = futures[future]
                try:
                    match_id, detail = future.result()
                except Exception as exc:
                    manifest["failed_details"] = int(manifest.get("failed_details", 0)) + 1
                    logger.exception(
                        "Unexpected failure downloading match %s; continuing: %s",
                        expected_match_id,
                        exc,
                    )
                    save_manifest(manifest_path, manifest)
                    continue
                # Only this thread writes JSONL and checkpoint state.
                if detail is None:
                    manifest["failed_details"] = int(manifest.get("failed_details", 0)) + 1
                    save_manifest(manifest_path, manifest)
                    continue
                detail_patch = detail.get("patch")
                if detail_patch is None or int(detail_patch) != int(patch["id"]):
                    manifest["status"] = "patch_boundary_reached"
                    save_manifest(manifest_path, manifest)
                    logger.info("Reached a different/unknown patch at match %s", match_id)
                    for pending in futures:
                        pending.cancel()
                    return partition

                written = append_match(partition, manifest, detail)
                manifest["raw_bytes"] = int(manifest["raw_bytes"]) + written
                manifest["matches"] = int(manifest["matches"]) + 1
                collected_this_run += 1
                save_manifest(manifest_path, manifest)

                if manifest["matches"] % 25 == 0:
                    logger.info(
                        "Patch %s: %s matches, %.3f/%.3f GB",
                        patch["name"],
                        manifest["matches"],
                        manifest["raw_bytes"] / 1e9,
                        target_bytes / 1e9,
                    )
                if manifest["matches"] % 100 == 0:
                    current_patch = call_with_retry(
                        lambda: latest_patch(api),
                        limiter,
                        "checking the current patch",
                    )
                    if int(current_patch["id"]) != int(patch["id"]):
                        manifest["status"] = "superseded"
                        save_manifest(manifest_path, manifest)
                        logger.info(
                            "Patch changed from %s to %s; rolling over",
                            patch["name"],
                            current_patch["name"],
                        )
                        return partition

            # Advance the discovery checkpoint only after every ID in the batch
            # has been handled, so a crash cannot silently skip queued matches.
            manifest["last_match_id"] = less_than
            save_manifest(manifest_path, manifest)
            if int(manifest["raw_bytes"]) >= target_bytes:
                manifest["status"] = "complete"
                save_manifest(manifest_path, manifest)
                return partition
            if max_matches and collected_this_run >= max_matches:
                save_manifest(manifest_path, manifest)
                return partition
    except KeyboardInterrupt:
        interrupted = True
        stop_event.set()
        limiter.stop()
        for pending in futures if "futures" in locals() else ():
            pending.cancel()
        save_manifest(manifest_path, manifest)
        logger.info("Stop requested; checkpoint saved to %s", manifest_path)
        raise
    finally:
        executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
    return partition


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-bytes", type=int, default=DEFAULT_TARGET_BYTES)
    parser.add_argument("--max-matches", type=int, help="stop this run after N new matches")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="bounded detail-download workers"
    )
    parser.add_argument(
        "--requests-per-minute", type=int, help="shared total OpenDota request budget"
    )
    parser.add_argument(
        "--min-rank-tier",
        type=int,
        default=0,
        help="reject public matches below this average rank tier before detail download",
    )
    parser.add_argument(
        "--watch", action="store_true", help="continue across errors and patch changes"
    )
    arguments = parser.parse_args()
    try:
        api_keys = configured_api_keys()
        arguments.requests_per_minute = resolve_request_rate(
            api_keys[0] if api_keys else None, arguments.requests_per_minute
        )
    except ValueError as exc:
        parser.error(str(exc))
    if arguments.watch:
        try:
            while True:
                try:
                    completed_partition = collect(
                        arguments.target_bytes,
                        arguments.max_matches,
                        arguments.workers,
                        arguments.requests_per_minute,
                        arguments.min_rank_tier,
                    )
                    manifest = json.loads(
                        (completed_partition / "manifest.json").read_text(encoding="utf-8")
                    )
                    if manifest.get("status") == "complete":
                        logger.info("Patch target complete: %s", completed_partition)
                        break
                except Exception as exc:
                    logger.exception("Collection cycle failed: %s", exc)
                time.sleep(300)
        except KeyboardInterrupt:
            logger.info("Collector stopped by user")
    else:
        try:
            print(
                collect(
                    arguments.target_bytes,
                    arguments.max_matches,
                    arguments.workers,
                    arguments.requests_per_minute,
                    arguments.min_rank_tier,
                )
            )
        except KeyboardInterrupt:
            logger.info("Collector stopped by user")
