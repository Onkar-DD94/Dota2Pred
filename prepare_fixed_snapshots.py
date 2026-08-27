"""Build leakage-safe minute-10/20/30 datasets from parsed OpenDota timelines."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from src.data.match_filters import is_ranked_match
from src.models.roles import ROLES, infer_team_roles

logger = logging.getLogger(__name__)

DEFAULT_MINUTES = (10, 20, 30)
CORE_TIMELINES = ("gold_t", "xp_t", "lh_t", "dn_t")


def _is_radiant(player: Mapping[str, Any]) -> bool:
    if "isRadiant" in player:
        return bool(player["isRadiant"])
    try:
        return int(player.get("player_slot", 128)) < 128
    except (TypeError, ValueError):
        return False


def _timeline_value(player: Mapping[str, Any], field: str, index: int) -> float:
    timeline = player.get(field)
    if not isinstance(timeline, list) or index >= len(timeline):
        return 0.0
    try:
        return max(0.0, float(timeline[index] or 0))
    except (TypeError, ValueError):
        return 0.0


def _event_count(events: Any, snapshot_seconds: int, *, hero_kills_only: bool = False) -> int:
    if not isinstance(events, list):
        return 0
    count = 0
    for event in events:
        if not isinstance(event, Mapping):
            continue
        try:
            before_snapshot = int(event.get("time", snapshot_seconds + 1)) <= snapshot_seconds
        except (TypeError, ValueError):
            before_snapshot = False
        if not before_snapshot:
            continue
        if hero_kills_only and not str(event.get("key", "")).startswith("npc_dota_hero_"):
            continue
        count += 1
    return count


def _timeline_index(player: Mapping[str, Any], snapshot_seconds: int) -> int | None:
    times = player.get("times")
    if not isinstance(times, list):
        return None
    try:
        return times.index(snapshot_seconds)
    except ValueError:
        return None


def _building_and_objective_state(objectives: Any, snapshot_seconds: int) -> dict[str, float]:
    destroyed = {"radiant_towers": 0, "dire_towers": 0, "radiant_barracks": 0, "dire_barracks": 0}
    roshans = {"radiant": 0, "dire": 0}
    for event in objectives if isinstance(objectives, list) else []:
        if not isinstance(event, Mapping):
            continue
        try:
            if int(event.get("time", snapshot_seconds + 1)) > snapshot_seconds:
                continue
        except (TypeError, ValueError):
            continue
        event_type = event.get("type")
        if event_type == "CHAT_MESSAGE_ROSHAN_KILL":
            if event.get("team") == 2:
                roshans["radiant"] += 1
            elif event.get("team") == 3:
                roshans["dire"] += 1
        if event_type != "building_kill":
            continue
        key = str(event.get("key", ""))
        side = "radiant" if "goodguys" in key else "dire" if "badguys" in key else None
        if side and "tower" in key:
            destroyed[f"{side}_towers"] += 1
        elif side and "rax" in key:
            destroyed[f"{side}_barracks"] += 1

    state: dict[str, float] = {}
    for team in ("radiant", "dire"):
        state[f"{team}_towers_remaining"] = max(0, 11 - destroyed[f"{team}_towers"])
        state[f"{team}_barracks_remaining"] = max(0, 6 - destroyed[f"{team}_barracks"])
        state[f"{team}_buildings_remaining"] = (
            state[f"{team}_towers_remaining"] + state[f"{team}_barracks_remaining"]
        )
        state[f"{team}_roshan_kills"] = roshans[team]
    state["tower_difference"] = state["radiant_towers_remaining"] - state["dire_towers_remaining"]
    state["barracks_difference"] = (
        state["radiant_barracks_remaining"] - state["dire_barracks_remaining"]
    )
    state["roshan_difference"] = state["radiant_roshan_kills"] - state["dire_roshan_kills"]
    return state


def snapshot_record(match: Mapping[str, Any], minute: int) -> dict[str, Any] | None:
    """Create one record without reading any event/value after the cutoff."""
    snapshot_seconds = int(minute) * 60
    if not is_ranked_match(match) or match.get("radiant_win") is None:
        return None
    try:
        if int(match.get("duration") or 0) <= snapshot_seconds:
            return None
    except (TypeError, ValueError):
        return None

    players = match.get("players")
    if not isinstance(players, list) or len(players) != 10:
        return None
    radiant = sorted(
        (player for player in players if isinstance(player, Mapping) and _is_radiant(player)),
        key=lambda player: int(player.get("player_slot", 0) or 0),
    )
    dire = sorted(
        (player for player in players if isinstance(player, Mapping) and not _is_radiant(player)),
        key=lambda player: int(player.get("player_slot", 128) or 128),
    )
    if len(radiant) != 5 or len(dire) != 5:
        return None

    indices = [_timeline_index(player, snapshot_seconds) for player in radiant + dire]
    if any(index is None for index in indices):
        return None
    for player, index in zip(radiant + dire, indices):
        if any(
            not isinstance(player.get(field), list) or index >= len(player[field])
            for field in CORE_TIMELINES
        ):
            return None

    result: dict[str, Any] = {
        "match_id": int(match["match_id"]),
        "start_time": int(match.get("start_time") or 0),
        "patch": int(match.get("patch") or 0),
        "lobby_type": 7,
        "radiant_win": int(bool(match["radiant_win"])),
        "snapshot_minute": int(minute),
        "snapshot_seconds": snapshot_seconds,
        # Duration is the observation time, never the final match duration.
        "duration": float(minute),
        "game_duration_min": float(minute),
        "is_early_game": int(minute < 20),
        "is_mid_game": int(20 <= minute < 40),
        "is_late_game": int(minute >= 40),
        "avg_skill": float(match.get("avg_rank_tier") or 0),
        "radiant_team_count": 1,
        "dire_team_count": 0,
    }

    snapshot_players: dict[str, list[dict[str, Any]]] = {"radiant": [], "dire": []}
    for team, team_players, offset in (("radiant", radiant, 0), ("dire", dire, 128)):
        heroes = []
        for position, (player, index) in enumerate(
            zip(team_players, indices[:5] if team == "radiant" else indices[5:])
        ):
            hero_id = int(player.get("hero_id") or 0)
            heroes.append(hero_id)
            result[f"{team}_hero_{offset + position}"] = hero_id
            current = {
                "player_slot": int(player.get("player_slot") or offset + position),
                "hero_id": hero_id,
                # OpenDota's final parsed lane labels have no timestamp. Strict
                # snapshots therefore infer roles only from cutoff-visible data.
                "gold": _timeline_value(player, "gold_t", index),
                "xp": _timeline_value(player, "xp_t", index),
                "gold_per_min": _timeline_value(player, "gold_t", index) / minute,
                "xp_per_min": _timeline_value(player, "xp_t", index) / minute,
                "last_hits": _timeline_value(player, "lh_t", index),
                "denies": _timeline_value(player, "dn_t", index),
                "kills": _event_count(
                    player.get("kills_log"), snapshot_seconds, hero_kills_only=True
                ),
                "obs_placed": _event_count(player.get("obs_log"), snapshot_seconds),
                "sen_placed": _event_count(player.get("sen_log"), snapshot_seconds),
                "buybacks": _event_count(player.get("buyback_log"), snapshot_seconds),
            }
            snapshot_players[team].append(current)
            for metric in (
                "gold",
                "xp",
                "gold_per_min",
                "xp_per_min",
                "last_hits",
                "denies",
                "kills",
                "obs_placed",
                "sen_placed",
                "buybacks",
            ):
                result[f"{team}_player_{position + 1}_{metric}"] = current[metric]

        result[f"{team}_hero_count"] = len([hero for hero in heroes if hero])
        result[f"{team}_diversity"] = len(set(hero for hero in heroes if hero))
        for metric in (
            "gold",
            "xp",
            "gold_per_min",
            "xp_per_min",
            "last_hits",
            "denies",
            "kills",
            "obs_placed",
            "sen_placed",
            "buybacks",
        ):
            result[f"{team}_team_{metric}"] = sum(
                player[metric] for player in snapshot_players[team]
            )

        assignments = infer_team_roles(
            snapshot_players[team], signal_scope="snapshot", allow_performance_fallback=True
        )
        for role in ROLES:
            assignment = assignments.get(role)
            for metric in (
                "gold",
                "xp",
                "gold_per_min",
                "xp_per_min",
                "last_hits",
                "denies",
                "kills",
                "obs_placed",
                "sen_placed",
                "buybacks",
            ):
                result[f"{team}_{role}_{metric}"] = (
                    float(assignment.player.get(metric, 0) or 0) if assignment else 0.0
                )
            result[f"{team}_{role}_role_confidence"] = assignment.confidence if assignment else 0.0

    for metric in (
        "gold",
        "xp",
        "gold_per_min",
        "xp_per_min",
        "last_hits",
        "denies",
        "kills",
        "obs_placed",
        "sen_placed",
        "buybacks",
    ):
        result[f"team_{metric}_difference"] = (
            result[f"radiant_team_{metric}"] - result[f"dire_team_{metric}"]
        )
    # Stable, concise names for the match-state advantages requested by the
    # model schema. The original team and role values above remain available.
    result["team_gold_difference"] = result["radiant_team_gold"] - result["dire_team_gold"]
    result["team_xp_difference"] = result["radiant_team_xp"] - result["dire_team_xp"]
    result["team_kill_difference"] = result["radiant_team_kills"] - result["dire_team_kills"]
    result["carry_gpm_difference"] = (
        result["radiant_carry_gold_per_min"] - result["dire_carry_gold_per_min"]
    )
    result["mid_xpm_difference"] = result["radiant_mid_xp_per_min"] - result["dire_mid_xp_per_min"]
    result["offlane_gold_difference"] = result["radiant_offlane_gold"] - result["dire_offlane_gold"]
    for team in ("radiant", "dire"):
        result[f"{team}_support_wards"] = sum(
            result[f"{team}_{role}_{ward_metric}"]
            for role in ("support", "hard_support")
            for ward_metric in ("obs_placed", "sen_placed")
        )
    result["support_ward_difference"] = (
        result["radiant_support_wards"] - result["dire_support_wards"]
    )
    result.update(_building_and_objective_state(match.get("objectives"), snapshot_seconds))
    return result


def iter_raw_matches(raw_root: Path) -> Iterable[dict[str, Any]]:
    for source in sorted(raw_root.glob("patch_*/matches_*.jsonl")):
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def build_fixed_snapshots(
    raw_root: Path = Path("data/raw"),
    output_dir: Path = Path("data/processed/fixed_snapshots"),
    minutes: tuple[int, ...] = DEFAULT_MINUTES,
) -> dict[int, Path]:
    rows: dict[int, list[dict[str, Any]]] = {minute: [] for minute in minutes}
    rejected: dict[int, Counter] = {minute: Counter() for minute in minutes}
    raw_matches = 0
    duplicate_raw_matches = 0
    seen_match_ids: set[int] = set()
    for match in iter_raw_matches(raw_root):
        raw_matches += 1
        try:
            match_id = int(match.get("match_id"))
        except (TypeError, ValueError):
            match_id = 0
        if not match_id or match_id in seen_match_ids:
            duplicate_raw_matches += 1
            continue
        seen_match_ids.add(match_id)
        for minute in minutes:
            record = snapshot_record(match, minute)
            if record is None:
                rejected[minute]["ineligible_or_unparsed"] += 1
            else:
                rows[minute].append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "source": "OpenDota parsed player timelines",
        "raw_matches_scanned": raw_matches,
        "unique_matches_scanned": len(seen_match_ids),
        "duplicate_raw_matches_skipped": duplicate_raw_matches,
        "leakage_policy": (
            "Only exact-cutoff timeline values and events at/before the snapshot are included; "
            "final duration, final GPM/XPM, final items, and final building bitmasks are excluded."
        ),
        "net_worth_policy": (
            "Parsed matches do not provide a timestamped net-worth timeline. Fixed snapshots "
            "therefore expose offlane_gold_difference as a cumulative-gold proxy and never "
            "mislabel final net_worth as a cutoff value."
        ),
        "datasets": {},
    }
    for minute in minutes:
        frame = pd.DataFrame(rows[minute]).sort_values(["start_time", "match_id"])
        if frame.empty:
            raise RuntimeError(f"No eligible parsed matches for minute {minute}")
        if frame["match_id"].duplicated().any():
            raise RuntimeError(f"Duplicate match IDs in minute-{minute} snapshot")
        output = output_dir / f"minute_{minute}.parquet"
        temporary = output.with_suffix(".tmp.parquet")
        frame.to_parquet(temporary, index=False)
        temporary.replace(output)
        outputs[minute] = output
        metadata["datasets"][str(minute)] = {
            "path": str(output),
            "rows": len(frame),
            "columns": len(frame.columns),
            "bytes": output.stat().st_size,
            "rejected": dict(rejected[minute]),
        }
        logger.info("Saved minute-%s: %s rows, %s columns", minute, len(frame), len(frame.columns))

    manifest = output_dir / "manifest.json"
    manifest.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/fixed_snapshots"))
    parser.add_argument("--minutes", type=int, nargs="+", default=list(DEFAULT_MINUTES))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    built = build_fixed_snapshots(args.raw_root, args.output_dir, tuple(args.minutes))
    for minute, path in built.items():
        print(f"Minute {minute}: {path}")
