"""Atomically remove non-ranked matches from an existing raw partition."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.data.match_filters import is_ranked_match


def filter_partition(partition: Path) -> tuple[int, int, int]:
    manifest_path = partition / "manifest.json"
    sources = sorted(partition.glob("matches_*.jsonl"))
    if not manifest_path.exists() or not sources:
        raise FileNotFoundError("partition must contain manifest.json and matches_*.jsonl")

    temporary_files: list[tuple[Path, Path]] = []
    total = 0
    retained = 0
    retained_bytes = 0
    try:
        for source in sources:
            temporary = source.with_suffix(".ranked.tmp")
            with (
                source.open(encoding="utf-8") as input_stream,
                temporary.open("w", encoding="utf-8", newline="\n") as output_stream,
            ):
                for line in input_stream:
                    match = json.loads(line)
                    total += 1
                    if is_ranked_match(match):
                        output_stream.write(line.rstrip("\r\n") + "\n")
                        retained += 1
            retained_bytes += temporary.stat().st_size
            temporary_files.append((source, temporary))
    except Exception:
        for _, temporary in temporary_files:
            temporary.unlink(missing_ok=True)
        raise

    for source, temporary in temporary_files:
        temporary.replace(source)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["matches"] = retained
    manifest["raw_bytes"] = retained_bytes
    manifest["ranked_only"] = True
    manifest.pop("contains_legacy_unranked_raw", None)
    manifest["removed_unranked_matches"] = total - retained
    manifest["ranked_migration_at"] = datetime.now(timezone.utc).isoformat()
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary_manifest = manifest_path.with_suffix(".ranked.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    return total, retained, retained_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", type=Path)
    args = parser.parse_args()
    before, after, size = filter_partition(args.partition)
    print(f"Retained {after}/{before} ranked matches ({size} bytes)")
