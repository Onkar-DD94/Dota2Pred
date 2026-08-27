"""Convert one completed patch partition into a patch-specific Parquet dataset."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.models.roles import annotate_players_with_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MATCH_FIELDS = [
    "match_id",
    "radiant_win",
    "start_time",
    "duration",
    "patch",
    "lobby_type",
    "game_mode",
    "avg_rank_tier",
    "tower_status_radiant",
    "tower_status_dire",
    "barracks_status_radiant",
    "barracks_status_dire",
    "players",
]


def prepare(partition: Path) -> Path:
    manifest_path = partition / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("Patch partition has not reached its configured byte target")

    rows = []
    for source in sorted(partition.glob("matches_*.jsonl")):
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                match = json.loads(line)
                if isinstance(match.get("players"), list):
                    match["players"] = annotate_players_with_roles(match["players"])
                rows.append({field: match.get(field) for field in MATCH_FIELDS})
    data = pd.DataFrame(rows)
    data = data[
        data["lobby_type"].eq(7)
        & data["duration"].between(300, 7200)
        & data["players"].apply(lambda players: isinstance(players, list) and len(players) == 10)
    ].sort_values("start_time")
    output_dir = Path("data/processed") / partition.name
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "matches_detailed.parquet"
    data.to_parquet(output, index=False)
    metadata = {
        **manifest,
        "usable_matches": len(data),
        "ranked_only": True,
        "player_roles": {
            "labels": ["carry", "mid", "offlane", "support", "hard_support"],
            "fields": ["role_label", "role_confidence", "role_source"],
            "inferred": True,
        },
        "processed_file": str(output),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    logger.info("Saved %s patch-%s matches to %s", len(data), manifest["patch_name"], output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", type=Path)
    args = parser.parse_args()
    print(prepare(args.partition))
