"""Convert the Kaggle/OpenDota historical CSV tables to project Parquet format."""

import logging
from pathlib import Path

import pandas as pd

from src.models.roles import annotate_players_with_roles

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SOURCE_DIR = Path("data/historical/kaggle_dota2_matches")
OUTPUT_FILE = Path("data/processed/dota2_training_dataset_detailed.parquet")

MATCH_COLUMNS = [
    "match_id",
    "start_time",
    "duration",
    "tower_status_radiant",
    "tower_status_dire",
    "barracks_status_radiant",
    "barracks_status_dire",
    "lobby_type",
    "game_mode",
    "radiant_win",
]
PLAYER_COLUMNS = [
    "match_id",
    "player_slot",
    "hero_id",
    "gold_per_min",
    "xp_per_min",
    "kills",
]


def prepare(source_dir: Path = SOURCE_DIR, output_file: Path = OUTPUT_FILE) -> pd.DataFrame:
    match_file = source_dir / "match.csv"
    player_file = source_dir / "players.csv"
    if not match_file.exists() or not player_file.exists():
        raise FileNotFoundError(
            "match.csv and players.csv are required in the historical source directory"
        )

    logger.info("Reading match-level columns")
    matches = pd.read_csv(match_file, usecols=MATCH_COLUMNS)
    logger.info("Reading player-level columns")
    players = pd.read_csv(player_file, usecols=PLAYER_COLUMNS)
    players = players.dropna(subset=["match_id", "player_slot", "hero_id"])
    players = players.sort_values(["match_id", "player_slot"])

    logger.info("Grouping %s players into matches", len(players))
    player_records = {
        int(match_id): annotate_players_with_roles(
            group.drop(columns="match_id").to_dict("records")
        )
        for match_id, group in players.groupby("match_id", sort=False)
        if len(group) == 10
    }
    matches["players"] = matches["match_id"].map(player_records)
    matches = (
        matches[matches["lobby_type"].eq(7) & matches["players"].notna()]
        .sort_values("start_time")
        .reset_index(drop=True)
    )
    matches["avg_rank_tier"] = 0

    output_file.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(output_file, index=False)
    logger.info(
        "Saved %s matches (%0.2f MB) to %s",
        len(matches),
        output_file.stat().st_size / 1_000_000,
        output_file,
    )
    return matches


if __name__ == "__main__":
    prepare()
