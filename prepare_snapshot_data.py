"""Build leakage-safe, minute-level training features from historical tables."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SOURCE = Path("data/historical/kaggle_dota2_matches")
OUTPUT = Path("data/processed/dota2_snapshot_features.parquet")
RADIANT_SLOTS = [0, 1, 2, 3, 4]
DIRE_SLOTS = [128, 129, 130, 131, 132]
ROLES = ("carry", "mid", "offlane", "support", "hard_support")


def _add_towers_remaining(snapshots: pd.DataFrame, objectives: pd.DataFrame) -> None:
    tower_events = objectives[objectives["subtype"].eq("CHAT_MESSAGE_TOWER_KILL")].copy()
    tower_events = tower_events[tower_events["team"].isin([2, 3])]
    # Event team is the destroying team, so the opposing side loses a tower.
    event_times = {
        (int(match_id), "dire" if int(team) == 2 else "radiant"): np.sort(group["time"].to_numpy())
        for (match_id, team), group in tower_events.groupby(["match_id", "team"])
    }
    snapshots["radiant_buildings_remaining"] = 11
    snapshots["dire_buildings_remaining"] = 11
    for match_id, indices in snapshots.groupby("match_id", sort=False).groups.items():
        times = snapshots.loc[indices, "snapshot_seconds"].to_numpy()
        for team in ("radiant", "dire"):
            destroyed_at = event_times.get((int(match_id), team), np.array([]))
            snapshots.loc[indices, f"{team}_buildings_remaining"] = 11 - np.searchsorted(
                destroyed_at, times, side="right"
            )


def prepare(source: Path = SOURCE, output: Path = OUTPUT) -> pd.DataFrame:
    logger.info("Loading minute-level gold and XP history")
    snapshots = pd.read_csv(source / "player_time.csv")
    matches = pd.read_csv(
        source / "match.csv",
        usecols=["match_id", "start_time", "duration", "radiant_win", "lobby_type"],
    )
    matches = matches[matches["lobby_type"].eq(7) & matches["duration"].between(300, 7200)].copy()
    players = pd.read_csv(source / "players.csv", usecols=["match_id", "player_slot", "hero_id"])

    snapshots = snapshots.rename(columns={"times": "snapshot_seconds"})
    snapshots = snapshots.merge(matches, on="match_id", how="inner", validate="many_to_one")
    # Start at minute 5 and exclude observations at/after the final minute.
    snapshots = snapshots[
        (snapshots["snapshot_seconds"] >= 300)
        & (snapshots["snapshot_seconds"] < snapshots["duration"])
    ].copy()
    snapshots["duration"] = snapshots["snapshot_seconds"] / 60.0
    snapshots["game_duration_min"] = snapshots["duration"]
    snapshots["is_early_game"] = (snapshots["duration"] < 20).astype("int8")
    snapshots["is_mid_game"] = (
        snapshots["duration"].between(20, 40, inclusive="left").astype("int8")
    )
    snapshots["is_late_game"] = (snapshots["duration"] >= 40).astype("int8")

    hero_pivot = players.pivot(index="match_id", columns="player_slot", values="hero_id")
    for team, slots in (("radiant", RADIANT_SLOTS), ("dire", DIRE_SLOTS)):
        heroes = hero_pivot.reindex(columns=slots).fillna(0)
        snapshots = snapshots.merge(
            heroes.add_prefix(f"{team}_hero_").reset_index(), on="match_id", how="left"
        )
        hero_columns = [f"{team}_hero_{slot}" for slot in slots]
        snapshots[f"{team}_avg_hero_id"] = snapshots[hero_columns].mean(axis=1)
        snapshots[f"{team}_max_hero_id"] = snapshots[hero_columns].max(axis=1)
        snapshots[f"{team}_hero_count"] = (snapshots[hero_columns] > 0).sum(axis=1)
        snapshots[f"{team}_diversity"] = snapshots[hero_columns].nunique(axis=1)

        for metric, raw_prefix in (("gold_per_min", "gold_t"), ("xp_per_min", "xp_t")):
            metric_columns = []
            for position, slot in enumerate(slots, start=1):
                column = f"{team}_player_{position}_{metric}"
                snapshots[column] = snapshots[f"{raw_prefix}_{slot}"] / snapshots["duration"]
                metric_columns.append(column)
            snapshots[f"{team}_team_{metric}"] = snapshots[metric_columns].sum(axis=1)

        # The historical archive has no authoritative positions. Rank only the
        # information visible at this snapshot and retain a deliberately low
        # confidence so this heuristic cannot masquerade as a ground-truth label.
        gold = snapshots[[f"gold_t_{slot}" for slot in slots]].to_numpy(dtype=float)
        xp = snapshots[[f"xp_t_{slot}" for slot in slots]].to_numpy(dtype=float)
        last_hits = snapshots[[f"lh_t_{slot}" for slot in slots]].to_numpy(dtype=float)
        farm_order = np.argsort(-(gold + xp * 0.5 + last_hits * 100.0), axis=1, kind="stable")
        row_indices = np.arange(len(snapshots))
        for rank, role in enumerate(ROLES):
            player_indices = farm_order[:, rank]
            snapshots[f"{team}_{role}_gold_per_min"] = (
                gold[row_indices, player_indices] / snapshots["duration"]
            )
            snapshots[f"{team}_{role}_xp_per_min"] = (
                xp[row_indices, player_indices] / snapshots["duration"]
            )
            snapshots[f"{team}_{role}_role_confidence"] = 0.38 if rank < 3 else 0.40

    logger.info("Reconstructing tower state at each snapshot")
    objectives = pd.read_csv(
        source / "objectives.csv", usecols=["match_id", "subtype", "team", "time"]
    )
    _add_towers_remaining(snapshots, objectives)

    # Hero slot columns provide meaningful draft identity; remove raw time-series columns.
    raw_columns = [
        column for column in snapshots if column.startswith(("gold_t_", "xp_t_", "lh_t_"))
    ]
    snapshots = snapshots.drop(columns=raw_columns)
    snapshots["avg_skill"] = 0
    snapshots["radiant_team_count"] = 1
    snapshots["dire_team_count"] = 0
    snapshots = snapshots.sort_values(["start_time", "match_id", "snapshot_seconds"])
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(output, index=False)
    logger.info(
        "Saved %s snapshots from %s matches (%0.2f MB)",
        len(snapshots),
        snapshots["match_id"].nunique(),
        output.stat().st_size / 1_000_000,
    )
    return snapshots


if __name__ == "__main__":
    prepare()
