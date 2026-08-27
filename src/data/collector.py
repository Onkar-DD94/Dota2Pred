import logging
from typing import Dict

import pandas as pd

from src.data.match_filters import is_ranked_match
from src.data.opendota_api import OpenDotaAPI
from src.models.roles import annotate_players_with_roles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCollector:
    """Collect and aggregate Dota 2 data from multiple sources"""

    def __init__(self):
        self.api = OpenDotaAPI()
        self.heroes_map = {}  # hero_id -> hero_data
        self.hero_stats_map = {}  # hero_id -> stats

    def load_heroes(self):
        """Load hero information"""
        logger.info("Loading heroes...")
        heroes = self.api.get_heroes()
        for hero in heroes:
            self.heroes_map[hero["id"]] = hero
        logger.info(f"Loaded {len(self.heroes_map)} heroes")

    def load_hero_stats(self):
        """Load hero statistics"""
        logger.info("Loading hero statistics...")
        hero_stats = self.api.get_hero_stats()
        for stat in hero_stats:
            self.hero_stats_map[stat["id"]] = stat
        logger.info(f"Loaded stats for {len(self.hero_stats_map)} heroes")

    def collect_matches(self, limit: int = 1000, batch_size: int = 100) -> pd.DataFrame:
        """
        Collect historical matches

        Args:
            limit: Total number of matches to collect
            batch_size: Matches per API request (max 100)

        Returns:
            DataFrame with match data
        """
        logger.info(f"Collecting {limit} matches...")

        all_matches = []
        less_than_id = None
        batches = (limit // batch_size) + (1 if limit % batch_size else 0)

        for batch_num in range(batches):
            to_fetch = min(batch_size, limit - len(all_matches))
            logger.info(f"Batch {batch_num + 1}/{batches} - Fetching {to_fetch} matches")

            try:
                matches = self.api.get_matches(limit=to_fetch, less_than_match_id=less_than_id)
                matches = [match for match in matches if is_ranked_match(match)]
                if not matches:
                    logger.info("No more matches available")
                    break

                all_matches.extend(matches)
                less_than_id = matches[-1]["match_id"]

            except Exception as e:
                logger.error(f"Error fetching batch {batch_num + 1}: {e}")
                break

        logger.info(f"Collected {len(all_matches)} matches total")
        return pd.DataFrame(all_matches)

    def collect_match_details(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Expand public-match summaries into full player/building records."""
        details = []
        for position, summary in enumerate(matches_df.to_dict("records"), start=1):
            match_id = int(summary["match_id"])
            try:
                detail = self.api.get_match_details(match_id)
                if isinstance(detail.get("players"), list):
                    detail["players"] = annotate_players_with_roles(detail["players"])
                for key in ("avg_rank_tier", "num_rank_tier", "skill"):
                    if detail.get(key) is None and summary.get(key) is not None:
                        detail[key] = summary[key]
                details.append(detail)
            except Exception as exc:
                logger.warning("Could not load details for match %s: %s", match_id, exc)
            if position % 25 == 0:
                logger.info("Loaded details for %s/%s matches", position, len(matches_df))
        return pd.DataFrame(details)

    def get_live_games(self) -> pd.DataFrame:
        """Get current live games"""
        logger.info("Fetching live games...")
        try:
            games = self.api.get_live_games(min_rank=60)  # Immortal rank
            logger.info(f"Found {len(games)} live games")
            return pd.DataFrame(games)
        except Exception as e:
            logger.error(f"Error fetching live games: {e}")
            return pd.DataFrame()

    def get_hero_winrates(self) -> Dict[int, float]:
        """Get win rates for all heroes"""
        win_rates = {}
        for hero_id, stats in self.hero_stats_map.items():
            if stats.get("pro_win") and stats.get("pro_pick"):
                # Calculate win rate from pro stats
                win_rate = stats["pro_win"] / stats["pro_pick"] if stats["pro_pick"] > 0 else 0.5
            else:
                # Fallback to pub stats
                win_rate = stats.get("1_pick_win_rate", 0.5)
            win_rates[hero_id] = win_rate

        return win_rates


if __name__ == "__main__":
    collector = DataCollector()

    # Load reference data
    collector.load_heroes()
    collector.load_hero_stats()

    # Collect matches (small batch for testing)
    matches_df = collector.collect_matches(limit=100)
    print(f"\nMatches dataframe shape: {matches_df.shape}")
    print(f"Columns: {matches_df.columns.tolist()}")
    print(f"\nFirst match:\n{matches_df.iloc[0] if len(matches_df) > 0 else 'No matches'}")

    # Get live games
    live_df = collector.get_live_games()
    print(f"\nLive games: {len(live_df)}")
