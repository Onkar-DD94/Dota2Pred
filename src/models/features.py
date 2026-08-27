import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.models.draft_features import DraftStats
from src.models.roles import ROLES, infer_team_roles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering for Dota 2 match prediction"""

    # Dota 2 game constants
    HERO_COUNT = 123  # Approximate as of 2024
    ITEM_COUNT = 180  # Approximate

    # Features to extract
    FEATURE_CATEGORIES = ["hero_features", "team_features", "item_features", "game_phase_features"]

    PLAYER_METRICS = ("gold_per_min", "xp_per_min", "kills")
    TEAM_SIZE = 5
    MAX_PLAUSIBLE_RATE = 2_500.0

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = []
        self.draft_stats: DraftStats | None = None

    def engineer_features(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from raw match data

        Args:
            matches_df: DataFrame with raw match data

        Returns:
            DataFrame with engineered features
        """
        logger.info("Engineering features from match data...")

        if "players" in matches_df:
            valid = matches_df["players"].apply(self._has_plausible_player_rates)
            rejected = int((~valid).sum())
            if rejected:
                logger.warning("Quarantined %s matches with corrupt GPM/XPM values", rejected)
                matches_df = matches_df.loc[valid].copy()

        features = pd.DataFrame(index=matches_df.index)

        # Extract basic match info
        features["match_id"] = matches_df["match_id"]
        features["radiant_win"] = matches_df["radiant_win"].astype(int)
        features["duration"] = matches_df["duration"] / 60  # Convert to minutes
        features["start_time"] = pd.to_datetime(matches_df["start_time"], unit="s")

        # Hero features
        if "players" in matches_df:
            split_players = matches_df["players"].apply(self._split_players)
            radiant_heroes = split_players.apply(
                lambda teams: [int(player.get("hero_id", 0) or 0) for player in teams[0]]
            )
            dire_heroes = split_players.apply(
                lambda teams: [int(player.get("hero_id", 0) or 0) for player in teams[1]]
            )
        else:
            radiant_heroes = matches_df["radiant_team"].apply(self._extract_hero_ids)
            dire_heroes = matches_df["dire_team"].apply(self._extract_hero_ids)

        hero_features = self._create_hero_features(radiant_heroes, dire_heroes)
        features = pd.concat([features, hero_features], axis=1)

        # Team composition features
        team_features = self._create_team_composition_features(radiant_heroes, dire_heroes)
        features = pd.concat([features, team_features], axis=1)

        # Player economy/combat and team totals from detailed match data.
        player_features = self._create_player_performance_features(matches_df)
        features = pd.concat([features, player_features], axis=1)

        # Remaining towers and barracks for each team.
        building_features = self._create_building_features(matches_df)
        features = pd.concat([features, building_features], axis=1)

        # Game phase features
        game_features = self._create_game_phase_features(matches_df)
        features = pd.concat([features, game_features], axis=1)

        # Skill level features
        if "skill" in matches_df:
            skill = matches_df["skill"]
        elif "avg_rank_tier" in matches_df:
            skill = matches_df["avg_rank_tier"]
        else:
            skill = pd.Series(0, index=matches_df.index)
        features["avg_skill"] = skill.fillna(0)

        logger.info(f"Created {len(features.columns)} features")
        self.feature_names = features.columns.tolist()

        return features

    @staticmethod
    def _extract_hero_ids(team_data) -> List[int]:
        """Extract hero IDs from team data"""
        if isinstance(team_data, (list, tuple, np.ndarray)):
            return [
                int(player.get("hero_id", 0) if isinstance(player, dict) else player)
                for player in team_data
            ]
        return []

    @staticmethod
    def _is_radiant_player(player: Dict[str, Any]) -> bool:
        if "isRadiant" in player:
            return bool(player["isRadiant"])
        if "is_radiant" in player:
            return bool(player["is_radiant"])
        try:
            return int(player.get("player_slot", 128)) < 128
        except (TypeError, ValueError):
            return False

    @classmethod
    def _split_players(cls, value: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        players = (
            [player for player in value if isinstance(player, dict)]
            if isinstance(value, (list, tuple, np.ndarray))
            else []
        )
        radiant = [player for player in players if cls._is_radiant_player(player)]
        dire = [player for player in players if not cls._is_radiant_player(player)]
        key = lambda player: int(player.get("player_slot", 0) or 0)
        return sorted(radiant, key=key)[: cls.TEAM_SIZE], sorted(dire, key=key)[: cls.TEAM_SIZE]

    @classmethod
    def _has_plausible_player_rates(cls, value: Any) -> bool:
        """Reject records whose rate fields are clearly corrupt, not merely elite."""
        if not isinstance(value, (list, tuple, np.ndarray)):
            return True
        for player in value:
            if not isinstance(player, dict):
                continue
            for metric in ("gold_per_min", "xp_per_min"):
                raw = player.get(metric)
                if raw is None:
                    continue
                try:
                    rate = float(raw)
                except (TypeError, ValueError):
                    return False
                if not np.isfinite(rate) or rate < 0 or rate > cls.MAX_PLAUSIBLE_RATE:
                    return False
        return True

    @classmethod
    def _create_player_performance_features(cls, matches_df: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=matches_df.index)
        player_series = (
            matches_df["players"]
            if "players" in matches_df
            else pd.Series([[]] * len(matches_df), index=matches_df.index)
        )
        split = player_series.apply(cls._split_players)

        for team_index, team in enumerate(("radiant", "dire")):
            for metric in cls.PLAYER_METRICS:
                columns = []
                for slot in range(cls.TEAM_SIZE):
                    column = f"{team}_player_{slot + 1}_{metric}"
                    result[column] = split.apply(
                        lambda teams, ti=team_index, s=slot, m=metric: (
                            float(teams[ti][s].get(m, 0) or 0) if len(teams[ti]) > s else 0.0
                        )
                    )
                    columns.append(column)
                result[f"{team}_team_{metric}"] = result[columns].sum(axis=1)

            # Preserve legacy slot features for saved-model compatibility while
            # adding position-aware values for newly trained models.
            role_assignments = split.apply(
                lambda teams, ti=team_index: infer_team_roles(
                    teams[ti], signal_scope="final", allow_performance_fallback=True
                )
            )
            for role in ROLES:
                for metric in cls.PLAYER_METRICS:
                    result[f"{team}_{role}_{metric}"] = role_assignments.apply(
                        lambda assignments, r=role, m=metric: (
                            float(assignments[r].player.get(m, 0) or 0) if r in assignments else 0.0
                        )
                    )
                result[f"{team}_{role}_role_confidence"] = role_assignments.apply(
                    lambda assignments, r=role: (
                        assignments[r].confidence if r in assignments else 0.0
                    )
                )

            # Preserve the absolute values used by the relative match-state
            # features. OpenDota's net_worth is the appropriate final-state
            # team-gold measure; total_gold is cumulative earned gold and is
            # intentionally not substituted for it here.
            result[f"{team}_team_gold"] = split.apply(
                lambda teams, ti=team_index: sum(
                    cls._numeric(player.get("net_worth")) for player in teams[ti]
                )
            )
            result[f"{team}_team_xp"] = split.apply(
                lambda teams, ti=team_index: sum(
                    cls._numeric(player.get("total_xp")) for player in teams[ti]
                )
            )
            result[f"{team}_offlane_net_worth"] = role_assignments.apply(
                lambda assignments: (
                    cls._numeric(assignments["offlane"].player.get("net_worth"))
                    if "offlane" in assignments
                    else 0.0
                )
            )
            result[f"{team}_support_wards"] = role_assignments.apply(
                lambda assignments: sum(
                    cls._numeric(assignments[role].player.get("obs_placed"))
                    + cls._numeric(assignments[role].player.get("sen_placed"))
                    for role in ("support", "hard_support")
                    if role in assignments
                )
            )

        result["team_gold_difference"] = result["radiant_team_gold"] - result["dire_team_gold"]
        result["team_xp_difference"] = result["radiant_team_xp"] - result["dire_team_xp"]
        result["team_kill_difference"] = result["radiant_team_kills"] - result["dire_team_kills"]
        result["carry_gpm_difference"] = (
            result["radiant_carry_gold_per_min"] - result["dire_carry_gold_per_min"]
        )
        result["mid_xpm_difference"] = (
            result["radiant_mid_xp_per_min"] - result["dire_mid_xp_per_min"]
        )
        result["offlane_net_worth_difference"] = (
            result["radiant_offlane_net_worth"] - result["dire_offlane_net_worth"]
        )
        result["support_ward_difference"] = (
            result["radiant_support_wards"] - result["dire_support_wards"]
        )
        return result

    @staticmethod
    def _numeric(value: Any) -> float:
        try:
            number = float(value or 0)
            return number if np.isfinite(number) else 0.0
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _count_buildings(tower_status: Any, barracks_status: Any) -> int:
        """Count standing towers and barracks represented by OpenDota bitmasks."""
        try:
            towers = max(0, int(tower_status or 0)).bit_count()
            barracks = max(0, int(barracks_status or 0)).bit_count()
            return towers + barracks
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _create_building_features(cls, matches_df: pd.DataFrame) -> pd.DataFrame:
        result = pd.DataFrame(index=matches_df.index)
        for team in ("radiant", "dire"):
            towers = matches_df.get(f"tower_status_{team}", pd.Series(0, index=matches_df.index))
            barracks = matches_df.get(
                f"barracks_status_{team}", pd.Series(0, index=matches_df.index)
            )
            result[f"{team}_towers_remaining"] = [
                max(0, int(tower or 0)).bit_count() if pd.notna(tower) else 0 for tower in towers
            ]
            result[f"{team}_barracks_remaining"] = [
                max(0, int(barrack or 0)).bit_count() if pd.notna(barrack) else 0
                for barrack in barracks
            ]
            result[f"{team}_buildings_remaining"] = [
                cls._count_buildings(tower, barrack) for tower, barrack in zip(towers, barracks)
            ]
        result["tower_difference"] = (
            result["radiant_towers_remaining"] - result["dire_towers_remaining"]
        )
        return result

    @staticmethod
    def _create_hero_features(radiant_heroes: pd.Series, dire_heroes: pd.Series) -> pd.DataFrame:
        """Create features based on hero selection"""
        features = pd.DataFrame(index=radiant_heroes.index)

        # Hero count verification
        features["radiant_hero_count"] = radiant_heroes.apply(len)
        features["dire_hero_count"] = dire_heroes.apply(len)

        return features

    @staticmethod
    def _create_team_composition_features(
        radiant_heroes: pd.Series, dire_heroes: pd.Series
    ) -> pd.DataFrame:
        """Create features based on team composition"""
        features = pd.DataFrame(index=radiant_heroes.index)

        # Team composition diversity (number of unique heroes)
        features["radiant_diversity"] = radiant_heroes.apply(lambda x: len(set(x)) if x else 0)
        features["dire_diversity"] = dire_heroes.apply(lambda x: len(set(x)) if x else 0)
        return features

    @staticmethod
    def _create_game_phase_features(matches_df: pd.DataFrame) -> pd.DataFrame:
        """Create features related to game phase"""
        features = pd.DataFrame(index=matches_df.index)

        # Game duration phases
        features["game_duration_min"] = matches_df["duration"] / 60
        features["is_early_game"] = (matches_df["duration"] / 60 < 20).astype(int)
        features["is_mid_game"] = (
            (matches_df["duration"] / 60 >= 20) & (matches_df["duration"] / 60 < 40)
        ).astype(int)
        features["is_late_game"] = (matches_df["duration"] / 60 >= 40).astype(int)

        # Game outcome
        features["radiant_team_count"] = 1  # Radiant perspective
        features["dire_team_count"] = 0

        return features

    def prepare_training_data(
        self, features_df: pd.DataFrame, test_size: float = 0.2, validation_size: float = 0.1
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Prepare features for model training

        Args:
            features_df: DataFrame with all features
            test_size: Fraction of data for testing
            validation_size: Fraction of data for validation

        Returns:
            Tuple of (train_df, validation_df, test_df)
        """
        # Remove rows with missing values
        features_df = features_df.dropna()

        # Split data
        n = len(features_df)
        if n < 3:
            raise ValueError("At least 3 matches are required to create train/validation/test sets")
        if test_size <= 0 or validation_size <= 0 or test_size + validation_size >= 1:
            raise ValueError(
                "test_size and validation_size must be positive and sum to less than 1"
            )
        n_test = int(n * test_size)
        n_val = int(n * validation_size)
        n_test = max(1, n_test)
        n_val = max(1, n_val)
        n_train = n - n_test - n_val
        if n_train < 1:
            raise ValueError("Split sizes leave no training rows")

        # Chronological split (important for time series)
        train_df = features_df.iloc[:n_train].copy()
        val_df = features_df.iloc[n_train : n_train + n_val].copy()
        test_df = features_df.iloc[n_train + n_val :].copy()

        logger.info(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")

        return train_df, val_df, test_df

    def normalize_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Normalize numeric features"""
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        if fit:
            X_normalized = self.scaler.fit_transform(X[numeric_cols])
        else:
            X_normalized = self.scaler.transform(X[numeric_cols])

        X_normalized_df = pd.DataFrame(X_normalized, columns=numeric_cols, index=X.index)
        return X_normalized_df


if __name__ == "__main__":
    # Test feature engineering
    # This would be used with actual match data
    engineer = FeatureEngineer()
    print("Feature engineer initialized")
    print(f"Feature categories: {engineer.FEATURE_CATEGORIES}")
