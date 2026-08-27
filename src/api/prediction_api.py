import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.data.opendota_api import OpenDotaAPI
from src.models.roles import ROLES, infer_team_roles
from src.models.xgboost_model import DotaXGBoostModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Pydantic models for request/response
class HeroSelection(BaseModel):
    """Hero selection in a match"""

    hero_ids: List[int]
    team_name: str


class MatchPredictionRequest(BaseModel):
    """Request for match prediction"""

    radiant_heroes: List[int] = Field(min_length=5, max_length=5)
    dire_heroes: List[int] = Field(min_length=5, max_length=5)
    game_duration_minutes: float = Field(default=0, ge=0, le=180)

    @field_validator("radiant_heroes", "dire_heroes")
    @classmethod
    def validate_heroes(cls, heroes: List[int]) -> List[int]:
        if any(hero_id <= 0 for hero_id in heroes):
            raise ValueError("hero IDs must be positive integers")
        if len(set(heroes)) != len(heroes):
            raise ValueError("a team cannot contain duplicate heroes")
        return heroes

    def model_post_init(self, __context: Any) -> None:
        if set(self.radiant_heroes) & set(self.dire_heroes):
            raise ValueError("the same hero cannot appear on both teams")


class MatchPredictionResponse(BaseModel):
    """Match prediction response"""

    radiant_win_probability: float
    dire_win_probability: float
    predicted_winner: str
    confidence: float
    timestamp: datetime


class LiveGamePrediction(BaseModel):
    """Prediction for a live game"""

    game_id: int
    radiant_team: List[int]
    dire_team: List[int]
    radiant_probability: float
    dire_probability: float
    timestamp: datetime


class PredictionAPI:
    """FastAPI application for Dota 2 predictions"""

    def __init__(self, model_path: str = None):
        self.app = FastAPI(
            title="Dota 2 Prediction API",
            description="Real-time Dota 2 match predictions using XGBoost",
            version="1.0.0",
        )

        # Load model
        self.model = DotaXGBoostModel()
        if model_path is None:
            default_model = Path("models/dota2_xgboost_model_latest.pkl")
            model_path = str(default_model) if default_model.exists() else None
        if model_path:
            try:
                self.model.load(model_path)
                logger.info(f"Model loaded from {model_path}")
            except Exception as e:
                logger.warning(f"Could not load model from {model_path}: {e}")

        self.api_client = OpenDotaAPI()

        # Setup routes
        self._setup_routes()

    def _setup_routes(self):
        """Setup FastAPI routes"""

        @self.app.get("/health")
        async def health_check():
            """Health check endpoint"""
            return {
                "status": "healthy",
                "model_loaded": self.model.model is not None,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        @self.app.post("/predict", response_model=MatchPredictionResponse)
        async def predict_match(request: MatchPredictionRequest):
            """
            Predict match outcome

            Args:
                request: Match prediction request

            Returns:
                Prediction with probabilities
            """
            if self.model.model is None:
                raise HTTPException(status_code=503, detail="Model not loaded")

            try:
                # Create feature dict from hero selections
                match_features = self._create_match_features(
                    request.radiant_heroes, request.dire_heroes, request.game_duration_minutes
                )

                # Make prediction
                result = self.model.predict_match(match_features)

                # Calculate confidence
                max_prob = max(result["radiant_win_probability"], result["dire_win_probability"])
                confidence = (max_prob - 0.5) * 2  # 0-1 scale

                return MatchPredictionResponse(
                    radiant_win_probability=result["radiant_win_probability"],
                    dire_win_probability=result["dire_win_probability"],
                    predicted_winner=result["predicted_winner"],
                    confidence=confidence,
                    timestamp=datetime.now(timezone.utc),
                )

            except Exception as e:
                logger.error(f"Prediction error: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/live-games")
        async def get_live_games():
            """Get current live games"""
            try:
                games = self.api_client.get_live_games(min_rank=60)
                return {
                    "count": len(games),
                    "games": games[:10],  # Return top 10
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as e:
                logger.error(f"Error fetching live games: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/heroes")
        async def get_heroes():
            """Get all heroes"""
            try:
                heroes = self.api_client.get_heroes()
                return {
                    "count": len(heroes),
                    "heroes": heroes,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as e:
                logger.error(f"Error fetching heroes: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/feature-importance")
        async def get_feature_importance(top_n: int = 20):
            """Get model feature importance"""
            if self.model.model is None:
                raise HTTPException(status_code=503, detail="Model not loaded")

            try:
                importance = self.model.get_feature_importance(top_n)
                return {
                    "features": importance.to_dict("records"),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as e:
                logger.error(f"Error getting feature importance: {e}")
                raise HTTPException(status_code=500, detail=str(e))

    @staticmethod
    def _create_match_features(
        radiant_heroes: List[int],
        dire_heroes: List[int],
        game_duration_minutes: float = 0,
        players: List[Dict[str, Any]] = None,
        tower_status_radiant: int = 0,
        tower_status_dire: int = 0,
        barracks_status_radiant: int = 0,
        barracks_status_dire: int = 0,
        radiant_lead: float = None,
        radiant_score: int = None,
        dire_score: int = None,
    ) -> Dict[str, float]:
        """
        Create feature dictionary from hero selections

        Args:
            radiant_heroes: List of radiant hero IDs
            dire_heroes: List of dire hero IDs
            game_duration_minutes: Game duration in minutes

        Returns:
            Dictionary of features for model prediction
        """
        features = {
            "duration": game_duration_minutes,
            "radiant_avg_hero_id": (
                sum(radiant_heroes) / len(radiant_heroes) if radiant_heroes else 0
            ),
            "dire_avg_hero_id": sum(dire_heroes) / len(dire_heroes) if dire_heroes else 0,
            "radiant_hero_count": len(radiant_heroes),
            "dire_hero_count": len(dire_heroes),
            "radiant_diversity": len(set(radiant_heroes)),
            "dire_diversity": len(set(dire_heroes)),
            "radiant_max_hero_id": max(radiant_heroes) if radiant_heroes else 0,
            "dire_max_hero_id": max(dire_heroes) if dire_heroes else 0,
            "game_duration_min": game_duration_minutes,
            "is_early_game": 1 if game_duration_minutes < 20 else 0,
            "is_mid_game": 1 if 20 <= game_duration_minutes < 40 else 0,
            "is_late_game": 1 if game_duration_minutes >= 40 else 0,
            "avg_skill": 3,  # Ranked
            "radiant_team_count": 1,
            "dire_team_count": 0,
        }
        for position, hero_id in enumerate(radiant_heroes):
            features[f"radiant_hero_{position}"] = hero_id
        for position, hero_id in enumerate(dire_heroes):
            features[f"dire_hero_{128 + position}"] = hero_id
        features["snapshot_seconds"] = game_duration_minutes * 60

        players = players or []
        radiant_players = PredictionAPI._players_for_team(players, radiant=True)
        dire_players = PredictionAPI._players_for_team(players, radiant=False)
        for team, team_players in (("radiant", radiant_players), ("dire", dire_players)):
            for metric in ("gold_per_min", "xp_per_min", "kills"):
                values = []
                for slot in range(5):
                    value = PredictionAPI._player_metric(
                        team_players[slot] if slot < len(team_players) else {},
                        metric,
                        game_duration_minutes,
                    )
                    features[f"{team}_player_{slot + 1}_{metric}"] = value
                    values.append(value)
                features[f"{team}_team_{metric}"] = sum(values)
            assignments = infer_team_roles(
                team_players,
                signal_scope="snapshot",
                allow_performance_fallback=game_duration_minutes > 0,
            )
            for role in ROLES:
                for metric in ("gold_per_min", "xp_per_min", "kills"):
                    features[f"{team}_{role}_{metric}"] = (
                        PredictionAPI._player_metric(
                            assignments[role].player, metric, game_duration_minutes
                        )
                        if role in assignments
                        else 0.0
                    )
                features[f"{team}_{role}_role_confidence"] = (
                    assignments[role].confidence if role in assignments else 0.0
                )

            features[f"{team}_team_gold"] = sum(
                PredictionAPI._player_metric(player, "net_worth", game_duration_minutes)
                for player in team_players
            )
            features[f"{team}_team_xp"] = sum(
                PredictionAPI._player_metric(player, "total_xp", game_duration_minutes)
                for player in team_players
            )
            features[f"{team}_offlane_net_worth"] = (
                PredictionAPI._player_metric(
                    assignments["offlane"].player, "net_worth", game_duration_minutes
                )
                if "offlane" in assignments
                else 0.0
            )
            features[f"{team}_support_wards"] = sum(
                PredictionAPI._player_metric(
                    assignments[role].player, "obs_placed", game_duration_minutes
                )
                + PredictionAPI._player_metric(
                    assignments[role].player, "sen_placed", game_duration_minutes
                )
                for role in ("support", "hard_support")
                if role in assignments
            )

        features["team_gold_difference"] = (
            features["radiant_team_gold"] - features["dire_team_gold"]
        )
        features["team_xp_difference"] = features["radiant_team_xp"] - features["dire_team_xp"]
        features["team_kill_difference"] = (
            features["radiant_team_kills"] - features["dire_team_kills"]
        )
        features["carry_gpm_difference"] = (
            features["radiant_carry_gold_per_min"] - features["dire_carry_gold_per_min"]
        )
        features["mid_xpm_difference"] = (
            features["radiant_mid_xp_per_min"] - features["dire_mid_xp_per_min"]
        )
        features["offlane_net_worth_difference"] = (
            features["radiant_offlane_net_worth"] - features["dire_offlane_net_worth"]
        )
        features["support_ward_difference"] = (
            features["radiant_support_wards"] - features["dire_support_wards"]
        )

        # OpenDota's live endpoint exposes match-state totals at the game level,
        # while its live player rows usually contain only hero/team identity.
        # Prefer those authoritative values over zero-filled player aggregates.
        if radiant_lead is not None:
            try:
                features["team_gold_difference"] = float(radiant_lead)
            except (TypeError, ValueError):
                pass
        if radiant_score is not None and dire_score is not None:
            try:
                features["radiant_team_kills"] = float(radiant_score)
                features["dire_team_kills"] = float(dire_score)
                features["team_kill_difference"] = float(radiant_score) - float(dire_score)
            except (TypeError, ValueError):
                pass

        # The leakage-safe snapshot archive has reliable tower timestamps but
        # not reliable per-side barracks timestamps, so this deployed model's
        # building signal is the number of standing defensive towers.
        features["radiant_towers_remaining"] = max(0, int(tower_status_radiant or 0)).bit_count()
        features["dire_towers_remaining"] = max(0, int(tower_status_dire or 0)).bit_count()
        features["radiant_barracks_remaining"] = max(
            0, int(barracks_status_radiant or 0)
        ).bit_count()
        features["dire_barracks_remaining"] = max(0, int(barracks_status_dire or 0)).bit_count()
        features["radiant_buildings_remaining"] = (
            features["radiant_towers_remaining"] + features["radiant_barracks_remaining"]
        )
        features["dire_buildings_remaining"] = (
            features["dire_towers_remaining"] + features["dire_barracks_remaining"]
        )
        features["tower_difference"] = (
            features["radiant_towers_remaining"] - features["dire_towers_remaining"]
        )
        return features

    @staticmethod
    def _players_for_team(players: List[Dict[str, Any]], radiant: bool) -> List[Dict[str, Any]]:
        def is_radiant(player: Dict[str, Any]) -> bool:
            if "isRadiant" in player:
                return bool(player["isRadiant"])
            if "is_radiant" in player:
                return bool(player["is_radiant"])
            try:
                return int(player.get("player_slot", 128)) < 128
            except (TypeError, ValueError):
                return False

        selected = [
            player
            for player in players
            if isinstance(player, dict) and is_radiant(player) == radiant
        ]
        return sorted(selected, key=lambda player: int(player.get("player_slot", 0) or 0))[:5]

    @staticmethod
    def _player_metric(player: Dict[str, Any], metric: str, minutes: float) -> float:
        aliases = {
            "gold_per_min": ("gold_per_min", "gpm"),
            "xp_per_min": ("xp_per_min", "xpm"),
            "kills": ("kills",),
            "net_worth": ("net_worth", "networth"),
            "total_xp": ("total_xp", "xp"),
            "obs_placed": ("obs_placed", "observer_wards_placed"),
            "sen_placed": ("sen_placed", "sentry_wards_placed"),
        }
        for key in aliases[metric]:
            if player.get(key) is not None:
                try:
                    return float(player[key])
                except (TypeError, ValueError):
                    pass
        total_key = "gold" if metric == "gold_per_min" else "xp" if metric == "xp_per_min" else None
        if total_key and minutes > 0 and player.get(total_key) is not None:
            try:
                return float(player[total_key]) / minutes
            except (TypeError, ValueError):
                pass
        return 0.0

    def run(self, host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
        """Run the API server"""
        logger.info(f"Starting API server on {host}:{port}")
        uvicorn.run(self.app, host=host, port=port, reload=reload)


if __name__ == "__main__":
    # Create and run API
    api = PredictionAPI(model_path="./models/dota2_xgboost_model_latest.pkl")
    api.run(port=8000)
