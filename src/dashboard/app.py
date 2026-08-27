"""Streamlit dashboard for Dota 2 data, models, and match predictions."""

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st

from src.api.prediction_api import PredictionAPI
from src.data.match_filters import is_ranked_match
from src.data.opendota_api import OpenDotaAPI
from src.models.xgboost_model import DotaXGBoostModel

logger = logging.getLogger(__name__)


class DotaPredictionDashboard:
    """Dashboard service layer backed by OpenDota and the trained model."""

    def __init__(self, model_path: Optional[str] = None):
        self.model = DotaXGBoostModel()
        if model_path is None:
            default_model = Path("models/dota2_xgboost_model_latest.pkl")
            model_path = str(default_model) if default_model.exists() else None
        if model_path:
            try:
                self.model.load(model_path)
            except Exception as exc:
                logger.warning("Could not load model: %s", exc)
        self.api = OpenDotaAPI()
        self.hero_names: Dict[int, str] = {}
        self.hero_names_attempted = False
        self.live_games_cache: List[Dict[str, Any]] = []
        self.live_retry_after: Optional[datetime] = None

    def _load_hero_names(self) -> None:
        if self.hero_names or self.hero_names_attempted:
            return
        self.hero_names_attempted = True
        try:
            self.hero_names = {
                int(hero["id"]): str(hero.get("localized_name") or hero.get("name") or hero["id"])
                for hero in self.api.get_heroes()
                if hero.get("id") is not None
            }
        except requests.RequestException as exc:
            logger.warning("Hero names unavailable; displaying numeric hero IDs: %s", exc)

    def _rate_limit_status(self, exc: requests.HTTPError) -> str:
        response = exc.response
        remaining = (
            response.headers.get("X-Rate-Limit-Remaining-Day") if response is not None else None
        )
        now = datetime.now(timezone.utc)
        try:
            exhausted = int(remaining) <= 0
        except (TypeError, ValueError):
            exhausted = False
        if exhausted:
            tomorrow = now.date() + timedelta(days=1)
            self.live_retry_after = datetime.combine(tomorrow, datetime.min.time(), timezone.utc)
            return "OpenDota daily quota is exhausted; live games will retry after 00:00 UTC."
        self.live_retry_after = now.replace(microsecond=0) + timedelta(minutes=1)
        return "OpenDota rate limit reached; live games will retry in one minute."

    @staticmethod
    def _game_id(game: Dict[str, Any]) -> Optional[int]:
        value = game.get("game_id", game.get("match_id"))
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _hero_id(player: Any) -> int:
        if isinstance(player, dict):
            player = player.get("hero_id", player.get("heroId", 0))
        try:
            return int(player)
        except (TypeError, ValueError):
            return 0

    @classmethod
    def _team_heroes(cls, game: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        radiant = [cls._hero_id(player) for player in game.get("radiant_team", [])]
        dire = [cls._hero_id(player) for player in game.get("dire_team", [])]
        if not radiant and not dire:
            for player in game.get("players", []):
                if not isinstance(player, dict):
                    continue
                hero_id = cls._hero_id(player)
                team = player.get("team_number", player.get("team"))
                is_radiant = player.get("isRadiant", player.get("is_radiant"))
                if hero_id and (is_radiant is True or team in (0, "radiant", "Radiant")):
                    radiant.append(hero_id)
                elif hero_id and (is_radiant is False or team in (1, "dire", "Dire")):
                    dire.append(hero_id)
        return [hero for hero in radiant if hero], [hero for hero in dire if hero]

    @staticmethod
    def _game_minutes(game: Dict[str, Any]) -> float:
        try:
            return max(0.0, float(game.get("game_time", game.get("duration", 0)))) / 60
        except (TypeError, ValueError):
            return 0.0

    def _predict_live_game(self, game: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        radiant, dire = self._team_heroes(game)
        live_state_available = all(
            game.get(field) is not None for field in ("radiant_lead", "radiant_score", "dire_score")
        )
        if (
            self.model.model is None
            or len(radiant) != 5
            or len(dire) != 5
            or not live_state_available
        ):
            return None
        players = game.get("players", [])
        if not players:
            players = [
                {**player, "isRadiant": is_radiant}
                for team, is_radiant in (
                    (game.get("radiant_team", []), True),
                    (game.get("dire_team", []), False),
                )
                for player in team
                if isinstance(player, dict)
            ]
        return self.model.predict_match(
            PredictionAPI._create_match_features(
                radiant,
                dire,
                self._game_minutes(game),
                players=players,
                tower_status_radiant=game.get(
                    "tower_status_radiant", game.get("radiant_tower_state", 0)
                ),
                tower_status_dire=game.get("tower_status_dire", game.get("dire_tower_state", 0)),
                barracks_status_radiant=game.get(
                    "barracks_status_radiant", game.get("radiant_barracks_state", 0)
                ),
                barracks_status_dire=game.get(
                    "barracks_status_dire", game.get("dire_barracks_state", 0)
                ),
                radiant_lead=game.get("radiant_lead"),
                radiant_score=game.get("radiant_score"),
                dire_score=game.get("dire_score"),
            )
        )

    def _hero_markdown(self, title: str, hero_ids: List[int]) -> str:
        names = [self.hero_names.get(hero, f"Unknown hero ({hero})") for hero in hero_ids]
        return f"### {title}\n\n" + (
            "\n".join(f"- {name}" for name in names) or "- Draft unavailable"
        )

    def select_live_game(
        self, selected_game_id: Optional[int]
    ) -> Tuple[str, str, str, Dict[str, Any]]:
        try:
            selected_id = int(selected_game_id) if selected_game_id is not None else None
        except (TypeError, ValueError):
            selected_id = None
        game = next(
            (item for item in self.live_games_cache if self._game_id(item) == selected_id), None
        )
        if game is None:
            return (
                "### Radiant\n\n- Select a match",
                "### Dire\n\n- Select a match",
                "Select a match ID.",
                {},
            )
        radiant, dire = self._team_heroes(game)
        minutes = self._game_minutes(game)
        result = self._predict_live_game(game)
        details: Dict[str, Any] = {"match_id": selected_id, "game_time_minutes": round(minutes, 1)}
        if result:
            confidence = abs(result["radiant_win_probability"] - 0.5) * 2
            prediction = (
                f"### {result['predicted_winner']} favored\n\n"
                f"**Radiant:** {result['radiant_win_probability']:.1%} &nbsp;&nbsp; "
                f"**Dire:** {result['dire_win_probability']:.1%}\n\n"
                f"Game time: **{minutes:.1f} min** · Confidence: **{confidence:.1%}**"
            )
            details.update(result)
            details.update(
                {"confidence": confidence, "refreshed_at": datetime.now(timezone.utc).isoformat()}
            )
        else:
            prediction = (
                "Prediction is pending until the model, both five-hero drafts, "
                "and live gold/score state are available."
            )
        return (
            self._hero_markdown("Radiant", radiant),
            self._hero_markdown("Dire", dire),
            prediction,
            details,
        )

    def refresh_live_games(
        self, selected_game_id: Optional[int] = None
    ) -> Tuple[Dict[str, Any], pd.DataFrame, str, str, str, str, Dict[str, Any]]:
        """Fetch ranked live matches and return framework-neutral view data."""
        unchanged = {"choices": [], "value": selected_game_id}
        try:
            now = datetime.now(timezone.utc)
            if self.live_retry_after and now < self.live_retry_after:
                selected = self.select_live_game(selected_game_id)
                retry_at = self.live_retry_after.strftime("%Y-%m-%d %H:%M:%S UTC")
                return (
                    unchanged,
                    pd.DataFrame(),
                    f"OpenDota rate-limited; retry after {retry_at}",
                    *selected,
                )
            games = self.api.get_live_games(min_rank=0)
            self.live_retry_after = None
            self._load_hero_names()
            self.live_games_cache = [
                game for game in games if is_ranked_match(game) and self._game_id(game) is not None
            ]
            if not self.live_games_cache:
                return (
                    {"choices": [], "value": None},
                    pd.DataFrame(),
                    "No live games found",
                    *self.select_live_game(None),
                )
            rows = []
            for game in self.live_games_cache:
                game_id = self._game_id(game)
                radiant, dire = self._team_heroes(game)
                result = self._predict_live_game(game)
                rows.append(
                    {
                        "Match ID": game_id,
                        "Game Time": f"{self._game_minutes(game):.1f} min",
                        "Radiant": ", ".join(
                            self.hero_names.get(hero, str(hero)) for hero in radiant
                        ),
                        "Radiant Win": (
                            f"{result['radiant_win_probability']:.1%}" if result else "Pending"
                        ),
                        "Dire": ", ".join(self.hero_names.get(hero, str(hero)) for hero in dire),
                        "Dire Win": (
                            f"{result['dire_win_probability']:.1%}" if result else "Pending"
                        ),
                    }
                )
            valid_ids = [self._game_id(game) for game in self.live_games_cache]
            try:
                requested_id = int(selected_game_id) if selected_game_id is not None else None
            except (TypeError, ValueError):
                requested_id = None
            selected_id = requested_id if requested_id in valid_ids else valid_ids[0]
            updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            status = f"Updated {updated} · {len(rows)} live games · refreshes every 60 seconds"
            return (
                {"choices": valid_ids, "value": selected_id},
                pd.DataFrame(rows),
                status,
                *self.select_live_game(selected_id),
            )
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 429:
                status = self._rate_limit_status(exc)
                logger.warning(status)
                return unchanged, pd.DataFrame(), status, *self.select_live_game(selected_game_id)
            logger.exception("Could not refresh live games")
            return (
                unchanged,
                pd.DataFrame(),
                f"Live-game refresh failed: {exc}",
                *self.select_live_game(selected_game_id),
            )
        except Exception as exc:
            logger.exception("Could not refresh live games")
            return (
                unchanged,
                pd.DataFrame(),
                f"Live-game refresh failed: {exc}",
                *self.select_live_game(selected_game_id),
            )

    def get_feature_importance_ui(self) -> Tuple[pd.DataFrame, str]:
        if self.model.model is None:
            return pd.DataFrame(), "Model not loaded"
        importance = self.model.get_feature_importance(top_n=15)
        return (
            importance.rename(columns={"feature": "Feature", "importance": "Importance"}),
            f"{len(self.model.feature_names)} model features",
        )


def load_collection_summary(raw_root: Path = Path("data/raw")) -> pd.DataFrame:
    rows = []
    for source in sorted(raw_root.glob("patch_*/manifest.json")):
        try:
            manifest = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        raw_bytes, target_bytes = int(manifest.get("raw_bytes", 0)), int(
            manifest.get("target_bytes", 0)
        )
        rows.append(
            {
                "Patch": manifest.get("patch_name", source.parent.name),
                "Status": manifest.get("status", "unknown"),
                "Matches": int(manifest.get("matches", 0)),
                "Downloaded (MB)": round(raw_bytes / 1_000_000, 2),
                "Target (MB)": round(target_bytes / 1_000_000, 2),
                "Progress": raw_bytes / target_bytes if target_bytes else 0.0,
                "Updated": manifest.get("updated_at", ""),
            }
        )
    return pd.DataFrame(rows)


def load_model_comparisons(model_dir: Path = Path("models")) -> pd.DataFrame:
    rows = []
    for source in sorted(model_dir.glob("*comparison*.json")):
        try:
            report = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        results, label = report.get("results", report), report.get("label", source.stem)
        for model_name in ("xgboost", "random_forest", "hybrid"):
            metrics = results.get(model_name)
            if isinstance(metrics, dict):
                rows.append(
                    {
                        "Experiment": label,
                        "Model": model_name.replace("_", " ").title(),
                        "Accuracy": metrics.get("accuracy"),
                        "AUC": metrics.get("auc"),
                        "Brier": metrics.get("brier_score"),
                        "Log Loss": metrics.get("log_loss"),
                        "Training Seconds": metrics.get("training_seconds"),
                    }
                )
    return pd.DataFrame(rows)


@st.cache_resource
def dashboard_service() -> DotaPredictionDashboard:
    return DotaPredictionDashboard()


def render_overview(service: DotaPredictionDashboard) -> None:
    st.subheader("Project overview")
    summary = load_collection_summary()
    left, middle, right = st.columns(3)
    left.metric("Ranked matches", f"{int(summary['Matches'].sum()) if not summary.empty else 0:,}")
    middle.metric(
        "Downloaded match data",
        f"{float(summary['Downloaded (MB)'].sum()) if not summary.empty else 0:,.1f} MB",
    )
    right.metric("Prediction model", "Loaded" if service.model.model is not None else "Unavailable")
    if summary.empty:
        st.info("No raw collection manifest is available yet.")
        return
    st.dataframe(summary, width="stretch", hide_index=True)
    latest = summary.iloc[-1]
    st.progress(
        float(min(1.0, latest["Progress"])), text=f"Patch {latest['Patch']} collection progress"
    )


@st.fragment(run_every=60)
def render_live_games(service: DotaPredictionDashboard) -> None:
    st.caption(
        "Choose a ranked OpenDota live match. Predictions refresh automatically every 60 seconds."
    )
    st.warning(
        "Live probabilities are experimental. The current model was trained on completed-match "
        "states; use the minute-checkpoint models for validated forecasting."
    )
    selector, table, status, _, _, _, _ = service.refresh_live_games(
        st.session_state.get("live_match_id")
    )
    choices = selector["choices"]
    if not choices:
        st.warning(status)
        return
    default_id = selector["value"]
    selected_id = st.selectbox(
        "Choose a live match",
        choices,
        index=choices.index(default_id) if default_id in choices else 0,
        format_func=lambda value: f"Match {value}",
        key="live_match_id",
    )
    radiant, dire, prediction, details = service.select_live_game(selected_id)
    st.caption(status)
    left, right = st.columns(2)
    left.markdown(radiant)
    right.markdown(dire)
    st.markdown(prediction)
    with st.expander("Prediction details"):
        st.json(details)
    st.dataframe(table, width="stretch", hide_index=True)


def render_model_comparison() -> None:
    st.title("Model comparison")
    comparisons = load_model_comparisons()
    if comparisons.empty:
        st.info("No model comparison reports are available.")
        return
    st.dataframe(
        comparisons.style.format(
            {
                "Accuracy": "{:.2%}",
                "AUC": "{:.4f}",
                "Brier": "{:.4f}",
                "Log Loss": "{:.4f}",
                "Training Seconds": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.bar_chart(
        comparisons.pivot(index="Experiment", columns="Model", values="Accuracy"),
        y_label="Accuracy",
    )
    st.warning(
        "Final-match features contain outcome leakage. These scores are not estimates of pre-match accuracy."
    )


def render_feature_importance(service: DotaPredictionDashboard) -> None:
    st.title("Feature importance")
    importance, status = service.get_feature_importance_ui()
    st.caption(status)
    if importance.empty:
        st.info("Train a model to display feature importance.")
        return
    st.bar_chart(importance.set_index("Feature"), horizontal=True)
    st.dataframe(importance, width="stretch", hide_index=True)
