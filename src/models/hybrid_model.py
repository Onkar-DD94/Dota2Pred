"""Soft-voting ensemble of the Dota XGBoost and Random Forest models."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.models.random_forest_model import DotaRandomForestModel
from src.models.xgboost_model import DotaXGBoostModel

logger = logging.getLogger(__name__)


class DotaHybridModel(DotaXGBoostModel):
    """Blend calibrated XGBoost and Random Forest win probabilities."""

    def __init__(
        self,
        xgboost_model: DotaXGBoostModel | None = None,
        random_forest_model: DotaRandomForestModel | None = None,
        xgboost_weight: float = 0.5,
    ) -> None:
        super().__init__({"xgboost_weight": float(xgboost_weight)})
        if not 0 <= xgboost_weight <= 1:
            raise ValueError("xgboost_weight must be between zero and one")
        self.xgboost_model = xgboost_model
        self.random_forest_model = random_forest_model
        self.model = None
        if xgboost_model is not None and random_forest_model is not None:
            self._finalize_components()

    def _finalize_components(self) -> None:
        if self.xgboost_model is None or self.random_forest_model is None:
            raise ValueError("Both component models are required")
        if self.xgboost_model.model is None or self.random_forest_model.model is None:
            raise ValueError("Both component models must be trained")
        if self.xgboost_model.feature_names != self.random_forest_model.feature_names:
            raise ValueError("Hybrid component feature schemas do not match")

        self.feature_names = list(self.xgboost_model.feature_names)
        self.draft_stats = self.xgboost_model.draft_stats
        self.feature_importance = self._blended_feature_importance()
        # The inherited evaluation and single-match APIs use this as the fitted flag.
        self.model = True

    def _blended_feature_importance(self) -> pd.DataFrame:
        weight = self.config["xgboost_weight"]
        xgb_importance = self.xgboost_model.feature_importance.set_index("feature")["importance"]
        rf_importance = self.random_forest_model.feature_importance.set_index("feature")[
            "importance"
        ]
        combined = xgb_importance.reindex(
            self.feature_names, fill_value=0
        ) * weight + rf_importance.reindex(self.feature_names, fill_value=0) * (1 - weight)
        return (
            combined.rename("importance").reset_index().sort_values("importance", ascending=False)
        )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        early_stopping_rounds: int = 20,
    ) -> Dict[str, Any]:
        """Train both components when the hybrid is used independently."""
        self.xgboost_model = self.xgboost_model or DotaXGBoostModel()
        self.random_forest_model = self.random_forest_model or DotaRandomForestModel()
        self.xgboost_model.train(
            X_train, y_train, X_val, y_val, early_stopping_rounds=early_stopping_rounds
        )
        self.random_forest_model.train(X_train, y_train)
        self._finalize_components()
        return {
            "status": "completed",
            "features_count": len(self.feature_names),
            "top_features": self.feature_importance.head(10).to_dict("records"),
        }

    def calibrate(self, X_cal: pd.DataFrame, y_cal: pd.Series) -> None:
        """Calibrate each base model before their probabilities are blended."""
        self.xgboost_model.calibrate(X_cal, y_cal)
        self.random_forest_model.calibrate(X_cal, y_cal)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("Hybrid model not trained yet")
        _, xgb_probability = self.xgboost_model.predict(X)
        _, rf_probability = self.random_forest_model.predict(X)
        weight = self.config["xgboost_weight"]
        probability = weight * xgb_probability + (1 - weight) * rf_probability
        return (probability >= 0.5).astype(int), probability

    def save(self, filepath: str) -> None:
        if self.model is None:
            raise ValueError("Hybrid model not trained yet")
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump(
                {
                    "xgboost_model": self.xgboost_model,
                    "random_forest_model": self.random_forest_model,
                    "xgboost_weight": self.config["xgboost_weight"],
                    "feature_names": self.feature_names,
                    "feature_importance": self.feature_importance,
                    "draft_stats": self.draft_stats,
                },
                stream,
            )
        logger.info("Hybrid model saved to %s", filepath)

    def load(self, filepath: str) -> None:
        with Path(filepath).open("rb") as stream:
            data = pickle.load(stream)
        self.xgboost_model = data["xgboost_model"]
        self.random_forest_model = data["random_forest_model"]
        self.config = {"xgboost_weight": float(data.get("xgboost_weight", 0.5))}
        self.feature_names = data.get("feature_names", [])
        self.feature_importance = data.get("feature_importance")
        self.draft_stats = data.get("draft_stats")
        self.model = True
