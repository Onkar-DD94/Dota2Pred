"""Random Forest benchmark model for Dota 2 match prediction."""

import logging
from typing import Any, Dict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from src.models.xgboost_model import DotaXGBoostModel

logger = logging.getLogger(__name__)


class DotaRandomForestModel(DotaXGBoostModel):
    """Random Forest with the same persistence and prediction API as XGBoost."""

    @staticmethod
    def _default_config() -> Dict[str, Any]:
        return {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "bootstrap": True,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": -1,
        }

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        early_stopping_rounds: int = 0,
    ) -> Dict[str, Any]:
        """Fit the forest; validation arguments preserve the shared model API."""
        del X_val, y_val, early_stopping_rounds
        logger.info("Training Random Forest model...")
        self.feature_names = X_train.columns.tolist()
        self.model = RandomForestClassifier(**self.config)
        self.model.fit(X_train, y_train)
        self.feature_importance = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": self.model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        return {
            "status": "completed",
            "features_count": len(self.feature_names),
            "top_features": self.feature_importance.head(10).to_dict("records"),
        }

    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, Any]:
        scores = cross_val_score(
            RandomForestClassifier(**self.config),
            X,
            y,
            cv=cv_folds,
            scoring="roc_auc",
            n_jobs=1,
        )
        return {
            "cv_fold_scores": scores.tolist(),
            "mean_cv_score": float(scores.mean()),
            "std_cv_score": float(scores.std()),
        }
