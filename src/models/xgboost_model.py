import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from src.models.draft_features import DRAFT_FEATURE_NAMES, DraftStats, match_draft

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DotaXGBoostModel:
    """XGBoost model for Dota 2 match prediction"""

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize model with configuration

        Args:
            config: Model hyperparameters
        """
        self.config = config or self._default_config()
        self.model = None
        self.feature_importance = None
        self.scaler = None
        self.feature_names = []
        self.calibrator = None
        self.draft_stats = None

    @staticmethod
    def _default_config() -> Dict[str, Any]:
        """Default XGBoost hyperparameters"""
        return {
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 1,
        }

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
        early_stopping_rounds: int = 20,
    ) -> Dict[str, Any]:
        """
        Train the XGBoost model

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            early_stopping_rounds: Early stopping patience

        Returns:
            Dictionary with training results
        """
        logger.info("Training XGBoost model...")
        self.feature_names = X_train.columns.tolist()

        # Create and train model. Recent XGBoost versions expect early stopping
        # in the estimator configuration rather than in fit().
        model_config = dict(self.config)
        if X_val is not None and y_val is not None and early_stopping_rounds:
            model_config["early_stopping_rounds"] = early_stopping_rounds
        self.model = xgb.XGBClassifier(**model_config)

        # For newer XGBoost versions, use eval_set without early_stopping_rounds
        if X_val is not None and y_val is not None:
            self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)
        else:
            self.model.fit(X_train, y_train, verbose=True)

        # Get feature importance
        self.feature_importance = pd.DataFrame(
            {"feature": self.feature_names, "importance": self.model.feature_importances_}
        ).sort_values("importance", ascending=False)

        logger.info("Model training completed")
        return {
            "status": "completed",
            "features_count": len(self.feature_names),
            "top_features": self.feature_importance.head(10).to_dict("records"),
        }

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate model on test set

        Args:
            X_test: Test features
            y_test: Test target

        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")

        logger.info("Evaluating model...")

        # Predictions
        y_pred, y_pred_proba = self.predict(X_test)

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        brier = brier_score_loss(y_test, y_pred_proba)
        probability_log_loss = log_loss(y_test, y_pred_proba)

        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"AUC: {auc_score:.4f}")
        logger.info(f"Brier score: {brier:.4f}")
        logger.info(f"Log loss: {probability_log_loss:.4f}")

        return {
            "accuracy": accuracy,
            "auc": auc_score,
            "brier_score": brier,
            "log_loss": probability_log_loss,
            "precision": class_report["1"]["precision"],
            "recall": class_report["1"]["recall"],
            "f1": class_report["1"]["f1-score"],
            "confusion_matrix": cm.tolist(),
            "classification_report": class_report,
        }

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data

        Args:
            X: Features for prediction

        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")

        probabilities = self.model.predict_proba(X)[:, 1]
        if self.calibrator is not None:
            probabilities = self.calibrator.transform(probabilities)
        predictions = (probabilities >= 0.5).astype(int)

        return predictions, probabilities

    def calibrate(self, X_cal: pd.DataFrame, y_cal: pd.Series) -> None:
        """Calibrate probabilities on data unused by model fitting."""
        from sklearn.isotonic import IsotonicRegression

        raw_probabilities = self.model.predict_proba(X_cal)[:, 1]
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(raw_probabilities, y_cal)
        logger.info("Probability calibration completed on %s samples", len(y_cal))

    def predict_match(self, match_features: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict outcome for a single match

        Args:
            match_features: Dictionary of feature values

        Returns:
            Dictionary with prediction and probabilities
        """
        if self.model is None:
            raise ValueError("Model not loaded or trained")
        match_features = dict(match_features)
        needs_draft = any(
            name in self.feature_names and name not in match_features
            for name in DRAFT_FEATURE_NAMES
        )
        if needs_draft and self.draft_stats:
            radiant, dire = match_draft(match_features)
            match_features.update(
                DraftStats.from_dict(self.draft_stats).features_for_draft(
                    radiant, dire, patch=int(match_features.get("patch", 0) or 0)
                )
            )
        missing = [name for name in self.feature_names if name not in match_features]
        if missing:
            raise ValueError(f"Missing model features: {', '.join(missing)}")

        # Create DataFrame with single row
        X = pd.DataFrame([match_features])

        # Ensure features are in correct order
        X = X[self.feature_names]

        pred, proba = self.predict(X)

        return {
            "radiant_win_probability": float(proba[0]),
            "dire_win_probability": float(1.0 - proba[0]),
            "predicted_winner": "Radiant" if pred[0] == 1 else "Dire",
        }

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get top N most important features"""
        if self.feature_importance is None:
            raise ValueError("Model not trained yet")

        return self.feature_importance.head(top_n)

    def save(self, filepath: str):
        """Save model to disk"""
        if self.model is None:
            raise ValueError("Model not trained yet")

        model_data = {
            "model": self.model,
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "config": self.config,
            "calibrator": self.calibrator,
            "draft_stats": self.draft_stats,
        }

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: str):
        """Load model from disk"""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        self.model = model_data["model"]
        self.feature_names = model_data["feature_names"]
        self.feature_importance = model_data["feature_importance"]
        self.config = model_data["config"]
        self.calibrator = model_data.get("calibrator")
        self.draft_stats = model_data.get("draft_stats")

        logger.info(f"Model loaded from {filepath}")

    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> Dict[str, Any]:
        """
        Perform cross-validation

        Args:
            X: Features
            y: Target
            cv_folds: Number of folds

        Returns:
            Cross-validation results
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation...")

        from sklearn.model_selection import cross_val_score

        scores = cross_val_score(
            xgb.XGBClassifier(**self.config), X, y, cv=cv_folds, scoring="roc_auc", n_jobs=-1
        )

        return {
            "cv_fold_scores": scores.tolist(),
            "mean_cv_score": float(scores.mean()),
            "std_cv_score": float(scores.std()),
        }


if __name__ == "__main__":
    # Test model initialization
    model = DotaXGBoostModel()
    print("XGBoost model initialized")
    print(f"Default config: {model.config}")
