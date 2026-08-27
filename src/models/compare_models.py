"""Compare XGBoost, Random Forest, and their hybrid on one held-out split."""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.models.draft_features import DraftStats
from src.models.hybrid_model import DotaHybridModel
from src.models.random_forest_model import DotaRandomForestModel
from src.models.train import load_training_data, prepare_data
from src.models.xgboost_model import DotaXGBoostModel
from src.utils.config import Config, ensure_directory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

IDENTIFIERS = ["match_id", "start_time", "radiant_win"]


def feature_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return (
        frame.drop(IDENTIFIERS, axis=1, errors="ignore"),
        frame["radiant_win"].astype(int),
    )


def build_xgboost(config: dict) -> DotaXGBoostModel:
    return DotaXGBoostModel(
        {
            "max_depth": config.get("xgb_max_depth", 6),
            "learning_rate": config.get("xgb_learning_rate", 0.1),
            "n_estimators": config.get("xgb_n_estimators", 200),
            "subsample": config.get("xgb_subsample", 0.8),
            "colsample_bytree": config.get("xgb_colsample_bytree", 0.8),
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
        }
    )


def comparable_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    names = ("accuracy", "auc", "brier_score", "log_loss", "precision", "recall", "f1")
    return {name: float(metrics[name]) for name in names}


def compare_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict,
    draft_stats: DraftStats | None = None,
) -> tuple[dict[str, Any], dict[str, DotaXGBoostModel]]:
    """Train and evaluate all candidates without touching deployment artifacts."""
    X_train, y_train = feature_target(train_df)
    X_val, y_val = feature_target(val_df)
    X_test, y_test = feature_target(test_df)
    calibration_start = len(X_val) // 2

    models: dict[str, DotaXGBoostModel] = {
        "xgboost": build_xgboost(config),
        "random_forest": DotaRandomForestModel(),
    }
    results: dict[str, Any] = {}
    for name, model in models.items():
        model.draft_stats = draft_stats.to_dict() if draft_stats is not None else None
        started = time.perf_counter()
        model.train(
            X_train,
            y_train,
            X_val.iloc[:calibration_start],
            y_val.iloc[:calibration_start],
            early_stopping_rounds=20,
        )
        model.calibrate(X_val.iloc[calibration_start:], y_val.iloc[calibration_start:])
        metrics = comparable_metrics(model.evaluate(X_test, y_test))
        metrics["training_seconds"] = time.perf_counter() - started
        results[name] = metrics

    # Blend already calibrated validation-only probabilities. The hybrid never
    # learns from the held-out test set and does not refit duplicate trees.
    hybrid_started = time.perf_counter()
    hybrid = DotaHybridModel(models["xgboost"], models["random_forest"], xgboost_weight=0.5)
    hybrid_metrics = comparable_metrics(hybrid.evaluate(X_test, y_test))
    hybrid_metrics["training_seconds"] = (
        results["xgboost"]["training_seconds"]
        + results["random_forest"]["training_seconds"]
        + time.perf_counter()
        - hybrid_started
    )
    results["hybrid"] = hybrid_metrics
    models["hybrid"] = hybrid

    results["winner_by_auc"] = max(models, key=lambda name: results[name]["auc"])
    results["winner_by_log_loss"] = min(models, key=lambda name: results[name]["log_loss"])
    results["test_rows"] = len(test_df)
    return results, models


def main() -> None:
    config = Config.load()
    matches = load_training_data(config)
    if matches.empty:
        raise SystemExit("No usable local ranked data. Run the collector first.")
    train_df, val_df, test_df, engineer = prepare_data(matches)
    results, models = compare_models(train_df, val_df, test_df, config, engineer.draft_stats)

    model_dir = ensure_directory("./models")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name, model in models.items():
        model.save(str(model_dir / f"dota2_{name}_comparison_{timestamp}.pkl"))
    latest_paths = {
        "xgboost": "dota2_xgboost_model_latest.pkl",
        "random_forest": "dota2_random_forest_latest.pkl",
        "hybrid": "dota2_hybrid_latest.pkl",
    }
    for name, filename in latest_paths.items():
        models[name].save(str(model_dir / filename))

    report_path = Path(model_dir) / f"model_comparison_{timestamp}.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Comparison report: {report_path}")


if __name__ == "__main__":
    main()
