import pandas as pd

from src.models.compare_models import compare_models


def split(start, stop):
    rows = []
    for value in range(start, stop):
        rows.append(
            {
                "match_id": value,
                "start_time": value,
                "radiant_win": value % 2 == 0,
                "feature_a": float(value % 2),
                "feature_b": float(value % 5),
            }
        )
    return pd.DataFrame(rows)


def test_models_are_compared_on_same_test_split():
    config = {
        "xgb_n_estimators": 5,
        "xgb_max_depth": 2,
        "xgb_learning_rate": 0.2,
    }
    results, models = compare_models(split(0, 40), split(40, 60), split(60, 80), config)

    assert set(models) == {"xgboost", "random_forest", "hybrid"}
    assert results["test_rows"] == 20
    assert results["winner_by_auc"] in models
    assert results["winner_by_log_loss"] in models
    for name in models:
        assert set(("accuracy", "auc", "brier_score", "log_loss")) <= set(results[name])
