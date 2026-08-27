"""Tests for the prediction API that do not require a running server."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api.prediction_api import PredictionAPI


def create_client(model_loaded: bool = True) -> TestClient:
    prediction_api = PredictionAPI(model_path="")
    if model_loaded:
        prediction_api.model.model = Mock()
        prediction_api.model.feature_names = list(
            prediction_api._create_match_features([1] * 5, [2] * 5).keys()
        )
        prediction_api.model.predict_match = Mock(
            return_value={
                "radiant_win_probability": 0.7,
                "dire_win_probability": 0.3,
                "predicted_winner": "Radiant",
            }
        )
    return TestClient(prediction_api.app)


def test_health() -> None:
    response = create_client().get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_prediction() -> None:
    response = create_client().post(
        "/predict",
        json={
            "radiant_heroes": [1, 2, 3, 4, 5],
            "dire_heroes": [10, 11, 12, 13, 14],
            "game_duration_minutes": 25.5,
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["predicted_winner"] == "Radiant"
    assert result["confidence"] == pytest.approx(0.4)


def test_prediction_rejects_invalid_teams() -> None:
    response = create_client().post(
        "/predict",
        json={"radiant_heroes": [1, 2], "dire_heroes": [1, 3, 4, 5, 6]},
    )
    assert response.status_code == 422


def test_prediction_requires_model() -> None:
    response = create_client(model_loaded=False).post(
        "/predict",
        json={
            "radiant_heroes": [1, 2, 3, 4, 5],
            "dire_heroes": [10, 11, 12, 13, 14],
        },
    )
    assert response.status_code == 503
