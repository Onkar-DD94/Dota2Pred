"""Streamlit dashboard service tests using deterministic API and model fakes."""

import json

import requests

from src.dashboard.app import (
    DotaPredictionDashboard,
    load_collection_summary,
    load_model_comparisons,
)


class FakeAPI:
    def get_heroes(self):
        return [{"id": hero_id, "localized_name": f"Hero {hero_id}"} for hero_id in range(1, 11)]

    def get_live_games(self, min_rank=0):
        assert min_rank == 0
        return [
            {
                "game_id": 12345,
                "lobby_type": 7,
                "game_time": 900,
                "radiant_lead": 2500,
                "radiant_score": 12,
                "dire_score": 8,
                "radiant_team": [{"hero_id": hero_id} for hero_id in range(1, 6)],
                "dire_team": [{"hero_id": hero_id} for hero_id in range(6, 11)],
            },
            {
                "game_id": 54321,
                "lobby_type": 0,
                "game_time": 600,
                "radiant_team": [],
                "dire_team": [],
            },
        ]


class FakeModel:
    model = object()
    feature_names = []

    def predict_match(self, features):
        assert features["game_duration_min"] == 15
        assert features["team_gold_difference"] == 2500
        assert features["radiant_team_kills"] == 12
        assert features["dire_team_kills"] == 8
        assert features["team_kill_difference"] == 4
        return {
            "radiant_win_probability": 0.6,
            "dire_win_probability": 0.4,
            "predicted_winner": "Radiant",
        }


def create_dashboard():
    dashboard = DotaPredictionDashboard(model_path="")
    dashboard.api = FakeAPI()
    dashboard.model = FakeModel()
    return dashboard


def test_refresh_lists_all_games_and_uses_hero_names():
    dashboard = create_dashboard()
    dropdown, table, status, radiant, dire, prediction, details = dashboard.refresh_live_games()

    assert dropdown["value"] == 12345
    assert len(table) == 1
    assert table.iloc[0]["Radiant"] == "Hero 1, Hero 2, Hero 3, Hero 4, Hero 5"
    assert "1 live games" in status
    assert "Hero 1" in radiant
    assert "Hero 6" in dire
    assert "Radiant favored" in prediction
    assert details["radiant_win_probability"] == 0.6


def test_combined_players_shape_is_supported():
    game = {
        "match_id": 99,
        "duration": 120,
        "players": [
            *[{"hero_id": hero_id, "team_number": 0} for hero_id in range(1, 6)],
            *[{"hero_id": hero_id, "team_number": 1} for hero_id in range(6, 11)],
        ],
    }
    assert DotaPredictionDashboard._team_heroes(game) == (list(range(1, 6)), list(range(6, 11)))
    assert DotaPredictionDashboard._game_minutes(game) == 2


def test_live_prediction_waits_for_match_state_instead_of_using_zeroes():
    dashboard = create_dashboard()
    game = FakeAPI().get_live_games()[0]
    game.pop("radiant_lead")

    assert dashboard._predict_live_game(game) is None


def test_collection_summary_reads_manifest(tmp_path):
    partition = tmp_path / "patch_1_test"
    partition.mkdir()
    (partition / "manifest.json").write_text(
        json.dumps(
            {
                "patch_name": "test",
                "status": "collecting",
                "matches": 25,
                "raw_bytes": 50,
                "target_bytes": 100,
            }
        ),
        encoding="utf-8",
    )

    summary = load_collection_summary(tmp_path)

    assert summary.iloc[0]["Matches"] == 25
    assert summary.iloc[0]["Progress"] == 0.5


def test_model_comparison_reports_are_combined(tmp_path):
    (tmp_path / "50mb-model_comparison.json").write_text(
        json.dumps(
            {
                "label": "50mb-model",
                "results": {"xgboost": {"accuracy": 0.9, "auc": 0.95}},
            }
        ),
        encoding="utf-8",
    )

    comparisons = load_model_comparisons(tmp_path)

    assert comparisons.iloc[0]["Experiment"] == "50mb-model"
    assert comparisons.iloc[0]["Model"] == "Xgboost"
    assert comparisons.iloc[0]["Accuracy"] == 0.9


def test_hero_metadata_failure_falls_back_to_ids():
    dashboard = create_dashboard()

    def unavailable_heroes():
        raise requests.ConnectionError("offline")

    dashboard.api.get_heroes = unavailable_heroes
    _, table, status, *_ = dashboard.refresh_live_games()

    assert len(table) == 1
    assert table.iloc[0]["Radiant"] == "1, 2, 3, 4, 5"
    assert "1 live games" in status


def test_daily_rate_limit_enters_cooldown():
    dashboard = create_dashboard()
    response = requests.Response()
    response.status_code = 429
    response.headers["X-Rate-Limit-Remaining-Day"] = "0"
    dashboard.api.get_live_games = lambda min_rank=0: (_ for _ in ()).throw(
        requests.HTTPError(response=response)
    )

    _, table, status, *_ = dashboard.refresh_live_games()

    assert table.empty
    assert "daily quota is exhausted" in status
    assert dashboard.live_retry_after is not None
