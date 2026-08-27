"""Tests for detailed player and building features."""

import pandas as pd

from src.api.prediction_api import PredictionAPI
from src.models.features import FeatureEngineer
from src.models.roles import ROLES, annotate_players_with_roles, infer_team_roles


def detailed_match():
    players = [
        {
            "player_slot": slot if radiant else 128 + slot,
            "hero_id": slot + 1 + (0 if radiant else 5),
            "gold_per_min": 400 + slot,
            "xp_per_min": 500 + slot,
            "kills": slot,
            "net_worth": 10_000 + slot + (0 if radiant else 100),
            "total_xp": 12_000 + slot + (0 if radiant else 200),
            "obs_placed": slot,
            "sen_placed": slot + 1,
        }
        for radiant in (True, False)
        for slot in range(5)
    ]
    return {
        "match_id": 1,
        "radiant_win": True,
        "duration": 1800,
        "start_time": 1_700_000_000,
        "avg_rank_tier": 60,
        "players": players,
        "tower_status_radiant": 0b1111,
        "barracks_status_radiant": 0b11,
        "tower_status_dire": 0b111,
        "barracks_status_dire": 0b1,
    }


def test_detailed_training_features():
    features = FeatureEngineer().engineer_features(pd.DataFrame([detailed_match()]))
    row = features.iloc[0]
    assert row["radiant_player_1_gold_per_min"] == 400
    assert row["dire_player_5_xp_per_min"] == 504
    assert row["radiant_team_kills"] == 10
    assert row["radiant_buildings_remaining"] == 6
    assert row["dire_buildings_remaining"] == 4
    assert row["radiant_towers_remaining"] == 4
    assert row["dire_towers_remaining"] == 3
    assert row["team_gold_difference"] == -500
    assert row["team_xp_difference"] == -1000
    assert row["team_kill_difference"] == 0
    assert row["tower_difference"] == 1
    assert row["carry_gpm_difference"] == 0
    assert row["mid_xpm_difference"] == 0
    assert row["offlane_net_worth_difference"] == -100
    assert row["support_ward_difference"] == 0


def test_live_features_match_training_names():
    match = detailed_match()
    training = FeatureEngineer().engineer_features(pd.DataFrame([match]))
    radiant = [player["hero_id"] for player in match["players"][:5]]
    dire = [player["hero_id"] for player in match["players"][5:]]
    live = PredictionAPI._create_match_features(
        radiant,
        dire,
        30,
        players=match["players"],
        tower_status_radiant=match["tower_status_radiant"],
        tower_status_dire=match["tower_status_dire"],
        barracks_status_radiant=match["barracks_status_radiant"],
        barracks_status_dire=match["barracks_status_dire"],
    )
    model_columns = set(training.columns) - {"match_id", "radiant_win", "start_time"}
    # Runtime features are a superset because they also support snapshot models.
    assert model_columns.issubset(set(live))
    assert live["team_gold_difference"] == -500
    assert live["team_xp_difference"] == -1000
    assert live["tower_difference"] == 1


def role_players():
    return [
        {
            "player_slot": 0,
            "lane_role": 1,
            "last_hits": 300,
            "gold_per_min": 650,
            "xp_per_min": 700,
            "kills": 8,
        },
        {
            "player_slot": 1,
            "lane_role": 2,
            "last_hits": 250,
            "gold_per_min": 600,
            "xp_per_min": 750,
            "kills": 10,
        },
        {
            "player_slot": 2,
            "lane_role": 3,
            "last_hits": 180,
            "gold_per_min": 480,
            "xp_per_min": 600,
            "kills": 4,
        },
        {
            "player_slot": 3,
            "lane_role": 3,
            "last_hits": 50,
            "gold_per_min": 320,
            "xp_per_min": 430,
            "kills": 2,
            "obs_placed": 4,
        },
        {
            "player_slot": 4,
            "lane_role": 1,
            "last_hits": 20,
            "gold_per_min": 270,
            "xp_per_min": 380,
            "kills": 1,
            "obs_placed": 12,
            "sen_placed": 15,
        },
    ]


def test_role_inference_uses_lane_and_support_evidence():
    assignments = infer_team_roles(role_players())

    assert set(assignments) == set(ROLES)
    assert assignments["carry"].player["player_slot"] == 0
    assert assignments["mid"].player["player_slot"] == 1
    assert assignments["offlane"].player["player_slot"] == 2
    assert assignments["support"].player["player_slot"] == 3
    assert assignments["hard_support"].player["player_slot"] == 4
    assert assignments["mid"].source == "opendota_lane"


def test_role_annotations_are_included_in_player_data():
    annotated = annotate_players_with_roles(role_players())

    assert {player["role_label"] for player in annotated} == set(ROLES)
    assert all(0 < player["role_confidence"] <= 1 for player in annotated)
    assert all(player["role_source"] for player in annotated)


def test_engineered_features_are_role_aware():
    match = detailed_match()
    match["players"][:5] = role_players()
    features = FeatureEngineer().engineer_features(pd.DataFrame([match])).iloc[0]

    assert features["radiant_carry_gold_per_min"] == 650
    assert features["radiant_mid_xp_per_min"] == 750
    assert features["radiant_hard_support_gold_per_min"] == 270
    assert features["radiant_carry_role_confidence"] > 0.8


def test_pre_match_role_inference_does_not_use_final_performance():
    assignments = infer_team_roles(
        role_players(), signal_scope="snapshot", allow_performance_fallback=False
    )

    assert assignments["carry"].source == "opendota_lane"
    assert assignments["mid"].source == "opendota_lane"
    assert assignments["offlane"].source == "opendota_lane"
    assert not any(value.source == "final_performance" for value in assignments.values())


def test_corrupt_player_rates_are_quarantined():
    valid = detailed_match()
    invalid = detailed_match()
    invalid["match_id"] = 2
    invalid["players"][0]["gold_per_min"] = 42_850

    features = FeatureEngineer().engineer_features(pd.DataFrame([valid, invalid]))

    assert features["match_id"].tolist() == [1]
