"""Tests for patch-aware draft statistics and leakage controls."""

import pandas as pd

from src.models.draft_features import DRAFT_FEATURE_NAMES, DraftStats
from src.models.train import prepare_data


def draft_match(match_id, radiant, dire, radiant_win, patch=60):
    players = [
        {"player_slot": slot, "hero_id": hero, "gold_per_min": 400, "xp_per_min": 500, "kills": 1}
        for slot, hero in enumerate(radiant)
    ] + [
        {
            "player_slot": 128 + slot,
            "hero_id": hero,
            "gold_per_min": 400,
            "xp_per_min": 500,
            "kills": 1,
        }
        for slot, hero in enumerate(dire)
    ]
    return {
        "match_id": match_id,
        "patch": patch,
        "lobby_type": 7,
        "radiant_win": radiant_win,
        "duration": 1800,
        "start_time": 1_700_000_000 + match_id,
        "avg_rank_tier": 60,
        "players": players,
        "tower_status_radiant": 0,
        "tower_status_dire": 0,
        "barracks_status_radiant": 0,
        "barracks_status_dire": 0,
    }


def test_training_match_is_excluded_from_its_own_draft_rates():
    match = draft_match(1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], True)
    frame = pd.DataFrame([match])
    stats = DraftStats(prior_games=1).fit(frame)

    regular = stats.transform(frame).iloc[0]
    leave_one_out = stats.transform(frame, leave_one_out=True).iloc[0]

    assert regular["draft_meta_win_rate_diff"] > 0
    assert leave_one_out["draft_meta_win_rate_diff"] == 0
    assert leave_one_out["draft_stats_coverage"] == 0


def test_draft_stats_round_trip_preserves_predictions():
    matches = pd.DataFrame(
        [
            draft_match(1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], True),
            draft_match(2, [1, 2, 11, 12, 13], [6, 7, 14, 15, 16], True),
        ]
    )
    stats = DraftStats(prior_games=5).fit(matches)
    restored = DraftStats.from_dict(stats.to_dict())

    expected = stats.transform(matches)
    actual = restored.transform(matches)

    pd.testing.assert_frame_equal(expected, actual)


def test_training_pipeline_uses_draft_scores_not_numeric_hero_ids():
    matches = pd.DataFrame(
        [
            draft_match(1, [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], True),
            draft_match(2, [1, 2, 11, 12, 13], [6, 7, 14, 15, 16], False),
            draft_match(3, [3, 4, 11, 14, 17], [2, 6, 12, 15, 18], True),
            draft_match(4, [5, 7, 13, 16, 19], [1, 8, 11, 14, 20], False),
        ]
    )

    train, validation, test, engineer = prepare_data(matches)
    columns = set(train) | set(validation) | set(test)

    assert set(DRAFT_FEATURE_NAMES).issubset(columns)
    assert "radiant_avg_hero_id" not in columns
    assert "dire_max_hero_id" not in columns
    assert engineer.draft_stats is not None
