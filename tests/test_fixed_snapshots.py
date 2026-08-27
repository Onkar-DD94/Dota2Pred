"""Leakage guards for fixed-minute snapshot generation."""

import json

import pandas as pd

from prepare_fixed_snapshots import build_fixed_snapshots, snapshot_record


def parsed_match(duration=2400):
    players = []
    for radiant in (True, False):
        for slot in range(5):
            base = slot + (0 if radiant else 5)
            players.append(
                {
                    "player_slot": slot if radiant else 128 + slot,
                    "hero_id": base + 1,
                    "lane_role": 2 if slot == 1 else 1 if slot in (0, 4) else 3,
                    "times": [0, 600, 1200, 1800],
                    "gold_t": [0, 1000 + base, 3000 + base, 9000 + base],
                    "xp_t": [0, 1200 + base, 3500 + base, 9500 + base],
                    "lh_t": [0, 20 + base, 80 + base, 300 + base],
                    "dn_t": [0, 2 + slot, 5 + slot, 20 + slot],
                    "gold_per_min": 99_999,  # Final value must never be read.
                    "xp_per_min": 99_999,
                    "kills": 99,
                    "kills_log": [
                        {"time": 500, "key": "npc_dota_hero_axe"},
                        {"time": 700, "key": "npc_dota_hero_bane"},
                        {"time": 400, "key": "npc_dota_lone_druid_bear1"},
                    ],
                    "obs_log": [{"time": 300}, {"time": 900}],
                    "sen_log": [],
                    "buyback_log": [{"time": 1500}],
                }
            )
    return {
        "match_id": 1,
        "start_time": 1_700_000_000,
        "patch": 60,
        "lobby_type": 7,
        "radiant_win": True,
        "duration": duration,
        "players": players,
        "tower_status_radiant": 0,  # Final bitmasks must never be read.
        "tower_status_dire": 0,
        "objectives": [
            {"time": 500, "type": "building_kill", "key": "npc_dota_badguys_tower1_mid"},
            {"time": 700, "type": "building_kill", "key": "npc_dota_goodguys_tower1_mid"},
            {"time": 550, "type": "CHAT_MESSAGE_ROSHAN_KILL", "team": 2},
        ],
    }


def test_minute_10_uses_only_values_and_events_at_or_before_cutoff():
    row = snapshot_record(parsed_match(), 10)

    assert row is not None
    assert row["duration"] == 10
    assert row["radiant_player_1_gold_per_min"] == 100
    assert row["radiant_player_1_kills"] == 1
    assert row["radiant_player_1_obs_placed"] == 1
    assert row["radiant_player_1_buybacks"] == 0
    assert row["dire_towers_remaining"] == 10
    assert row["radiant_towers_remaining"] == 11
    assert row["radiant_roshan_kills"] == 1
    assert row["radiant_team_gold"] == 5010
    assert row["dire_team_gold"] == 5035
    assert row["team_gold_difference"] == -25
    assert row["team_xp_difference"] == -25
    assert row["team_kill_difference"] == 0
    assert row["tower_difference"] == 1
    assert row["carry_gpm_difference"] == -0.5
    assert row["mid_xpm_difference"] == -0.5
    assert row["offlane_gold_difference"] == -5
    assert row["support_ward_difference"] == 0
    assert "offlane_net_worth_difference" not in row
    assert max(value for key, value in row.items() if key.endswith("gold_per_min")) < 1000


def test_match_that_has_already_ended_is_excluded():
    assert snapshot_record(parsed_match(duration=600), 10) is None


def test_unparsed_timeline_is_excluded_instead_of_using_final_values():
    match = parsed_match()
    match["players"][0].pop("gold_t")

    assert snapshot_record(match, 10) is None


def test_dataset_builder_deduplicates_resumed_raw_records(tmp_path):
    partition = tmp_path / "raw" / "patch_60_test"
    partition.mkdir(parents=True)
    match = parsed_match()
    (partition / "matches_00001.jsonl").write_text(
        json.dumps(match) + "\n" + json.dumps(match) + "\n", encoding="utf-8"
    )

    output_dir = tmp_path / "processed"
    outputs = build_fixed_snapshots(tmp_path / "raw", output_dir, (10,))
    frame = pd.read_parquet(outputs[10])
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert frame["match_id"].tolist() == [1]
    assert manifest["duplicate_raw_matches_skipped"] == 1
