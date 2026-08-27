import pandas as pd
import pytest
import requests

from collect_patch_data import (
    APIKeyRotator,
    eligible_summary,
    get_with_retry,
    resolve_request_rate,
    save_discovery_page,
)


def summary(**overrides):
    value = {
        "match_id": 123,
        "duration": 2400,
        "radiant_win": True,
        "lobby_type": 7,
        "avg_rank_tier": 65,
        "radiant_team": [1, 2, 3, 4, 5],
        "dire_team": [6, 7, 8, 9, 10],
    }
    value.update(overrides)
    return value


def test_discovery_filter_rejects_before_detail_download():
    assert eligible_summary(summary(), min_rank_tier=60)
    assert not eligible_summary(summary(lobby_type=0), min_rank_tier=60)
    assert not eligible_summary(summary(duration=100), min_rank_tier=60)
    assert not eligible_summary(summary(avg_rank_tier=55), min_rank_tier=60)
    assert not eligible_summary(summary(dire_team=[6, 7]), min_rank_tier=60)


def test_discovery_page_is_immutable_and_parquet(tmp_path):
    output, created = save_discovery_page(tmp_path, [summary()])
    second_output, created_again = save_discovery_page(tmp_path, [summary()])

    assert created is True
    assert created_again is False
    assert second_output == output
    frame = pd.read_parquet(output)
    assert frame.loc[0, "match_id"] == 123
    assert frame.loc[0, "radiant_team"] == "[1,2,3,4,5]"


def test_request_rate_defaults_and_requires_key_for_high_rate():
    assert resolve_request_rate(None, None) == 50
    assert resolve_request_rate("secret", None) == 240
    assert resolve_request_rate(None, 40) == 40
    assert resolve_request_rate("secret", 300) == 300
    with pytest.raises(ValueError, match="OPENDOTA_API_KEY"):
        resolve_request_rate(None, 240)


def test_api_key_rotator_distributes_keys_round_robin():
    rotator = APIKeyRotator(["first", "second"])
    assert [rotator.next() for _ in range(5)] == ["first", "second", "first", "second", "first"]


def test_match_detail_500_is_retried_then_skipped(monkeypatch):
    class FailingAPI:
        calls = 0

        def get_match_details(self, match_id):
            self.calls += 1
            response = requests.Response()
            response.status_code = 500
            response.url = f"https://api.opendota.com/api/matches/{match_id}"
            raise requests.HTTPError(response=response)

    api = FailingAPI()
    monkeypatch.setattr("collect_patch_data.time.sleep", lambda _seconds: None)

    assert get_with_retry(api, 123) is None
    assert api.calls == 5
