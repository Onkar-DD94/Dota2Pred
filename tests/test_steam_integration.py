from urllib.parse import parse_qs, urlsplit

import pytest

from src.dashboard.access import resolve_access_mode, steam_features_enabled
from src.dashboard.steam_auth import (
    STEAM_OPENID_ENDPOINT,
    STEAM_OPENID_NAMESPACE,
    build_steam_login_url,
    verify_steam_openid,
)
from src.dashboard.steam_views import (
    STEAM_ID64_ACCOUNT_BASE,
    find_live_game,
    live_game_account_ids,
    recent_matches_frame,
    steam_id64_to_account_id,
)


class FakeResponse:
    text = "ns:http://specs.openid.net/auth/2.0\nis_valid:true\n"

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self):
        self.data = None

    def post(self, url, data, timeout):
        assert url == STEAM_OPENID_ENDPOINT
        assert timeout == 15
        self.data = data
        return FakeResponse()


def openid_callback(steam_id64, return_to="http://localhost:8501/"):
    claimed = f"https://steamcommunity.com/openid/id/{steam_id64}"
    return {
        "openid.ns": STEAM_OPENID_NAMESPACE,
        "openid.mode": "id_res",
        "openid.op_endpoint": STEAM_OPENID_ENDPOINT,
        "openid.claimed_id": claimed,
        "openid.identity": claimed,
        "openid.return_to": return_to,
        "openid.response_nonce": "2026-08-26T00:00:00Znonce",
        "openid.signed": "op_endpoint,claimed_id,identity,return_to,response_nonce",
        "openid.sig": "signed-by-steam",
    }


def test_steam_login_url_uses_openid_and_dashboard_return_url():
    url = build_steam_login_url("http://localhost:8501/?old=value")
    query = parse_qs(urlsplit(url).query)

    assert url.startswith(STEAM_OPENID_ENDPOINT)
    assert query["openid.mode"] == ["checkid_setup"]
    assert query["openid.return_to"] == ["http://localhost:8501/"]


def test_steam_callback_is_verified_server_side():
    steam_id = STEAM_ID64_ACCOUNT_BASE + 12345
    session = FakeSession()

    verified = verify_steam_openid(
        openid_callback(steam_id), "http://localhost:8501", session=session
    )

    assert verified == steam_id
    assert session.data["openid.mode"] == "check_authentication"


def test_steam_callback_rejects_wrong_return_url():
    steam_id = STEAM_ID64_ACCOUNT_BASE + 12345
    with pytest.raises(ValueError, match="return URL"):
        verify_steam_openid(
            openid_callback(steam_id, "https://attacker.example/"),
            "http://localhost:8501",
            session=FakeSession(),
        )


def test_live_game_can_be_matched_to_steam_account():
    account_id = 12345
    steam_id = STEAM_ID64_ACCOUNT_BASE + account_id
    game = {"players": [{"steamid": str(steam_id)}, {"account_id": 999}]}

    assert steam_id64_to_account_id(steam_id) == account_id
    assert live_game_account_ids(game) == {account_id, 999}
    assert find_live_game([game], account_id) is game


def test_recent_matches_table_contains_ranked_games_only():
    matches = [
        {
            "match_id": 100,
            "lobby_type": 7,
            "player_slot": 0,
            "radiant_win": True,
            "hero_id": 1,
            "start_time": 1_700_000_000,
            "duration": 1800,
        },
        {
            "match_id": 200,
            "lobby_type": 0,
            "player_slot": 0,
            "radiant_win": True,
            "hero_id": 2,
            "start_time": 1_700_000_100,
            "duration": 1200,
        },
        {
            "match_id": 300,
            # Missing lobby metadata must fail closed instead of appearing ranked.
            "player_slot": 128,
            "radiant_win": False,
            "hero_id": 3,
            "start_time": 1_700_000_200,
            "duration": 2400,
        },
    ]

    frame = recent_matches_frame(matches, {1: "Anti-Mage", 2: "Axe", 3: "Bane"})

    assert frame["Match"].tolist() == [100]
    assert frame["Hero"].tolist() == ["Anti-Mage"]


def test_guest_access_never_enables_steam_features():
    assert resolve_access_mode(None, "guest") == "guest"
    assert not steam_features_enabled(None, "guest")


def test_verified_steam_identity_overrides_guest_mode():
    steam_id = STEAM_ID64_ACCOUNT_BASE + 12345

    assert resolve_access_mode(steam_id, "guest") == "steam"
    assert steam_features_enabled(steam_id, "guest")
