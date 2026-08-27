"""Steam-connected player and friend views for the Streamlit dashboard."""

import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests
import streamlit as st

from src.data.match_filters import is_ranked_match
from src.data.opendota_api import OpenDotaAPI
from src.data.steam_api import SteamAPI

STEAM_ID64_ACCOUNT_BASE = 76_561_197_960_265_728
DOTA_APP_ID = "570"


def steam_id64_to_account_id(steam_id64: int) -> int:
    account_id = int(steam_id64) - STEAM_ID64_ACCOUNT_BASE
    if account_id < 0 or account_id > 0xFFFFFFFF:
        raise ValueError("SteamID64 is outside the Dota account range")
    return account_id


def steam_api_key() -> Optional[str]:
    value = os.getenv("STEAM_WEB_API_KEY")
    if value:
        return value
    try:
        return st.secrets.get("STEAM_WEB_API_KEY")
    except (FileNotFoundError, KeyError):
        return None


def live_game_account_ids(game: Dict[str, Any]) -> set[int]:
    account_ids: set[int] = set()
    teams: Iterable[Any] = [
        *game.get("players", []),
        *game.get("radiant_team", []),
        *game.get("dire_team", []),
    ]
    for player in teams:
        if not isinstance(player, dict):
            continue
        value = player.get("account_id")
        if value is None:
            steam_id = player.get("steam_id", player.get("steamid"))
            if steam_id is not None:
                try:
                    value = steam_id64_to_account_id(int(steam_id))
                except (TypeError, ValueError):
                    value = None
        try:
            if value is not None and int(value) >= 0:
                account_ids.add(int(value))
        except (TypeError, ValueError):
            continue
    return account_ids


def find_live_game(games: List[Dict[str, Any]], account_id: int) -> Optional[Dict[str, Any]]:
    return next((game for game in games if account_id in live_game_account_ids(game)), None)


@st.cache_data(ttl=120, max_entries=200, show_spinner=False)
def load_recent_matches(account_id: int) -> List[Dict[str, Any]]:
    return OpenDotaAPI().get_player_recent_matches(account_id)


@st.cache_data(ttl=300, max_entries=200, show_spinner=False)
def load_opendota_profile(account_id: int) -> Dict[str, Any]:
    return OpenDotaAPI().get_player_profile(account_id)


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def load_hero_names() -> Dict[int, str]:
    return {
        int(hero["id"]): str(hero.get("localized_name") or hero.get("name") or hero["id"])
        for hero in OpenDotaAPI().get_heroes()
        if hero.get("id") is not None
    }


@st.cache_data(ttl=30, max_entries=2, show_spinner=False)
def load_all_live_games() -> List[Dict[str, Any]]:
    return OpenDotaAPI().get_live_games(min_rank=0, ranked_only=False)


@st.cache_data(ttl=300, max_entries=200, show_spinner=False)
def load_steam_summaries(steam_ids: tuple[int, ...], api_key: str) -> List[Dict[str, Any]]:
    return SteamAPI(api_key).get_player_summaries(steam_ids)


@st.cache_data(ttl=300, max_entries=100, show_spinner=False)
def load_steam_friend_ids(steam_id64: int, api_key: str) -> List[int]:
    return SteamAPI(api_key).get_friend_ids(steam_id64)


def recent_matches_frame(matches: List[Dict[str, Any]], heroes: Dict[int, str]) -> pd.DataFrame:
    rows = []
    for match in matches:
        if not is_ranked_match(match):
            continue
        radiant_player = int(match.get("player_slot", 128) or 128) < 128
        radiant_win = bool(match.get("radiant_win"))
        start_time = int(match.get("start_time", 0) or 0)
        rows.append(
            {
                "Match": int(match.get("match_id", 0) or 0),
                "Played": datetime.fromtimestamp(start_time, timezone.utc) if start_time else None,
                "Hero": heroes.get(
                    int(match.get("hero_id", 0) or 0), str(match.get("hero_id", "Unknown"))
                ),
                "Result": "Won" if radiant_player == radiant_win else "Lost",
                "Duration": round(float(match.get("duration", 0) or 0) / 60, 1),
                "K / D / A": f"{match.get('kills', 0)} / {match.get('deaths', 0)} / {match.get('assists', 0)}",
                "OpenDota": f"https://www.opendota.com/matches/{match.get('match_id')}",
            }
        )
    return pd.DataFrame(rows)


def render_live_prediction(service: Any, game: Dict[str, Any]) -> None:
    game_id = service._game_id(game)
    service.live_games_cache = [game]
    radiant, dire, prediction, details = service.select_live_game(game_id)
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown(radiant)
    with right.container(border=True):
        st.markdown(dire)
    st.markdown(prediction)
    with st.expander("Prediction details", icon=":material/query_stats:"):
        st.json(details)


def render_my_matches(service: Any, steam_id64: int) -> None:
    account_id = steam_id64_to_account_id(steam_id64)
    api_key = steam_api_key()
    steam_profile = None
    if api_key:
        try:
            summaries = load_steam_summaries((steam_id64,), api_key)
            steam_profile = summaries[0] if summaries else None
        except requests.RequestException as exc:
            st.warning(
                f"Steam profile is temporarily unavailable: {exc}", icon=":material/warning:"
            )
    try:
        opendota = load_opendota_profile(account_id)
    except requests.RequestException:
        opendota = {}

    profile = (opendota.get("profile") or {}) if isinstance(opendota, dict) else {}
    name = (
        (steam_profile or {}).get("personaname")
        or profile.get("personaname")
        or f"Steam {steam_id64}"
    )
    st.title(f"Welcome, {name}")
    st.caption(f"SteamID64 {steam_id64} · Dota account ID {account_id}")
    with st.container(horizontal=True):
        st.metric("Rank tier", opendota.get("rank_tier") or "Unknown", border=True)
        st.metric("Leaderboard rank", opendota.get("leaderboard_rank") or "—", border=True)
        playing_dota = str((steam_profile or {}).get("gameid", "")) == DOTA_APP_ID
        st.metric(
            "Steam status", "Playing Dota 2" if playing_dota else "Not in Dota 2", border=True
        )

    st.subheader("Current game")
    try:
        live_game = find_live_game(load_all_live_games(), account_id)
    except requests.RequestException as exc:
        live_game = None
        st.warning(f"Live games are temporarily unavailable: {exc}", icon=":material/warning:")
    if live_game:
        st.success("Your live OpenDota match was found.", icon=":material/sports_esports:")
        render_live_prediction(service, live_game)
    elif playing_dota:
        st.info(
            "Steam reports that you are playing Dota 2, but OpenDota has not exposed the live match or player IDs yet.",
            icon=":material/pending:",
        )
    else:
        st.caption("No live Dota 2 match is visible for this account.")

    st.subheader("Recent matches")
    try:
        matches = load_recent_matches(account_id)
        heroes = load_hero_names()
    except requests.RequestException as exc:
        st.error(f"Could not load recent matches: {exc}", icon=":material/error:")
        return
    frame = recent_matches_frame(matches, heroes)
    if frame.empty:
        st.info("No public ranked recent matches were returned by OpenDota.")
        return
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            "Played": st.column_config.DatetimeColumn(format="MMM DD, YYYY · HH:mm"),
            "Duration": st.column_config.NumberColumn("Minutes", format="%.1f"),
            "OpenDota": st.column_config.LinkColumn("Details", display_text="Open match"),
        },
    )


def render_friend_games(service: Any, steam_id64: int) -> None:
    st.title("Friends playing Dota 2")
    st.caption("Friend visibility follows each Steam account's privacy settings.")
    api_key = steam_api_key()
    if not api_key:
        st.error(
            "Friends require a server-side Steam Web API key. Configure STEAM_WEB_API_KEY and restart the dashboard.",
            icon=":material/key:",
        )
        return
    try:
        friend_ids = load_steam_friend_ids(steam_id64, api_key)
        summaries = load_steam_summaries(tuple(friend_ids), api_key)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 401:
            st.warning("Your Steam friends list is private.", icon=":material/lock:")
        else:
            st.error(f"Steam friends are unavailable: {exc}", icon=":material/error:")
        return
    except requests.RequestException as exc:
        st.error(f"Steam friends are unavailable: {exc}", icon=":material/error:")
        return

    playing = [profile for profile in summaries if str(profile.get("gameid", "")) == DOTA_APP_ID]
    if not playing:
        st.info("None of your visible Steam friends are currently playing Dota 2.")
        return
    try:
        live_games = load_all_live_games()
    except requests.RequestException:
        live_games = []

    rows, games_by_steam_id = [], {}
    for profile in playing:
        friend_id = int(profile["steamid"])
        game = find_live_game(live_games, steam_id64_to_account_id(friend_id))
        if game:
            games_by_steam_id[friend_id] = game
        rows.append(
            {
                "Friend": profile.get("personaname", friend_id),
                "Status": profile.get("gameextrainfo", "Playing Dota 2"),
                "Live match": service._game_id(game) if game else None,
                "Steam profile": profile.get("profileurl"),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "Steam profile": st.column_config.LinkColumn("Profile", display_text="Open Steam")
        },
    )
    if not games_by_steam_id:
        st.caption("Steam activity is visible, but OpenDota did not expose a matching live game.")
        return
    options = list(games_by_steam_id)
    names = {
        int(profile["steamid"]): profile.get("personaname", profile["steamid"])
        for profile in playing
    }
    selected = st.selectbox(
        "Check a friend's prediction", options, format_func=lambda value: names[value]
    )
    render_live_prediction(service, games_by_steam_id[selected])
