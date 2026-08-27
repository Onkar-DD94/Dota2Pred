"""Authenticated entry point for the Dota2Pred Streamlit application."""

import streamlit as st

from src.dashboard.access import resolve_access_mode, steam_features_enabled
from src.dashboard.steam_auth import public_dashboard_url, verify_steam_openid

st.set_page_config(
    page_title="Dota2Pred",
    page_icon=":material/sports_esports:",
    layout="wide",
)

st.session_state.setdefault("steam_id64", None)
st.session_state.setdefault("access_mode", None)
st.session_state.setdefault("auth_error", None)


if "openid.mode" in st.query_params:
    try:
        st.session_state.steam_id64 = verify_steam_openid(
            dict(st.query_params), public_dashboard_url(str(st.context.url))
        )
        st.session_state.access_mode = "steam"
        st.session_state.auth_error = None
    except Exception as exc:
        st.session_state.auth_error = str(exc)
    st.query_params.clear()
    st.rerun()


access_mode = resolve_access_mode(st.session_state.steam_id64, st.session_state.access_mode)

if access_mode is None:
    navigation = st.navigation(
        [st.Page("app_pages/login.py", title="Sign in", icon=":material/login:", default=True)],
        position="hidden",
    )
else:
    account_pages = [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
    ]
    if steam_features_enabled(st.session_state.steam_id64, access_mode):
        account_pages.extend(
            [
                st.Page(
                    "app_pages/my_matches.py", title="My matches", icon=":material/sports_esports:"
                ),
                st.Page("app_pages/friends.py", title="Friends", icon=":material/group:"),
            ]
        )
    navigation = st.navigation(
        {
            "Account": account_pages,
            "Predictions": [
                st.Page(
                    "app_pages/live_games.py", title="Live predictions", icon=":material/live_tv:"
                ),
            ],
            "Models": [
                st.Page(
                    "app_pages/model_comparison.py",
                    title="Model comparison",
                    icon=":material/analytics:",
                ),
                st.Page(
                    "app_pages/feature_importance.py",
                    title="Feature importance",
                    icon=":material/bar_chart:",
                ),
            ],
        },
        position="sidebar",
    )
    with st.sidebar:
        if access_mode == "steam":
            st.caption(f"Signed in as SteamID64 {st.session_state.steam_id64}")
            exit_label = "Sign out"
        else:
            st.caption("Browsing as guest · Steam matches and friends are unavailable")
            exit_label = "Exit guest mode"
        if st.button(exit_label, icon=":material/logout:", width="stretch"):
            st.session_state.steam_id64 = None
            st.session_state.access_mode = None
            st.session_state.auth_error = None
            st.rerun()

navigation.run()
