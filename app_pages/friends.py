import streamlit as st

from src.dashboard.access import steam_features_enabled
from src.dashboard.app import dashboard_service
from src.dashboard.steam_views import render_friend_games

if not steam_features_enabled(
    st.session_state.get("steam_id64"), st.session_state.get("access_mode")
):
    st.error("Steam sign-in is required to view friend games.", icon=":material/lock:")
    st.stop()

render_friend_games(dashboard_service(), int(st.session_state.steam_id64))
