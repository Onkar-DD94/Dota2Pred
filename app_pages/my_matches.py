import streamlit as st

from src.dashboard.access import steam_features_enabled
from src.dashboard.app import dashboard_service
from src.dashboard.steam_views import render_my_matches

if not steam_features_enabled(
    st.session_state.get("steam_id64"), st.session_state.get("access_mode")
):
    st.error("Steam sign-in is required to view your matches.", icon=":material/lock:")
    st.stop()

render_my_matches(dashboard_service(), int(st.session_state.steam_id64))
