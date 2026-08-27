import streamlit as st

from src.dashboard.app import dashboard_service, render_live_games

st.title("Ranked live-game predictions")
render_live_games(dashboard_service())
