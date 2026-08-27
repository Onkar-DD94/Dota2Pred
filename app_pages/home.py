import streamlit as st

from src.dashboard.app import dashboard_service, render_overview

st.title("Dashboard")
st.caption("Collection health and prediction model status")
render_overview(dashboard_service())
