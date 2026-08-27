import streamlit as st

from src.dashboard.steam_auth import build_steam_login_url, public_dashboard_url

with st.container(horizontal_alignment="center"):
    st.title("Dota2Pred", text_alignment="center")
    st.subheader("Your matches. Your friends. Live predictions.", text_alignment="center")
    st.caption(
        "Sign in through Steam to connect your public Dota 2 activity. "
        "Dota2Pred never receives your Steam password.",
        text_alignment="center",
    )
    if st.session_state.get("auth_error"):
        st.error(st.session_state.auth_error, icon=":material/error:")
    with st.container(border=True, width=520, horizontal_alignment="center"):
        st.markdown(":material/security: **Secure Steam OpenID sign-in**")
        st.write("Steam verifies your identity and returns only your public SteamID64.")
        st.link_button(
            "Sign in through Steam",
            build_steam_login_url(public_dashboard_url(str(st.context.url))),
            icon=":material/login:",
            type="primary",
            width="stretch",
        )
        st.caption("Friend games depend on Steam privacy settings and a configured server API key.")
        st.divider()
        st.markdown(":material/person: **Continue without Steam**")
        st.write("Guest access includes public live predictions and model insights.")
        if st.button(
            "Continue as guest",
            icon=":material/arrow_forward:",
            width="stretch",
            key="continue_as_guest",
        ):
            st.session_state.steam_id64 = None
            st.session_state.access_mode = "guest"
            st.session_state.auth_error = None
            st.rerun()
        st.caption("My matches and friend games are hidden in guest mode.")
