import streamlit as st

from app.auth import authenticate, create_user
from app.database import SessionLocal


def login_screen():
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        st.markdown("## 🎓 Study Companion")
        st.caption("Your course-aware study assistant")
        tab_login, tab_signup = st.tabs(["Sign in", "Create account"])

        with tab_login:
            with st.form("login"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", use_container_width=True, type="primary"):
                    with SessionLocal() as db:
                        user = authenticate(db, username, password)
                    if user:
                        st.session_state["user"] = {
                            "id": user.id,
                            "username": user.username,
                            "role": user.role,
                        }
                        st.rerun()
                    st.error("Invalid credentials")

        with tab_signup:
            with st.form("signup"):
                username = st.text_input("Choose a username")
                password1 = st.text_input("Password (min. 8 characters)", type="password")
                password2 = st.text_input("Confirm password", type="password")
                if st.form_submit_button("Create account", use_container_width=True):
                    if password1 != password2:
                        st.error("Passwords do not match")
                    else:
                        try:
                            with SessionLocal() as db:
                                create_user(db, username, password1, role="student")
                            st.success("Account created. You can sign in now.")
                        except ValueError as exc:
                            st.error(str(exc))


def sidebar_user_box(user):
    with st.sidebar:
        st.markdown(f"**👤 {user['username']}**")
        st.caption(user["role"].capitalize())
        if st.button("Log out", use_container_width=True):
            st.session_state.clear()
            st.rerun()


def require_role(role: str):
    user = st.session_state.get("user")
    if not user or user["role"] != role:
        st.error("You do not have access to this page.")
        st.stop()
    return user
