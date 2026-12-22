from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from sqlalchemy import select

from app.database import SessionLocal
from app.models import User, UserRole
from config import BOOTSTRAP_ADMIN_PASSWORD, BOOTSTRAP_ADMIN_USERNAME

ph = PasswordHasher()


def _normalize_username(username: str) -> str:
    return username.strip().lower()


def create_user(db, username: str, password: str, role: str = UserRole.student.value) -> User:
    normalized_username = _normalize_username(username)
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    if not normalized_username:
        raise ValueError("Username is required")
    if db.scalar(select(User).where(User.username == normalized_username)):
        raise ValueError("Username already exists")

    user = User(
        username=normalized_username,
        password_hash=ph.hash(password),
        role=role if isinstance(role, str) else role.value,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def ensure_bootstrap_admin() -> bool:
    if not BOOTSTRAP_ADMIN_USERNAME and not BOOTSTRAP_ADMIN_PASSWORD:
        return False
    if not BOOTSTRAP_ADMIN_USERNAME or not BOOTSTRAP_ADMIN_PASSWORD:
        raise RuntimeError(
            "Set both BOOTSTRAP_ADMIN_USERNAME and BOOTSTRAP_ADMIN_PASSWORD in .env."
        )
    if len(BOOTSTRAP_ADMIN_PASSWORD) < 12:
        raise RuntimeError("The bootstrap admin password must be at least 12 characters.")
    if BOOTSTRAP_ADMIN_PASSWORD.casefold() == BOOTSTRAP_ADMIN_USERNAME.casefold():
        raise RuntimeError("The bootstrap admin password must differ from the username.")

    username = _normalize_username(BOOTSTRAP_ADMIN_USERNAME)
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.username == username))
        if user is None:
            create_user(db, username, BOOTSTRAP_ADMIN_PASSWORD, role=UserRole.admin.value)
        elif user.role != UserRole.admin.value:
            user.role = UserRole.admin.value
            db.commit()
    return True


def authenticate(db, username: str, password: str) -> User | None:
    normalized_username = _normalize_username(username)
    user = db.scalar(select(User).where(User.username == normalized_username))
    if not user or not user.is_active:
        return None

    try:
        ph.verify(user.password_hash, password)
    except VerifyMismatchError:
        return None

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    return user


def current_user():
    return st.session_state.get("user")


def user_has_role(user: dict | None, required_role: str | None) -> bool:
    if not user or not required_role:
        return bool(user)
    return user.get("role") == required_role


def login_form():
    st.subheader("Login")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

        if submitted:
            if not username or not password:
                st.error("Username and password are required.")
                return

            with SessionLocal() as db:
                user = authenticate(db, username, password)

            if user:
                st.session_state["user"] = {
                    "id": user.id,
                    "username": user.username,
                    "role": user.role,
                }
                st.rerun()
            else:
                st.error("Invalid credentials")


def require_login(role: str | None = None):
    user = current_user()
    if not user:
        login_form()
        st.stop()
    if role and user.get("role") != role:
        st.error("You do not have access to this page.")
        st.stop()
    return user


def require_role(required_role: str):
    return require_login(role=required_role)


def logout_button():
    if st.sidebar.button("Log out"):
        st.session_state.clear()
        st.rerun()
