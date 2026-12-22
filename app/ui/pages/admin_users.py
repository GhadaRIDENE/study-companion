import pandas as pd
import streamlit as st
from sqlalchemy import select

from app.auth import create_user
from app.database import SessionLocal
from app.models import User
from app.ui.auth_ui import require_role
from app.ui.styles import page_header

require_role("admin")
page_header("👥 Users")

with st.expander("➕ Create a user"):
    with st.form("new_user", clear_on_submit=True):
        username = st.text_input("Username")
        password = st.text_input("Temporary password", type="password")
        role = st.selectbox("Role", ["student", "admin"])
        if st.form_submit_button("Create"):
            try:
                with SessionLocal() as db:
                    create_user(db, username, password, role=role)
                st.success("User created")
            except ValueError as exc:
                st.error(str(exc))

with SessionLocal() as db:
    users = db.scalars(select(User).order_by(User.id)).all()

st.dataframe(
    pd.DataFrame(
        [
            {
                "id": user.id,
                "username": user.username,
                "role": user.role,
                "active": user.is_active,
                "last login": user.last_login_at,
            }
            for user in users
        ]
    ),
    use_container_width=True,
    hide_index=True,
)
