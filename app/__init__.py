"""Application package for the Study Companion."""

from app.auth import authenticate, create_user, current_user, login_form, logout_button, require_login, user_has_role
from app.database import SessionLocal, create_db_and_tables
from app.models import User, UserRole

__all__ = [
    "User",
    "UserRole",
    "SessionLocal",
    "create_db_and_tables",
    "create_user",
    "authenticate",
    "current_user",
    "login_form",
    "logout_button",
    "require_login",
    "user_has_role",
]
