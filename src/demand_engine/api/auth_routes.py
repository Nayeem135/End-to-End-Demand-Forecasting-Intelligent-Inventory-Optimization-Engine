"""Authentication endpoints: log in for a JWT, sign-in options, the current user, users."""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm

from demand_engine.api import accounts
from demand_engine.api.deps import AdminUser, CurrentUser, SessionDep
from demand_engine.api.schemas import AuthConfig, Token, UserCreate, UserOut
from demand_engine.api.security import Role, create_access_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/token", response_model=Token)
def login(
    request: Request,
    session: SessionDep,
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
) -> Token:
    """Exchange a username and password (form fields) for a bearer access token."""
    user = accounts.authenticate(session, form.username, form.password)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    minutes: int = request.app.state.settings.auth.token_minutes
    role = cast(Role, user.role)  # the database only admits valid roles (ck_users_role)
    token = create_access_token(user.username, role, request.app.state.jwt_secret, minutes)
    return Token(access_token=token, expires_in=minutes * 60, username=user.username, role=role)


@router.get("/config", response_model=AuthConfig)
def auth_config(request: Request) -> AuthConfig:
    """Public: how the dashboard can sign people in (the Neon Auth URL if sign-up is on)."""
    return AuthConfig(neon_auth_url=request.app.state.settings.auth.neon_auth_url)


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    """The logged-in user."""
    return UserOut.model_validate(user)


@router.get("/users", response_model=list[UserOut])
def users(session: SessionDep, _: AdminUser) -> list[UserOut]:
    """All accounts (admin only)."""
    return [UserOut.model_validate(u) for u in accounts.list_users(session)]


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(body: UserCreate, session: SessionDep, _: AdminUser) -> UserOut:
    """Create an account (admin only); 409 if the username is taken."""
    user = accounts.create_user(session, body.username, body.password, body.role)
    return UserOut.model_validate(user)
