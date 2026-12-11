"""FastAPI dependencies: DB sessions, authentication, run resolution, shared services."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Query, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from demand_engine.api import accounts
from demand_engine.api import repository as repo
from demand_engine.api.db.models import User
from demand_engine.api.neon_auth import NeonAuthUnavailableError, NeonAuthVerifier, is_neon_token
from demand_engine.api.retrain import RetrainRunner
from demand_engine.api.security import InvalidTokenError, decode_access_token
from demand_engine.api.simulation_service import SimulationService

TOKEN_URL = "/api/auth/token"
# auto_error=False: a missing token gets the same explicit 401 body as an invalid one.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=TOKEN_URL, auto_error=False)


def get_session(request: Request) -> Iterator[Session]:
    """Request-scoped database session."""
    session: Session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_simulation_service(request: Request) -> SimulationService:
    """Process-wide simulation service (holds the input cache)."""
    service: SimulationService = request.app.state.simulation
    return service


def get_retrain_runner(request: Request) -> RetrainRunner:
    """Process-wide runner of background retraining jobs."""
    runner: RetrainRunner = request.app.state.retrain
    return runner


SessionDep = Annotated[Session, Depends(get_session)]
SimulationDep = Annotated[SimulationService, Depends(get_simulation_service)]
RetrainDep = Annotated[RetrainRunner, Depends(get_retrain_runner)]


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )


def _neon_account(session: Session, verifier: NeonAuthVerifier, token: str) -> User:
    """The account of a verified Neon Auth token (created as an analyst on first use)."""
    try:
        identity = verifier.verify(token)
    except InvalidTokenError as exc:
        raise _unauthorized("invalid or expired token; log in again") from exc
    except NeonAuthUnavailableError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "cannot reach Neon Auth to check the sign-in; try again shortly",
        ) from exc
    return accounts.neon_user(session, identity.user_id, identity.email)


def current_user(
    request: Request,
    session: SessionDep,
    token: Annotated[str | None, Depends(oauth2_scheme)],
) -> User:
    """The active user identified by the bearer token (401 otherwise).

    The token is either this API's own (HS256, from ``POST /api/auth/token``) or, when
    Neon Auth is configured, a Neon Auth JWT of someone who signed up there. The user is
    reloaded on every request, so deactivation and role changes apply at once.
    """
    if token is None:
        raise _unauthorized("not authenticated: log in at POST /api/auth/token")
    verifier: NeonAuthVerifier | None = request.app.state.neon_auth
    if verifier is not None and is_neon_token(token):
        account = _neon_account(session, verifier, token)
        if not account.is_active:
            raise _unauthorized("account not found or disabled")
        return account
    try:
        claims = decode_access_token(token, request.app.state.jwt_secret)
    except InvalidTokenError as exc:
        raise _unauthorized("invalid or expired token; log in again") from exc
    user = accounts.get_user(session, claims.username)
    if user is None or not user.is_active:
        raise _unauthorized("account not found or disabled")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def require_admin(user: CurrentUser) -> User:
    """The current user if it has the admin role (403 otherwise)."""
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "this action needs the admin role")
    return user


AdminUser = Annotated[User, Depends(require_admin)]


def resolve_run_id(
    session: SessionDep,
    run_id: Annotated[
        str | None, Query(description="Pipeline run id; defaults to the latest run.")
    ] = None,
) -> str:
    """Return the requested run id (validated) or the latest one."""
    if run_id is not None:
        try:
            repo.get_run(session, run_id)
        except repo.NotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        return run_id
    latest = repo.latest_run_id(session)
    if latest is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "no pipeline run published yet; run 'demand-engine run-all'"
        )
    return latest


RunIdDep = Annotated[str, Depends(resolve_run_id)]
