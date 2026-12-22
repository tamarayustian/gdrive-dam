"""Google sign-in, session, logout and current-user endpoints."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth import (
    OAUTH_STATE_COOKIE_NAME,
    AuthProvider,
    AuthProviderError,
    SessionContext,
    clear_session_cookie,
    clear_state_cookie,
    create_oauth_state,
    create_session_cookie,
    create_state_cookie,
    get_auth_provider,
    get_current_session,
    validate_oauth_state,
)
from app.config import Settings, get_settings
from app.db import get_session
from app.models import User, UserStatus, utcnow
from app.permissions import capabilities_for

router = APIRouter(tags=["auth"])


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"detail": {"code": code, "message": message}},
    )


def _status_value(status: UserStatus | str) -> str:
    return status.value if isinstance(status, UserStatus) else status


@router.get("/auth/google/login")
def google_login(
    provider: AuthProvider = Depends(get_auth_provider),
    settings: Settings = Depends(get_settings),
) -> Response:
    state = create_oauth_state()
    try:
        authorization_url = provider.authorization_url(state)
    except AuthProviderError:
        return _error(503, "oauth_unavailable", "Google sign-in is not configured")
    response = RedirectResponse(url=authorization_url, status_code=302)
    create_state_cookie(response, state, settings=settings)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/auth/google/callback")
def google_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    provider: AuthProvider = Depends(get_auth_provider),
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> Response:
    state_cookie = request.cookies.get(OAUTH_STATE_COOKIE_NAME)
    if not validate_oauth_state(state, state_cookie, settings=settings):
        response = _error(400, "invalid_state", "Invalid or missing OAuth state")
        clear_state_cookie(response)
        return response
    if not code:
        response = _error(400, "missing_code", "Missing authorization code")
        clear_state_cookie(response)
        return response

    try:
        identity = provider.exchange_code(code)
    except AuthProviderError:
        response = _error(401, "oauth_failed", "Google sign-in could not be verified")
        clear_state_cookie(response)
        return response

    email = identity.email.strip().lower()
    subject = identity.sub.strip()
    if not email or not subject:
        response = _error(401, "oauth_failed", "Google sign-in returned incomplete identity")
        clear_state_cookie(response)
        return response

    user = db.scalar(select(User).where(func.lower(User.email) == email))
    if user is None:
        response = _error(
            403, "not_approved", "This Google account is not on the approved list"
        )
        clear_state_cookie(response)
        return response
    if _status_value(user.status) != UserStatus.active.value:
        response = _error(403, "account_disabled", "This account has been disabled")
        clear_state_cookie(response)
        return response
    if user.google_sub is None:
        existing_link = db.scalar(select(User).where(User.google_sub == subject))
        if existing_link is not None and existing_link.id != user.id:
            response = _error(
                403,
                "identity_conflict",
                "This Google identity is already linked to another account",
            )
            clear_state_cookie(response)
            return response
        user.google_sub = subject
    elif user.google_sub != subject:
        response = _error(
            403,
            "identity_mismatch",
            "This Google identity does not match the approved account",
        )
        clear_state_cookie(response)
        return response

    user.last_login_at = utcnow()
    if not user.display_name and identity.name.strip():
        user.display_name = identity.name.strip()[:255]
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        response = _error(
            403,
            "identity_conflict",
            "This Google identity is already linked to another account",
        )
        clear_state_cookie(response)
        return response

    csrf_token = secrets.token_urlsafe(32)
    response = RedirectResponse(url="/", status_code=302)
    clear_state_cookie(response)
    create_session_cookie(response, user.id, csrf_token, settings=settings)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/auth/logout")
def logout(session: SessionContext = Depends(get_current_session)) -> JSONResponse:
    _ = session
    response = JSONResponse({"ok": True})
    clear_session_cookie(response)
    clear_state_cookie(response)
    return response


@router.get("/api/auth/me")
def me(session: SessionContext = Depends(get_current_session)) -> dict[str, object]:
    user = session.user
    role = user.role.value if hasattr(user.role, "value") else user.role
    return {
        "id": str(user.id),
        "email": user.email,
        "display_name": user.display_name,
        "role": role,
        "capabilities": capabilities_for(user.role),
        "csrf_token": session.csrf_token,
    }
