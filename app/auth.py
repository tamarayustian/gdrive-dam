"""Google OIDC sign-in, signed session cookies and CSRF enforcement."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Protocol

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_session
from app.models import User, UserStatus

SESSION_COOKIE_NAME = "gdd_session"
OAUTH_STATE_COOKIE_NAME = "gdd_oauth_state"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7
OAUTH_STATE_TTL_SECONDS = 60 * 10
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})


class AuthProviderError(Exception):
    """Raised when Google OAuth/OIDC configuration or exchange fails."""


@dataclass(frozen=True)
class GoogleIdentity:
    sub: str
    email: str
    name: str = ""


class AuthProvider(Protocol):
    def authorization_url(self, state: str) -> str: ...

    def exchange_code(self, code: str) -> GoogleIdentity: ...


class GoogleOIDCProvider:
    """Google OAuth 2.0 / OpenID Connect provider using server-side flows."""

    AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
    TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
    USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def authorization_url(self, state: str) -> str:
        client_id = self._settings.google_client_id
        if not client_id:
            raise AuthProviderError("Google OAuth client ID is not configured")
        query = urllib.parse.urlencode(
            {
                "client_id": client_id,
                "redirect_uri": self._settings.google_redirect_uri,
                "response_type": "code",
                "scope": "openid email profile",
                "state": state,
                "access_type": "online",
                "prompt": "select_account",
            }
        )
        return f"{self.AUTHORIZATION_ENDPOINT}?{query}"

    def exchange_code(self, code: str) -> GoogleIdentity:
        if not code:
            raise AuthProviderError("missing authorization code")
        client_id = self._settings.google_client_id
        client_secret = self._settings.google_client_secret
        if not client_id or not client_secret:
            raise AuthProviderError("Google OAuth is not configured")

        token_request = urllib.request.Request(
            self.TOKEN_ENDPOINT,
            data=urllib.parse.urlencode(
                {
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": self._settings.google_redirect_uri,
                    "grant_type": "authorization_code",
                }
            ).encode("utf-8"),
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )
        token_payload = self._fetch_json(token_request)
        access_token = token_payload.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise AuthProviderError("Google token exchange returned no access token")

        userinfo_request = urllib.request.Request(
            self.USERINFO_ENDPOINT,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {access_token}",
            },
            method="GET",
        )
        info = self._fetch_json(userinfo_request)
        sub = info.get("sub")
        email = info.get("email")
        name = info.get("name", "")
        if not isinstance(sub, str) or not sub.strip():
            raise AuthProviderError("Google userinfo is missing subject")
        if not isinstance(email, str) or not email.strip():
            raise AuthProviderError("Google userinfo is missing email")
        if info.get("email_verified") is not True:
            raise AuthProviderError("Google email is not verified")
        return GoogleIdentity(
            sub=sub.strip(),
            email=email.strip().lower(),
            name=name.strip() if isinstance(name, str) else "",
        )

    def _fetch_json(self, request: urllib.request.Request) -> dict[str, object]:
        try:
            with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError):
            raise AuthProviderError("Google authentication request failed") from None
        if not isinstance(payload, dict):
            raise AuthProviderError("Google authentication returned invalid data")
        return payload


def get_auth_provider(settings: Settings = Depends(get_settings)) -> AuthProvider:
    return GoogleOIDCProvider(settings)


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def _signing_secret(settings: Settings) -> str:
    secret = settings.session_secret
    if not secret:
        raise RuntimeError("SESSION_SECRET is not configured")
    return secret


def _sign(encoded_payload: str, secret: str) -> str:
    digest = hmac.new(
        secret.encode("utf-8"), encoded_payload.encode("ascii"), hashlib.sha256
    ).digest()
    return _b64encode(digest)


def _encode_signed(payload: dict[str, object], settings: Settings) -> str:
    encoded = _b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    return f"{encoded}.{_sign(encoded, _signing_secret(settings))}"


def _decode_signed(
    token: str | None,
    *,
    expected_type: str,
    settings: Settings,
) -> dict[str, object] | None:
    if not token or token.count(".") != 1:
        return None
    encoded, signature = token.split(".", 1)
    if not encoded or not signature:
        return None
    expected_signature = _sign(encoded, _signing_secret(settings))
    if not hmac.compare_digest(signature, expected_signature):
        return None
    try:
        payload = json.loads(_b64decode(encoded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error):
        return None
    if not isinstance(payload, dict) or payload.get("typ") != expected_type:
        return None
    expires = payload.get("exp")
    if not isinstance(expires, (int, float)) or expires < time.time():
        return None
    return payload


def create_session_token(
    user_id: uuid.UUID | str,
    csrf_token: str,
    *,
    settings: Settings | None = None,
) -> str:
    resolved = settings or get_settings()
    return _encode_signed(
        {
            "typ": "session",
            "uid": str(user_id),
            "csrf": csrf_token,
            "exp": int(time.time()) + SESSION_TTL_SECONDS,
        },
        resolved,
    )


def decode_session_token(
    token: str | None,
    *,
    settings: Settings | None = None,
) -> tuple[uuid.UUID, str] | None:
    resolved = settings or get_settings()
    payload = _decode_signed(token, expected_type="session", settings=resolved)
    if payload is None:
        return None
    raw_id = payload.get("uid")
    csrf_token = payload.get("csrf")
    if not isinstance(raw_id, str) or not isinstance(csrf_token, str) or not csrf_token:
        return None
    try:
        user_id = uuid.UUID(raw_id)
    except ValueError:
        return None
    return user_id, csrf_token


def create_session_cookie(
    response: Response,
    user_id: uuid.UUID | str,
    csrf_token: str,
    *,
    settings: Settings | None = None,
) -> None:
    token = create_session_token(user_id, csrf_token, settings=settings)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=True,
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=True,
        samesite="lax",
    )


def create_oauth_state() -> str:
    return secrets.token_urlsafe(32)


def create_state_cookie(
    response: Response,
    state: str,
    *,
    settings: Settings | None = None,
) -> None:
    resolved = settings or get_settings()
    token = _encode_signed(
        {
            "typ": "oauth_state",
            "state": state,
            "exp": int(time.time()) + OAUTH_STATE_TTL_SECONDS,
        },
        resolved,
    )
    response.set_cookie(
        key=OAUTH_STATE_COOKIE_NAME,
        value=token,
        max_age=OAUTH_STATE_TTL_SECONDS,
        httponly=True,
        secure=True,
        samesite="lax",
        path="/",
    )


def clear_state_cookie(response: Response) -> None:
    response.delete_cookie(
        key=OAUTH_STATE_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=True,
        samesite="lax",
    )


def validate_oauth_state(
    state: str | None,
    state_cookie: str | None,
    *,
    settings: Settings | None = None,
) -> bool:
    if not state or not state_cookie:
        return False
    resolved = settings or get_settings()
    payload = _decode_signed(
        state_cookie, expected_type="oauth_state", settings=resolved
    )
    if payload is None:
        return False
    stored = payload.get("state")
    return isinstance(stored, str) and hmac.compare_digest(stored, state)


@dataclass
class SessionContext:
    user: User
    csrf_token: str


def is_active_user(user: User | None) -> bool:
    """Central active-account check shared by auth, permissions and history."""
    if user is None:
        return False
    status = user.status.value if isinstance(user.status, UserStatus) else user.status
    return status == UserStatus.active.value


def _check_csrf(request: Request, csrf_token: str) -> None:
    if request.method.upper() in SAFE_METHODS:
        return
    header = request.headers.get("X-CSRF-Token")
    if not header or not hmac.compare_digest(header, csrf_token):
        raise HTTPException(
            status_code=403,
            detail={
                "code": "csrf_invalid",
                "message": "Missing or invalid CSRF token",
            },
        )


def _load_session(
    request: Request,
    db: Session,
    settings: Settings,
    *,
    required: bool,
) -> SessionContext | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        if required:
            raise HTTPException(
                status_code=401,
                detail={
                    "code": "unauthenticated",
                    "message": "Authentication required",
                },
            )
        return None
    decoded = decode_session_token(token, settings=settings)
    if decoded is None:
        if required:
            raise HTTPException(
                status_code=401,
                detail={
                    "code": "unauthenticated",
                    "message": "Invalid or expired session",
                },
            )
        return None
    user_id, csrf_token = decoded
    user = db.get(User, user_id)
    if user is None:
        if required:
            raise HTTPException(
                status_code=401,
                detail={
                    "code": "unauthenticated",
                    "message": "Session user no longer exists",
                },
            )
        return None
    if not is_active_user(user):
        if required:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "account_disabled",
                    "message": "This account is not active",
                },
            )
        return None
    _check_csrf(request, csrf_token)
    return SessionContext(user=user, csrf_token=csrf_token)


def get_current_session(
    request: Request,
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> SessionContext:
    context = _load_session(request, db, settings, required=True)
    assert context is not None
    return context


def get_current_user(
    request: Request,
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> User:
    context = _load_session(request, db, settings, required=True)
    assert context is not None
    return context.user


def get_current_user_optional(
    request: Request,
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> User | None:
    context = _load_session(request, db, settings, required=False)
    return context.user if context is not None else None


def get_csrf_token(
    request: Request,
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> str:
    context = _load_session(request, db, settings, required=True)
    assert context is not None
    return context.csrf_token
