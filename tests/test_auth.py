"""Google sign-in allowlist, session cookie/CSRF and logout tests."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import (
    AuthProviderError,
    GoogleIdentity,
    GoogleOIDCProvider,
)
from app.config import Settings
from app.models import User, utcnow


def start_google_login(client: TestClient) -> tuple[object, str]:
    response = client.get("/auth/google/login", follow_redirects=False)
    assert response.status_code == 302, response.text
    location = response.headers["location"]
    query = parse_qs(urlparse(location).query)
    assert "state" in query and query["state"][0]
    return response, query["state"][0]


def complete_google_login(
    client: TestClient,
    *,
    code: str = "test-code",
):
    _login, state = start_google_login(client)
    return client.get(
        "/auth/google/callback",
        params={"code": code, "state": state},
        follow_redirects=False,
    )


def make_user(
    db_session: Session,
    email: str = "alice@example.org",
    *,
    role: str = "leader",
    status: str = "active",
    google_sub: str | None = None,
) -> User:
    user = User(
        email=email,
        google_sub=google_sub,
        display_name="Alice",
        role=role,
        status=status,
        approved_at=utcnow(),
    )
    db_session.add(user)
    db_session.flush()
    return user


def test_unapproved_google_email_is_403_and_not_created(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    fake_oidc.identity = GoogleIdentity(
        sub="g-stranger", email="stranger@example.org", name="Stranger"
    )
    response = complete_google_login(client)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "not_approved"
    assert (
        db_session.scalar(select(User).where(User.email == "stranger@example.org"))
        is None
    )
    assert "gdd_session=" not in response.headers.get("set-cookie", "").lower()


def test_approved_login_binds_google_sub_sets_secure_cookie_and_me(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    user = make_user(db_session, "alice@example.org", role="leader")
    fake_oidc.identity = GoogleIdentity(
        sub="google-sub-1", email="Alice@Example.ORG", name="Alice"
    )

    response = complete_google_login(client, code="first-code")
    assert response.status_code == 302
    assert response.headers["location"] == "/"
    set_cookie = response.headers.get("set-cookie", "").lower()
    assert "gdd_session=" in set_cookie
    assert "httponly" in set_cookie
    assert "secure" in set_cookie
    assert "samesite=lax" in set_cookie

    db_session.refresh(user)
    assert user.google_sub == "google-sub-1"
    assert user.last_login_at is not None
    assert user.approved_at is not None

    me = client.get("/api/auth/me")
    assert me.status_code == 200
    body = me.json()
    assert set(body) == {
        "id",
        "email",
        "display_name",
        "role",
        "capabilities",
        "csrf_token",
    }
    assert body["id"] == str(user.id)
    assert body["email"] == "alice@example.org"
    assert body["display_name"] == "Alice"
    assert body["role"] == "leader"
    assert body["capabilities"] == {
        "manage_allowlist": True,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    }
    assert isinstance(body["csrf_token"], str) and len(body["csrf_token"]) >= 20

    # Subsequent login with the same subject succeeds and keeps the binding.
    fake_oidc.identity = GoogleIdentity(
        sub="google-sub-1", email="alice@example.org", name="Alice"
    )
    again = complete_google_login(client, code="second-code")
    assert again.status_code == 302
    db_session.refresh(user)
    assert user.google_sub == "google-sub-1"


def test_mismatched_google_sub_is_403_and_does_not_rebind(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    user = make_user(db_session, google_sub="google-sub-1")
    fake_oidc.identity = GoogleIdentity(
        sub="google-sub-other", email="alice@example.org", name="Alice"
    )
    response = complete_google_login(client)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "identity_mismatch"
    db_session.refresh(user)
    assert user.google_sub == "google-sub-1"
    assert user.last_login_at is None
    assert client.get("/api/auth/me").status_code == 401


def test_first_login_cannot_bind_subject_owned_by_another_user(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    make_user(db_session, "first@example.org", google_sub="shared-sub")
    second = make_user(db_session, "second@example.org", google_sub=None)
    fake_oidc.identity = GoogleIdentity(
        sub="shared-sub", email="second@example.org", name="Second"
    )
    response = complete_google_login(client)
    assert response.status_code == 403
    db_session.refresh(second)
    assert second.google_sub is None


def test_disabled_user_callback_403_and_existing_session_denied(
    client: TestClient,
    fake_oidc,
    db_session: Session,
    login_as,
) -> None:
    disabled = make_user(
        db_session,
        "disabled@example.org",
        role="team_member",
        status="disabled",
    )
    fake_oidc.identity = GoogleIdentity(
        sub="g-disabled", email="disabled@example.org", name="Disabled"
    )
    response = complete_google_login(client)
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "account_disabled"
    db_session.refresh(disabled)
    assert disabled.google_sub is None

    session = login_as("team_member", email="active@example.org")
    assert client.get("/api/auth/me").status_code == 200
    session.user.status = "disabled"
    db_session.flush()
    denied = client.get("/api/auth/me")
    assert denied.status_code == 403
    assert denied.json()["detail"]["code"] == "account_disabled"


def test_invalid_or_missing_oauth_state_is_rejected(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    fake_oidc.identity = GoogleIdentity(
        sub="g1", email="alice@example.org", name="Alice"
    )
    make_user(db_session)

    no_cookie = client.get(
        "/auth/google/callback?code=x&state=ok", follow_redirects=False
    )
    assert no_cookie.status_code in (400, 403)

    _login, state = start_google_login(client)
    wrong_state = client.get(
        "/auth/google/callback",
        params={"code": "x", "state": state + "tampered"},
        follow_redirects=False,
    )
    assert wrong_state.status_code in (400, 403)

    missing_code = client.get(
        "/auth/google/callback",
        params={"state": state},
        follow_redirects=False,
    )
    assert missing_code.status_code in (400, 403)

    missing_state = client.get(
        "/auth/google/callback?code=x", follow_redirects=False
    )
    assert missing_state.status_code in (400, 403)

    assert fake_oidc.exchanged_codes == []
    assert client.get("/api/auth/me").status_code == 401


def test_login_generates_random_state_cookie(
    client: TestClient,
    fake_oidc,
) -> None:
    first, first_state = start_google_login(client)
    set_cookie = first.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie
    assert "secure" in set_cookie
    assert "samesite=lax" in set_cookie
    _second, second_state = start_google_login(client)
    assert first_state != second_state


def test_callback_exchange_error_returns_401(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    user = make_user(db_session, google_sub="g1")
    fake_oidc.error = AuthProviderError("upstream failed")
    response = complete_google_login(client)
    assert response.status_code == 401
    db_session.refresh(user)
    assert user.last_login_at is None
    assert client.get("/api/auth/me").status_code == 401


def test_logout_requires_csrf_and_clears_cookie(
    client: TestClient,
    login_as,
) -> None:
    session = login_as("team_member")
    missing = client.post("/auth/logout")
    assert missing.status_code == 403
    wrong = client.post(
        "/auth/logout", headers={"X-CSRF-Token": "not-the-token"}
    )
    assert wrong.status_code == 403
    assert client.get("/api/auth/me").status_code == 200

    logout = client.post("/auth/logout", headers=session.csrf_headers)
    assert logout.status_code == 200
    assert logout.json() == {"ok": True}
    set_cookie = logout.headers.get("set-cookie", "").lower()
    assert "gdd_session=" in set_cookie
    assert "max-age=0" in set_cookie
    assert client.get("/api/auth/me").status_code == 401


def test_admin_mutation_requires_matching_csrf(
    client: TestClient,
    login_as,
    db_session: Session,
) -> None:
    login_as("maintainer")
    payload = {"email": "new@example.org", "role": "team_member"}

    missing = client.post("/api/admin/users", json=payload)
    assert missing.status_code == 403
    evil = client.post(
        "/api/admin/users",
        json=payload,
        headers={"X-CSRF-Token": "evil"},
    )
    assert evil.status_code == 403
    assert (
        db_session.scalar(select(User).where(User.email == "new@example.org"))
        is None
    )


def test_me_unauthenticated_401(client: TestClient) -> None:
    response = client.get("/api/auth/me")
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "unauthenticated"


def test_google_oidc_provider_builds_authorization_url_without_secret() -> None:
    settings = Settings(
        _env_file=None,
        google_client_id="client-id-123",
        google_client_secret="super-secret-value",
        google_redirect_uri="https://dam.example.org/auth/google/callback",
    )
    provider = GoogleOIDCProvider(settings)
    url = provider.authorization_url("state-abc")
    parsed = urlparse(url)
    assert parsed.scheme == "https"
    assert parsed.netloc == "accounts.google.com"
    assert parsed.path == "/o/oauth2/v2/auth"
    query = parse_qs(parsed.query)
    assert query["client_id"] == ["client-id-123"]
    assert query["redirect_uri"] == [
        "https://dam.example.org/auth/google/callback"
    ]
    assert query["response_type"] == ["code"]
    assert query["state"] == ["state-abc"]
    scopes = set(query["scope"][0].split())
    assert {"openid", "email", "profile"}.issubset(scopes)
    assert "super-secret-value" not in url
    assert query.get("client_secret") is None


def test_oauth_callback_browser_denial_redirects_to_safe_login_error_code(
    client: TestClient,
    fake_oidc,
    db_session: Session,
) -> None:
    browser_accept = (
        "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    )

    # Invalid state: no secret/token in query, HTML gets 303 to /login?error=...
    response = client.get(
        "/auth/google/callback",
        params={"code": "leaky-code", "state": "wrong"},
        headers={"Accept": browser_accept},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/login?error=invalid_state"
    assert "leaky-code" not in response.headers["location"]
    assert "gdd_session=" not in response.headers.get("set-cookie", "").lower()

    # Missing code with valid state.
    _login, state = start_google_login(client)
    missing = client.get(
        "/auth/google/callback",
        params={"state": state},
        headers={"Accept": browser_accept},
        follow_redirects=False,
    )
    assert missing.status_code == 303
    assert missing.headers["location"] == "/login?error=missing_code"

    # Unapproved Google identity: HTML redirect, no email in query/Location.
    fake_oidc.identity = GoogleIdentity(
        sub="g-stranger", email="stranger@example.org", name="Stranger"
    )
    _login, state = start_google_login(client)
    unapproved = client.get(
        "/auth/google/callback",
        params={"code": "valid-code", "state": state},
        headers={"Accept": browser_accept},
        follow_redirects=False,
    )
    assert unapproved.status_code == 303
    assert unapproved.headers["location"] == "/login?error=not_approved"
    assert "stranger" not in unapproved.headers["location"]
    assert "valid-code" not in unapproved.headers["location"]
    assert db_session.scalar(
        select(User).where(User.email == "stranger@example.org")
    ) is None

    # Disabled user: HTML redirect with safe account_disabled code.
    make_user(db_session, "disabled@example.org", status="disabled")
    fake_oidc.identity = GoogleIdentity(
        sub="g-disabled", email="disabled@example.org", name="Disabled"
    )
    _login, state = start_google_login(client)
    disabled = client.get(
        "/auth/google/callback",
        params={"code": "valid-code", "state": state},
        headers={"Accept": browser_accept},
        follow_redirects=False,
    )
    assert disabled.status_code == 303
    assert disabled.headers["location"] == "/login?error=account_disabled"

    # API/JSON callers keep the exact JSON error contract.
    fake_oidc.identity = GoogleIdentity(
        sub="g-stranger", email="stranger@example.org", name="Stranger"
    )
    _login, state = start_google_login(client)
    json_response = client.get(
        "/auth/google/callback",
        params={"code": "valid-code", "state": state},
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert json_response.status_code == 403
    assert json_response.json()["detail"]["code"] == "not_approved"
