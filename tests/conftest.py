"""Shared pytest fixtures for the backend test suite."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

# Test isolation: a developer shell may export real Drive credentials; keep
# the app lifespan from autostarting the background sync loop in TestClient.
os.environ["DRIVE_SYNC_ENABLED"] = "false"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.orm import Session

from app.auth import (
    SESSION_COOKIE_NAME,
    AuthProviderError,
    GoogleIdentity,
    create_session_token,
    get_auth_provider,
)
from app.config import Settings, get_settings
from app.db import get_session
from app.main import app
from app.models import Role, User, utcnow

DEFAULT_TEST_DATABASE_URL = (
    "postgresql+psycopg://postgres:postgres@localhost:55432/google_drive_dam_test"
)

APP_TABLES = [
    "app_settings",
    "change_events",
    "audience_link_items",
    "audience_links",
    "item_tags",
    "face_cluster_members",
    "face_clusters",
    "face_observations",
    "auto_annotations",
    "media_artifacts",
    "drive_items",
    "entity_aliases",
    "master_entities",
    "jobs",
    "drive_sync_state",
    "users",
]


@pytest.fixture(scope="session")
def test_database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


@pytest.fixture(scope="session")
def engine(test_database_url: str) -> Iterator[Engine]:
    eng = create_engine(test_database_url, pool_pre_ping=True)
    with eng.connect() as conn:
        tables = set(
            conn.execute(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
                )
            ).scalars()
        )
        if "alembic_version" not in tables or "drive_items" not in tables:
            pytest.fail(
                "test database is not migrated; run ./scripts/test_backend.sh "
                "so Alembic upgrades TEST_DATABASE_URL"
            )
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture
def db_session(engine: Engine) -> Iterator[Session]:
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
    finally:
        session.rollback()
        session.close()
        with engine.begin() as conn:
            conn.execute(
                text(
                    "TRUNCATE TABLE "
                    + ", ".join(APP_TABLES)
                    + " RESTART IDENTITY CASCADE"
                )
            )


@pytest.fixture
def settings(test_database_url: str, tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=test_database_url,
        derived_root=tmp_path / "derived",
        drive_ids=["drive-main"],
        burst_shared_token="test-burst-token",
        session_secret="test-session-secret",
        google_client_id="test-client-id",
        google_client_secret="test-client-secret",
    )


@pytest.fixture
def client(db_session: Session, settings: Settings) -> Iterator[TestClient]:
    def override_get_session() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_session] = override_get_session
    app.dependency_overrides[get_settings] = lambda: settings
    # Secure cookies are only sent by the client over HTTPS; mirror production.
    with TestClient(app, base_url="https://testserver") as test_client:
        yield test_client
    app.dependency_overrides.clear()


class FakeOIDCProvider:
    """In-memory AuthProvider used by tests; never touches the network."""

    def __init__(self, identity: GoogleIdentity | None = None) -> None:
        self.identity = identity or GoogleIdentity(
            sub="google-default", email="alice@example.org", name="Alice"
        )
        self.last_state: str | None = None
        self.exchanged_codes: list[str] = []
        self.error: Exception | None = None

    def authorization_url(self, state: str) -> str:
        self.last_state = state
        return "https://accounts.google.com/o/oauth2/auth?" + urlencode(
            {"state": state, "client_id": "fake-client-id"}
        )

    def exchange_code(self, code: str) -> GoogleIdentity:
        self.exchanged_codes.append(code)
        if self.error is not None:
            raise self.error
        return self.identity


@pytest.fixture
def fake_oidc(client: TestClient) -> Iterator[FakeOIDCProvider]:
    provider = FakeOIDCProvider()
    previous = app.dependency_overrides.get(get_auth_provider)
    app.dependency_overrides[get_auth_provider] = lambda: provider
    try:
        yield provider
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_auth_provider, None)
        else:
            app.dependency_overrides[get_auth_provider] = previous


@dataclass
class LoginSession:
    user: User
    csrf_token: str

    @property
    def csrf_headers(self) -> dict[str, str]:
        return {"X-CSRF-Token": self.csrf_token}


@pytest.fixture
def login_as(
    client: TestClient,
    db_session: Session,
    settings: Settings,
) -> Callable[..., LoginSession]:
    def _login_as(
        role: str = "regular_member",
        *,
        email: str | None = None,
        status: str = "active",
        google_sub: str | None = None,
        display_name: str | None = None,
    ) -> LoginSession:
        role_value = Role(role).value
        email_value = (email or f"{role_value}@example.org").strip().lower()
        user = db_session.scalar(
            select(User).where(func.lower(User.email) == email_value)
        )
        if user is None:
            user = User(
                email=email_value,
                google_sub=google_sub,
                display_name=display_name or role_value.replace("_", " ").title(),
                role=role_value,
                status=status,
                approved_at=utcnow(),
            )
            db_session.add(user)
        else:
            user.role = role_value
            user.status = status
            if google_sub is not None:
                user.google_sub = google_sub
            if display_name is not None:
                user.display_name = display_name
        db_session.flush()

        csrf_token = secrets.token_urlsafe(24)
        token = create_session_token(user.id, csrf_token, settings=settings)
        client.cookies.set(
            SESSION_COOKIE_NAME, token, domain="testserver.local", path="/"
        )
        return LoginSession(user=user, csrf_token=csrf_token)

    return _login_as


__all__ = ["AuthProviderError", "LoginSession", "fake_oidc"]
