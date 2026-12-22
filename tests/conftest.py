"""Shared pytest fixtures for the backend test suite."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import get_session
from app.main import app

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
def client(db_session: Session) -> Iterator[TestClient]:
    def override_get_session() -> Iterator[Session]:
        yield db_session

    app.dependency_overrides[get_session] = override_get_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
