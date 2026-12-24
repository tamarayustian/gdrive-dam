"""Model, migration, settings and health-check tests for Task 1."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import (
    AppSetting,
    AudienceLink,
    AudienceLinkItem,
    AutoAnnotation,
    ChangeEvent,
    DriveItem,
    DriveSyncState,
    EntityAlias,
    FaceCluster,
    FaceClusterMember,
    FaceObservation,
    ItemTag,
    Job,
    MasterEntity,
    MediaArtifact,
    User,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALL_TABLES = {
    "users",
    "drive_sync_state",
    "drive_items",
    "media_artifacts",
    "auto_annotations",
    "face_observations",
    "face_clusters",
    "face_cluster_members",
    "master_entities",
    "entity_aliases",
    "item_tags",
    "audience_links",
    "audience_link_items",
    "change_events",
    "jobs",
    "app_settings",
}


def make_user(db_session: Session, email: str = "alice@example.org", **kwargs) -> User:
    user = User(email=email, **kwargs)
    db_session.add(user)
    db_session.flush()
    return user


def make_item(
    db_session: Session,
    drive_file_id: str = "file-1",
    *,
    drive_id: str = "drive-main",
    media_type: str = "photo",
    **kwargs,
) -> DriveItem:
    item = DriveItem(
        drive_file_id=drive_file_id,
        drive_id=drive_id,
        name=kwargs.pop("name", f"{drive_file_id}.jpg"),
        mime=kwargs.pop("mime", "image/jpeg"),
        media_type=media_type,
        **kwargs,
    )
    db_session.add(item)
    db_session.flush()
    return item


def test_initial_schema_tables(db_session: Session) -> None:
    tables = set(inspect(db_session.get_bind()).get_table_names())
    assert ALL_TABLES.issubset(tables)
    assert "alembic_version" in tables


def test_pgvector_extension_and_vector_columns(db_session: Session) -> None:
    ext = db_session.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).scalar_one()
    assert ext

    inspector = inspect(db_session.get_bind())
    for table, column in (
        ("drive_items", "visual_embedding"),
        ("auto_annotations", "embedding"),
        ("face_observations", "embedding"),
    ):
        cols = {c["name"]: c for c in inspector.get_columns(table)}
        assert column in cols
        col_type = cols[column]["type"]
        assert isinstance(col_type, Vector)
        assert col_type.dim == 512

    dims = db_session.execute(
        text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'drive_items'::regclass AND attname = 'visual_embedding'"
        )
    ).scalar_one()
    assert dims == "vector(512)"


def test_drive_item_unique_and_user_defaults(db_session: Session) -> None:
    user = make_user(db_session, email="first@example.org")
    assert user.role == "regular_member"
    assert user.status == "active"
    assert user.google_sub is None
    assert user.approved_at is None
    assert user.id is not None
    assert user.created_at is not None
    assert user.updated_at is not None

    with pytest.raises(IntegrityError):
        make_user(db_session, email="first@example.org")
    db_session.rollback()

    make_item(db_session, "drive-file-1")
    assert db_session.scalar(select(DriveItem).where(DriveItem.drive_file_id == "drive-file-1"))
    with pytest.raises(IntegrityError):
        make_item(db_session, "drive-file-1")
    db_session.rollback()


def test_drive_item_status_and_media_type_constraints(db_session: Session) -> None:
    with pytest.raises(IntegrityError):
        make_item(db_session, "bad-type", media_type="document")
    db_session.rollback()

    with pytest.raises(IntegrityError):
        make_item(db_session, "bad-status", status="unknown")
    db_session.rollback()


def test_vector_roundtrip_and_similarity_query(db_session: Session) -> None:
    user = make_user(db_session)
    emb = [0.1] * 512
    item = make_item(
        db_session,
        "vector-file",
        status="ready",
        visual_embedding=emb,
        model_versions_json={"embedding": "v1"},
    )
    ann = AutoAnnotation(
        item_id=item.id,
        description="old people holding hands",
        embedding=[0.05] * 512,
        model="fake-embedding",
        prompt_version="v1",
    )
    obs = FaceObservation(
        item_id=item.id,
        bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
        det_score=0.99,
        embedding=[0.2] * 512,
        model="fake-face",
    )
    artifact = MediaArtifact(
        item_id=item.id,
        kind="thumbnail",
        path=f"{item.id}/thumbnail.jpg",
        width=480,
        height=320,
    )
    db_session.add_all([ann, obs, artifact])
    db_session.flush()

    db_session.expire_all()
    loaded = db_session.get(DriveItem, item.id)
    assert loaded is not None
    assert len(loaded.visual_embedding) == 512
    assert list(loaded.visual_embedding) == pytest.approx(emb, abs=1e-5)
    assert loaded.model_versions_json == {"embedding": "v1"}

    loaded_ann = db_session.get(AutoAnnotation, ann.id)
    assert len(loaded_ann.embedding) == 512

    nearest = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.visual_embedding.is_not(None))
        .order_by(DriveItem.visual_embedding.cosine_distance([0.1] * 512))
    )
    assert nearest is not None and nearest.id == item.id

    # delete cascades to derived rows
    ann_id, obs_id, artifact_id = ann.id, obs.id, artifact.id
    db_session.delete(loaded)
    db_session.flush()
    db_session.expire_all()
    assert db_session.get(AutoAnnotation, ann_id) is None
    assert db_session.get(FaceObservation, obs_id) is None
    assert db_session.get(MediaArtifact, artifact_id) is None


def test_master_entities_aliases_and_item_tag_uniqueness(db_session: Session) -> None:
    user = make_user(db_session, email="tagger@example.org")
    item = make_item(db_session, "tag-file")
    person = MasterEntity(kind="person", name="Alice", created_by_id=user.id)
    db_session.add(person)
    db_session.flush()
    assert person.status == "active"
    assert person.merged_into_id is None

    other = MasterEntity(kind="person", name="Alice")
    db_session.add(other)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    user = make_user(db_session, email="tagger2@example.org")
    item = make_item(db_session, "tag-file-2")
    person = MasterEntity(kind="person", name="Alice")
    db_session.add(person)
    db_session.flush()

    with pytest.raises(IntegrityError):
        db_session.add(MasterEntity(kind="event", name="Sunday Celebration"))
        db_session.flush()
    db_session.rollback()

    # recreate after rollback
    user = make_user(db_session, email="tagger3@example.org")
    item = make_item(db_session, "tag-file-3")
    person = MasterEntity(kind="person", name="Alice")
    db_session.add(person)
    db_session.flush()
    aliases = EntityAlias(entity_id=person.id, alias="Alicia")
    db_session.add(aliases)
    db_session.flush()
    with pytest.raises(IntegrityError):
        db_session.add(EntityAlias(entity_id=person.id, alias="Alicia"))
        db_session.flush()
    db_session.rollback()

    user = make_user(db_session, email="tagger4@example.org")
    item = make_item(db_session, "tag-file-4")
    person = MasterEntity(kind="person", name="Alice")
    db_session.add(person)
    db_session.flush()

    tag = ItemTag(item_id=item.id, kind="event", label="Sunday Celebration", created_by_id=user.id)
    db_session.add(tag)
    db_session.flush()
    assert tag.entity_id is None
    assert tag.created_at is not None

    # duplicate label tag with NULL entity_id must also be rejected
    with pytest.raises(IntegrityError):
        db_session.add(
            ItemTag(item_id=item.id, kind="event", label="Sunday Celebration")
        )
        db_session.flush()
    db_session.rollback()

    user = make_user(db_session, email="tagger5@example.org")
    item = make_item(db_session, "tag-file-5")
    person = MasterEntity(kind="person", name="Alice")
    db_session.add(person)
    db_session.flush()
    db_session.add(
        ItemTag(
            item_id=item.id,
            kind="person",
            label="Alice",
            entity_id=person.id,
            created_by_id=user.id,
        )
    )
    db_session.flush()
    with pytest.raises(IntegrityError):
        db_session.add(
            ItemTag(
                item_id=item.id,
                kind="person",
                label="Alice",
                entity_id=person.id,
                created_by_id=user.id,
            )
        )
        db_session.flush()
    db_session.rollback()
    item = make_item(db_session, "tag-file-6")
    with pytest.raises(IntegrityError):
        db_session.add(ItemTag(item_id=item.id, kind="bogus_kind", label="x"))
        db_session.flush()
    db_session.rollback()


def test_face_clusters_and_members(db_session: Session) -> None:
    user = make_user(db_session)
    item = make_item(db_session, "face-file")
    person = MasterEntity(kind="person", name="Bob")
    db_session.add(person)
    db_session.flush()
    obs = FaceObservation(
        item_id=item.id,
        bbox_json={"x": 0, "y": 0, "w": 1, "h": 1},
        det_score=0.9,
        embedding=[0.0] * 512,
        model="fake-face",
    )
    db_session.add(obs)
    db_session.flush()
    cluster = FaceCluster(status="candidate", created_by_id=user.id)
    cluster2 = FaceCluster(status="confirmed", entity_id=person.id)
    db_session.add_all([cluster, cluster2])
    db_session.flush()
    assert cluster.status == "candidate"
    assert cluster.suggested_entity_id is None
    assert cluster2.entity_id == person.id

    db_session.add(FaceClusterMember(cluster_id=cluster.id, observation_id=obs.id))
    db_session.flush()
    with pytest.raises(IntegrityError):
        db_session.add(FaceClusterMember(cluster_id=cluster2.id, observation_id=obs.id))
        db_session.flush()
    db_session.rollback()

    cluster = FaceCluster(status="bogus")
    with pytest.raises(IntegrityError):
        db_session.add(cluster)
        db_session.flush()
    db_session.rollback()


def test_keys_defaults_constraints_and_snapshots(db_session: Session) -> None:
    user = make_user(db_session)
    item = make_item(db_session, "share-file")
    link = AudienceLink(public_token="tok-abc123", title="Guest Album", created_by_id=user.id)
    db_session.add(link)
    db_session.flush()
    assert link.status == "active"
    assert link.download_enabled is True
    assert link.created_at is not None
    assert link.updated_at is not None
    assert link.last_change_note is None

    with pytest.raises(IntegrityError):
        db_session.add(AudienceLink(public_token="tok-abc123", title="Duplicate"))
        db_session.flush()
    db_session.rollback()

    user = make_user(db_session, email="second@example.org")
    item = make_item(db_session, "share-file-2")
    link = AudienceLink(
        public_token="tok-def456",
        title="Guests",
        status="disabled",
        download_enabled=False,
        created_by_id=user.id,
    )
    db_session.add(link)
    db_session.flush()
    db_session.add(
        AudienceLinkItem(link_id=link.id, item_id=item.id, added_by_id=user.id)
    )
    db_session.flush()
    row = db_session.scalar(
        select(AudienceLinkItem).where(AudienceLinkItem.link_id == link.id)
    )
    assert row is not None and row.added_at is not None
    db_session.expunge_all()
    with pytest.raises(IntegrityError):
        db_session.add(AudienceLinkItem(link_id=link.id, item_id=item.id))
        db_session.flush()
    db_session.rollback()

    user = make_user(db_session, email="third@example.org")
    scope = {
        "scope": "tags",
        "action": "bulk_apply",
        "payload": {"item_ids": []},
    }
    ev = ChangeEvent(
        actor_id=user.id,
        action_type="bulk_apply",
        scope="tags",
        scope_json=scope,
        before_json={"labels": []},
        after_json={"labels": ["baptism"]},
    )
    db_session.add(ev)
    db_session.flush()
    assert ev.undo_of_id is None and ev.undone_by_id is None
    assert ev.created_at is not None
    comp = ChangeEvent(
        actor_id=user.id,
        action_type="undo",
        scope="tags",
        scope_json={"scope": "tags", "action": "undo"},
        before_json={},
        after_json={},
        undo_of_id=ev.id,
    )
    db_session.add(comp)
    db_session.flush()
    ev.undone_by_id = comp.id
    db_session.flush()
    assert ev.undone_by_id == comp.id

    with pytest.raises(IntegrityError):
        db_session.add(
            ChangeEvent(
                actor_id=user.id,
                action_type="link_edit",
                scope="links",
                scope_json={},
            )
        )
        db_session.flush()
    db_session.rollback()

    job = Job(type="index_media", payload_json={"file_id": "f1"}, dedupe_key="index_media:f1:1")
    db_session.add(job)
    db_session.flush()
    assert job.status == "queued"
    assert job.priority == 50
    assert job.attempts == 0
    assert job.max_attempts == 3
    assert job.available_at is not None
    assert job.locked_at is None and job.locked_by is None
    assert job.result_json is None and job.finished_at is None
    assert job.created_at is not None and job.updated_at is not None

    with pytest.raises(IntegrityError):
        db_session.add(
            Job(type="index_media", payload_json={}, dedupe_key="index_media:f1:1")
        )
        db_session.flush()
    db_session.rollback()

    # dedupe_key is nullable; multiple NULL keys are allowed
    db_session.add_all(
        [Job(type="index_media", payload_json={}), Job(type="index_media", payload_json={})]
    )
    db_session.flush()
    db_session.rollback()

    setting = AppSetting(key="model_versions", value_json={"embedding": "v1"})
    db_session.add(setting)
    db_session.flush()
    assert setting.updated_at is not None
    db_session.expunge_all()
    with pytest.raises(IntegrityError):
        db_session.add(AppSetting(key="model_versions", value_json={}))
        db_session.flush()
    db_session.rollback()

    db_session.add(DriveSyncState(drive_id="drive-main", page_token="p1"))
    db_session.flush()
    state = db_session.get(DriveSyncState, "drive-main")
    assert state is not None and state.page_token == "p1"


def test_required_indexes_exist(db_session: Session) -> None:
    inspector = inspect(db_session.get_bind())

    def indexed_columns(table: str) -> set[tuple[str, ...]]:
        return {
            tuple(index["column_names"])
            for index in inspector.get_indexes(table)
            if index.get("column_names")
        }

    assert ("drive_id", "status") in indexed_columns("drive_items")
    assert ("item_id",) in indexed_columns("item_tags")
    assert ("link_id",) in indexed_columns("audience_link_items")
    assert ("status", "available_at") in indexed_columns("jobs")


def test_alembic_upgrade_from_empty_database_and_downgrade() -> None:
    base_url = make_url(
        os.environ.get(
            "TEST_DATABASE_URL",
            "postgresql+psycopg://postgres:postgres@localhost:55432/google_drive_dam_test",
        )
    )
    db_name = f"gdd_migration_test_{uuid.uuid4().hex[:12]}"
    admin_url = base_url.set(database="postgres")
    temp_url = base_url.set(database=db_name)
    admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{db_name}"'))
    temp = create_engine(temp_url)
    try:
        env = dict(os.environ)
        env["DATABASE_URL"] = temp_url.render_as_string(hide_password=False)
        env.pop("TEST_DATABASE_URL", None)

        upgrade = subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert upgrade.returncode == 0, upgrade.stderr + upgrade.stdout

        tables = set(inspect(temp).get_table_names())
        assert ALL_TABLES.issubset(tables)
        with temp.connect() as conn:
            assert conn.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one() == 1
            assert conn.execute(
                text(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                    "WHERE attrelid = 'auto_annotations'::regclass AND attname = 'embedding'"
                )
            ).scalar_one() == "vector(512)"

        downgrade = subprocess.run(
            [sys.executable, "-m", "alembic", "downgrade", "base"],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert downgrade.returncode == 0, downgrade.stderr + downgrade.stdout
        remaining = set(inspect(temp).get_table_names())
        assert remaining.isdisjoint(ALL_TABLES)
    finally:
        temp.dispose()
        with admin.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :name AND pid <> pg_backend_pid()"
                ),
                {"name": db_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{db_name}"'))
        admin.dispose()


def test_settings_defaults_and_env_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.embedding_dim == 512
    assert defaults.face_embedding_dim == 512
    assert defaults.thumbnail_max_px == 480
    assert defaults.proxy_max_height == 720
    assert defaults.drive_ids == []
    assert isinstance(defaults.derived_root, Path)
    assert defaults.google_service_account_file is None
    assert defaults.face_cluster_similarity_threshold == 0.6
    assert defaults.face_cluster_min_score == 0.6
    assert defaults.face_cluster_min_bbox_fraction == 0.02
    assert defaults.drive_folder_ids == []
    for attr in (
        "database_url",
        "derived_root",
        "google_client_id",
        "google_client_secret",
        "google_redirect_uri",
        "burst_shared_token",
        "session_secret",
    ):
        assert hasattr(defaults, attr)
    assert any(name.startswith("model_") for name in Settings.model_fields)

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:55432/custom")
    monkeypatch.setenv("DERIVED_ROOT", str(tmp_path / "derived-env"))
    monkeypatch.setenv("DRIVE_IDS", "drive-1,drive-2")
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_FILE", str(tmp_path / "sa.json"))
    monkeypatch.setenv("EMBEDDING_DIM", "512")
    monkeypatch.setenv("THUMBNAIL_MAX_PX", "320")
    monkeypatch.setenv("SESSION_SECRET", "env-secret")
    monkeypatch.setenv("BURST_SHARED_TOKEN", "env-burst")
    try:
        get_settings.cache_clear()
        loaded = get_settings()
        assert loaded.database_url.endswith("/custom")
        assert loaded.derived_root == tmp_path / "derived-env"
        assert loaded.drive_ids == ["drive-1", "drive-2"]
        assert loaded.google_service_account_file == tmp_path / "sa.json"
        assert loaded.embedding_dim == 512
        assert loaded.thumbnail_max_px == 320
        assert loaded.session_secret == "env-secret"
        assert loaded.burst_shared_token == "env-burst"
    finally:
        get_settings.cache_clear()


def test_settings_drive_folder_ids_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.drive_folder_ids == []

    comma = Settings(
        _env_file=None,
        drive_folder_ids=" folder-a, folder-b ,folder-a ",
    )
    assert comma.drive_folder_ids == ["folder-a", "folder-b"]

    json_parsed = Settings(
        _env_file=None,
        drive_folder_ids='["folder-x", "folder-y", "folder-x"]',
    )
    assert json_parsed.drive_folder_ids == ["folder-x", "folder-y"]

    monkeypatch.setenv("DRIVE_FOLDER_IDS", "folder-env-1,folder-env-2")
    try:
        get_settings.cache_clear()
        loaded = get_settings()
        assert loaded.drive_folder_ids == ["folder-env-1", "folder-env-2"]
    finally:
        get_settings.cache_clear()

    monkeypatch.setenv("DRIVE_FOLDER_IDS", "   ")
    try:
        get_settings.cache_clear()
        loaded = get_settings()
        assert loaded.drive_folder_ids == []
    finally:
        get_settings.cache_clear()


def test_settings_face_cluster_ranges_and_empty_env_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for kwargs in (
        {"face_cluster_similarity_threshold": 0.0},
        {"face_cluster_similarity_threshold": 1.01},
        {"face_cluster_similarity_threshold": float("nan")},
        {"face_cluster_min_score": -0.01},
        {"face_cluster_min_score": 1.01},
        {"face_cluster_min_score": float("inf")},
        {"face_cluster_min_bbox_fraction": -0.01},
        {"face_cluster_min_bbox_fraction": 1.01},
        {"face_cluster_min_bbox_fraction": float("nan")},
    ):
        with pytest.raises(ValueError):
            Settings(_env_file=None, **kwargs)

    parsed = Settings(
        _env_file=None,
        face_cluster_similarity_threshold=0.72,
        face_cluster_min_score=0.55,
        face_cluster_min_bbox_fraction=0.05,
    )
    assert parsed.face_cluster_similarity_threshold == 0.72
    assert parsed.face_cluster_min_score == 0.55
    assert parsed.face_cluster_min_bbox_fraction == 0.05

    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_FILE", "")
    monkeypatch.setenv("BURST_SCRATCH_ROOT", "   ")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "")
    try:
        get_settings.cache_clear()
        loaded = get_settings()
        assert loaded.google_service_account_file is None
        assert loaded.burst_scratch_root is None
        assert (
            loaded.google_redirect_uri
            == "http://localhost:8000/auth/google/callback"
        )
    finally:
        get_settings.cache_clear()


def test_healthz(client) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}
