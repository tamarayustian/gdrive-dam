"""SQLAlchemy models for the Google Drive DAM schema.

The Alembic migration `app/alembic/versions/0001_initial.py` is the source of
truth for the physical schema; these models mirror it for queries.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Role(StrEnum):
    maintainer = "maintainer"
    leader = "leader"
    team_member = "team_member"
    regular_member = "regular_member"


class UserStatus(StrEnum):
    active = "active"
    disabled = "disabled"


class MediaType(StrEnum):
    photo = "photo"
    video = "video"


class DriveItemStatus(StrEnum):
    active = "active"
    indexing = "indexing"
    ready = "ready"
    failed = "failed"
    trashed = "trashed"
    deleted = "deleted"


class MediaArtifactKind(StrEnum):
    thumbnail = "thumbnail"
    poster = "poster"
    video_proxy = "video_proxy"
    sampled_frame = "sampled_frame"


class FaceClusterStatus(StrEnum):
    candidate = "candidate"
    ignored = "ignored"
    confirmed = "confirmed"


class EntityKind(StrEnum):
    person = "person"
    speaker = "speaker"
    ministry_group = "ministry_group"


class EntityStatus(StrEnum):
    active = "active"
    merged = "merged"


class ItemTagKind(StrEnum):
    event = "event"
    action = "action"
    moment = "moment"
    freeform = "freeform"
    person = "person"
    speaker = "speaker"
    ministry_group = "ministry_group"


class AudienceLinkStatus(StrEnum):
    active = "active"
    disabled = "disabled"


class ChangeScope(StrEnum):
    tags = "tags"
    master_mapping = "master_mapping"


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class Base(DeclarativeBase):
    pass


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )


def created_at_col() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )


def updated_at_col() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
        onupdate=utcnow,
    )


def jsonb_col(*, nullable: bool = True, default: object | None = None):
    if default is not None:
        return mapped_column(
            JSONB,
            nullable=nullable,
            default=default,
            server_default=text("'{}'::jsonb"),
        )
    return mapped_column(JSONB, nullable=nullable)


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("email", name="uq_users_email"),
        UniqueConstraint("google_sub", name="uq_users_google_sub"),
        CheckConstraint(
            "role IN ('maintainer', 'leader', 'team_member', 'regular_member')",
            name="ck_users_role",
        ),
        CheckConstraint("status IN ('active', 'disabled')", name="ck_users_status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    google_sub: Mapped[str | None] = mapped_column(String(255), nullable=True)
    display_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(
        String(32), nullable=False, default=Role.regular_member.value, server_default="regular_member"
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=UserStatus.active.value, server_default="active"
    )
    approved_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()


class DriveSyncState(Base):
    __tablename__ = "drive_sync_state"

    drive_id: Mapped[str] = mapped_column(String(255), primary_key=True)
    page_token: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_full_scan_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class MasterEntity(Base):
    __tablename__ = "master_entities"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('person', 'speaker', 'ministry_group')",
            name="ck_master_entities_kind",
        ),
        CheckConstraint("status IN ('active', 'merged')", name="ck_master_entities_status"),
        Index(
            "uq_master_entities_kind_lower_name_active",
            "kind",
            text("lower(name)"),
            unique=True,
            postgresql_where=text("status = 'active'"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=EntityStatus.active.value, server_default="active"
    )
    merged_into_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("master_entities.id", ondelete="SET NULL"), nullable=True
    )
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    updated_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()


class EntityAlias(Base):
    __tablename__ = "entity_aliases"
    __table_args__ = (
        UniqueConstraint("alias", name="uq_entity_aliases_alias"),
        Index("ix_entity_aliases_entity_id", "entity_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("master_entities.id", ondelete="CASCADE"), nullable=False
    )
    alias: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = created_at_col()


class DriveItem(Base):
    __tablename__ = "drive_items"
    __table_args__ = (
        UniqueConstraint("drive_file_id", name="uq_drive_items_drive_file_id"),
        CheckConstraint("media_type IN ('photo', 'video')", name="ck_drive_items_media_type"),
        CheckConstraint(
            "status IN ('active', 'indexing', 'ready', 'failed', 'trashed', 'deleted')",
            name="ck_drive_items_status",
        ),
        Index("ix_drive_items_drive_id_status", "drive_id", "status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    drive_file_id: Mapped[str] = mapped_column(String(255), nullable=False)
    drive_id: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(1024), nullable=False)
    mime: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    created_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    modified_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revision: Mapped[str | None] = mapped_column(String(255), nullable=True)
    md5: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parent_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    capture_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    capture_time_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=DriveItemStatus.active.value, server_default="active"
    )
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    visual_embedding: Mapped[list[float] | None] = mapped_column(Vector(512), nullable=True)
    model_versions_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)


class MediaArtifact(Base):
    __tablename__ = "media_artifacts"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('thumbnail', 'poster', 'video_proxy', 'sampled_frame')",
            name="ck_media_artifacts_kind",
        ),
        Index("ix_media_artifacts_item_id", "item_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("drive_items.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    frame_time_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)


class AutoAnnotation(Base):
    __tablename__ = "auto_annotations"
    __table_args__ = (Index("ix_auto_annotations_item_id", "item_id"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("drive_items.id", ondelete="CASCADE"), nullable=False
    )
    segment_start_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    segment_end_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(512), nullable=False)
    model: Mapped[str] = mapped_column(String(160), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)


class FaceObservation(Base):
    __tablename__ = "face_observations"
    __table_args__ = (Index("ix_face_observations_item_id", "item_id"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("drive_items.id", ondelete="CASCADE"), nullable=False
    )
    frame_time_s: Mapped[float | None] = mapped_column(Double, nullable=True)
    bbox_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    det_score: Mapped[float] = mapped_column(Double, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(512), nullable=False)
    model: Mapped[str] = mapped_column(String(160), nullable=False)


class FaceCluster(Base):
    __tablename__ = "face_clusters"
    __table_args__ = (
        CheckConstraint(
            "status IN ('candidate', 'ignored', 'confirmed')",
            name="ck_face_clusters_status",
        ),
        Index("ix_face_clusters_entity_id", "entity_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=FaceClusterStatus.candidate.value, server_default="candidate"
    )
    suggested_entity_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("master_entities.id", ondelete="SET NULL"), nullable=True
    )
    entity_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("master_entities.id", ondelete="SET NULL"), nullable=True
    )
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()


class FaceClusterMember(Base):
    __tablename__ = "face_cluster_members"
    __table_args__ = (
        UniqueConstraint(
            "observation_id", name="uq_face_cluster_members_observation_id"
        ),
        Index("ix_face_cluster_members_cluster_id", "cluster_id"),
    )

    cluster_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("face_clusters.id", ondelete="CASCADE"),
        primary_key=True,
    )
    observation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("face_observations.id", ondelete="CASCADE"),
        primary_key=True,
    )


class ItemTag(Base):
    __tablename__ = "item_tags"
    __table_args__ = (
        CheckConstraint(
            "kind IN ('event', 'action', 'moment', 'freeform', 'person', 'speaker', 'ministry_group')",
            name="ck_item_tags_kind",
        ),
        Index(
            "uq_item_tags_item_id_kind_label_entity_id",
            "item_id",
            "kind",
            "label",
            "entity_id",
            unique=True,
            postgresql_nulls_not_distinct=True,
        ),
        Index("ix_item_tags_item_id", "item_id"),
        Index("ix_item_tags_entity_id", "entity_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("drive_items.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    label: Mapped[str] = mapped_column(String(500), nullable=False)
    entity_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("master_entities.id", ondelete="SET NULL"), nullable=True
    )
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()


class AudienceLink(Base):
    __tablename__ = "audience_links"
    __table_args__ = (
        UniqueConstraint("public_token", name="uq_audience_links_public_token"),
        CheckConstraint("status IN ('active', 'disabled')", name="ck_audience_links_status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    public_token: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=AudienceLinkStatus.active.value, server_default="active"
    )
    download_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    created_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = created_at_col()
    updated_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[datetime] = updated_at_col()
    last_change_note: Mapped[str | None] = mapped_column(Text, nullable=True)


class AudienceLinkItem(Base):
    __tablename__ = "audience_link_items"
    __table_args__ = (
        Index("ix_audience_link_items_link_id", "link_id"),
        Index("ix_audience_link_items_item_id", "item_id"),
    )

    link_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("audience_links.id", ondelete="CASCADE"),
        primary_key=True,
    )
    item_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("drive_items.id", ondelete="CASCADE"),
        primary_key=True,
    )
    added_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    added_at: Mapped[datetime] = created_at_col()


class ChangeEvent(Base):
    __tablename__ = "change_events"
    __table_args__ = (
        CheckConstraint("scope IN ('tags', 'master_mapping')", name="ck_change_events_scope"),
        Index("ix_change_events_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    actor_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    scope: Mapped[str] = mapped_column(String(32), nullable=False)
    scope_json: Mapped[dict] = jsonb_col(nullable=False, default=dict)
    before_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    after_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    undo_of_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("change_events.id", ondelete="SET NULL"), nullable=True
    )
    undone_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("change_events.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = created_at_col()


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        UniqueConstraint("dedupe_key", name="uq_jobs_dedupe_key"),
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_jobs_status",
        ),
        Index("ix_jobs_status_available_at", "status", "available_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict] = jsonb_col(nullable=False, default=dict)
    dedupe_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=JobStatus.queued.value, server_default="queued"
    )
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=50, server_default="50")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3, server_default="3")
    available_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
    )
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    locked_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = created_at_col()
    updated_at: Mapped[datetime] = updated_at_col()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(255), primary_key=True)
    value_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    updated_by_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[datetime] = updated_at_col()
