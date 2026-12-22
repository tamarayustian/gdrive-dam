"""Initial schema for Google Drive DAM.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-22
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _uuid_pk() -> sa.Column:
    return sa.Column(
        "id",
        postgresql.UUID(as_uuid=True),
        primary_key=True,
        server_default=sa.text("gen_random_uuid()"),
        nullable=False,
    )


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at",
        sa.DateTime(timezone=True),
        server_default=sa.text("now()"),
        nullable=False,
    )


def _updated_at() -> sa.Column:
    return sa.Column(
        "updated_at",
        sa.DateTime(timezone=True),
        server_default=sa.text("now()"),
        nullable=False,
    )


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "users",
        _uuid_pk(),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("google_sub", sa.String(255), nullable=True),
        sa.Column("display_name", sa.String(255), nullable=True),
        sa.Column("role", sa.String(32), server_default=sa.text("'regular_member'"), nullable=False),
        sa.Column("status", sa.String(16), server_default=sa.text("'active'"), nullable=False),
        sa.Column("approved_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        _created_at(),
        _updated_at(),
        sa.UniqueConstraint("email", name="uq_users_email"),
        sa.UniqueConstraint("google_sub", name="uq_users_google_sub"),
        sa.CheckConstraint(
            "role IN ('maintainer', 'leader', 'team_member', 'regular_member')",
            name="ck_users_role",
        ),
        sa.CheckConstraint("status IN ('active', 'disabled')", name="ck_users_status"),
        sa.ForeignKeyConstraint(
            ["approved_by_id"], ["users.id"], name="fk_users_approved_by_id_users", ondelete="SET NULL"
        ),
    )

    op.create_table(
        "drive_sync_state",
        sa.Column("drive_id", sa.String(255), primary_key=True),
        sa.Column("page_token", sa.String(1024), nullable=True),
        sa.Column("last_sync_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_full_scan_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "master_entities",
        _uuid_pk(),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("status", sa.String(16), server_default=sa.text("'active'"), nullable=False),
        sa.Column("merged_into_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("updated_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _created_at(),
        _updated_at(),
        sa.CheckConstraint(
            "kind IN ('person', 'speaker', 'ministry_group')",
            name="ck_master_entities_kind",
        ),
        sa.CheckConstraint("status IN ('active', 'merged')", name="ck_master_entities_status"),
        sa.ForeignKeyConstraint(
            ["merged_into_id"],
            ["master_entities.id"],
            name="fk_master_entities_merged_into_id",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["created_by_id"], ["users.id"], name="fk_master_entities_created_by_id", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["updated_by_id"], ["users.id"], name="fk_master_entities_updated_by_id", ondelete="SET NULL"
        ),
    )
    op.create_index(
        "uq_master_entities_kind_lower_name_active",
        "master_entities",
        ["kind", sa.text("lower(name)")],
        unique=True,
        postgresql_where=sa.text("status = 'active'"),
    )

    op.create_table(
        "entity_aliases",
        _uuid_pk(),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("alias", sa.String(255), nullable=False),
        _created_at(),
        sa.UniqueConstraint("alias", name="uq_entity_aliases_alias"),
        sa.ForeignKeyConstraint(
            ["entity_id"], ["master_entities.id"], name="fk_entity_aliases_entity_id", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_entity_aliases_entity_id", "entity_aliases", ["entity_id"])

    op.create_table(
        "drive_items",
        _uuid_pk(),
        sa.Column("drive_file_id", sa.String(255), nullable=False),
        sa.Column("drive_id", sa.String(255), nullable=False),
        sa.Column("name", sa.String(1024), nullable=False),
        sa.Column("mime", sa.String(255), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("created_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("modified_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revision", sa.String(255), nullable=True),
        sa.Column("md5", sa.String(64), nullable=True),
        sa.Column("parent_path", sa.Text(), nullable=True),
        sa.Column("capture_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("capture_time_source", sa.String(64), nullable=True),
        sa.Column("media_type", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), server_default=sa.text("'active'"), nullable=False),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("visual_embedding", Vector(512), nullable=True),
        sa.Column("model_versions_json", postgresql.JSONB(), nullable=True),
        sa.UniqueConstraint("drive_file_id", name="uq_drive_items_drive_file_id"),
        sa.CheckConstraint("media_type IN ('photo', 'video')", name="ck_drive_items_media_type"),
        sa.CheckConstraint(
            "status IN ('active', 'indexing', 'ready', 'failed', 'trashed', 'deleted')",
            name="ck_drive_items_status",
        ),
    )
    op.create_index("ix_drive_items_drive_id_status", "drive_items", ["drive_id", "status"])

    op.create_table(
        "media_artifacts",
        _uuid_pk(),
        sa.Column("item_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("duration_s", sa.Double(), nullable=True),
        sa.Column("frame_time_s", sa.Double(), nullable=True),
        sa.Column("model_version", sa.String(128), nullable=True),
        sa.CheckConstraint(
            "kind IN ('thumbnail', 'poster', 'video_proxy', 'sampled_frame')",
            name="ck_media_artifacts_kind",
        ),
        sa.ForeignKeyConstraint(
            ["item_id"], ["drive_items.id"], name="fk_media_artifacts_item_id", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_media_artifacts_item_id", "media_artifacts", ["item_id"])

    op.create_table(
        "auto_annotations",
        _uuid_pk(),
        sa.Column("item_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("segment_start_s", sa.Double(), nullable=True),
        sa.Column("segment_end_s", sa.Double(), nullable=True),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(512), nullable=False),
        sa.Column("model", sa.String(160), nullable=False),
        sa.Column("prompt_version", sa.String(64), nullable=False),
        sa.ForeignKeyConstraint(
            ["item_id"], ["drive_items.id"], name="fk_auto_annotations_item_id", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_auto_annotations_item_id", "auto_annotations", ["item_id"])

    op.create_table(
        "face_observations",
        _uuid_pk(),
        sa.Column("item_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("frame_time_s", sa.Double(), nullable=True),
        sa.Column("bbox_json", postgresql.JSONB(), nullable=False),
        sa.Column("det_score", sa.Double(), nullable=False),
        sa.Column("embedding", Vector(512), nullable=False),
        sa.Column("model", sa.String(160), nullable=False),
        sa.ForeignKeyConstraint(
            ["item_id"], ["drive_items.id"], name="fk_face_observations_item_id", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_face_observations_item_id", "face_observations", ["item_id"])

    op.create_table(
        "face_clusters",
        _uuid_pk(),
        sa.Column("status", sa.String(16), server_default=sa.text("'candidate'"), nullable=False),
        sa.Column("suggested_entity_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _created_at(),
        _updated_at(),
        sa.CheckConstraint(
            "status IN ('candidate', 'ignored', 'confirmed')",
            name="ck_face_clusters_status",
        ),
        sa.ForeignKeyConstraint(
            ["suggested_entity_id"],
            ["master_entities.id"],
            name="fk_face_clusters_suggested_entity_id",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            ["master_entities.id"],
            name="fk_face_clusters_entity_id",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["created_by_id"], ["users.id"], name="fk_face_clusters_created_by_id", ondelete="SET NULL"
        ),
    )
    op.create_index("ix_face_clusters_entity_id", "face_clusters", ["entity_id"])

    op.create_table(
        "face_cluster_members",
        sa.Column("cluster_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("observation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.PrimaryKeyConstraint("cluster_id", "observation_id", name="pk_face_cluster_members"),
        sa.UniqueConstraint(
            "observation_id", name="uq_face_cluster_members_observation_id"
        ),
        sa.ForeignKeyConstraint(
            ["cluster_id"],
            ["face_clusters.id"],
            name="fk_face_cluster_members_cluster_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["observation_id"],
            ["face_observations.id"],
            name="fk_face_cluster_members_observation_id",
            ondelete="CASCADE",
        ),
    )
    op.create_index(
        "ix_face_cluster_members_cluster_id", "face_cluster_members", ["cluster_id"]
    )

    op.create_table(
        "item_tags",
        _uuid_pk(),
        sa.Column("item_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("label", sa.String(500), nullable=False),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("created_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _created_at(),
        _updated_at(),
        sa.CheckConstraint(
            "kind IN ('event', 'action', 'moment', 'freeform', 'person', 'speaker', 'ministry_group')",
            name="ck_item_tags_kind",
        ),
        sa.ForeignKeyConstraint(
            ["item_id"], ["drive_items.id"], name="fk_item_tags_item_id", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["entity_id"], ["master_entities.id"], name="fk_item_tags_entity_id", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["created_by_id"], ["users.id"], name="fk_item_tags_created_by_id", ondelete="SET NULL"
        ),
    )
    op.create_index(
        "uq_item_tags_item_id_kind_label_entity_id",
        "item_tags",
        ["item_id", "kind", "label", "entity_id"],
        unique=True,
        postgresql_nulls_not_distinct=True,
    )
    op.create_index("ix_item_tags_item_id", "item_tags", ["item_id"])
    op.create_index("ix_item_tags_entity_id", "item_tags", ["entity_id"])

    op.create_table(
        "audience_links",
        _uuid_pk(),
        sa.Column("public_token", sa.String(255), nullable=False),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("status", sa.String(16), server_default=sa.text("'active'"), nullable=False),
        sa.Column(
            "download_enabled", sa.Boolean(), server_default=sa.text("true"), nullable=False
        ),
        sa.Column("created_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _created_at(),
        sa.Column("updated_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _updated_at(),
        sa.Column("last_change_note", sa.Text(), nullable=True),
        sa.UniqueConstraint("public_token", name="uq_audience_links_public_token"),
        sa.CheckConstraint("status IN ('active', 'disabled')", name="ck_audience_links_status"),
        sa.ForeignKeyConstraint(
            ["created_by_id"], ["users.id"], name="fk_audience_links_created_by_id", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["updated_by_id"], ["users.id"], name="fk_audience_links_updated_by_id", ondelete="SET NULL"
        ),
    )

    op.create_table(
        "audience_link_items",
        sa.Column("link_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("item_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("added_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("added_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("link_id", "item_id", name="pk_audience_link_items"),
        sa.ForeignKeyConstraint(
            ["link_id"],
            ["audience_links.id"],
            name="fk_audience_link_items_link_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["item_id"],
            ["drive_items.id"],
            name="fk_audience_link_items_item_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["added_by_id"], ["users.id"], name="fk_audience_link_items_added_by_id", ondelete="SET NULL"
        ),
    )
    op.create_index("ix_audience_link_items_link_id", "audience_link_items", ["link_id"])
    op.create_index("ix_audience_link_items_item_id", "audience_link_items", ["item_id"])

    op.create_table(
        "change_events",
        _uuid_pk(),
        sa.Column("actor_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("action_type", sa.String(64), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column(
            "scope_json",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("before_json", postgresql.JSONB(), nullable=True),
        sa.Column("after_json", postgresql.JSONB(), nullable=True),
        sa.Column("undo_of_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("undone_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _created_at(),
        sa.CheckConstraint("scope IN ('tags', 'master_mapping')", name="ck_change_events_scope"),
        sa.ForeignKeyConstraint(["actor_id"], ["users.id"], name="fk_change_events_actor_id"),
        sa.ForeignKeyConstraint(
            ["undo_of_id"], ["change_events.id"], name="fk_change_events_undo_of_id", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["undone_by_id"],
            ["change_events.id"],
            name="fk_change_events_undone_by_id",
            ondelete="SET NULL",
        ),
    )
    op.create_index("ix_change_events_created_at", "change_events", ["created_at"])

    op.create_table(
        "jobs",
        _uuid_pk(),
        sa.Column("type", sa.String(64), nullable=False),
        sa.Column(
            "payload_json",
            postgresql.JSONB(),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("dedupe_key", sa.String(255), nullable=True),
        sa.Column("status", sa.String(16), server_default=sa.text("'queued'"), nullable=False),
        sa.Column("priority", sa.Integer(), server_default=sa.text("50"), nullable=False),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default=sa.text("3"), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("locked_by", sa.String(255), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("result_json", postgresql.JSONB(), nullable=True),
        _created_at(),
        _updated_at(),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("dedupe_key", name="uq_jobs_dedupe_key"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_jobs_status",
        ),
    )
    op.create_index("ix_jobs_status_available_at", "jobs", ["status", "available_at"])

    op.create_table(
        "app_settings",
        sa.Column("key", sa.String(255), primary_key=True),
        sa.Column("value_json", postgresql.JSONB(), nullable=False),
        sa.Column("updated_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        _updated_at(),
        sa.ForeignKeyConstraint(
            ["updated_by_id"], ["users.id"], name="fk_app_settings_updated_by_id", ondelete="SET NULL"
        ),
    )


def downgrade() -> None:
    op.drop_table("app_settings")
    op.drop_table("jobs")
    op.drop_table("change_events")
    op.drop_table("audience_link_items")
    op.drop_table("audience_links")
    op.drop_table("item_tags")
    op.drop_table("face_cluster_members")
    op.drop_table("face_clusters")
    op.drop_table("face_observations")
    op.drop_table("auto_annotations")
    op.drop_table("media_artifacts")
    op.drop_table("drive_items")
    op.drop_table("entity_aliases")
    op.drop_table("master_entities")
    op.drop_table("drive_sync_state")
    op.drop_table("users")
