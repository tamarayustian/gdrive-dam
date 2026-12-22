"""Safe cleanup of orphan derived artifact files.

Derived artifact generations live under
``<derived_root>/<item_id>/<generation>/<kind>/<file>`` (or the legacy layout
``<derived_root>/<item_id>/<kind>/<file>``) and are only meaningful while a
``media_artifacts`` row references them. When an item is deleted/trashed or a
stale generation is left behind, this sweep removes only unreferenced files
inside the resolved derived root.

Safety rules:

- only canonical UUID item directories discovered via
  :meth:`ArtifactStore.list_item_ids` (or validated caller-supplied item ids)
  are touched; path traversal and symlink/escape attempts are rejected/ignored;
- a generation referenced by any committed ``media_artifacts`` row is kept;
- each unreferenced generation is deleted only while holding the same
  PostgreSQL advisory lock used by pipeline/burst jobs; if a job holds the
  lock (or uploads/new generation is in flight) the generation is skipped;
- burst generations for currently running ``index_media`` jobs are protected
  even before completion commits their ``media_artifacts`` rows;
- legacy files are deleted only when no ``media_artifacts`` row for the item
  uses the legacy (non-generation) layout;
- the operation is idempotent and never touches originals (which are never
  stored in the artifact store) or non-artifact directories.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import Job, JobStatus, MediaArtifact
from app.worker.artifacts import ArtifactStore
from app.worker.pipeline import (
    _advisory_key,
    _path_generation,
    _release_advisory_conn,
    _try_generation_lock,
)

logger = logging.getLogger(__name__)

INDEX_JOB_TYPE = "index_media"
BURST_GENERATION_PREFIX = "burst-"


@dataclass(frozen=True)
class ArtifactCleanupStats:
    items_scanned: int = 0
    generations_removed: int = 0
    generations_kept_referenced: int = 0
    generations_skipped_locked: int = 0
    generations_skipped_active: int = 0
    legacy_removed: int = 0


def _referenced_generations(
    db: Session, item_id: uuid.UUID
) -> tuple[set[str], bool]:
    paths = db.scalars(
        select(MediaArtifact.path).where(MediaArtifact.item_id == item_id)
    ).all()
    generations: set[str] = set()
    legacy = False
    for path in paths:
        generation = _path_generation(path, item_id)
        if generation is None:
            legacy = True
        else:
            generations.add(generation)
    return generations, legacy


def _active_burst_generations(db: Session) -> set[str]:
    rows = db.execute(
        select(Job.id, Job.attempts).where(
            Job.type == INDEX_JOB_TYPE,
            Job.status == JobStatus.running.value,
        )
    ).all()
    return {
        f"{BURST_GENERATION_PREFIX}{job_id.hex}-{attempts}"
        for job_id, attempts in rows
    }


def _resolve_item_keys(
    artifacts: ArtifactStore,
    item_ids: Iterable[uuid.UUID | str] | None,
) -> list[str]:
    if item_ids is None:
        return artifacts.list_item_ids()
    keys: set[str] = set()
    for item_id in item_ids:
        keys.add(ArtifactStore._canonical_item_id(item_id))
    return sorted(keys)


def cleanup_orphan_artifacts(
    db: Session,
    artifacts: ArtifactStore,
    *,
    settings: Settings | None = None,
    item_ids: Iterable[uuid.UUID | str] | None = None,
) -> ArtifactCleanupStats:
    """Remove unreferenced derived artifact generations/legacy files.

    Returns durable counts for tests/ops. Never raises on a single locked or
    concurrently changed generation; logs and skips it. Invalid caller-supplied
    item ids raise :class:`ArtifactValidationError` before any file is touched.
    """
    _ = settings if settings is not None else get_settings()
    items_scanned = 0
    generations_removed = 0
    generations_kept_referenced = 0
    generations_skipped_locked = 0
    generations_skipped_active = 0
    legacy_removed = 0

    item_keys = _resolve_item_keys(artifacts, item_ids)
    active_burst = _active_burst_generations(db)

    for item_key in item_keys:
        items_scanned += 1
        item_uuid = uuid.UUID(item_key)
        referenced, legacy_referenced = _referenced_generations(db, item_uuid)
        generations = artifacts.list_generations(item_key)
        for generation in generations:
            if generation in referenced:
                generations_kept_referenced += 1
                continue
            if generation in active_burst:
                generations_skipped_active += 1
                continue
            key = _advisory_key("artifact-generation", item_uuid, generation)
            lock_conn = _try_generation_lock(db, key)
            if lock_conn is None:
                generations_skipped_locked += 1
                continue
            try:
                current_referenced, _ = _referenced_generations(db, item_uuid)
                if generation in current_referenced:
                    generations_kept_referenced += 1
                    continue
                current_active = _active_burst_generations(db)
                if generation in current_active:
                    generations_skipped_active += 1
                    continue
                artifacts.delete_item(item_key, generation=generation)
                generations_removed += 1
            except Exception:
                logger.warning(
                    "failed to delete orphan artifact generation %s for %s",
                    generation,
                    item_key,
                )
            finally:
                _release_advisory_conn(lock_conn, key)

        _, current_legacy_referenced = _referenced_generations(db, item_uuid)
        if legacy_referenced or current_legacy_referenced:
            continue
        if artifacts.has_legacy(item_key):
            try:
                artifacts.delete_legacy(item_key)
                legacy_removed += 1
            except Exception:
                logger.warning(
                    "failed to delete orphan legacy artifacts for %s", item_key
                )

    return ArtifactCleanupStats(
        items_scanned=items_scanned,
        generations_removed=generations_removed,
        generations_kept_referenced=generations_kept_referenced,
        generations_skipped_locked=generations_skipped_locked,
        generations_skipped_active=generations_skipped_active,
        legacy_removed=legacy_removed,
    )


__all__ = ["ArtifactCleanupStats", "cleanup_orphan_artifacts"]
