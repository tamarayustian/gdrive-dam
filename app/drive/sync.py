"""Drive sync service: full scan, delta sync and indexing job discovery.

State model for ``drive_items.status`` (constrained by the schema):
- ``indexing``: discovered (new file, changed revision, or restore) and an
  ``index_media`` job is queued/exists; pipeline Task 5 later sets ``ready`` or
  ``failed``.
- ``ready`` / ``failed``: owned by the indexing pipeline.
- ``deleted``: file is missing, trashed, removed or no longer media; the row is
  kept for history and derived rows/embedding are removed.
- ``active`` / ``trashed``: legacy schema states accepted on existing rows.

Sync never downloads or persists original bytes. On a changed revision or
deletion/trash, stale derived ``auto_annotations``, ``face_observations`` and
``media_artifacts`` rows plus item embeddings/versions are removed immediately
so no stale derived content remains searchable. Task 5 recreates derived data
on reprocess; the artifact store owns any on-disk derived files.

Indexing jobs use ``index_media:{file_id}:{revision}`` dedupe keys. When a
deleted item is restored/reprocessed at the same revision, or a target
revision job already exists in a terminal state, a deterministic
``index_media:{file_id}:{revision}:reprocess:{n}`` job is enqueued instead of
suppressing enqueue and leaving the item stuck in ``indexing``. Existing
queued/running jobs for the target revision are reused.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Protocol

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.drive.base import (
    DriveChange,
    DriveItemInfo,
    DriveSource,
    DriveTokenExpired,
    is_token_expired_error,
)
from app.services.face_clustering import (
    acquire_candidate_cluster_lock,
    purge_face_cluster_memberships_for_item,
    reap_empty_candidate_clusters,
)
from app.worker.artifacts import ArtifactStore
from app.worker.cleanup import cleanup_orphan_artifacts
from app.worker.queue import JobQueue as WorkerJobQueue
from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveItemStatus,
    DriveSyncState,
    FaceObservation,
    Job,
    JobStatus,
    MediaArtifact,
    utcnow,
)

logger = logging.getLogger(__name__)

INDEX_JOB_TYPE = "index_media"
INDEX_JOB_MAX_ATTEMPTS = 3
MEDIA_MIME_PREFIXES = ("image/", "video/")
ACTIVE_JOB_STATUSES = frozenset(
    {JobStatus.queued.value, JobStatus.running.value}
)
REPROCESS_KEY_INFIX = ":reprocess:"

# Values used in jobs.payload_json for index_media.
PAYLOAD_KEYS = ("drive_file_id", "drive_id", "revision")


@dataclass(frozen=True)
class SyncStats:
    scanned: int = 0
    enqueued: int = 0
    skipped: int = 0
    next_page_token: str | None = None


class JobQueue(Protocol):
    """Queue protocol shared with Task 4's concrete JobQueue."""

    def enqueue(
        self,
        type: str,
        payload: dict[str, Any],
        *,
        dedupe_key: str | None = None,
        priority: int = 50,
        max_attempts: int = 3,
        available_at: datetime | None = None,
    ) -> Any: ...


def media_type_for_mime(mime: str | None) -> str | None:
    if not mime:
        return None
    lower = mime.lower()
    if lower.startswith("image/"):
        return "photo"
    if lower.startswith("video/"):
        return "video"
    return None


def _coerce_datetime(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _effective_revision(info: DriveItemInfo) -> str:
    if info.revision is not None and str(info.revision) != "":
        return str(info.revision)
    if info.md5:
        return info.md5
    modified = _coerce_datetime(info.modified_time)
    if modified is not None:
        return modified.isoformat()
    return "unknown"


class DatabaseJobQueue(WorkerJobQueue):
    """Backwards-compatible concrete jobs queue used by sync.

    This is the Task 4 :class:`app.worker.queue.JobQueue`; sync's enqueue
    transaction semantics (flush only, caller commits) are preserved.
    """


@dataclass
class _SyncContext:
    items: dict[str, DriveItem | None] = field(default_factory=dict)
    pending: dict[str, tuple[dict[str, Any], str]] = field(default_factory=dict)
    pending_keys: set[str] = field(default_factory=set)
    deleted_item_ids: set[uuid.UUID] = field(default_factory=set)


class SyncService:
    """Discover Drive media and enqueue ``index_media`` jobs.

    ``queue`` only needs the Task 4 enqueue protocol; when omitted a
    :class:`DatabaseJobQueue` backed by ``db`` is used.
    """

    def __init__(
        self,
        db: Session,
        source: DriveSource,
        queue: JobQueue | None = None,
        *,
        settings: Settings | None = None,
        drive_ids: Iterable[str] | None = None,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.db = db
        self.source = source
        self.queue: JobQueue = queue if queue is not None else DatabaseJobQueue(db)
        self.settings = settings
        self.artifacts = artifacts
        self._drive_ids = list(drive_ids) if drive_ids is not None else None

    # Configuration --------------------------------------------------------

    def _configured_drive_ids(self) -> list[str]:
        if self._drive_ids is not None:
            return list(self._drive_ids)
        if self.settings is not None:
            return list(self.settings.drive_ids)
        return list(get_settings().drive_ids)

    def _folder_scoped(self) -> bool:
        return bool(getattr(self.source, "folder_scoped", False))

    # Item helpers ---------------------------------------------------------

    def _get_item(self, ctx: _SyncContext, file_id: str) -> DriveItem | None:
        if file_id in ctx.items:
            return ctx.items[file_id]
        item = self.db.scalar(
            select(DriveItem).where(DriveItem.drive_file_id == file_id)
        )
        ctx.items[file_id] = item
        return item

    def _set_pending(
        self,
        ctx: _SyncContext,
        file_id: str,
        payload: dict[str, Any],
        dedupe_key: str,
    ) -> None:
        old = ctx.pending.pop(file_id, None)
        if old is not None:
            ctx.pending_keys.discard(old[1])
        ctx.pending[file_id] = (payload, dedupe_key)
        ctx.pending_keys.add(dedupe_key)

    def _cancel_pending(self, ctx: _SyncContext, file_id: str) -> None:
        old = ctx.pending.pop(file_id, None)
        if old is not None:
            ctx.pending_keys.discard(old[1])

    def _purge_derived(self, item: DriveItem) -> None:
        """Delete stale derived rows for an item inside the current transaction."""
        if item.id is None:
            return
        # Global lock order: candidate-cluster lock before any derived DELETE /
        # item row autoflush in this transaction.
        acquire_candidate_cluster_lock(self.db)
        purge_face_cluster_memberships_for_item(self.db, item.id)
        for model in (AutoAnnotation, FaceObservation, MediaArtifact):
            self.db.execute(delete(model).where(model.item_id == item.id))
        reap_empty_candidate_clusters(self.db)
        item.visual_embedding = None
        item.model_versions_json = None
        item.indexed_at = None
        item.last_error = None

    def _mark_item_deleted(self, ctx: _SyncContext, item: DriveItem) -> None:
        self._purge_derived(item)
        item.status = DriveItemStatus.deleted.value
        if item.id is not None:
            ctx.deleted_item_ids.add(item.id)

    def _mark_deleted(self, ctx: _SyncContext, file_id: str) -> None:
        acquire_candidate_cluster_lock(self.db)
        item = self._get_item(ctx, file_id)
        if item is not None:
            self._mark_item_deleted(ctx, item)
        self._cancel_pending(ctx, file_id)

    def _artifact_store(self) -> ArtifactStore | None:
        if self.artifacts is not None:
            return self.artifacts
        if self.settings is None:
            return None
        return ArtifactStore(
            self.settings.derived_root,
            max_bytes=self.settings.artifact_max_bytes,
        )

    def _cleanup_deleted_artifacts(self, item_ids: set[uuid.UUID]) -> None:
        if not item_ids:
            return
        store = self._artifact_store()
        if store is None:
            return
        try:
            cleanup_orphan_artifacts(
                self.db,
                store,
                settings=self.settings,
                item_ids=sorted(str(item_id) for item_id in item_ids),
            )
        except Exception:
            logger.exception(
                "failed to clean orphan derived artifacts after sync deletion"
            )
            try:
                self.db.rollback()
            except Exception:
                pass

    def _request_index_job(
        self,
        ctx: _SyncContext,
        file_id: str,
        item: DriveItem,
        payload: dict[str, Any],
        base_key: str,
        *,
        only_if_existing: bool = False,
    ) -> None:
        """Ensure item has a pending or live job without duplicating active work.

        First processing uses ``base_key``. If only terminal jobs exist for the
        same revision (e.g. restore after deletion/trash, failed job requeue, or
        changed revision whose target job already ran), a deterministic
        ``:reprocess:N`` key is enqueued so the item can never remain
        ``status='indexing'`` without a queued/live job. If an active
        (queued/running) job already exists for the target, it is reused.
        """
        prefix = f"{base_key}{REPROCESS_KEY_INFIX}"
        pending = ctx.pending.get(file_id)
        if pending is not None:
            pending_key = pending[1]
            if pending_key == base_key or pending_key.startswith(prefix):
                item.status = DriveItemStatus.indexing.value
                return

        base_job = self.db.scalar(
            select(Job).where(Job.dedupe_key == base_key)
        )
        reprocess_jobs = self.db.scalars(
            select(Job).where(
                Job.dedupe_key.startswith(prefix, autoescape=True)
            )
        ).all()
        existing_jobs = ([base_job] if base_job is not None else []) + list(
            reprocess_jobs
        )
        if not existing_jobs and only_if_existing:
            return
        if any(job.status in ACTIVE_JOB_STATUSES for job in existing_jobs):
            item.status = DriveItemStatus.indexing.value
            item.last_error = None
            return

        if base_job is None:
            next_key = base_key
        else:
            attempts: list[int] = []
            for job in reprocess_jobs:
                if job.dedupe_key is None or not job.dedupe_key.startswith(prefix):
                    continue
                suffix = job.dedupe_key[len(prefix) :]
                if suffix.isdigit():
                    attempts.append(int(suffix))
            next_n = max(attempts, default=0) + 1
            next_key = f"{prefix}{next_n}"

        self._set_pending(ctx, file_id, payload, next_key)
        item.status = DriveItemStatus.indexing.value
        item.last_error = None

    def _process_media(
        self,
        ctx: _SyncContext,
        drive_id: str,
        info: DriveItemInfo,
    ) -> None:
        file_id = info.file_id
        mime = info.mime or ""
        media_type = media_type_for_mime(mime)
        if info.trashed or media_type is None:
            self._mark_deleted(ctx, file_id)
            return

        # Global lock order: candidate-cluster lock before item writes/flush
        # so a later purge in this transaction cannot deadlock with workers.
        acquire_candidate_cluster_lock(self.db)
        revision = _effective_revision(info)
        dedupe_key = f"{INDEX_JOB_TYPE}:{file_id}:{revision}"
        payload = {
            "drive_file_id": file_id,
            "drive_id": drive_id,
            "revision": revision,
        }
        item = self._get_item(ctx, file_id)

        if item is None:
            item = DriveItem(
                drive_file_id=file_id,
                drive_id=drive_id,
                name=info.name or file_id,
                mime=mime,
                size_bytes=info.size,
                created_time=_coerce_datetime(info.created_time),
                modified_time=_coerce_datetime(info.modified_time),
                revision=revision,
                md5=info.md5,
                parent_path=info.parent_path,
                media_type=media_type,
                status=DriveItemStatus.indexing.value,
            )
            self.db.add(item)
            ctx.items[file_id] = item
            self._request_index_job(ctx, file_id, item, payload, dedupe_key)
            return

        old_status = item.status
        old_revision = item.revision
        item.drive_id = drive_id
        item.name = info.name or item.name or file_id
        item.mime = mime
        item.size_bytes = info.size
        item.created_time = _coerce_datetime(info.created_time)
        item.modified_time = _coerce_datetime(info.modified_time)
        item.revision = revision
        item.md5 = info.md5
        item.parent_path = info.parent_path
        item.media_type = media_type

        if old_status == DriveItemStatus.deleted.value:
            # File reappeared (possibly same revision after trash/untrash):
            # prior derived rows were purged, so requeue or reuse an active job.
            self._purge_derived(item)
            self._cancel_pending(ctx, file_id)
            self._request_index_job(ctx, file_id, item, payload, dedupe_key)
        elif old_revision == revision:
            # Same revision: refresh metadata only. Ready/failed/active rows
            # are not re-enqueued; an indexing row with an existing terminal
            # job (e.g. prior failed attempt) is requeued, while an active job
            # is reused.
            if old_status == DriveItemStatus.indexing.value:
                self._request_index_job(
                    ctx,
                    file_id,
                    item,
                    payload,
                    dedupe_key,
                    only_if_existing=True,
                )
        else:
            # New revision: remove stale derived rows/embedding immediately
            # so old content is never searchable; Task 5 recreates them. A live
            # job for the new revision is reused, terminal jobs are requeued.
            self._purge_derived(item)
            self._cancel_pending(ctx, file_id)
            self._request_index_job(ctx, file_id, item, payload, dedupe_key)

    def _soft_delete_missing(
        self, ctx: _SyncContext, drive_id: str, seen_file_ids: set[str]
    ) -> None:
        acquire_candidate_cluster_lock(self.db)
        rows = self.db.scalars(
            select(DriveItem).where(
                DriveItem.drive_id == drive_id,
                DriveItem.status != DriveItemStatus.deleted.value,
            )
        ).all()
        for row in rows:
            if row.drive_file_id not in seen_file_ids:
                self._mark_item_deleted(ctx, row)
                self._cancel_pending(ctx, row.drive_file_id)

    def _flush_pending(self, ctx: _SyncContext) -> int:
        enqueued = 0
        for payload, dedupe_key in ctx.pending.values():
            self.queue.enqueue(
                INDEX_JOB_TYPE,
                payload,
                dedupe_key=dedupe_key,
                max_attempts=INDEX_JOB_MAX_ATTEMPTS,
            )
            enqueued += 1
        return enqueued

    # Public sync operations ----------------------------------------------

    def full_scan(self, drive_id: str) -> SyncStats:
        ctx = _SyncContext()
        scanned = 0
        try:
            if self._folder_scoped():
                start_token = None
            else:
                start_token = self.source.get_start_page_token(drive_id)
            token_value = str(start_token) if start_token is not None else None
            seen_media: set[str] = set()
            page_token: str | None = None
            seen_tokens: set[str] = set()

            while True:
                items, next_token = self.source.list_media(
                    drive_id, page_token=page_token
                )
                for info in items:
                    scanned += 1
                    if (
                        media_type_for_mime(info.mime) is not None
                        and not info.trashed
                    ):
                        seen_media.add(info.file_id)
                    self._process_media(ctx, drive_id, info)
                if not next_token:
                    break
                next_token = str(next_token)
                if next_token == page_token or next_token in seen_tokens:
                    raise RuntimeError(
                        f"Drive pagination did not advance for {drive_id}"
                    )
                seen_tokens.add(next_token)
                page_token = next_token

            self._soft_delete_missing(ctx, drive_id, seen_media)

            now = utcnow()
            state = self.db.get(DriveSyncState, drive_id)
            if state is None:
                state = DriveSyncState(drive_id=drive_id)
                self.db.add(state)
            state.page_token = token_value
            state.last_sync_at = now
            state.last_full_scan_at = now

            enqueued = self._flush_pending(ctx)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        self._cleanup_deleted_artifacts(ctx.deleted_item_ids)

        skipped = max(scanned - enqueued, 0)
        return SyncStats(
            scanned=scanned,
            enqueued=enqueued,
            skipped=skipped,
            next_page_token=token_value,
        )

    def sync_delta(self, drive_id: str) -> SyncStats:
        if self._folder_scoped():
            return self.full_scan(drive_id)
        ctx = _SyncContext()
        try:
            state = self.db.get(DriveSyncState, drive_id)
            if state is None or not state.page_token:
                start_token = self.source.get_start_page_token(drive_id)
                now = utcnow()
                if state is None:
                    state = DriveSyncState(drive_id=drive_id)
                    self.db.add(state)
                state.page_token = (
                    str(start_token) if start_token is not None else None
                )
                state.last_sync_at = now
                self.db.commit()
                return SyncStats(
                    scanned=0,
                    enqueued=0,
                    skipped=0,
                    next_page_token=state.page_token,
                )

            start_token = state.page_token
            try:
                changes, next_token = self.source.get_changes(
                    drive_id, start_token
                )
            except Exception as exc:
                if not (
                    isinstance(exc, DriveTokenExpired)
                    or is_token_expired_error(exc)
                ):
                    raise
                logger.warning(
                    "Drive page token expired for %s; resetting and running full scan",
                    drive_id,
                )
                # Persist the reset first so a failed full scan still leaves the
                # drive scheduled for a fresh full scan rather than retrying the
                # same expired delta token forever.
                state.page_token = None
                state.last_full_scan_at = None
                self.db.commit()
                return self.full_scan(drive_id)
            scanned = len(changes)
            for change in changes:
                file_id = change.file_id
                if file_id is None and change.item is not None:
                    file_id = change.item.file_id
                if change.kind == "delete" or (
                    change.item is not None and change.item.trashed
                ):
                    if file_id is not None:
                        self._mark_deleted(ctx, file_id)
                    continue
                if change.kind != "upsert" or change.item is None:
                    continue
                self._process_media(ctx, drive_id, change.item)

            new_token = next_token if next_token is not None else state.page_token
            if new_token is not None:
                new_token = str(new_token)
            state.page_token = new_token
            state.last_sync_at = utcnow()

            enqueued = self._flush_pending(ctx)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        self._cleanup_deleted_artifacts(ctx.deleted_item_ids)

        skipped = max(scanned - enqueued, 0)
        return SyncStats(
            scanned=scanned,
            enqueued=enqueued,
            skipped=skipped,
            next_page_token=new_token,
        )

    def run_poll_step(self) -> dict[str, SyncStats]:
        summary: dict[str, SyncStats] = {}
        for drive_id in self._configured_drive_ids():
            try:
                state = self.db.get(DriveSyncState, drive_id)
                if (
                    self._folder_scoped()
                    or state is None
                    or state.last_full_scan_at is None
                ):
                    stats = self.full_scan(drive_id)
                else:
                    stats = self.sync_delta(drive_id)
                summary[drive_id] = stats
            except Exception:
                logger.exception("Drive sync failed for %s", drive_id)
                self.db.rollback()
                summary[drive_id] = SyncStats()
        return summary
