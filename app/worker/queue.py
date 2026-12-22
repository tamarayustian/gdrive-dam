"""PostgreSQL-backed job queue for indexing work.

Semantics:

- ``enqueue`` is idempotent on ``dedupe_key``. Existing queued/running rows are
  always preserved (including payload, priority and attempt counter). Existing
  terminal (``succeeded``/``failed``) rows are preserved by default so callers
  keep an explicit audit trail; pass ``requeue_terminal=True`` to reset the
  same dedupe row to a fresh queued job. New revisions use a new dedupe key.
  ``enqueue`` flushes within the caller's transaction and never commits, so
  sync can enqueue jobs atomically with item updates.
- ``claim`` commits its own transaction. It first reclaims stale running jobs
  (``locked_at`` older than ``stale_seconds`` or missing): jobs below
  ``max_attempts`` are requeued immediately with a lease error, while jobs at
  ``max_attempts`` become terminal ``failed`` and remain in the table. Stale
  cleanup is committed even when no matching job is claimable. Claiming then
  picks the next due queued job for the requested types ordered by priority,
  creation time and id with ``FOR UPDATE SKIP LOCKED``, sets it running, and
  increments ``attempts``.
- ``complete``/``fail`` lock the job row in their own transaction. Only running
  jobs transition (``failed``/``succeeded`` repeats are returned unchanged for
  idempotent burst retries). Pass ``worker_id`` to enforce lock ownership.
  Retried failures become queued with backoff
  ``retry_backoff_seconds[min(attempts - 1, len - 1)]``; exhausted failures
  (or ``permanent=True`` failures, e.g. invalid media) become terminal
  ``failed`` and stay in the table.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import Job, JobStatus

DEFAULT_STALE_SECONDS = 1800
DEFAULT_RETRY_BACKOFF_SECONDS = (60, 300, 1800)
STALE_LEASE_ERROR = "worker lease expired (stale running job)"


class JobQueueError(ValueError):
    """Base error for invalid queue operations (also a ValueError)."""


class JobNotFoundError(JobQueueError):
    pass


class InvalidJobStateError(JobQueueError):
    pass


class JobOwnershipError(JobQueueError):
    pass


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_backoff(values: Sequence[int]) -> tuple[int, ...]:
    normalized: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("retry backoff values must be integers")
        if value < 0:
            raise ValueError("retry backoff values must be non-negative")
        normalized.append(value)
    return tuple(normalized)


class JobQueue:
    def __init__(
        self,
        db: Session,
        *,
        stale_seconds: int | None = None,
        retry_backoff_seconds: Sequence[int] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        config = settings if settings is not None else get_settings()
        resolved_stale = (
            stale_seconds if stale_seconds is not None else config.job_stale_seconds
        )
        if (
            isinstance(resolved_stale, bool)
            or not isinstance(resolved_stale, int)
            or resolved_stale <= 0
        ):
            raise ValueError("stale_seconds must be a positive integer")
        self.stale_seconds = resolved_stale
        resolved_backoff = (
            retry_backoff_seconds
            if retry_backoff_seconds is not None
            else config.job_retry_backoff_seconds
        )
        self.retry_backoff_seconds = _validate_backoff(resolved_backoff)

    # Transaction helpers -------------------------------------------------

    def _db_now(self) -> datetime:
        value = self.db.scalar(select(func.clock_timestamp()))
        if value is None:  # pragma: no cover - PostgreSQL always returns clock_timestamp()
            raise JobQueueError("database did not return current time")
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _coerce_job_id(self, job: Job | uuid.UUID | str) -> uuid.UUID:
        job_id: Any = job.id if isinstance(job, Job) else job
        if isinstance(job_id, str):
            try:
                job_id = uuid.UUID(job_id)
            except ValueError as exc:
                raise JobNotFoundError(f"invalid job id: {job_id!r}") from exc
        if not isinstance(job_id, uuid.UUID):
            raise TypeError("job must be a Job, UUID or UUID string")
        return job_id

    def _precheck_job(
        self,
        job: Job | uuid.UUID | str,
        *,
        idempotent_status: str,
        transition_status: str = JobStatus.running.value,
        action: str,
        worker_id: str | None = None,
    ) -> Job | None:
        """Validate state without row-locking so domain errors do not nuke
        the caller's uncommitted transaction. Returns the job for idempotent
        terminal repeats, else None when transition is allowed."""
        job_id = self._coerce_job_id(job)
        existing = self.db.scalar(
            select(Job)
            .where(Job.id == job_id)
            .execution_options(populate_existing=True)
        )
        if existing is None:
            raise JobNotFoundError(f"job not found: {job_id}")
        if existing.status == idempotent_status:
            return existing
        if existing.status != transition_status:
            raise InvalidJobStateError(
                f"cannot {action} job {existing.id} in status {existing.status!r}"
            )
        self._check_owner(existing, worker_id)
        return None

    def _locked_job(self, job: Job | uuid.UUID | str) -> Job:
        job_id = self._coerce_job_id(job)
        locked = self.db.scalar(
            select(Job)
            .where(Job.id == job_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if locked is None:
            raise JobNotFoundError(f"job not found: {job_id}")
        return locked

    def _check_owner(self, job: Job, worker_id: str | None) -> None:
        if worker_id is not None and job.locked_by != worker_id:
            raise JobOwnershipError(
                f"job {job.id} is locked by {job.locked_by!r}, not {worker_id!r}"
            )

    # Public API ----------------------------------------------------------

    def enqueue(
        self,
        type: str,
        payload: dict[str, Any],
        dedupe_key: str | None = None,
        priority: int = 50,
        max_attempts: int = 3,
        available_at: datetime | None = None,
        *,
        requeue_terminal: bool = False,
    ) -> Job:
        if not isinstance(type, str) or not type.strip():
            raise ValueError("job type must be a non-empty string")
        if len(type) > 64:
            raise ValueError("job type must be at most 64 characters")
        if not isinstance(payload, dict):
            raise TypeError("job payload must be a dict")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise ValueError("priority must be an integer")
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")
        if dedupe_key is not None:
            if not isinstance(dedupe_key, str) or not dedupe_key:
                raise ValueError("dedupe_key must be a non-empty string or None")
            if len(dedupe_key) > 255:
                raise ValueError("dedupe_key must be at most 255 characters")

        now = self._db_now()
        available = _as_utc(available_at) or now
        job_id = uuid.uuid4()
        try:
            stmt = (
                pg_insert(Job)
                .values(
                    id=job_id,
                    type=type,
                    payload_json=payload,
                    dedupe_key=dedupe_key,
                    status=JobStatus.queued.value,
                    priority=priority,
                    attempts=0,
                    max_attempts=max_attempts,
                    available_at=available,
                    created_at=now,
                    updated_at=now,
                )
                .on_conflict_do_nothing(index_elements=["dedupe_key"])
                .returning(Job.id)
            )
            inserted_id = self.db.execute(stmt).scalar_one_or_none()
            if inserted_id is not None:
                self.db.flush()
                inserted = self.db.get(Job, inserted_id)
                if inserted is None:  # pragma: no cover
                    raise JobQueueError("inserted job was not found")
                return inserted

            if dedupe_key is None:  # pragma: no cover - NULL keys never conflict
                raise JobQueueError("job enqueue did not insert or find a row")

            existing = self.db.scalar(
                select(Job)
                .where(Job.dedupe_key == dedupe_key)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if existing is None:
                raise JobQueueError(
                    f"dedupe conflict for {dedupe_key!r} but job row is missing"
                )
            if not requeue_terminal or existing.status not in (
                JobStatus.succeeded.value,
                JobStatus.failed.value,
            ):
                return existing

            existing.type = type
            existing.payload_json = payload
            existing.priority = priority
            existing.max_attempts = max_attempts
            existing.status = JobStatus.queued.value
            existing.attempts = 0
            existing.available_at = available
            existing.locked_at = None
            existing.locked_by = None
            existing.last_error = None
            existing.result_json = None
            existing.finished_at = None
            existing.updated_at = now
            self.db.flush()
            return existing
        except Exception:
            self.db.rollback()
            raise

    def claim(self, worker_id: str, types: Iterable[str] | str) -> Job | None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        if len(worker_id) > 255:
            raise ValueError("worker_id must be at most 255 characters")
        type_list = [types] if isinstance(types, str) else list(types)
        for type_name in type_list:
            if not isinstance(type_name, str) or not type_name:
                raise ValueError("job types must be non-empty strings")

        try:
            now = self._db_now()
            self._reclaim_stale(now)
            if not type_list:
                self.db.commit()
                return None

            job = self.db.scalar(
                select(Job)
                .where(
                    Job.status == JobStatus.queued.value,
                    Job.type.in_(type_list),
                    Job.available_at <= now,
                )
                .order_by(Job.priority.asc(), Job.created_at.asc(), Job.id.asc())
                .with_for_update(skip_locked=True)
                .execution_options(populate_existing=True)
                .limit(1)
            )
            if job is None:
                self.db.commit()
                return None

            job.status = JobStatus.running.value
            job.locked_at = now
            job.locked_by = worker_id
            job.attempts = job.attempts + 1
            job.finished_at = None
            job.updated_at = now
            self.db.commit()
            return job
        except Exception:
            self.db.rollback()
            raise

    def complete(
        self,
        job: Job | uuid.UUID | str,
        result: dict[str, Any] | None = None,
        *,
        worker_id: str | None = None,
    ) -> Job:
        if result is not None and not isinstance(result, dict):
            raise TypeError("job result must be a dict or None")
        idempotent = self._precheck_job(
            job,
            idempotent_status=JobStatus.succeeded.value,
            action="complete",
            worker_id=worker_id,
        )
        if idempotent is not None:
            self.db.commit()
            return idempotent
        try:
            locked = self._locked_job(job)
            if locked.status == JobStatus.succeeded.value:
                self.db.commit()
                return locked
            if locked.status != JobStatus.running.value:
                raise InvalidJobStateError(
                    f"cannot complete job {locked.id} in status {locked.status!r}"
                )
            self._check_owner(locked, worker_id)
            now = self._db_now()
            locked.status = JobStatus.succeeded.value
            locked.result_json = result
            locked.finished_at = now
            locked.locked_at = None
            locked.locked_by = None
            locked.last_error = None
            locked.updated_at = now
            self.db.commit()
            return locked
        except Exception:
            self.db.rollback()
            raise

    def fail(
        self,
        job: Job | uuid.UUID | str,
        error: str,
        retry_backoff_seconds: Sequence[int] | None = None,
        *,
        worker_id: str | None = None,
        permanent: bool = False,
    ) -> Job:
        backoff = _validate_backoff(
            self.retry_backoff_seconds
            if retry_backoff_seconds is None
            else retry_backoff_seconds
        )
        error_text = error if isinstance(error, str) else str(error)
        idempotent = self._precheck_job(
            job,
            idempotent_status=JobStatus.failed.value,
            action="fail",
            worker_id=worker_id,
        )
        if idempotent is not None:
            self.db.commit()
            return idempotent
        try:
            locked = self._locked_job(job)
            if locked.status == JobStatus.failed.value:
                self.db.commit()
                return locked
            if locked.status != JobStatus.running.value:
                raise InvalidJobStateError(
                    f"cannot fail job {locked.id} in status {locked.status!r}"
                )
            self._check_owner(locked, worker_id)
            now = self._db_now()
            locked.last_error = error_text
            locked.locked_at = None
            locked.locked_by = None
            locked.updated_at = now
            if locked.attempts >= locked.max_attempts or permanent:
                locked.status = JobStatus.failed.value
                locked.finished_at = now
            else:
                delay = 0
                if backoff:
                    index = min(max(locked.attempts - 1, 0), len(backoff) - 1)
                    delay = backoff[index]
                locked.status = JobStatus.queued.value
                locked.available_at = now + timedelta(seconds=delay)
                locked.finished_at = None
            self.db.commit()
            return locked
        except Exception:
            self.db.rollback()
            raise

    # Internals -----------------------------------------------------------

    def _reclaim_stale(self, now: datetime) -> None:
        cutoff = now - timedelta(seconds=self.stale_seconds)
        stale_jobs = self.db.scalars(
            select(Job)
            .where(
                Job.status == JobStatus.running.value,
                or_(Job.locked_at.is_(None), Job.locked_at < cutoff),
            )
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        ).all()
        if not stale_jobs:
            return
        for job in stale_jobs:
            job.last_error = STALE_LEASE_ERROR
            job.locked_at = None
            job.locked_by = None
            job.updated_at = now
            if job.attempts >= job.max_attempts:
                job.status = JobStatus.failed.value
                job.finished_at = now
            else:
                job.status = JobStatus.queued.value
                job.available_at = now
                job.finished_at = None
        self.db.flush()
