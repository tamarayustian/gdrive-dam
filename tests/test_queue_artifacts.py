"""Offline tests for the job queue, derived artifact store and analyzer contracts."""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import io
import math
import os
import socket
import sys
import types
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import Job, utcnow
from app.worker.analyzer import (
    ArtifactUpload,
    BurstTransport,
    FaceDetection,
    FakeAnalyzer,
    LocalModelAnalyzer,
    MediaAnalyzer,
    ModelConfigurationError,
    l2_normalize,
    validate_embedding,
    validate_face_detections,
)
from app.worker.artifacts import ALLOWED_KINDS, ArtifactRecord, ArtifactStore
from app.worker.queue import (
    InvalidJobStateError,
    JobNotFoundError,
    JobOwnershipError,
    JobQueue,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _unit_vector(dim: int = 512) -> list[float]:
    return [1.0] + [0.0] * (dim - 1)


def _make_available_now(db_session: Session, job: Job) -> None:
    job.available_at = utcnow() - timedelta(seconds=1)
    db_session.commit()


def _make_stale(db_session: Session, job: Job, *, seconds: int = 7200) -> None:
    job.locked_at = utcnow() - timedelta(seconds=seconds)
    db_session.commit()


@pytest.fixture
def queue(db_session: Session) -> JobQueue:
    return JobQueue(db_session)


# ---------------------------------------------------------------------------
# Queue
# ---------------------------------------------------------------------------


def test_queue_enqueue_is_idempotent_for_arbitrary_dedupe_keys(
    db_session: Session, queue: JobQueue
) -> None:
    available_at = utcnow() + timedelta(seconds=30)
    key = "custom:key/with spaces and #symbols"
    job = queue.enqueue(
        "custom_type",
        {"k": "v"},
        dedupe_key=key,
        priority=40,
        max_attempts=5,
        available_at=available_at,
    )
    db_session.commit()

    assert isinstance(job, Job)
    assert job.type == "custom_type"
    assert job.payload_json == {"k": "v"}
    assert job.dedupe_key == key
    assert job.status == "queued"
    assert job.priority == 40
    assert job.max_attempts == 5
    assert job.attempts == 0
    assert job.locked_at is None and job.locked_by is None
    assert job.last_error is None and job.result_json is None
    assert job.available_at.tzinfo is not None
    assert abs((job.available_at - available_at).total_seconds()) < 0.01

    duplicate = queue.enqueue(
        "custom_type",
        {"k": "changed"},
        dedupe_key=key,
        priority=1,
        max_attempts=9,
    )
    db_session.commit()

    assert duplicate.id == job.id
    assert duplicate.status == "queued"
    assert duplicate.payload_json == {"k": "v"}
    assert duplicate.priority == 40
    assert duplicate.max_attempts == 5
    rows = db_session.scalars(select(Job).where(Job.dedupe_key == key)).all()
    assert len(rows) == 1

    # A None dedupe_key never dedupes.
    first = queue.enqueue("index_media", {"n": 1})
    second = queue.enqueue("index_media", {"n": 2})
    db_session.commit()
    assert first.id != second.id
    assert first.dedupe_key is None and second.dedupe_key is None
    assert db_session.scalar(select(func.count()).select_from(Job)) == 3


def test_queue_enqueue_preserves_active_and_terminal_jobs_unless_requeued(
    db_session: Session, queue: JobQueue
) -> None:
    job = queue.enqueue(
        "index_media", {"v": 1}, dedupe_key="terminal:1", priority=20, max_attempts=2
    )
    claimed = queue.claim("w1", ["index_media"])
    assert claimed is not None and claimed.id == job.id

    # Active (running) job must not be reset by a duplicate enqueue.
    preserved_running = queue.enqueue(
        "index_media",
        {"v": 99},
        dedupe_key="terminal:1",
        priority=1,
        max_attempts=9,
        requeue_terminal=True,
    )
    assert preserved_running.id == job.id
    assert preserved_running.status == "running"
    assert preserved_running.locked_by == "w1"
    assert preserved_running.attempts == 1
    assert preserved_running.payload_json == {"v": 1}

    done = queue.complete(claimed, {"ok": True})
    assert done.status == "succeeded"

    # Terminal job is returned unchanged by default (sync uses fresh reprocess keys).
    again = queue.enqueue(
        "index_media", {"v": 2}, dedupe_key="terminal:1", priority=1, max_attempts=9
    )
    assert again.id == job.id
    assert again.status == "succeeded"
    assert again.result_json == {"ok": True}
    assert again.payload_json == {"v": 1}
    assert again.priority == 20

    # Explicit requeue revives the same dedupe row as a fresh queued job.
    requeued = queue.enqueue(
        "index_media",
        {"v": 3},
        dedupe_key="terminal:1",
        priority=5,
        max_attempts=4,
        requeue_terminal=True,
    )
    db_session.commit()
    assert requeued.id == job.id
    assert requeued.status == "queued"
    assert requeued.attempts == 0
    assert requeued.priority == 5
    assert requeued.max_attempts == 4
    assert requeued.payload_json == {"v": 3}
    assert requeued.result_json is None
    assert requeued.last_error is None
    assert requeued.finished_at is None
    assert requeued.locked_at is None and requeued.locked_by is None
    assert db_session.scalar(select(func.count()).select_from(Job)) == 1

    # Failed terminal jobs are also retained unless explicitly requeued.
    failed_job = queue.enqueue(
        "index_media",
        {"v": 1},
        dedupe_key="terminal:failed",
        priority=1,
        max_attempts=1,
    )
    claimed_failed = queue.claim("w1", ["index_media"])
    assert claimed_failed is not None and claimed_failed.id == failed_job.id
    failed = queue.fail(claimed_failed, "boom")
    assert failed.status == "failed"
    preserved_failed = queue.enqueue(
        "index_media", {"v": 2}, dedupe_key="terminal:failed"
    )
    assert preserved_failed.status == "failed"
    assert preserved_failed.last_error == "boom"
    revived = queue.enqueue(
        "index_media",
        {"v": 3},
        dedupe_key="terminal:failed",
        requeue_terminal=True,
    )
    assert revived.id == failed_job.id
    assert revived.status == "queued"
    assert revived.last_error is None
    assert revived.attempts == 0


def test_queue_claim_sets_lock_attempts_filters_types_and_orders_priority(
    db_session: Session, queue: JobQueue
) -> None:
    future = queue.enqueue(
        "index_media",
        {"x": "future"},
        dedupe_key="order:future",
        priority=1,
        available_at=utcnow() + timedelta(hours=1),
    )
    other = queue.enqueue("other_type", {"x": "other"}, dedupe_key="order:other", priority=1)
    low = queue.enqueue("index_media", {"x": "low"}, dedupe_key="order:low", priority=80)
    high = queue.enqueue("index_media", {"x": "high"}, dedupe_key="order:high", priority=10)
    mid = queue.enqueue("index_media", {"x": "mid"}, dedupe_key="order:mid", priority=50)
    db_session.commit()

    claimed_ids = []
    for worker_id in ("w1", "w2", "w3"):
        claimed = queue.claim(worker_id, ["index_media"])
        assert claimed is not None
        assert claimed.status == "running"
        assert claimed.locked_by == worker_id
        assert claimed.locked_at is not None
        assert claimed.attempts == 1
        assert claimed.finished_at is None
        claimed_ids.append(claimed.id)
    assert claimed_ids == [high.id, mid.id, low.id]
    assert queue.claim("w4", ["index_media"]) is None
    assert queue.claim("w4", ["missing_type"]) is None

    other_claimed = queue.claim("w5", ["other_type"])
    assert other_claimed is not None and other_claimed.id == other.id
    db_session.expire_all()
    future_row = db_session.get(Job, future.id)
    assert future_row is not None and future_row.status == "queued"
    assert future_row.locked_by is None


def test_queue_claim_skips_rows_locked_by_other_transactions(
    db_session: Session, engine, queue: JobQueue
) -> None:
    first = queue.enqueue("index_media", {"n": 1}, dedupe_key="skip:1", priority=1)
    second = queue.enqueue("index_media", {"n": 2}, dedupe_key="skip:2", priority=2)
    db_session.commit()

    with engine.connect() as blocker:
        transaction = blocker.begin()
        blocker.execute(
            text("SELECT id FROM jobs WHERE id = :id FOR UPDATE"), {"id": first.id}
        )
        # The first job is row-locked; SKIP LOCKED must skip it.
        claimed = queue.claim("w1", ["index_media"])
        assert claimed is not None and claimed.id == second.id
        transaction.rollback()

    next_claimed = queue.claim("w2", ["index_media"])
    assert next_claimed is not None and next_claimed.id == first.id


def test_queue_fail_retries_with_backoff_then_exhausts_and_retains_failed(
    db_session: Session, queue: JobQueue
) -> None:
    job = queue.enqueue(
        "index_media", {"n": 1}, dedupe_key="retry:1", max_attempts=3
    )

    for attempt, expected_delay in ((1, 60), (2, 300)):
        claimed = queue.claim(f"w{attempt}", ["index_media"])
        assert claimed is not None and claimed.id == job.id
        assert claimed.attempts == attempt
        before = utcnow()
        failed = queue.fail(claimed, f"boom-{attempt}")
        after = utcnow()

        assert failed.status == "queued"
        assert failed.id == job.id
        assert failed.attempts == attempt
        assert failed.last_error == f"boom-{attempt}"
        assert failed.locked_at is None and failed.locked_by is None
        assert failed.finished_at is None
        lower = before + timedelta(seconds=expected_delay - 2)
        upper = after + timedelta(seconds=expected_delay + 2)
        assert lower <= failed.available_at <= upper
        assert failed.available_at > after

        assert queue.claim("too-early", ["index_media"]) is None
        _make_available_now(db_session, failed)

    final_attempt = queue.claim("w3", ["index_media"])
    assert final_attempt is not None and final_attempt.attempts == 3
    final = queue.fail(final_attempt, "boom-final")
    assert final.status == "failed"
    assert final.attempts == 3
    assert final.last_error == "boom-final"
    assert final.finished_at is not None
    assert final.locked_at is None and final.locked_by is None
    assert queue.claim("w4", ["index_media"]) is None

    db_session.expire_all()
    retained = db_session.get(Job, job.id)
    assert retained is not None
    assert retained.status == "failed"
    assert retained.last_error == "boom-final"

    # Failing an already-failed job is idempotent and keeps the original error.
    idempotent = queue.fail(retained, "different error")
    assert idempotent.status == "failed"
    assert idempotent.last_error == "boom-final"


def test_queue_fail_custom_backoff_and_settings_integration(
    db_session: Session, settings: Settings
) -> None:
    custom = settings.model_copy(
        update={
            "job_stale_seconds": 7,
            "job_retry_backoff_seconds": (2, 4),
        }
    )
    configured = JobQueue(db_session, settings=custom)
    job = configured.enqueue(
        "index_media", {"n": 1}, dedupe_key="retry:configured", max_attempts=5
    )
    claimed = configured.claim("w1", ["index_media"])
    assert claimed is not None and claimed.id == job.id
    before = utcnow()
    failed = configured.fail(claimed, "configured boom")
    after = utcnow()
    assert failed.status == "queued"
    assert before + timedelta(seconds=1) <= failed.available_at <= after + timedelta(seconds=3)

    # Explicit retry_backoff_seconds overrides configured defaults and clamps index.
    _make_available_now(db_session, failed)
    claimed2 = configured.claim("w2", ["index_media"])
    assert claimed2 is not None and claimed2.attempts == 2
    before2 = utcnow()
    failed2 = configured.fail(claimed2, "explicit", retry_backoff_seconds=(5,))
    after2 = utcnow()
    assert failed2.status == "queued"
    assert before2 + timedelta(seconds=3) <= failed2.available_at <= after2 + timedelta(seconds=7)


def test_queue_stale_running_jobs_are_reclaimed_or_failed_after_max_attempts(
    db_session: Session, queue: JobQueue
) -> None:
    stale_queue = JobQueue(db_session, stale_seconds=60)
    job = stale_queue.enqueue(
        "index_media", {"n": 1}, dedupe_key="stale:retry", max_attempts=3
    )
    first = stale_queue.claim("w1", ["index_media"])
    assert first is not None and first.id == job.id and first.attempts == 1

    # Fresh lock is not reclaimed.
    first.locked_at = utcnow() - timedelta(seconds=30)
    db_session.commit()
    assert stale_queue.claim("w2", ["index_media"]) is None
    db_session.expire_all()
    still_running = db_session.get(Job, job.id)
    assert still_running is not None and still_running.status == "running"
    assert still_running.locked_by == "w1"

    # Expired lock is reclaimed and claimed by the next worker.
    still_running.locked_at = utcnow() - timedelta(seconds=120)
    db_session.commit()
    reclaimed = stale_queue.claim("w2", ["index_media"])
    assert reclaimed is not None
    assert reclaimed.id == job.id
    assert reclaimed.status == "running"
    assert reclaimed.attempts == 2
    assert reclaimed.locked_by == "w2"
    assert reclaimed.locked_at is not None
    assert utcnow() - reclaimed.locked_at < timedelta(seconds=30)
    assert reclaimed.last_error is not None
    assert "lease" in reclaimed.last_error.lower() or "stale" in reclaimed.last_error.lower()

    # Exhausted stale job becomes terminal failed and is retained, not re-queued.
    exhausted = stale_queue.enqueue(
        "index_media", {"n": 2}, dedupe_key="stale:exhausted", max_attempts=1
    )
    claimed = stale_queue.claim("w1", ["index_media"])
    assert claimed is not None and claimed.id == exhausted.id
    _make_stale(db_session, claimed)
    assert stale_queue.claim("w2", ["index_media"]) is None
    db_session.expire_all()
    row = db_session.get(Job, exhausted.id)
    assert row is not None
    assert row.status == "failed"
    assert row.attempts == 1
    assert row.finished_at is not None
    assert row.locked_at is None and row.locked_by is None
    assert row.last_error is not None
    assert "lease" in row.last_error.lower() or "stale" in row.last_error.lower()


def test_queue_stale_cleanup_commits_even_when_no_matching_job_is_claimed(
    db_session: Session, queue: JobQueue
) -> None:
    stale_queue = JobQueue(db_session, stale_seconds=30)
    job = stale_queue.enqueue(
        "index_media", {"n": 1}, dedupe_key="stale:othertype", max_attempts=3
    )
    claimed = stale_queue.claim("w1", ["index_media"])
    assert claimed is not None and claimed.id == job.id
    _make_stale(db_session, claimed, seconds=120)

    assert stale_queue.claim("w2", ["unrelated_type"]) is None
    db_session.expire_all()
    row = db_session.get(Job, job.id)
    assert row is not None
    assert row.status == "queued"
    assert row.locked_at is None and row.locked_by is None
    assert row.available_at <= utcnow() + timedelta(seconds=1)

    reclaimed = stale_queue.claim("w3", ["index_media"])
    assert reclaimed is not None
    assert reclaimed.id == job.id
    assert reclaimed.attempts == 2


def test_queue_complete_and_invalid_states(
    db_session: Session, queue: JobQueue
) -> None:
    queued = queue.enqueue("index_media", {"n": 1}, dedupe_key="complete:1")
    with pytest.raises(InvalidJobStateError):
        queue.complete(queued, {"x": 1})

    claimed = queue.claim("w1", ["index_media"])
    assert claimed is not None and claimed.id == queued.id
    with pytest.raises(JobOwnershipError):
        queue.complete(claimed, {"x": 1}, worker_id="other")
    with pytest.raises(JobOwnershipError):
        queue.fail(claimed, "nope", worker_id="other")
    db_session.expire_all()
    running = db_session.get(Job, queued.id)
    assert running is not None and running.status == "running"
    assert running.locked_by == "w1"
    assert running.last_error is None

    done = queue.complete(claimed, {"ok": True}, worker_id="w1")
    assert done.id == queued.id
    assert done.status == "succeeded"
    assert done.result_json == {"ok": True}
    assert done.finished_at is not None
    assert done.locked_at is None and done.locked_by is None
    assert done.last_error is None
    assert done.attempts == 1

    # Completing an already-succeeded job is idempotent and keeps its result.
    again = queue.complete(done, {"ignored": True})
    assert again.status == "succeeded"
    assert again.result_json == {"ok": True}
    with pytest.raises(InvalidJobStateError):
        queue.fail(done, "nope")

    failed_job = queue.enqueue(
        "index_media", {"n": 2}, dedupe_key="complete:2", max_attempts=1
    )
    claimed_failed = queue.claim("w1", ["index_media"])
    assert claimed_failed is not None and claimed_failed.id == failed_job.id
    failed = queue.fail(claimed_failed, "err")
    assert failed.status == "failed"
    with pytest.raises(InvalidJobStateError):
        queue.complete(failed, {"x": 1})

    with pytest.raises(JobNotFoundError):
        queue.complete(uuid.uuid4(), {})
    with pytest.raises(JobNotFoundError):
        queue.fail(uuid.uuid4(), "err")


def test_queue_validation(db_session: Session, queue: JobQueue) -> None:
    with pytest.raises(ValueError):
        queue.enqueue("", {})
    with pytest.raises((TypeError, ValueError)):
        queue.enqueue("index_media", ["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        queue.enqueue("index_media", {}, max_attempts=0)
    with pytest.raises(ValueError):
        queue.enqueue("index_media", {}, dedupe_key="x" * 256)
    with pytest.raises(ValueError):
        queue.claim("", ["index_media"])
    assert db_session.scalar(select(func.count()).select_from(Job)) == 0


# ---------------------------------------------------------------------------
# Artifact store
# ---------------------------------------------------------------------------


def test_artifact_store_saves_lists_opens_and_deletes_item(tmp_path: Path) -> None:
    root = tmp_path / "derived"
    store = ArtifactStore(root, max_bytes=1024)
    item_id = uuid.uuid4()
    rec = store.save_bytes(item_id, "thumbnail", b"jpeg", suffix=".jpg")

    assert isinstance(rec, ArtifactRecord)
    assert rec.kind == "thumbnail"
    assert rec.size == 4
    assert rec.sha256 == hashlib.sha256(b"jpeg").hexdigest()
    assert rec.frame_time_s is None
    assert rec.relpath.startswith(f"{item_id}/thumbnail/")
    assert rec.relpath.endswith(".jpg")
    assert rec.path == root / rec.relpath
    assert rec.path.is_file()
    with store.open(rec.relpath) as handle:
        assert handle.read() == b"jpeg"
    assert store.read_bytes(rec.relpath) == b"jpeg"
    assert store.exists(rec.relpath) is True
    assert store.exists(f"{item_id}/thumbnail/missing.jpg") is False
    with pytest.raises(FileNotFoundError):
        store.open(f"{item_id}/thumbnail/missing.jpg")

    other_item = uuid.uuid4()
    frame = store.save_bytes(
        str(other_item),
        "sampled_frame",
        b"pngdata",
        suffix=".PNG",
        frame_time_s=1.2345,
    )
    assert frame.kind == "sampled_frame"
    assert frame.frame_time_s == 1.2345
    assert frame.relpath.startswith(f"{other_item}/sampled_frame/")
    assert frame.relpath.endswith(".png")
    poster = store.save_bytes(other_item, "poster", b"poster", suffix=".jpg")
    proxy = store.save_bytes(other_item, "video_proxy", b"mp4bytes", suffix=".mp4")

    records = store.list_item(other_item)
    assert len(records) == 3
    assert store.list_item(str(other_item)) == records
    assert {record.kind for record in records} == {
        "sampled_frame",
        "poster",
        "video_proxy",
    }
    listed_frame = next(record for record in records if record.kind == "sampled_frame")
    assert listed_frame.relpath == frame.relpath
    assert listed_frame.frame_time_s == 1.2345
    assert listed_frame.frame_time == 1.2345
    assert listed_frame.sha256 == frame.sha256
    assert listed_frame.size == len(b"pngdata")
    assert set(store.kinds(other_item)) == {"sampled_frame", "poster", "video_proxy"}
    assert store.list_item(uuid.uuid4()) == []

    second_thumb = store.save_bytes(item_id, "thumbnail", b"jpeg2", suffix=".jpg")
    assert second_thumb.relpath != rec.relpath
    assert len(store.list_item(item_id)) == 2

    store.delete_item(item_id)
    assert not rec.path.exists() and not second_thumb.path.exists()
    assert store.list_item(item_id) == []
    assert store.exists(rec.relpath) is False
    with pytest.raises(FileNotFoundError):
        store.open(rec.relpath)
    # Deleting an item twice is safe; other items are untouched.
    store.delete_item(item_id)
    assert poster.path.exists() and proxy.path.exists()
    assert len(store.list_item(other_item)) == 3


def test_artifact_store_blocks_traversal_unknown_kinds_and_bad_suffixes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "derived"
    store = ArtifactStore(root, max_bytes=1024)
    item_id = uuid.uuid4()
    rec = store.save_bytes(item_id, "thumbnail", b"ok", suffix=".jpg")

    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    unsafe_paths = [
        "../../etc/passwd",
        "/etc/passwd",
        str(outside),
        f"{item_id}/../../{tmp_path.name}/secret.txt",
        f"{item_id}/thumbnail/../../../secret.txt",
        "",
        ".",
        "..",
        "a\\b",
        f"{item_id}/thumbnail/bad\x00.jpg",
    ]
    for bad_path in unsafe_paths:
        with pytest.raises(ValueError):
            store.open(bad_path)
        with pytest.raises(ValueError):
            store.read_bytes(bad_path)
        with pytest.raises(ValueError):
            store.exists(bad_path)

    # A symlink inside the derived root must not escape the root.
    symlink_item = uuid.uuid4()
    symlink_dir = root / str(symlink_item) / "thumbnail"
    symlink_dir.mkdir(parents=True)
    symlink_path = symlink_dir / "evil.jpg"
    symlink_path.symlink_to(outside)
    with pytest.raises(ValueError):
        store.open(f"{symlink_item}/thumbnail/evil.jpg")

    # A symlinked item directory must be rejected before creating any dirs.
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    escaped_item = uuid.uuid4()
    (root / str(escaped_item)).symlink_to(outside_dir, target_is_directory=True)
    with pytest.raises(ValueError):
        store.save_bytes(escaped_item, "thumbnail", b"x", suffix=".jpg")
    assert list(outside_dir.rglob("*")) == []

    bad_item_ids: list[Any] = ["../evil", "not-a-uuid", "", "/tmp/evil", 123]
    for bad_item in bad_item_ids:
        with pytest.raises((ValueError, TypeError)):
            store.save_bytes(bad_item, "thumbnail", b"x", suffix=".jpg")

    for bad_kind in ["original", "source", "full_media", "", "../thumbnail", "Thumbnail"]:
        with pytest.raises(ValueError):
            store.save_bytes(item_id, bad_kind, b"x", suffix=".jpg")

    for bad_suffix in [".exe", ".txt", "jpg", "../.jpg", ".jpg/../../x", ""]:
        with pytest.raises(ValueError):
            store.save_bytes(item_id, "thumbnail", b"x", suffix=bad_suffix)
    with pytest.raises(ValueError):
        store.save_bytes(item_id, "video_proxy", b"x", suffix=".jpg")
    with pytest.raises(ValueError):
        store.save_bytes(item_id, "thumbnail", b"x", suffix=".mp4")

    # No originals API exists, and no rejected write created extra files.
    assert "original" not in ALLOWED_KINDS
    assert not hasattr(store, "save_original")
    assert not hasattr(store, "save_file")
    assert len(store.list_item(item_id)) == 1
    assert store.read_bytes(rec.relpath) == b"ok"
    assert outside.read_text() == "secret"


def test_artifact_store_enforces_max_bytes_and_cleans_up_failed_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "derived"
    store = ArtifactStore(root, max_bytes=8)
    item_id = uuid.uuid4()
    ok = store.save_bytes(item_id, "thumbnail", b"12345678", suffix=".jpg")

    with pytest.raises(ValueError):
        store.save_bytes(item_id, "thumbnail", b"123456789", suffix=".jpg")
    assert len(store.list_item(item_id)) == 1

    # Per-call limit can tighten but never loosen the store limit.
    with pytest.raises(ValueError):
        store.save_bytes(
            item_id, "thumbnail", b"12345", suffix=".jpg", max_bytes=4
        )
    with pytest.raises(ValueError):
        store.save_bytes(
            item_id, "thumbnail", b"123456789", suffix=".jpg", max_bytes=100
        )
    with pytest.raises(ValueError):
        ArtifactStore(root, max_bytes=0)
    with pytest.raises(ValueError):
        store.save_bytes(item_id, "thumbnail", b"1", suffix=".jpg", max_bytes=0)
    with pytest.raises(ValueError):
        store.save_bytes(
            item_id,
            "thumbnail",
            b"1",
            suffix=".jpg",
            frame_time_s=float("nan"),
        )

    def fail_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("app.worker.artifacts.os.replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        store.save_bytes(item_id, "poster", b"abc", suffix=".jpg")

    assert len(store.list_item(item_id)) == 1
    files = [path for path in root.rglob("*") if path.is_file()]
    assert files == [ok.path]
    assert not [path for path in root.rglob("*") if path.name.startswith(".tmp-")]


def test_artifact_store_normalizes_negative_zero_frame_time(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "derived", max_bytes=100)
    item_id = uuid.uuid4()
    rec = store.save_bytes(
        item_id, "sampled_frame", b"frame", suffix=".jpg", frame_time_s=-0.0
    )
    assert rec.frame_time_s == 0.0
    assert math.copysign(1.0, rec.frame_time_s) > 0
    listed = store.list_item(item_id)
    assert len(listed) == 1
    assert listed[0].frame_time_s == 0.0
    assert math.copysign(1.0, listed[0].frame_time_s) > 0


# ---------------------------------------------------------------------------
# Analyzer contract
# ---------------------------------------------------------------------------


def test_l2_normalize_and_validation_helpers() -> None:
    assert l2_normalize([3, 4]) == pytest.approx([0.6, 0.8])
    for bad in ([], [0, 0], [float("nan"), 1], [float("inf"), 1]):
        with pytest.raises(ValueError):
            l2_normalize(bad)

    normalized = validate_embedding(_unit_vector())
    assert len(normalized) == 512
    assert _norm(normalized) == pytest.approx(1.0)
    for bad_vector in (
        [1.0] * 10,
        [2.0] + [0.0] * 511,
        [float("nan")] + [0.0] * 511,
        [float("inf")] + [0.0] * 511,
    ):
        with pytest.raises(ValueError):
            validate_embedding(bad_vector)

    good = FaceDetection(
        bbox=(0.1, 0.2, 0.3, 0.4), score=0.9, embedding=_unit_vector()
    )
    validated = validate_face_detections([good])
    assert len(validated) == 1
    assert validated[0].bbox == (0.1, 0.2, 0.3, 0.4)
    assert validated[0].score == 0.9
    assert _norm(validated[0].embedding) == pytest.approx(1.0)

    bad_detections = [
        FaceDetection(bbox=(0.1, 0.2), score=0.9, embedding=_unit_vector()),
        FaceDetection(
            bbox=(0.1, 0.2, 0.3, 0.4), score=1.5, embedding=_unit_vector()
        ),
        FaceDetection(
            bbox=(-0.1, 0.2, 0.3, 0.4), score=0.9, embedding=_unit_vector()
        ),
        FaceDetection(
            bbox=(0.1, 0.2, 0.3, 0.4), score=0.9, embedding=[1.0] * 10
        ),
        FaceDetection(
            bbox=(0.1, 0.2, 0.3, 0.4),
            score=0.9,
            embedding=[2.0] + [0.0] * 511,
        ),
    ]
    for bad_detection in bad_detections:
        with pytest.raises(ValueError):
            validate_face_detections([bad_detection])


def test_fake_analyzer_is_deterministic_normalized_and_configurable() -> None:
    default = FakeAnalyzer()
    assert isinstance(default, MediaAnalyzer)

    image_one = default.embed_image(b"image-one")
    image_one_again = default.embed_image(b"image-one")
    image_two = default.embed_image(b"image-two")
    assert len(image_one) == 512
    assert _norm(image_one) == pytest.approx(1.0)
    assert image_one == image_one_again
    assert image_one != image_two
    validate_embedding(image_one)

    text_one = default.embed_text("church event")
    text_one_again = default.embed_text("church event")
    text_two = default.embed_text("different")
    assert len(text_one) == 512
    assert _norm(text_one) == pytest.approx(1.0)
    assert text_one == text_one_again
    assert text_one != text_two

    # Empty text still yields a valid deterministic unit vector.
    empty_text = default.embed_text("")
    assert len(empty_text) == 512
    assert _norm(empty_text) == pytest.approx(1.0)

    caption = default.caption(b"image-one")
    assert isinstance(caption, str) and caption
    assert caption == default.caption(b"image-one")
    assert default.detect_faces(b"image-one") == []

    class FakeImage:
        def __init__(self, data: bytes) -> None:
            self.data = data

        def tobytes(self) -> bytes:
            return self.data

    assert default.embed_image(FakeImage(b"image-one")) == image_one

    assert FakeAnalyzer(caption="fixed caption").caption(b"x") == "fixed caption"
    assert (
        FakeAnalyzer(caption=lambda img: f"len={len(img)}").caption(b"abcd")
        == "len=4"
    )
    mapping = FakeAnalyzer(
        caption={hashlib.sha256(b"img").hexdigest(): "mapped caption"}
    )
    assert mapping.caption(b"img") == "mapped caption"
    fallback = mapping.caption(b"other")
    assert isinstance(fallback, str) and fallback

    detection = FaceDetection(
        bbox=(0.1, 0.2, 0.3, 0.4), score=0.95, embedding=_unit_vector()
    )
    configured = FakeAnalyzer(caption="x", detections=[detection])
    got = configured.detect_faces(b"img")
    assert len(got) == 1
    assert got[0].bbox == (0.1, 0.2, 0.3, 0.4)
    assert got[0].score == 0.95
    assert _norm(got[0].embedding) == pytest.approx(1.0)

    callable_detections = FakeAnalyzer(
        detections=lambda img: [
            FaceDetection(
                bbox=(0.0, 0.0, 0.5, 0.5), score=0.8, embedding=_unit_vector()
            )
        ]
    )
    assert len(callable_detections.detect_faces(b"anything")) == 1

    invalid_detection = FakeAnalyzer(
        detections=[
            FaceDetection(
                bbox=(0.1, 0.2, 0.3, 0.4), score=0.9, embedding=[2.0] + [0.0] * 511
            )
        ]
    )
    with pytest.raises(ValueError):
        invalid_detection.detect_faces(b"img")


def test_local_model_analyzer_sets_offline_flags_without_eager_imports_or_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)

    real_import = builtins.__import__
    blocked = {"transformers", "torch", "insightface", "PIL"}

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in blocked:
            raise AssertionError(f"eager import attempted: {name}")
        return real_import(name, *args, **kwargs)

    def blocked_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted during analyzer construction")

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(socket, "socket", blocked_socket)

    settings = Settings(_env_file=None)
    analyzer = LocalModelAnalyzer(settings)
    assert isinstance(analyzer, MediaAnalyzer)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert analyzer.settings is settings
    assert analyzer.model_versions == {
        "embedding_model": settings.model_embedding_id,
        "embedding_version": settings.model_embedding_version,
        "caption_model": settings.model_caption_id,
        "caption_prompt_version": settings.model_caption_prompt_version,
        "face_model": settings.model_face_id,
        "face_version": settings.model_face_version,
        "device": settings.model_device,
    }


@pytest.mark.parametrize("field", ["model_embedding_id", "model_caption_id", "model_face_id"])
@pytest.mark.parametrize(
    "value",
    ["https://api.example.com/model", "http://localhost:11434/v1", "s3://bucket/model"],
)
def test_local_model_analyzer_refuses_external_endpoints(
    field: str, value: str
) -> None:
    settings = Settings(_env_file=None, **{field: value})
    with pytest.raises(ModelConfigurationError):
        LocalModelAnalyzer(settings)


@pytest.mark.parametrize("field", ["model_embedding_id", "model_caption_id", "model_face_id"])
def test_local_model_analyzer_refuses_empty_model_ids(field: str) -> None:
    with pytest.raises(ModelConfigurationError):
        LocalModelAnalyzer(Settings(_env_file=None, **{field: "   "}))


def test_local_model_analyzer_missing_local_model_files_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blocked_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked_socket)
    missing = tmp_path / "missing-model"
    settings = Settings(
        _env_file=None,
        model_embedding_id=str(missing / "embedding"),
        model_caption_id=str(missing / "caption"),
        model_face_id=str(missing / "face"),
    )
    analyzer = LocalModelAnalyzer(settings)

    for call in (
        lambda: analyzer.embed_text("hello"),
        lambda: analyzer.embed_image(b"image"),
    ):
        with pytest.raises(ModelConfigurationError) as exc_info:
            call()
        message = str(exc_info.value).lower()
        assert "local" in message
        assert "not found" in message or "missing" in message or "provision" in message

    with pytest.raises(ModelConfigurationError) as caption_exc:
        analyzer.caption(b"image")
    assert "not found" in str(caption_exc.value).lower()
    with pytest.raises(ModelConfigurationError) as face_exc:
        analyzer.detect_faces(b"image")
    assert "not found" in str(face_exc.value).lower()


def test_local_model_analyzer_default_logical_models_fail_closed_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def blocked_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked_socket)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    settings = Settings(_env_file=None)
    analyzer = LocalModelAnalyzer(settings)
    assert os.environ["HF_HUB_OFFLINE"] == "1"

    with pytest.raises(ModelConfigurationError):
        analyzer.embed_text("hello")
    with pytest.raises(ModelConfigurationError):
        analyzer.caption(b"image")
    with pytest.raises(ModelConfigurationError):
        analyzer.detect_faces(b"image")


def test_local_model_analyzer_normalizes_unnormalized_clip_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_dir = tmp_path / "embedding-model"
    model_dir.mkdir()

    class FakeTensor:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def to(self, device: str) -> "FakeTensor":
            return self

        def detach(self) -> "FakeTensor":
            return self

        def cpu(self) -> "FakeTensor":
            return self

        def tolist(self) -> list[float]:
            return list(self._values)

    class FakeBatch:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def __getitem__(self, index: int) -> FakeTensor:
            assert index == 0
            return FakeTensor(self._values)

    class FakeCLIPModel:
        image_vector = [3.0, 4.0] + [0.0] * 510
        text_vector = [0.0, 5.0, 12.0] + [0.0] * 509

        @classmethod
        def from_pretrained(
            cls, source: str, *, local_files_only: bool = False
        ) -> "FakeCLIPModel":
            assert local_files_only is True
            return cls()

        def to(self, device: str) -> "FakeCLIPModel":
            return self

        def eval(self) -> "FakeCLIPModel":
            return self

        def get_image_features(self, **inputs: Any) -> FakeBatch:
            return FakeBatch(self.image_vector)

        def get_text_features(self, **inputs: Any) -> FakeBatch:
            return FakeBatch(self.text_vector)

    class FakeCLIPProcessor:
        @classmethod
        def from_pretrained(
            cls, source: str, *, local_files_only: bool = False
        ) -> "FakeCLIPProcessor":
            assert local_files_only is True
            return cls()

        def __call__(self, *args: Any, **kwargs: Any) -> dict[str, FakeTensor]:
            return {"pixel_values": FakeTensor([1.0])}

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.CLIPModel = FakeCLIPModel  # type: ignore[attr-defined]
    fake_transformers.CLIPProcessor = FakeCLIPProcessor  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: contextlib.nullcontext()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    settings = Settings(_env_file=None, model_embedding_id=str(model_dir))
    analyzer = LocalModelAnalyzer(settings)

    image_vector = analyzer.embed_image(object())
    assert len(image_vector) == 512
    assert image_vector[:2] == pytest.approx([0.6, 0.8])
    assert _norm(image_vector) == pytest.approx(1.0)
    validate_embedding(image_vector)

    text_vector = analyzer.embed_text("hello")
    expected_norm = math.sqrt(5.0**2 + 12.0**2)
    assert len(text_vector) == 512
    assert text_vector[:3] == pytest.approx(
        [0.0, 5.0 / expected_norm, 12.0 / expected_norm]
    )
    assert _norm(text_vector) == pytest.approx(1.0)
    validate_embedding(text_vector)


def _install_fake_insightface(
    monkeypatch: pytest.MonkeyPatch, face_analysis_cls: type
) -> types.ModuleType:
    module = types.ModuleType("insightface")
    app_module = types.ModuleType("insightface.app")
    app_module.FaceAnalysis = face_analysis_cls  # type: ignore[attr-defined]
    module.app = app_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", module)
    monkeypatch.setitem(sys.modules, "insightface.app", app_module)
    return module


def test_local_model_analyzer_resolves_face_pack_root_without_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    insight_root = tmp_path / "insightface"
    pack = insight_root / "models" / "buffalo_l"
    pack.mkdir(parents=True)
    (pack / "det_10g.onnx").write_bytes(b"onnx-detection")
    (pack / "w600k_r50.onnx").write_bytes(b"onnx-recognition")

    calls: list[dict[str, Any]] = []

    class StubFaceAnalysis:
        def __init__(
            self,
            name: str,
            root: str,
            allowed_modules: list[str],
            providers: list[str],
        ) -> None:
            resolved = Path(os.path.join(root, "models", name))
            assert resolved == pack.resolve()
            assert resolved.is_dir()
            assert sorted(resolved.glob("*.onnx"))
            calls.append(
                {
                    "name": name,
                    "root": root,
                    "allowed_modules": allowed_modules,
                    "providers": providers,
                }
            )
            self.models = {"detection": object(), "recognition": object()}

        def prepare(self, ctx_id: int, det_size: tuple[int, int]) -> None:
            calls.append({"prepared": (ctx_id, det_size)})

    _install_fake_insightface(monkeypatch, StubFaceAnalysis)
    analyzer = LocalModelAnalyzer(
        Settings(_env_file=None, model_face_id=str(pack))
    )
    analyzer._ensure_face_loaded()
    assert calls[0] == {
        "name": "buffalo_l",
        "root": str(insight_root),
        "allowed_modules": ["detection", "recognition"],
        "providers": ["CPUExecutionProvider"],
    }
    assert calls[1] == {"prepared": (-1, (640, 640))}
    assert analyzer._face_app is not None
    analyzer._ensure_face_loaded()
    assert len(calls) == 2


def test_local_model_analyzer_resolves_direct_face_pack_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pack = tmp_path / "face-pack"
    pack.mkdir()
    (pack / "model.onnx").write_bytes(b"onnx")
    calls: list[dict[str, str]] = []

    class StubFaceAnalysis:
        def __init__(
            self,
            name: str,
            root: str,
            allowed_modules: list[str],
            providers: list[str],
        ) -> None:
            resolved = Path(os.path.join(root, "models", name))
            assert resolved == pack.resolve()
            calls.append({"root": root, "name": name})
            self.models = {"detection": object(), "recognition": object()}

        def prepare(self, ctx_id: int, det_size: tuple[int, int]) -> None:
            pass

    _install_fake_insightface(monkeypatch, StubFaceAnalysis)
    analyzer = LocalModelAnalyzer(
        Settings(_env_file=None, model_face_id=str(pack))
    )
    analyzer._ensure_face_loaded()
    assert len(calls) == 1
    assert Path(os.path.join(calls[0]["root"], "models", calls[0]["name"])) == pack.resolve()


def test_local_model_analyzer_face_missing_local_files_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pack = tmp_path / "insightface" / "models" / "empty_pack"
    pack.mkdir(parents=True)
    constructed: list[bool] = []

    class StubFaceAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            constructed.append(True)
            raise AssertionError("must not construct without local model files")

    _install_fake_insightface(monkeypatch, StubFaceAnalysis)
    analyzer = LocalModelAnalyzer(
        Settings(_env_file=None, model_face_id=str(pack))
    )
    with pytest.raises(ModelConfigurationError) as exc_info:
        analyzer.detect_faces(object())
    message = str(exc_info.value).lower()
    assert "onnx" in message
    assert "provision" in message
    assert constructed == []
    assert analyzer._face_app is None


def test_local_model_analyzer_face_missing_required_modules_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pack = tmp_path / "insightface" / "models" / "partial_pack"
    pack.mkdir(parents=True)
    (pack / "det_only.onnx").write_bytes(b"onnx")
    prepared: list[bool] = []

    class StubFaceAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.models = {"detection": object()}

        def prepare(self, ctx_id: int, det_size: tuple[int, int]) -> None:
            prepared.append(True)

    _install_fake_insightface(monkeypatch, StubFaceAnalysis)
    analyzer = LocalModelAnalyzer(
        Settings(_env_file=None, model_face_id=str(pack))
    )
    with pytest.raises(ModelConfigurationError) as exc_info:
        analyzer.detect_faces(object())
    message = str(exc_info.value).lower()
    assert "recognition" in message
    assert prepared == []
    assert analyzer._face_app is None


# ---------------------------------------------------------------------------
# Burst transport protocol
# ---------------------------------------------------------------------------


def test_burst_transport_protocol_shape() -> None:
    class FakeUpload:
        def __init__(self) -> None:
            self.calls: list[tuple[Any, ...]] = []

        def push_artifact(
            self,
            job_id: uuid.UUID | str,
            kind: str,
            filename: str,
            content: BinaryIO,
        ) -> str:
            data = content.read()
            self.calls.append(("push", job_id, kind, filename, data))
            return f"/internal/burst/jobs/{job_id}/artifacts/{kind}/{filename}"

    class FakeTransport(FakeUpload):
        def complete_job(self, job_id: uuid.UUID | str, payload: dict[str, Any]) -> None:
            self.calls.append(("complete", job_id, payload))

        def fail_job(self, job_id: uuid.UUID | str, error: str) -> None:
            self.calls.append(("fail", job_id, error))

    upload = FakeUpload()
    assert isinstance(upload, ArtifactUpload)
    assert not isinstance(upload, BurstTransport)

    transport = FakeTransport()
    assert isinstance(transport, ArtifactUpload)
    assert isinstance(transport, BurstTransport)

    job_id = uuid.uuid4()
    url = transport.push_artifact(
        job_id, "thumbnail", "thumb.jpg", io.BytesIO(b"jpeg")
    )
    assert isinstance(url, str)
    assert "thumbnail" in url and "thumb.jpg" in url
    transport.complete_job(job_id, {"annotation_count": 1})
    transport.fail_job(job_id, "boom")

    assert transport.calls[0] == ("push", job_id, "thumbnail", "thumb.jpg", b"jpeg")
    assert transport.calls[1] == ("complete", job_id, {"annotation_count": 1})
    assert transport.calls[2] == ("fail", job_id, "boom")


# ---------------------------------------------------------------------------
# Worker configuration
# ---------------------------------------------------------------------------


def test_worker_config_defaults_and_env_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.job_stale_seconds == 1800
    assert tuple(defaults.job_retry_backoff_seconds) == (60, 300, 1800)
    assert defaults.artifact_max_bytes > 0

    monkeypatch.setenv("JOB_STALE_SECONDS", "42")
    monkeypatch.setenv("JOB_RETRY_BACKOFF_SECONDS", "5,10,20")
    monkeypatch.setenv("ARTIFACT_MAX_BYTES", "12345")
    try:
        get_settings.cache_clear()
        loaded = get_settings()
        assert loaded.job_stale_seconds == 42
        assert tuple(loaded.job_retry_backoff_seconds) == (5, 10, 20)
        assert loaded.artifact_max_bytes == 12345
    finally:
        get_settings.cache_clear()
