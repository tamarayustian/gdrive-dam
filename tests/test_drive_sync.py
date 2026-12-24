"""Offline tests for Drive source abstraction, sync service and polling loop."""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from app.config import Settings, get_settings
from app.drive.base import DriveChange, DriveItemInfo, DriveTokenExpired
from app.drive.google import (
    DriveConfigurationError,
    DriveResponseError,
    GoogleDriveSource,
    _GoogleDownloadStream,
)
from app.drive.loop import DriveSyncLoop, run_forever
from app.drive.sync import (
    DatabaseJobQueue,
    SyncService,
    SyncStats,
)
from app.main import app
from app.worker.artifacts import ArtifactStore, ArtifactValidationError
from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveSyncState,
    FaceCluster,
    FaceClusterMember,
    FaceObservation,
    Job,
    MediaArtifact,
)

# ---------------------------------------------------------------------------
# Test fakes / builders
# ---------------------------------------------------------------------------


def _iso(value: str = "2026-01-02T03:04:05Z") -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def jpg(file_id: str, *, rev: str = "1", drive_id: str = "drive-main", **kwargs: Any) -> DriveItemInfo:
    defaults: dict[str, Any] = {
        "file_id": file_id,
        "drive_id": drive_id,
        "name": f"{file_id}.jpg",
        "mime": "image/jpeg",
        "size": 1024,
        "created_time": _iso(),
        "modified_time": _iso(),
        "revision": rev,
        "md5": f"md5-{file_id}-{rev}",
        "parent_path": "/Media",
        "trashed": False,
    }
    defaults.update(kwargs)
    return DriveItemInfo(**defaults)


def mp4(file_id: str, *, rev: str = "1", drive_id: str = "drive-main", **kwargs: Any) -> DriveItemInfo:
    defaults = jpg(
        file_id,
        rev=rev,
        drive_id=drive_id,
        name=f"{file_id}.mp4",
        mime="video/mp4",
        size=4096,
        **kwargs,
    )
    return defaults


def pdf(file_id: str, *, drive_id: str = "drive-main", **kwargs: Any) -> DriveItemInfo:
    defaults: dict[str, Any] = {
        "file_id": file_id,
        "drive_id": drive_id,
        "name": f"{file_id}.pdf",
        "mime": "application/pdf",
        "size": 500,
        "created_time": _iso(),
        "modified_time": _iso(),
        "revision": "doc-1",
        "md5": f"md5-{file_id}",
        "parent_path": "/Docs",
        "trashed": False,
    }
    defaults.update(kwargs)
    return DriveItemInfo(**defaults)


def trashed(item: DriveItemInfo) -> DriveItemInfo:
    return replace(item, trashed=True)


class FakeDriveSource:
    """In-memory, paginated fake of the DriveSource protocol."""

    def __init__(self, *, page_size: int = 2, change_page_size: int | None = None) -> None:
        self.drives: dict[str, dict[str, DriveItemInfo]] = {}
        self.changes: dict[str, list[DriveChange]] = {}
        self.page_size = page_size
        self.change_page_size = change_page_size
        self.download_calls: list[str] = []
        self.list_calls: list[tuple[str, str | None]] = []
        self.change_calls: list[tuple[str, str]] = []
        self.start_token_calls: list[str] = []
        self.fail_list_drives: set[str] = set()
        self.fail_changes_drives: set[str] = set()
        self.expire_changes_drives: set[str] = set()
        self.fail_start_token_drives: set[str] = set()
        self.fail_list_after_page: dict[str, int] = {}

    def _ensure(self, drive_id: str) -> None:
        self.drives.setdefault(drive_id, {})
        self.changes.setdefault(drive_id, [])

    def add(self, item: DriveItemInfo) -> None:
        """Add/replace a snapshot item without recording a delta change."""
        self._ensure(item.drive_id)
        self.drives[item.drive_id][item.file_id] = item

    def upload(self, item: DriveItemInfo) -> None:
        """Simulate creating/updating a file, recording an upsert change."""
        self._ensure(item.drive_id)
        self.drives[item.drive_id][item.file_id] = item
        self.changes[item.drive_id].append(
            DriveChange(kind="upsert", item=item, file_id=item.file_id)
        )

    def delete(self, drive_id: str, file_id: str) -> None:
        self._ensure(drive_id)
        self.drives[drive_id].pop(file_id, None)
        self.changes[drive_id].append(
            DriveChange(kind="delete", item=None, file_id=file_id)
        )

    def remove_without_change(self, drive_id: str, file_id: str) -> None:
        self._ensure(drive_id)
        self.drives[drive_id].pop(file_id, None)

    # DriveSource protocol -------------------------------------------------

    def list_media(
        self, drive_id: str, page_token: str | None = None
    ) -> tuple[list[DriveItemInfo], str | None]:
        if drive_id in self.fail_list_drives:
            raise RuntimeError(f"list failed for {drive_id}")
        self._ensure(drive_id)
        self.list_calls.append((drive_id, page_token))
        offset = 0 if page_token is None else int(page_token.removeprefix("list:"))
        if page_token is not None:
            page_index = offset // self.page_size
            if page_index >= self.fail_list_after_page.get(drive_id, 10**9):
                raise RuntimeError(f"list failed mid-pagination for {drive_id}")
        items = list(self.drives[drive_id].values())
        page = items[offset : offset + self.page_size]
        next_offset = offset + self.page_size
        next_token = f"list:{next_offset}" if next_offset < len(items) else None
        return page, next_token

    def get_changes(
        self, drive_id: str, start_page_token: str
    ) -> tuple[list[DriveChange], str | None]:
        if drive_id in self.expire_changes_drives:
            self.expire_changes_drives.discard(drive_id)
            raise DriveTokenExpired(f"page token expired for {drive_id}")
        if drive_id in self.fail_changes_drives:
            raise RuntimeError(f"changes failed for {drive_id}")
        self._ensure(drive_id)
        self.change_calls.append((drive_id, start_page_token))
        offset = int(start_page_token.removeprefix("change:"))
        all_changes = self.changes[drive_id]
        if self.change_page_size is None:
            return list(all_changes[offset:]), f"change:{len(all_changes)}"
        # The protocol returns a full batch plus the next start token; a
        # paginated source still has to return everything it fetched.
        batch = all_changes[offset : offset + self.change_page_size]
        next_index = offset + len(batch)
        return list(batch), f"change:{next_index}"

    def get_start_page_token(self, drive_id: str) -> str:
        if drive_id in self.fail_start_token_drives:
            raise RuntimeError(f"start token failed for {drive_id}")
        self._ensure(drive_id)
        self.start_token_calls.append(drive_id)
        return f"change:{len(self.changes[drive_id])}"

    def download(self, file_id: str) -> BinaryIO:
        self.download_calls.append(file_id)
        return io.BytesIO(b"original-bytes")


@dataclass
class FakeQueue:
    jobs: list[SimpleNamespace] = field(default_factory=list)
    enqueue_calls: int = 0
    fail_next: bool = False

    def enqueue(
        self,
        type: str,
        payload: dict[str, Any],
        *,
        dedupe_key: str | None = None,
        max_attempts: int = 3,
    ) -> SimpleNamespace | None:
        self.enqueue_calls += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("queue unavailable")
        if dedupe_key is not None:
            for existing in self.jobs:
                if existing.dedupe_key == dedupe_key:
                    return existing
        job = SimpleNamespace(
            type=type,
            payload=payload,
            dedupe_key=dedupe_key,
            max_attempts=max_attempts,
        )
        self.jobs.append(job)
        return job


@pytest.fixture
def fake_source() -> FakeDriveSource:
    return FakeDriveSource()


@pytest.fixture
def queue() -> FakeQueue:
    return FakeQueue()


def _get_state(db_session, drive_id: str = "drive-main") -> DriveSyncState | None:
    db_session.expire_all()
    return db_session.get(DriveSyncState, drive_id)


def _items(db_session) -> dict[str, DriveItem]:
    db_session.expire_all()
    return {
        item.drive_file_id: item
        for item in db_session.scalars(select(DriveItem)).all()
    }


def _seed_derived(db_session, item: DriveItem) -> None:
    """Attach searchable derived rows + embedding to simulate a ready item."""
    item.status = "ready"
    item.indexed_at = _iso()
    item.visual_embedding = [0.1] * 512
    item.model_versions_json = {"embedding": "1"}
    db_session.add_all(
        [
            AutoAnnotation(
                item_id=item.id,
                description="old caption",
                embedding=[0.1] * 512,
                model="fake",
                prompt_version="1",
            ),
            FaceObservation(
                item_id=item.id,
                bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
                det_score=0.99,
                embedding=[0.2] * 512,
                model="fake-face",
            ),
            MediaArtifact(
                item_id=item.id,
                kind="thumbnail",
                path=f"{item.id}/thumbnail.jpg",
                width=480,
                height=320,
            ),
        ]
    )
    db_session.commit()


def _derived_counts(db_session, item_id) -> dict[str, int]:
    db_session.expire_all()
    return {
        "annotations": len(
            db_session.scalars(
                select(AutoAnnotation).where(AutoAnnotation.item_id == item_id)
            ).all()
        ),
        "observations": len(
            db_session.scalars(
                select(FaceObservation).where(FaceObservation.item_id == item_id)
            ).all()
        ),
        "artifacts": len(
            db_session.scalars(
                select(MediaArtifact).where(MediaArtifact.item_id == item_id)
            ).all()
        ),
    }


def _db_jobs(db_session) -> list[Job]:
    db_session.expire_all()
    return list(
        db_session.scalars(select(Job).order_by(Job.created_at, Job.id)).all()
    )


def _seed_job(
    db_session,
    dedupe_key: str,
    *,
    status: str = "succeeded",
    payload: dict[str, Any] | None = None,
) -> Job:
    job = Job(
        type="index_media",
        payload_json=payload or {},
        dedupe_key=dedupe_key,
        status=status,
        max_attempts=3,
    )
    db_session.add(job)
    db_session.commit()
    return job


class FailingQueue:
    """Wraps DatabaseJobQueue to inject one enqueue failure for rollback tests."""

    def __init__(self, inner: DatabaseJobQueue) -> None:
        self.inner = inner
        self.fail_next = False

    def enqueue(self, *args: Any, **kwargs: Any) -> Any:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("queue unavailable")
        return self.inner.enqueue(*args, **kwargs)


# ---------------------------------------------------------------------------
# full_scan
# ---------------------------------------------------------------------------


def test_full_scan_enqueues_only_media_and_dedupes(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    fake_source.add(pdf("f2"))
    fake_source.add(trashed(jpg("f3")))

    service = SyncService(db_session, fake_source, queue)
    stats = service.full_scan("drive-main")

    assert isinstance(stats, SyncStats)
    assert (stats.scanned, stats.enqueued, stats.skipped) == (3, 1, 2)
    assert stats.next_page_token == "change:0"

    assert len(queue.jobs) == 1
    job = queue.jobs[0]
    assert job.type == "index_media"
    assert job.payload == {
        "drive_file_id": "f1",
        "drive_id": "drive-main",
        "revision": "1",
    }
    assert job.dedupe_key == "index_media:f1:1"
    assert job.max_attempts == 3

    items = _items(db_session)
    assert set(items) == {"f1"}
    f1 = items["f1"]
    assert f1.media_type == "photo"
    assert f1.status == "indexing"
    assert f1.drive_id == "drive-main"
    assert f1.name == "f1.jpg"
    assert f1.mime == "image/jpeg"
    assert f1.size_bytes == 1024
    assert f1.revision == "1"
    assert f1.md5 == "md5-f1-1"
    assert f1.parent_path == "/Media"
    assert f1.created_time == _iso()
    assert f1.modified_time == _iso()

    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == "change:0"
    assert state.last_sync_at is not None
    assert state.last_full_scan_at is not None

    # No originals are downloaded or persisted by sync.
    assert fake_source.download_calls == []
    assert not settings.derived_root.exists()

    # Rerun with the same revision is a no-op.
    stats2 = service.full_scan("drive-main")
    assert (stats2.scanned, stats2.enqueued, stats2.skipped) == (3, 0, 3)
    assert len(queue.jobs) == 1
    assert queue.enqueue_calls == 1
    assert _items(db_session)["f1"].status == "indexing"

    # Simulate the pipeline having completed indexing, then a new revision.
    f1_row = _items(db_session)["f1"]
    _seed_derived(db_session, f1_row)
    fake_source.add(jpg("f1", rev="2"))

    stats3 = service.full_scan("drive-main")
    assert (stats3.scanned, stats3.enqueued, stats3.skipped) == (3, 1, 2)
    assert len(queue.jobs) == 2
    new_job = queue.jobs[1]
    assert new_job.payload["revision"] == "2"
    assert new_job.dedupe_key == "index_media:f1:2"
    assert new_job.max_attempts == 3

    f1 = _items(db_session)["f1"]
    assert f1.revision == "2"
    assert f1.status == "indexing"
    assert f1.indexed_at is None
    assert f1.visual_embedding is None
    assert f1.model_versions_json is None
    # Stale derived rows are removed immediately on revision change.
    assert _derived_counts(db_session, f1.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }


def test_full_scan_accepts_video_and_paginates(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.page_size = 1
    fake_source.add(jpg("p1", rev="1"))
    fake_source.add(mp4("v1", rev="1"))
    fake_source.add(pdf("doc1"))
    fake_source.add(trashed(mp4("v2", rev="1")))

    stats = SyncService(db_session, fake_source, queue).full_scan("drive-main")
    assert (stats.scanned, stats.enqueued, stats.skipped) == (4, 2, 2)
    assert len(fake_source.list_calls) == 4
    assert [call[1] for call in fake_source.list_calls] == [
        None,
        "list:1",
        "list:2",
        "list:3",
    ]
    assert {j.payload["drive_file_id"] for j in queue.jobs} == {"p1", "v1"}
    items = _items(db_session)
    assert items["p1"].media_type == "photo"
    assert items["v1"].media_type == "video"
    assert items["v1"].name == "v1.mp4"


def test_full_scan_soft_deletes_missing_and_trashed_and_restores(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    fake_source.add(jpg("f2", rev="1"))
    service = SyncService(db_session, fake_source, queue)

    first = service.full_scan("drive-main")
    assert (first.scanned, first.enqueued) == (2, 2)
    assert len(queue.jobs) == 2
    items_after_first = _items(db_session)
    _seed_derived(db_session, items_after_first["f1"])
    _seed_derived(db_session, items_after_first["f2"])
    f1_id = items_after_first["f1"].id
    f2_id = items_after_first["f2"].id

    # f1 disappears from the drive; f2 is now trashed and returned in listing.
    fake_source.remove_without_change("drive-main", "f1")
    fake_source.add(trashed(jpg("f2", rev="1")))

    second = service.full_scan("drive-main")
    assert (second.scanned, second.enqueued, second.skipped) == (1, 0, 1)
    assert len(queue.jobs) == 2
    items = _items(db_session)
    assert set(items) == {"f1", "f2"}
    assert items["f1"].status == "deleted"
    assert items["f2"].status == "deleted"
    for deleted in (items["f1"], items["f2"]):
        assert deleted.visual_embedding is None
        assert deleted.model_versions_json is None
        assert deleted.indexed_at is None
    assert _derived_counts(db_session, f1_id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }
    assert _derived_counts(db_session, f2_id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }

    # A new revision reappears after deletion: restore and enqueue.
    fake_source.add(jpg("f2", rev="2"))
    third = service.full_scan("drive-main")
    assert third.enqueued == 1
    assert len(queue.jobs) == 3
    assert queue.jobs[-1].dedupe_key == "index_media:f2:2"
    items = _items(db_session)
    assert items["f2"].status == "indexing"
    assert items["f2"].revision == "2"
    assert items["f1"].status == "deleted"


def test_full_scan_error_rolls_back_state_and_items(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.add(jpg("f1"))
    fake_source.add(jpg("f2"))
    fake_source.add(jpg("f3"))
    fake_source.fail_list_after_page["drive-main"] = 1

    service = SyncService(db_session, fake_source, queue)
    with pytest.raises(RuntimeError, match="mid-pagination"):
        service.full_scan("drive-main")

    assert _get_state(db_session) is None
    assert _items(db_session) == {}
    assert queue.jobs == []
    assert queue.enqueue_calls == 0


# ---------------------------------------------------------------------------
# sync_delta
# ---------------------------------------------------------------------------


def test_delta_without_token_initializes_start_token(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    stats = SyncService(db_session, fake_source, queue).sync_delta("drive-main")

    assert stats == SyncStats(0, 0, 0, "change:0")
    assert fake_source.start_token_calls == ["drive-main"]
    assert fake_source.change_calls == []
    assert queue.jobs == []
    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == "change:0"
    assert state.last_sync_at is not None
    assert state.last_full_scan_at is None


def test_delta_upsert_modify_delete_and_ignores_non_media(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    fake_source.add(jpg("gone", rev="1"))
    service = SyncService(db_session, fake_source, queue)
    initial = service.full_scan("drive-main")
    assert initial.enqueued == 2
    assert len(queue.jobs) == 2
    state_before = _get_state(db_session)
    full_scan_at = state_before.last_full_scan_at
    initial_items = _items(db_session)
    _seed_derived(db_session, initial_items["f1"])
    _seed_derived(db_session, initial_items["gone"])
    f1_id = initial_items["f1"].id
    gone_id = initial_items["gone"].id

    fake_source.upload(jpg("new", rev="1"))
    fake_source.upload(jpg("f1", rev="2"))
    fake_source.upload(pdf("doc-new"))
    fake_source.delete("drive-main", "gone")

    stats = service.sync_delta("drive-main")
    assert stats.scanned == 4
    assert stats.enqueued == 2
    assert stats.skipped == 2
    assert stats.next_page_token == "change:4"
    assert len(queue.jobs) == 4
    keys = {j.dedupe_key for j in queue.jobs}
    assert "index_media:new:1" in keys
    assert "index_media:f1:2" in keys

    items = _items(db_session)
    assert items["new"].status == "indexing"
    assert items["new"].media_type == "photo"
    assert items["f1"].status == "indexing"
    assert items["f1"].revision == "2"
    assert items["f1"].visual_embedding is None
    assert items["f1"].model_versions_json is None
    assert items["f1"].indexed_at is None
    assert items["gone"].status == "deleted"
    assert items["gone"].visual_embedding is None
    assert "doc-new" not in items
    for item_id in (f1_id, gone_id):
        assert _derived_counts(db_session, item_id) == {
            "annotations": 0,
            "observations": 0,
            "artifacts": 0,
        }

    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == "change:4"
    assert state.last_full_scan_at == full_scan_at
    assert state.last_sync_at >= state_before.last_sync_at

    # Trashed upserts from the change feed soft-delete too, and cancel pending.
    new_item = _items(db_session)["new"]
    _seed_derived(db_session, new_item)
    fake_source.upload(trashed(jpg("new", rev="2")))
    stats2 = service.sync_delta("drive-main")
    assert stats2.scanned == 1
    assert stats2.enqueued == 0
    assert stats2.next_page_token == "change:5"
    assert len(queue.jobs) == 4
    items = _items(db_session)
    assert items["new"].status == "deleted"
    assert items["new"].visual_embedding is None
    assert _derived_counts(db_session, new_item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }


def test_delta_non_media_only_and_deduped_same_revision(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    service = SyncService(db_session, fake_source, queue)
    first = service.sync_delta("drive-main")
    assert first.next_page_token == "change:0"

    fake_source.upload(pdf("d1"))
    fake_source.upload(mp4("v1", rev="1"))
    stats = service.sync_delta("drive-main")
    assert (stats.scanned, stats.enqueued, stats.skipped) == (2, 1, 1)
    assert queue.jobs[-1].payload["drive_file_id"] == "v1"

    # Same revision uploaded again in a later delta is not re-enqueued.
    fake_source.upload(mp4("v1", rev="1"))
    stats2 = service.sync_delta("drive-main")
    assert (stats2.scanned, stats2.enqueued, stats2.skipped) == (1, 0, 1)
    assert len(queue.jobs) == 1


def test_delta_errors_leave_token_untouched(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.add(jpg("f1"))
    service = SyncService(db_session, fake_source, queue)
    service.full_scan("drive-main")
    assert len(queue.jobs) == 1
    state = _get_state(db_session)
    assert state is not None
    token_before = state.page_token
    sync_before = state.last_sync_at

    # Source failure.
    fake_source.fail_changes_drives.add("drive-main")
    fake_source.upload(jpg("new", rev="1"))
    with pytest.raises(RuntimeError, match="changes failed"):
        service.sync_delta("drive-main")
    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == token_before
    assert state.last_sync_at == sync_before
    assert len(queue.jobs) == 1
    assert "new" not in _items(db_session)

    # Queue failure while processing a valid change rolls back item + state.
    fake_source.fail_changes_drives.clear()
    queue.fail_next = True
    with pytest.raises(RuntimeError, match="queue unavailable"):
        service.sync_delta("drive-main")
    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == token_before
    assert state.last_sync_at == sync_before
    assert len(queue.jobs) == 1
    assert "new" not in _items(db_session)

    # Initial token fetch failure leaves no state row behind.
    db_session.query(DriveSyncState).delete()
    db_session.commit()
    fake_source.fail_start_token_drives.add("drive-main")
    with pytest.raises(RuntimeError, match="start token failed"):
        service.sync_delta("drive-main")
    assert _get_state(db_session) is None


def test_delta_pagination_token_is_persisted(
    db_session, queue: FakeQueue
) -> None:
    source = FakeDriveSource(page_size=1, change_page_size=1)
    source.add(jpg("f1"))
    service = SyncService(db_session, source, queue)
    service.full_scan("drive-main")

    source.upload(jpg("f2"))
    source.upload(jpg("f3"))
    stats = service.sync_delta("drive-main")
    # Fake changes source returns one change and the next start token;
    # the token returned by the source is persisted.
    assert stats.scanned == 1
    assert stats.enqueued == 1
    assert stats.next_page_token == "change:1"
    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == "change:1"


def test_delta_expired_token_resets_state_and_runs_full_scan(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    service = SyncService(db_session, fake_source, queue)
    initial = service.full_scan("drive-main")
    assert initial.enqueued == 1
    state_before = _get_state(db_session)
    assert state_before is not None
    old_token = state_before.page_token
    old_full_scan = state_before.last_full_scan_at

    # A new upload happened while the stored page token became invalid.
    fake_source.upload(jpg("f2", rev="1"))
    fake_source.expire_changes_drives.add("drive-main")

    stats = service.sync_delta("drive-main")
    assert stats.scanned == 2
    assert stats.enqueued == 1
    assert stats.skipped == 1
    assert stats.next_page_token == "change:1"
    assert len(queue.jobs) == 2
    assert queue.jobs[-1].dedupe_key == "index_media:f2:1"

    state = _get_state(db_session)
    assert state is not None
    assert state.page_token != old_token
    assert state.page_token == "change:1"
    assert state.last_full_scan_at is not None
    assert state.last_full_scan_at >= old_full_scan
    items = _items(db_session)
    assert items["f1"].status == "indexing"
    assert items["f2"].status == "indexing"

    # The next delta continues from the fresh token (no retry loop).
    fake_source.upload(jpg("f3", rev="1"))
    stats2 = service.sync_delta("drive-main")
    assert stats2.enqueued == 1
    assert stats2.next_page_token == "change:2"
    assert len(queue.jobs) == 3
    assert _get_state(db_session).page_token == "change:2"


def test_run_poll_step_token_expiry_full_scan_failure_keeps_reset_state(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    settings.drive_ids = ["drive-main"]
    fake_source.add(jpg("f1", rev="1"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    first = service.run_poll_step()
    assert first["drive-main"].enqueued == 1
    state = _get_state(db_session)
    assert state is not None and state.page_token == "change:0"

    # Delta expires and fallback full scan fails transiently.
    fake_source.upload(jpg("f2", rev="1"))
    fake_source.expire_changes_drives.add("drive-main")
    fake_source.fail_list_drives.add("drive-main")
    second = service.run_poll_step()
    assert second["drive-main"] == SyncStats(0, 0, 0, None)
    state = _get_state(db_session)
    assert state is not None
    assert state.page_token is None
    assert state.last_full_scan_at is None

    # Next poll selects full scan (not the expired token) and recovers.
    fake_source.fail_list_drives.clear()
    third = service.run_poll_step()
    assert third["drive-main"].enqueued == 1
    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == "change:1"
    assert state.last_full_scan_at is not None
    assert _items(db_session)["f2"].status == "indexing"


def test_delta_queue_failure_rolls_back_derived_cleanup(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    service = SyncService(db_session, fake_source, queue)
    service.full_scan("drive-main")
    f1 = _items(db_session)["f1"]
    f1_id = f1.id
    _seed_derived(db_session, f1)

    fake_source.upload(jpg("f1", rev="2"))
    queue.fail_next = True
    with pytest.raises(RuntimeError, match="queue unavailable"):
        service.sync_delta("drive-main")

    state = _get_state(db_session)
    assert state is not None and state.page_token == "change:0"
    f1 = _items(db_session)["f1"]
    assert f1.revision == "1"
    assert f1.status == "ready"
    assert f1.indexed_at is not None
    assert f1.visual_embedding is not None
    assert f1.model_versions_json == {"embedding": "1"}
    assert _derived_counts(db_session, f1_id) == {
        "annotations": 1,
        "observations": 1,
        "artifacts": 1,
    }
    assert len(queue.jobs) == 1


@pytest.mark.parametrize("terminal_status", ["succeeded", "failed"])
def test_same_revision_restore_requeues_terminal_job(
    db_session,
    fake_source: FakeDriveSource,
    terminal_status: str,
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    jobs = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, jobs)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None and base_job.status == "queued"
    base_job.status = terminal_status
    if terminal_status == "succeeded":
        _seed_derived(db_session, item)
    else:
        item.status = "failed"
        item.last_error = "prior failure"
        db_session.commit()

    fake_source.delete("drive-main", "f1")
    deleted = service.sync_delta("drive-main")
    assert deleted.enqueued == 0
    item = _items(db_session)["f1"]
    assert item.status == "deleted"
    assert _derived_counts(db_session, item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }

    # Same revision reappears: terminal job is not enough, requeue a
    # deterministic reprocess job and move the item to indexing.
    fake_source.upload(jpg("f1", rev="1"))
    restored = service.sync_delta("drive-main")
    assert restored.enqueued == 1
    item = _items(db_session)["f1"]
    assert item.status == "indexing"
    assert item.last_error is None

    current_jobs = _db_jobs(db_session)
    by_key = {job.dedupe_key: job for job in current_jobs}
    assert set(by_key) == {
        "index_media:f1:1",
        "index_media:f1:1:reprocess:1",
    }
    assert by_key["index_media:f1:1"].status == terminal_status
    new_job = by_key["index_media:f1:1:reprocess:1"]
    assert new_job.status == "queued"
    assert new_job.type == "index_media"
    assert new_job.payload_json == {
        "drive_file_id": "f1",
        "drive_id": "drive-main",
        "revision": "1",
    }
    assert new_job.max_attempts == 3

    # The indexing item now has a live queued job; rerun does not duplicate.
    rerun = service.full_scan("drive-main")
    assert rerun.enqueued == 0
    assert len(_db_jobs(db_session)) == 2
    assert _items(db_session)["f1"].status == "indexing"


def test_trash_untrash_same_revision_requeues_and_purges_derived(
    db_session, fake_source: FakeDriveSource
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    jobs = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, jobs)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None
    base_job.status = "succeeded"
    _seed_derived(db_session, item)

    # Trash via delta change feed.
    fake_source.upload(trashed(jpg("f1", rev="1")))
    trashed_stats = service.sync_delta("drive-main")
    assert trashed_stats.enqueued == 0
    item = _items(db_session)["f1"]
    assert item.status == "deleted"
    assert item.visual_embedding is None
    assert _derived_counts(db_session, item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }

    # Untrash same revision.
    fake_source.upload(jpg("f1", rev="1"))
    restored = service.sync_delta("drive-main")
    assert restored.enqueued == 1
    item = _items(db_session)["f1"]
    assert item.status == "indexing"
    assert item.visual_embedding is None
    keys = {job.dedupe_key for job in _db_jobs(db_session)}
    assert keys == {
        "index_media:f1:1",
        "index_media:f1:1:reprocess:1",
    }
    new_job = next(
        job for job in _db_jobs(db_session)
        if job.dedupe_key == "index_media:f1:1:reprocess:1"
    )
    assert new_job.status == "queued"


@pytest.mark.parametrize("terminal_status", ["succeeded", "failed"])
def test_changed_revision_with_existing_terminal_target_job_requeues(
    db_session, fake_source: FakeDriveSource, terminal_status: str
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    jobs = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, jobs)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None
    base_job.status = "succeeded"
    _seed_derived(db_session, item)
    _seed_job(
        db_session,
        "index_media:f1:2",
        status=terminal_status,
        payload={"drive_file_id": "f1", "drive_id": "drive-main", "revision": "2"},
    )

    fake_source.add(jpg("f1", rev="2"))
    stats = service.full_scan("drive-main")
    assert stats.scanned == 1
    assert stats.enqueued == 1
    item = _items(db_session)["f1"]
    assert item.revision == "2"
    assert item.status == "indexing"
    assert item.visual_embedding is None
    assert _derived_counts(db_session, item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }
    by_key = {job.dedupe_key: job for job in _db_jobs(db_session)}
    assert by_key["index_media:f1:2"].status == terminal_status
    new_job = by_key["index_media:f1:2:reprocess:1"]
    assert new_job.status == "queued"
    assert new_job.payload_json == {
        "drive_file_id": "f1",
        "drive_id": "drive-main",
        "revision": "2",
    }


@pytest.mark.parametrize("active_status", ["queued", "running"])
def test_changed_revision_with_active_target_job_reuses_it(
    db_session, fake_source: FakeDriveSource, active_status: str
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    jobs = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, jobs)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None
    base_job.status = "succeeded"
    _seed_derived(db_session, item)
    _seed_job(
        db_session,
        "index_media:f1:2",
        status=active_status,
        payload={"drive_file_id": "f1", "drive_id": "drive-main", "revision": "2"},
    )

    fake_source.add(jpg("f1", rev="2"))
    stats = service.full_scan("drive-main")
    assert stats.enqueued == 0
    item = _items(db_session)["f1"]
    assert item.revision == "2"
    assert item.status == "indexing"
    assert item.visual_embedding is None
    assert _derived_counts(db_session, item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }
    by_key = {job.dedupe_key: job for job in _db_jobs(db_session)}
    assert set(by_key) == {"index_media:f1:1", "index_media:f1:2"}
    assert by_key["index_media:f1:2"].status == active_status

    # Re-scan sees an indexing item with a live active job: no duplicate.
    again = service.full_scan("drive-main")
    assert again.enqueued == 0
    assert len(_db_jobs(db_session)) == 2
    assert _items(db_session)["f1"].status == "indexing"


def test_same_revision_indexing_with_failed_job_requeues(
    db_session, fake_source: FakeDriveSource
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    jobs = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, jobs)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    item.status = "indexing"
    item.last_error = "old error"
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None
    base_job.status = "failed"
    db_session.commit()

    stats = service.full_scan("drive-main")
    assert stats.enqueued == 1
    item = _items(db_session)["f1"]
    assert item.status == "indexing"
    assert item.last_error is None
    by_key = {job.dedupe_key: job for job in _db_jobs(db_session)}
    assert set(by_key) == {
        "index_media:f1:1",
        "index_media:f1:1:reprocess:1",
    }
    assert by_key["index_media:f1:1"].status == "failed"
    assert by_key["index_media:f1:1:reprocess:1"].status == "queued"


def test_same_revision_failed_item_stays_failed_without_duplicate_job(
    db_session, fake_source: FakeDriveSource
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    jobs = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, jobs)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    item.status = "failed"
    item.last_error = "unsupported media"
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None
    base_job.status = "failed"
    db_session.commit()

    stats = service.full_scan("drive-main")
    assert stats.enqueued == 0
    item = _items(db_session)["f1"]
    assert item.status == "failed"
    assert item.last_error == "unsupported media"
    assert len(_db_jobs(db_session)) == 1


def test_restore_requeue_queue_failure_rolls_back(
    db_session, fake_source: FakeDriveSource
) -> None:
    fake_source.add(jpg("f1", rev="1"))
    base_queue = DatabaseJobQueue(db_session)
    service = SyncService(db_session, fake_source, base_queue)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    base_job = db_session.scalar(
        select(Job).where(Job.dedupe_key == "index_media:f1:1")
    )
    assert base_job is not None
    base_job.status = "succeeded"
    _seed_derived(db_session, item)

    fake_source.delete("drive-main", "f1")
    service.sync_delta("drive-main")
    token_after_delete = _get_state(db_session).page_token
    assert _items(db_session)["f1"].status == "deleted"

    failing_queue = FailingQueue(base_queue)
    failing_queue.fail_next = True
    failing_service = SyncService(db_session, fake_source, failing_queue)
    fake_source.upload(jpg("f1", rev="1"))
    with pytest.raises(RuntimeError, match="queue unavailable"):
        failing_service.sync_delta("drive-main")

    state = _get_state(db_session)
    assert state is not None
    assert state.page_token == token_after_delete
    item = _items(db_session)["f1"]
    assert item.status == "deleted"
    assert _derived_counts(db_session, item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }
    assert [job.dedupe_key for job in _db_jobs(db_session)] == [
        "index_media:f1:1"
    ]


# ---------------------------------------------------------------------------
# run_poll_step / DatabaseJobQueue
# ---------------------------------------------------------------------------


def test_run_poll_step_full_scan_then_delta_and_error_isolation(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings.drive_ids = ["drive-main", "drive-other"]
    fake_source.add(jpg("f1"))
    fake_source.add(jpg("other-1", drive_id="drive-other"))
    service = SyncService(db_session, fake_source, queue, settings=settings)

    first = service.run_poll_step()
    assert set(first) == {"drive-main", "drive-other"}
    assert first["drive-main"].enqueued == 1
    assert first["drive-other"].enqueued == 1
    state = _get_state(db_session, "drive-main")
    assert state is not None and state.last_full_scan_at is not None

    # Next poll uses delta and discovers the new upload automatically.
    fake_source.upload(jpg("f2"))
    second = service.run_poll_step()
    assert second["drive-main"].enqueued == 1
    assert second["drive-main"].scanned == 1
    assert second["drive-other"].enqueued == 0

    # A failure on one drive does not abort the other and does not corrupt state.
    main_token = _get_state(db_session, "drive-main").page_token
    fake_source.upload(jpg("f3"))
    fake_source.fail_changes_drives.add("drive-main")
    fake_source.upload(jpg("other-2", drive_id="drive-other"))
    third = service.run_poll_step()
    assert third["drive-main"] == SyncStats(0, 0, 0, None)
    assert third["drive-other"].enqueued == 1
    main_state = _get_state(db_session, "drive-main")
    assert main_state is not None
    assert main_state.page_token == main_token
    assert "f3" not in _items(db_session)
    assert "failed" in caplog.text or "Drive sync failed" in caplog.text


def test_run_poll_step_initial_delta_state_without_full_scan_runs_full_scan(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    fake_source.add(jpg("f1"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    init = service.sync_delta("drive-main")
    assert init.next_page_token == "change:0"
    assert _get_state(db_session).last_full_scan_at is None

    summary = service.run_poll_step()
    assert summary["drive-main"].enqueued == 1
    assert _get_state(db_session).last_full_scan_at is not None


def test_database_job_queue_dedupes_on_conflict(db_session) -> None:
    queue = DatabaseJobQueue(db_session)
    payload = {"drive_file_id": "f1", "drive_id": "drive-main", "revision": "1"}

    job = queue.enqueue(
        "index_media", payload, dedupe_key="index_media:f1:1", max_attempts=3
    )
    assert job is not None
    assert job.type == "index_media"
    assert job.payload_json == payload
    assert job.dedupe_key == "index_media:f1:1"
    assert job.status == "queued"
    assert job.max_attempts == 3
    db_session.commit()

    duplicate = queue.enqueue(
        "index_media", payload, dedupe_key="index_media:f1:1", max_attempts=3
    )
    assert duplicate is not None
    assert duplicate.id == job.id
    db_session.commit()
    rows = db_session.scalars(select(Job).where(Job.dedupe_key == "index_media:f1:1")).all()
    assert len(rows) == 1


# ---------------------------------------------------------------------------
# Loop / lifespan
# ---------------------------------------------------------------------------


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met before timeout")


def test_drive_sync_loop_start_stop_with_fake_source(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    fake_source.add(jpg("f1"))
    loop = DriveSyncLoop(
        settings,
        source=fake_source,
        queue_factory=lambda db: queue,
        poll_seconds=0.05,
    )
    assert loop.running is False
    loop.start()
    try:
        assert loop.running is True
        _wait_until(
            lambda: db_session.scalar(
                select(DriveSyncState).where(DriveSyncState.drive_id == "drive-main")
            )
            is not None,
        )
        _wait_until(lambda: len(queue.jobs) == 1)
    finally:
        loop.stop(timeout=3.0)
    assert loop.running is False
    assert queue.jobs[0].payload == {
        "drive_file_id": "f1",
        "drive_id": "drive-main",
        "revision": "1",
    }
    assert fake_source.download_calls == []
    assert not settings.derived_root.exists()

    # Stop is idempotent and loop can be started again.
    loop.stop()
    loop.start()
    try:
        assert loop.running is True
    finally:
        loop.stop(timeout=3.0)
    assert loop.running is False


def test_run_forever_returns_immediately_when_stopped(
    monkeypatch, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    stop_event = threading.Event()
    stop_event.set()
    run_forever(
        stop_event,
        settings=settings,
        source=fake_source,
        queue_factory=lambda db: queue,
        poll_seconds=0.05,
    )
    assert queue.jobs == []
    assert fake_source.list_calls == []


def test_lifespan_exposes_drive_loop_and_disabled_without_credentials(
    client: TestClient,
) -> None:
    loop = client.app.state.drive_loop
    assert isinstance(loop, DriveSyncLoop)
    assert loop.running is False
    loop.stop()


def test_lifespan_respects_drive_sync_disabled_even_with_env_credentials(
    monkeypatch,
    db_session,
    settings: Settings,
) -> None:
    settings.drive_sync_enabled = False
    settings.drive_ids = ["drive-main"]
    settings.google_service_account_file = Path("/srv/secrets/fake-service-account.json")
    settings.google_drive_access_token = "fake-token"
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr(
        "app.main.DriveSyncLoop",
        lambda cfg: DriveSyncLoop(
            cfg,
            source=FakeDriveSource(),
            queue_factory=lambda db: FakeQueue(),
            poll_seconds=0.05,
        ),
    )
    with TestClient(app, base_url="https://testserver") as test_client:
        loop = test_client.app.state.drive_loop
        assert isinstance(loop, DriveSyncLoop)
        assert loop.running is False


def test_lifespan_starts_and_stops_loop_with_injected_fake(
    monkeypatch,
    db_session,
    fake_source: FakeDriveSource,
    queue: FakeQueue,
    settings: Settings,
) -> None:
    settings.drive_ids = ["drive-main"]
    settings.google_drive_access_token = "fake-token"
    settings.drive_sync_enabled = True
    fake_source.add(jpg("f1"))

    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr(
        "app.main.DriveSyncLoop",
        lambda cfg: DriveSyncLoop(
            cfg,
            source=fake_source,
            queue_factory=lambda db: queue,
            poll_seconds=0.05,
        ),
    )
    with TestClient(app, base_url="https://testserver") as test_client:
        loop = test_client.app.state.drive_loop
        assert loop.running is True
        _wait_until(lambda: len(queue.jobs) == 1)
    assert loop.running is False
    assert queue.jobs[0].dedupe_key == "index_media:f1:1"
    assert not settings.derived_root.exists()


# ---------------------------------------------------------------------------
# GoogleDriveSource (offline, injected fake API client)
# ---------------------------------------------------------------------------


def test_google_drive_source_lazy_constructor_without_credentials(
    settings: Settings, tmp_path: Path
) -> None:
    settings.google_service_account_file = None
    settings.google_drive_access_token = ""
    source = GoogleDriveSource(settings)  # must not raise or import/network
    with pytest.raises(DriveConfigurationError, match="credentials are not configured"):
        source.get_start_page_token("drive-main")
    with pytest.raises(DriveConfigurationError, match="credentials are not configured"):
        source.list_media("drive-main")
    with pytest.raises(DriveConfigurationError, match="credentials are not configured"):
        source.get_changes("drive-main", "tok")
    with pytest.raises(DriveConfigurationError, match="credentials are not configured"):
        source.download("f1")

    missing = GoogleDriveSource(
        Settings(_env_file=None, google_service_account_file=tmp_path / "missing.json")
    )
    with pytest.raises(DriveConfigurationError, match="not found"):
        missing.list_media("drive-main")


def test_delta_trash_removes_derived_artifact_files_and_candidate_clusters(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    fake_source.add(jpg("f1"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    store = ArtifactStore(
        settings.derived_root, max_bytes=settings.artifact_max_bytes
    )
    record = store.save_bytes(
        item.id,
        "thumbnail",
        b"derived-thumbnail",
        suffix=".jpg",
        generation="gen-trash",
    )
    item.status = "ready"
    item.indexed_at = _iso()
    observation = FaceObservation(
        item_id=item.id,
        bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
        det_score=0.95,
        embedding=[0.1] * 512,
        model="fake-face",
    )
    db_session.add(observation)
    db_session.flush()
    cluster = FaceCluster(status="candidate")
    db_session.add(cluster)
    db_session.flush()
    db_session.add(
        FaceClusterMember(cluster_id=cluster.id, observation_id=observation.id)
    )
    db_session.add(
        MediaArtifact(item_id=item.id, kind="thumbnail", path=record.relpath)
    )
    db_session.commit()
    assert record.path.exists()

    fake_source.upload(trashed(jpg("f1", rev="1")))
    stats = service.sync_delta("drive-main")
    assert stats.enqueued == 0
    assert _items(db_session)["f1"].status == "deleted"
    assert not record.path.exists()
    assert store.list_item(item.id) == []
    assert _derived_counts(db_session, item.id) == {
        "annotations": 0,
        "observations": 0,
        "artifacts": 0,
    }
    assert db_session.scalar(select(func.count()).select_from(FaceCluster)) == 0


def test_delta_delete_removes_derived_artifact_files(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    fake_source.add(jpg("f2"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    service.full_scan("drive-main")
    item = _items(db_session)["f2"]
    store = ArtifactStore(
        settings.derived_root, max_bytes=settings.artifact_max_bytes
    )
    record = store.save_bytes(
        item.id,
        "thumbnail",
        b"derived-thumbnail",
        suffix=".jpg",
        generation="gen-delete",
    )
    db_session.add(
        MediaArtifact(item_id=item.id, kind="thumbnail", path=record.relpath)
    )
    db_session.commit()
    assert record.path.exists()

    fake_source.delete("drive-main", "f2")
    stats = service.sync_delta("drive-main")
    assert stats.enqueued == 0
    assert _items(db_session)["f2"].status == "deleted"
    assert not record.path.exists()
    assert store.list_item(item.id) == []


def test_cleanup_orphan_artifacts_preserves_referenced_and_skips_locked(
    db_session, engine, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    from app.worker.cleanup import cleanup_orphan_artifacts
    from app.worker.pipeline import _advisory_key

    fake_source.add(jpg("f1"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    store = ArtifactStore(
        settings.derived_root, max_bytes=settings.artifact_max_bytes
    )
    referenced = store.save_bytes(
        item.id,
        "thumbnail",
        b"referenced",
        suffix=".jpg",
        generation="keep-gen",
    )
    orphan = store.save_bytes(
        item.id,
        "thumbnail",
        b"orphan",
        suffix=".jpg",
        generation="drop-gen",
    )
    legacy_referenced = store.save_bytes(
        item.id, "poster", b"legacy-referenced", suffix=".jpg"
    )
    db_session.add_all(
        [
            MediaArtifact(
                item_id=item.id, kind="thumbnail", path=referenced.relpath
            ),
            MediaArtifact(
                item_id=item.id, kind="poster", path=legacy_referenced.relpath
            ),
        ]
    )
    db_session.commit()

    stats = cleanup_orphan_artifacts(db_session, store, item_ids=[str(item.id)])
    assert referenced.path.exists()
    assert legacy_referenced.path.exists()
    assert not orphan.path.exists()
    assert stats.generations_kept_referenced == 1
    assert stats.generations_removed == 1
    second = cleanup_orphan_artifacts(db_session, store, item_ids=[item.id])
    assert second.generations_removed == 0

    locked = store.save_bytes(
        item.id,
        "thumbnail",
        b"locked",
        suffix=".jpg",
        generation="locked-gen",
    )
    key = _advisory_key("artifact-generation", item.id, "locked-gen")
    with engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:key)"), {"key": key})
        conn.commit()
        try:
            locked_stats = cleanup_orphan_artifacts(
                db_session, store, item_ids=[item.id]
            )
            assert locked.path.exists()
            assert locked_stats.generations_skipped_locked == 1
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
            conn.commit()
    unlocked_stats = cleanup_orphan_artifacts(
        db_session, store, item_ids=[item.id]
    )
    assert not locked.path.exists()
    assert unlocked_stats.generations_removed == 1


def test_cleanup_orphan_artifacts_skips_active_burst_and_rejects_traversal(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    from app.worker.cleanup import cleanup_orphan_artifacts

    fake_source.add(jpg("f1"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    store = ArtifactStore(
        settings.derived_root, max_bytes=settings.artifact_max_bytes
    )
    burst_job = Job(
        type="index_media",
        payload_json={"drive_file_id": item.drive_file_id},
        dedupe_key="index_media:f1:1",
        status="running",
        attempts=1,
        max_attempts=3,
    )
    db_session.add(burst_job)
    db_session.commit()
    generation = f"burst-{burst_job.id.hex}-{burst_job.attempts}"
    burst_record = store.save_bytes(
        item.id,
        "thumbnail",
        b"in-flight-burst",
        suffix=".jpg",
        generation=generation,
    )
    stats = cleanup_orphan_artifacts(db_session, store, item_ids=[item.id])
    assert burst_record.path.exists()
    assert stats.generations_skipped_active == 1

    burst_job.status = "failed"
    db_session.commit()
    after = cleanup_orphan_artifacts(db_session, store, item_ids=[item.id])
    assert not burst_record.path.exists()
    assert after.generations_removed == 1

    outside = settings.derived_root.parent / "original-keep.jpg"
    outside.write_bytes(b"original")
    unrelated_dir = settings.derived_root / "not-a-uuid"
    unrelated_dir.mkdir(parents=True, exist_ok=True)
    unrelated_file = unrelated_dir / "keep.bin"
    unrelated_file.write_bytes(b"keep")
    with pytest.raises(ArtifactValidationError):
        cleanup_orphan_artifacts(db_session, store, item_ids=["../escape"])
    cleanup_orphan_artifacts(db_session, store, item_ids=None)
    assert outside.exists()
    assert unrelated_file.exists()


def test_drive_sync_loop_run_once_sweeps_orphan_artifacts(
    db_session, fake_source: FakeDriveSource, queue: FakeQueue, settings: Settings
) -> None:
    fake_source.add(jpg("f1"))
    service = SyncService(db_session, fake_source, queue, settings=settings)
    service.full_scan("drive-main")
    item = _items(db_session)["f1"]
    store = ArtifactStore(
        settings.derived_root, max_bytes=settings.artifact_max_bytes
    )
    orphan = store.save_bytes(
        item.id,
        "thumbnail",
        b"orphan",
        suffix=".jpg",
        generation="loop-orphan",
    )
    assert orphan.path.exists()
    loop = DriveSyncLoop(
        settings,
        source=fake_source,
        queue_factory=lambda db: queue,
        poll_seconds=0.05,
    )
    loop.run_once()
    assert not orphan.path.exists()


class _FakeRequest:
    def __init__(
        self, response: dict[str, Any] | None = None, *, error: Exception | None = None
    ) -> None:
        self.response = response
        self.error = error

    def execute(self) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class _FakeFilesResource:
    def __init__(self, client: "_FakeGoogleClient") -> None:
        self.client = client

    def list(self, **kwargs: Any) -> _FakeRequest:
        self.client.file_list_calls.append(kwargs)
        page = kwargs.get("pageToken", "page-1")
        return _FakeRequest(self.client.file_pages[page])

    def get(self, **kwargs: Any) -> _FakeRequest:
        self.client.file_get_calls.append(kwargs)
        return _FakeRequest(self.client.parents[kwargs["fileId"]])

    def get_media(self, **kwargs: Any) -> Any:
        self.client.media_calls.append(kwargs)
        return f"media-request:{kwargs['fileId']}"


class _FakeChangesResource:
    def __init__(self, client: "_FakeGoogleClient") -> None:
        self.client = client

    def list(self, **kwargs: Any) -> _FakeRequest:
        self.client.change_list_calls.append(kwargs)
        page = kwargs["pageToken"]
        error = self.client.change_errors.get(page)
        if error is not None:
            return _FakeRequest(error=error)
        return _FakeRequest(self.client.change_pages[page])

    def getStartPageToken(self, **kwargs: Any) -> _FakeRequest:
        self.client.start_token_calls.append(kwargs)
        return _FakeRequest({"startPageToken": self.client.start_token_value})


class _FakeGoogleClient:
    def __init__(self) -> None:
        self.file_pages: dict[str, dict[str, Any]] = {}
        self.change_pages: dict[str, dict[str, Any]] = {}
        self.change_errors: dict[str, Exception] = {}
        self.parents: dict[str, dict[str, Any]] = {}
        self.start_token_value = "start-1"
        self.file_list_calls: list[dict[str, Any]] = []
        self.file_get_calls: list[dict[str, Any]] = []
        self.change_list_calls: list[dict[str, Any]] = []
        self.start_token_calls: list[dict[str, Any]] = []
        self.media_calls: list[dict[str, Any]] = []
        self._files = _FakeFilesResource(self)
        self._changes = _FakeChangesResource(self)

    def files(self) -> _FakeFilesResource:
        return self._files

    def changes(self) -> _FakeChangesResource:
        return self._changes


def test_google_drive_source_maps_list_changes_and_tokens(
    settings: Settings,
) -> None:
    client = _FakeGoogleClient()
    raw_file = {
        "id": "g1",
        "name": "clip.jpg",
        "mimeType": "image/jpeg",
        "size": "2048",
        "createdTime": "2026-01-01T00:00:00Z",
        "modifiedTime": "2026-01-02T00:00:00Z",
        "version": "7",
        "md5Checksum": "abc123",
        "parents": ["folder-1"],
        "trashed": False,
    }
    client.file_pages = {
        "page-1": {"files": [raw_file], "nextPageToken": "page-2"},
        "page-2": {
            "files": [
                {
                    "id": "g2",
                    "name": "movie.mp4",
                    "mimeType": "video/mp4",
                    "size": "99",
                    "version": "3",
                    "md5Checksum": "def456",
                    "parents": [],
                }
            ]
        },
    }
    client.parents = {"folder-1": {"id": "folder-1", "name": "Media", "parents": []}}
    client.change_pages = {
        "start-1": {
            "changes": [
                {"changeType": "file", "fileId": "g2", "file": {**raw_file, "id": "g2"}},
                {"changeType": "file", "fileId": "gone", "removed": True},
                {
                    "changeType": "file",
                    "fileId": "trashed-file",
                    "file": {"id": "trashed-file", "name": "old.jpg", "mimeType": "image/jpeg", "trashed": True},
                },
                {"changeType": "drive", "fileId": "drive-level"},
            ],
            "nextPageToken": "change-page-2",
        },
        "change-page-2": {
            "changes": [
                {"changeType": "file", "fileId": "g3", "file": {**raw_file, "id": "g3", "parents": []}}
            ],
            "newStartPageToken": "start-2",
        },
    }

    source = GoogleDriveSource(settings, client=client)

    first_page, next_token = source.list_media("drive-main")
    assert next_token == "page-2"
    assert len(first_page) == 1
    info = first_page[0]
    assert info.file_id == "g1"
    assert info.drive_id == "drive-main"
    assert info.name == "clip.jpg"
    assert info.mime == "image/jpeg"
    assert info.size == 2048
    assert info.created_time == _iso("2026-01-01T00:00:00Z")
    assert info.modified_time == _iso("2026-01-02T00:00:00Z")
    assert info.revision == "7"
    assert info.md5 == "abc123"
    assert info.parent_path == "/Media"
    assert info.trashed is False

    second_page, next_token2 = source.list_media("drive-main", page_token="page-2")
    assert next_token2 is None
    assert second_page[0].file_id == "g2"
    assert second_page[0].mime == "video/mp4"
    assert second_page[0].revision == "3"

    list_kwargs = client.file_list_calls[0]
    assert list_kwargs["driveId"] == "drive-main"
    assert list_kwargs["supportsAllDrives"] is True
    assert list_kwargs["includeItemsFromAllDrives"] is True
    assert "image/" in list_kwargs["q"] and "video/" in list_kwargs["q"]
    assert "pageToken" not in list_kwargs
    assert client.file_list_calls[1]["pageToken"] == "page-2"

    changes, next_change_token = source.get_changes("drive-main", "start-1")
    assert next_change_token == "start-2"
    assert len(changes) == 4
    assert changes[0].kind == "upsert"
    assert changes[0].item is not None and changes[0].item.file_id == "g2"
    assert changes[1] == DriveChange(kind="delete", item=None, file_id="gone")
    assert changes[2] == DriveChange(kind="delete", item=None, file_id="trashed-file")
    assert changes[3].kind == "upsert"
    assert changes[3].item is not None and changes[3].item.file_id == "g3"

    change_kwargs = client.change_list_calls[0]
    assert change_kwargs["driveId"] == "drive-main"
    assert change_kwargs["supportsAllDrives"] is True
    assert change_kwargs["includeItemsFromAllDrives"] is True
    assert change_kwargs["includeRemoved"] is True
    assert client.change_list_calls[1]["pageToken"] == "change-page-2"

    assert source.get_start_page_token("drive-main") == "start-1"
    start_kwargs = client.start_token_calls[-1]
    assert start_kwargs["supportsAllDrives"] is True
    assert start_kwargs["driveId"] == "drive-main"


def test_google_drive_source_maps_410_and_invalid_page_token_to_token_expired(
    settings: Settings,
) -> None:
    class HttpErrorLike(Exception):
        def __init__(self, status: int, message: str) -> None:
            super().__init__(message)
            self.resp = SimpleNamespace(status=status)

    client = _FakeGoogleClient()
    client.change_errors["expired"] = HttpErrorLike(410, "Gone")
    client.change_errors["invalid"] = Exception("HttpError 400: Invalid page token")
    client.change_errors["boom"] = RuntimeError("network down")
    source = GoogleDriveSource(settings, client=client)

    with pytest.raises(DriveTokenExpired, match="expired or invalid"):
        source.get_changes("drive-main", "expired")
    with pytest.raises(DriveTokenExpired, match="expired or invalid"):
        source.get_changes("drive-main", "invalid")
    with pytest.raises(RuntimeError, match="network down"):
        source.get_changes("drive-main", "boom")


def test_google_drive_download_streams_without_temp_files(
    settings: Settings, monkeypatch, tmp_path: Path
) -> None:
    client = _FakeGoogleClient()
    source = GoogleDriveSource(settings, client=client)

    class FakeDownloader:
        def __init__(self, fd, request, chunksize=None) -> None:
            self.fd = fd
            self.request = request
            self.chunksize = chunksize
            self.chunks = [b"abc", b"def", b"ghi"]
            self.index = 0

        def next_chunk(self):
            if self.index >= len(self.chunks):
                return None, True
            chunk = self.chunks[self.index]
            self.index += 1
            self.fd.write(chunk)
            return None, self.index == len(self.chunks)

    monkeypatch.setattr(
        "app.drive.google._import_media_downloader", lambda: FakeDownloader
    )
    stream = source.download("file-1")
    assert isinstance(stream, _GoogleDownloadStream)
    assert client.media_calls == [{"fileId": "file-1", "supportsAllDrives": True}]
    assert stream.read(4) == b"abcd"
    tail = stream.read()
    assert tail == b"efghi"
    assert stream.read(10) == b""
    stream.close()
    assert not any(p.exists() for p in tmp_path.iterdir())


class _FolderFilesResource:
    def __init__(self, client: "_FolderFakeGoogleClient") -> None:
        self.client = client

    def list(self, **kwargs: Any) -> _FakeRequest:
        self.client.file_list_calls.append(kwargs)
        query = str(kwargs.get("q", ""))
        try:
            folder_id = query.split("'")[1]
        except IndexError as exc:  # pragma: no cover - test helper guard
            raise AssertionError(f"unexpected folder query: {query}") from exc
        key = (folder_id, kwargs.get("pageToken"))
        if key not in self.client.folder_pages:
            raise AssertionError(f"unexpected folder list call: {key}")
        return _FakeRequest(self.client.folder_pages[key])

    def get(self, **kwargs: Any) -> _FakeRequest:
        self.client.file_get_calls.append(kwargs)
        file_id = kwargs["fileId"]
        error = self.client.folder_errors.get(file_id)
        if error is not None:
            return _FakeRequest(error=error)
        if file_id not in self.client.folder_meta:
            raise AssertionError(f"unexpected folder metadata call: {file_id}")
        return _FakeRequest(self.client.folder_meta[file_id])

    def get_media(self, **kwargs: Any) -> Any:
        self.client.media_calls.append(kwargs)
        return f"media-request:{kwargs['fileId']}"


class _FolderFakeGoogleClient:
    def __init__(self) -> None:
        self.folder_meta: dict[str, dict[str, Any]] = {}
        self.folder_pages: dict[tuple[str, str | None], dict[str, Any]] = {}
        self.folder_errors: dict[str, Exception] = {}
        self.file_list_calls: list[dict[str, Any]] = []
        self.file_get_calls: list[dict[str, Any]] = []
        self.media_calls: list[dict[str, Any]] = []
        self._files = _FolderFilesResource(self)

    def files(self) -> _FolderFilesResource:
        return self._files


def _raw_media(
    file_id: str,
    name: str,
    mime: str = "image/jpeg",
    *,
    version: str = "1",
) -> dict[str, Any]:
    return {
        "id": file_id,
        "name": name,
        "mimeType": mime,
        "size": "1024",
        "createdTime": "2026-01-01T00:00:00Z",
        "modifiedTime": "2026-01-02T00:00:00Z",
        "version": version,
        "md5Checksum": f"md5-{file_id}",
        "parents": ["folder-root"],
        "trashed": False,
    }


def test_google_drive_folder_scoped_list_media_traverses_subfolders(
    settings: Settings,
) -> None:
    client = _FolderFakeGoogleClient()
    client.folder_meta = {
        "folder-root": {
            "id": "folder-root",
            "name": "Library",
            "mimeType": "application/vnd.google-apps.folder",
            "driveId": "drive-main",
            "trashed": False,
        },
        "folder-sub": {
            "id": "folder-sub",
            "name": "2026",
            "mimeType": "application/vnd.google-apps.folder",
            "driveId": "drive-main",
            "trashed": False,
        },
    }
    child_folder = {
        "id": "folder-sub",
        "name": "2026",
        "mimeType": "application/vnd.google-apps.folder",
        "parents": ["folder-root"],
        "driveId": "drive-main",
        "trashed": False,
    }
    pdf = {
        **_raw_media("doc-1", "notes.pdf", "application/pdf"),
    }
    client.folder_pages = {
        ("folder-root", None): {
            "files": [
                child_folder,
                _raw_media("a", "a.jpg"),
                pdf,
            ],
            "nextPageToken": "root-2",
        },
        ("folder-root", "root-2"): {
            "files": [_raw_media("d", "d.jpg")],
        },
        ("folder-sub", None): {
            "files": [_raw_media("b", "b.mp4", "video/mp4")],
            "nextPageToken": "sub-2",
        },
        ("folder-sub", "sub-2"): {
            "files": [_raw_media("c", "c.jpg")],
        },
    }
    scoped_settings = settings.model_copy(
        update={"drive_ids": ["drive-main"], "drive_folder_ids": ["folder-root"]}
    )
    source = GoogleDriveSource(scoped_settings, client=client)
    assert source.folder_scoped is True

    collected: list[DriveItemInfo] = []
    token: str | None = None
    tokens: list[str] = []
    while True:
        page, token = source.list_media("drive-main", page_token=token)
        collected.extend(page)
        if token:
            tokens.append(token)
        if token is None:
            break

    assert [item.file_id for item in collected] == ["a", "d", "b", "c"]
    assert [item.parent_path for item in collected] == [
        "/Library",
        "/Library",
        "/Library/2026",
        "/Library/2026",
    ]
    assert len(tokens) == 3
    assert client.file_get_calls
    root_get = client.file_get_calls[0]
    assert root_get["fileId"] == "folder-root"
    assert root_get["supportsAllDrives"] is True
    assert "driveId" in root_get["fields"]

    assert len(client.file_list_calls) == 4
    queries = [call["q"] for call in client.file_list_calls]
    assert queries == [
        "'folder-root' in parents and trashed = false",
        "'folder-root' in parents and trashed = false",
        "'folder-sub' in parents and trashed = false",
        "'folder-sub' in parents and trashed = false",
    ]
    assert [call.get("pageToken") for call in client.file_list_calls] == [
        None,
        "root-2",
        None,
        "sub-2",
    ]
    for call in client.file_list_calls:
        assert call["corpora"] == "allDrives"
        assert call["supportsAllDrives"] is True
        assert call["includeItemsFromAllDrives"] is True
        assert "driveId" not in call


def test_google_drive_folder_scoped_rejects_foreign_or_missing_folder(
    settings: Settings,
) -> None:
    client = _FolderFakeGoogleClient()
    client.folder_meta["folder-root"] = {
        "id": "folder-root",
        "name": "Library",
        "mimeType": "application/vnd.google-apps.folder",
        "driveId": "other-drive",
        "trashed": False,
    }
    scoped_settings = settings.model_copy(
        update={"drive_ids": ["drive-main"], "drive_folder_ids": ["folder-root"]}
    )
    source = GoogleDriveSource(scoped_settings, client=client)
    with pytest.raises(DriveResponseError):
        source.list_media("drive-main")

    client_missing = _FolderFakeGoogleClient()
    client_missing.folder_errors["missing-folder"] = RuntimeError("404 not found")
    missing_settings = settings.model_copy(
        update={
            "drive_ids": ["drive-main"],
            "drive_folder_ids": ["missing-folder"],
        }
    )
    missing_source = GoogleDriveSource(missing_settings, client=client_missing)
    with pytest.raises(DriveResponseError):
        missing_source.list_media("drive-main")


def test_google_drive_folder_scoped_rejects_invalid_state_token(
    settings: Settings,
) -> None:
    client = _FolderFakeGoogleClient()
    client.folder_meta["folder-root"] = {
        "id": "folder-root",
        "name": "Library",
        "mimeType": "application/vnd.google-apps.folder",
        "driveId": "drive-main",
        "trashed": False,
    }
    source = GoogleDriveSource(
        settings.model_copy(update={"drive_folder_ids": ["folder-root"]}),
        client=client,
    )
    with pytest.raises(DriveResponseError):
        source.list_media("drive-main", page_token="not-a-valid-folder-token")


def test_folder_scoped_sync_polls_full_tree_and_soft_deletes_missing(
    db_session,
    queue: FakeQueue,
    settings: Settings,
) -> None:
    source = FakeDriveSource()
    source.folder_scoped = True  # type: ignore[attr-defined]
    source.add(jpg("f1"))
    service = SyncService(
        db_session,
        source,
        queue,
        settings=settings,
        drive_ids=["drive-main"],
    )

    first = service.run_poll_step()
    assert first["drive-main"].scanned == 1
    assert source.start_token_calls == []
    assert source.change_calls == []
    state = db_session.get(DriveSyncState, "drive-main")
    assert state is not None
    assert state.page_token is None
    assert state.last_full_scan_at is not None

    source.upload(jpg("f2"))
    source.remove_without_change("drive-main", "f1")
    second = service.run_poll_step()
    assert second["drive-main"].scanned == 1
    assert source.start_token_calls == []
    assert source.change_calls == []
    rows = _items(db_session)
    assert rows["f1"].status == "deleted"
    assert rows["f2"].status == "indexing"


def test_folder_scoped_sync_delta_delegates_to_full_scan(
    db_session,
    queue: FakeQueue,
    settings: Settings,
) -> None:
    source = FakeDriveSource()
    source.folder_scoped = True  # type: ignore[attr-defined]
    source.add(jpg("f1"))
    service = SyncService(
        db_session,
        source,
        queue,
        settings=settings,
        drive_ids=["drive-main"],
    )

    stats = service.sync_delta("drive-main")

    assert stats.scanned == 1
    assert source.start_token_calls == []
    assert source.change_calls == []
    state = db_session.get(DriveSyncState, "drive-main")
    assert state is not None
    assert state.page_token is None
    assert state.last_full_scan_at is not None
    assert _items(db_session)["f1"].status == "indexing"
