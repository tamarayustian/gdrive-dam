"""Offline tests for the internal GPU burst transport, API and worker."""

from __future__ import annotations

import io
import json
import math
import shutil
import subprocess
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.drive.base import DriveItemInfo
from app.main import app
from app.models import (
    AudienceLink,
    AutoAnnotation,
    ChangeEvent,
    DriveItem,
    FaceCluster,
    FaceClusterMember,
    FaceObservation,
    Job,
    MasterEntity,
    MediaArtifact,
    Role,
    User,
    UserStatus,
    utcnow,
)
from app.services.search import SearchQuery, SearchService
from app.worker.analyzer import (
    FaceDetection,
    FakeAnalyzer,
    ModelConfigurationError,
)
from app.worker.artifacts import ArtifactStore
from app.worker.burst_worker import (
    BURST_TOKEN_HEADER,
    BURST_WORKER_HEADER,
    BurstHttpError,
    BurstHttpTransport,
    BurstWorker,
)
from app.worker.pipeline import InvalidMediaError, ProcessedPayload
from app.worker.queue import JobQueue

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


def make_jpeg(width: int = 96, height: int = 64) -> bytes:
    img = Image.new("RGB", (width, height), color=(120, 80, 200))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    return buffer.getvalue()


def _make_video(path: Path, *, duration: float = 1.0) -> bytes:
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=160x120:rate=10:duration={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return path.read_bytes()


class TrackingStream(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.was_closed = False

    def close(self) -> None:
        self.was_closed = True
        super().close()


class FakeDriveSource:
    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.download_calls: list[str] = []
        self.streams: list[TrackingStream] = []

    def list_media(self, drive_id: str, page_token: str | None = None):
        return [], None

    def get_changes(self, drive_id: str, start_page_token: str):
        return [], None

    def get_start_page_token(self, drive_id: str) -> str:
        return "token"

    def download(self, file_id: str) -> BinaryIO:
        self.download_calls.append(file_id)
        stream = TrackingStream(self.files[file_id])
        self.streams.append(stream)
        return stream


class TestClientBurstTransport:
    """In-process transport that exercises the real FastAPI burst routes."""

    __test__ = False

    def __init__(self, client: TestClient, token: str) -> None:
        self.client = client
        self.token = token
        self.worker_id: str | None = None
        self.lease_calls = 0
        self.uploaded: list[tuple[str, str, str, str]] = []
        self.complete_calls: list[tuple[str, dict[str, Any]]] = []
        self.fail_calls: list[tuple[str, str, bool]] = []
        self.drop_first_complete_response = False

    def _headers(self, *, worker: bool = True) -> dict[str, str]:
        headers = {BURST_TOKEN_HEADER: self.token}
        if worker and self.worker_id:
            headers[BURST_WORKER_HEADER] = self.worker_id
        return headers

    @staticmethod
    def _json(response) -> Any:
        if not response.is_success:
            raise AssertionError(
                f"burst API error {response.status_code}: {response.text}"
            )
        return response.json() if response.content else None

    def lease(self) -> dict[str, Any]:
        self.lease_calls += 1
        response = self.client.post(
            "/internal/burst/jobs/lease", headers=self._headers(worker=False)
        )
        data = self._json(response)
        self.worker_id = data.get("worker_id")
        return data

    def push_artifact(
        self,
        job_id: uuid.UUID | str,
        kind: str,
        filename: str,
        content: BinaryIO,
    ) -> str:
        def chunks():
            while True:
                chunk = content.read(64 * 1024)
                if not chunk:
                    break
                yield chunk

        headers = self._headers()
        headers["Content-Type"] = "application/octet-stream"
        response = self.client.put(
            f"/internal/burst/jobs/{job_id}/artifacts/{kind}/{filename}",
            headers=headers,
            content=chunks(),
        )
        data = self._json(response)
        path = data["path"]
        self.uploaded.append((str(job_id), kind, filename, path))
        return path

    def complete_job(
        self, job_id: uuid.UUID | str, payload: dict[str, Any]
    ) -> None:
        self.complete_calls.append((str(job_id), payload))
        response = self.client.post(
            f"/internal/burst/jobs/{job_id}/complete",
            headers=self._headers(),
            json=payload,
        )
        if self.drop_first_complete_response:
            self.drop_first_complete_response = False
            self._json(response)
            raise RuntimeError("simulated lost complete response")
        self._json(response)

    def fail_job(
        self,
        job_id: uuid.UUID | str,
        error: str,
        *,
        permanent: bool = False,
    ) -> None:
        self.fail_calls.append((str(job_id), error, permanent))
        response = self.client.post(
            f"/internal/burst/jobs/{job_id}/fail",
            headers=self._headers(),
            json={"error": error, "permanent": permanent},
        )
        self._json(response)


@contextmanager
def override_settings(updated: Settings):
    previous = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_settings] = lambda: updated
    try:
        yield
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_settings, None)
        else:
            app.dependency_overrides[get_settings] = previous


def _seed_item_and_job(
    db_session: Session,
    settings: Settings,
    *,
    file_id: str = "drive-file-1",
    name: str = "photo.jpg",
    mime: str = "image/jpeg",
    revision: str = "rev-1",
    media_type: str = "photo",
    status: str = "indexing",
    max_attempts: int = 3,
) -> tuple[DriveItem, Job]:
    created = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    modified = datetime(2024, 1, 3, 4, 5, 6, tzinfo=timezone.utc)
    item = DriveItem(
        drive_file_id=file_id,
        drive_id="drive-main",
        name=name,
        mime=mime,
        size_bytes=4096,
        created_time=created,
        modified_time=modified,
        revision=revision,
        md5="a" * 32,
        parent_path="/Media/2024",
        media_type=media_type,
        status=status,
    )
    db_session.add(item)
    db_session.flush()
    queue = JobQueue(db_session, settings=settings)
    job = queue.enqueue(
        "index_media",
        {
            "drive_file_id": file_id,
            "drive_id": "drive-main",
            "revision": revision,
        },
        dedupe_key=f"index_media:{file_id}:{revision}",
        max_attempts=max_attempts,
    )
    db_session.commit()
    return item, job


def _lease(client: TestClient, token: str, *, worker_id: str | None = None):
    headers = {BURST_TOKEN_HEADER: token}
    if worker_id:
        headers[BURST_WORKER_HEADER] = worker_id
    return client.post("/internal/burst/jobs/lease", headers=headers)


def _complete_payload(
    file_id: str,
    artifact_path: str,
    *,
    revision: str | None = "rev-1",
    **overrides: Any,
) -> dict[str, Any]:
    unit = [1.0] + [0.0] * 511
    payload: dict[str, Any] = {
        "file_id": file_id,
        "revision": revision,
        "media_type": "photo",
        "capture_time": "2024-05-06T07:08:09+00:00",
        "capture_time_source": "exif_datetime_original",
        "width": 96,
        "height": 64,
        "duration_s": None,
        "visual_embedding": unit,
        "model_versions": {
            "embedding_model": "local/clip-image-text",
            "embedding_version": "1",
            "caption_model": "local/vlm-caption",
            "caption_prompt_version": "1",
            "face_model": "local/face-embedding",
            "face_version": "1",
            "device": "cpu",
        },
        "artifacts": [
            {
                "kind": "thumbnail",
                "path": artifact_path,
                "width": 96,
                "height": 64,
                "duration_s": None,
                "frame_time_s": None,
                "model_version": "1",
            }
        ],
        "annotations": [
            {
                "segment_start_s": None,
                "segment_end_s": None,
                "description": "people singing at church",
                "embedding": unit,
                "model": "local/vlm-caption",
                "prompt_version": "1",
            }
        ],
        "faces": [
            {
                "frame_time_s": None,
                "bbox_json": {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
                "det_score": 0.92,
                "embedding": unit,
                "model": "local/face-embedding",
            }
        ],
        "frame_count": None,
    }
    payload.update(overrides)
    return payload


def _face_detection() -> FaceDetection:
    return FaceDetection(
        bbox=(0.1, 0.2, 0.3, 0.4),
        score=0.92,
        embedding=[1.0] + [0.0] * 511,
    )


def _refresh(db_session: Session) -> None:
    db_session.expire_all()


# ---------------------------------------------------------------------------
# Auth / disabled / routing
# ---------------------------------------------------------------------------


def test_burst_api_disabled_when_token_unset_and_never_shadowed(
    client: TestClient, settings: Settings, monkeypatch, tmp_path: Path
) -> None:
    disabled = settings.model_copy(update={"burst_shared_token": ""})
    with override_settings(disabled):
        missing = client.post("/internal/burst/jobs/lease")
        assert missing.status_code in {403, 404}
        assert missing.status_code == 404
        with_header = client.post(
            "/internal/burst/jobs/lease",
            headers={BURST_TOKEN_HEADER: "anything"},
        )
        assert with_header.status_code == 404

    # SPA fallback must never serve /internal routes.
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    monkeypatch.setattr("app.main.static_dist_dir", lambda: dist)
    get_response = client.get("/internal/burst/jobs/lease")
    assert get_response.status_code in {404, 405}
    assert "<div id='root'></div>" not in get_response.text
    # Disabled API returns 404 even for the exact route/method.
    with override_settings(disabled):
        disabled_post = client.post(
            "/internal/burst/jobs/lease",
            headers={BURST_TOKEN_HEADER: "anything"},
        )
        assert disabled_post.status_code == 404


def test_burst_token_constant_time_and_no_auth_bypass(
    client: TestClient, settings: Settings, caplog
) -> None:
    missing = client.post("/internal/burst/jobs/lease")
    assert missing.status_code == 401
    wrong = client.post(
        "/internal/burst/jobs/lease",
        headers={BURST_TOKEN_HEADER: "wrong-token"},
    )
    assert wrong.status_code == 401
    assert settings.burst_shared_token not in wrong.text
    assert settings.burst_shared_token not in caplog.text

    # Valid burst token must not authenticate normal user APIs or CSRF.
    bypass = client.post(
        "/api/tags/bulk",
        headers={BURST_TOKEN_HEADER: settings.burst_shared_token},
        json={"item_ids": [], "add": [], "remove": []},
    )
    assert bypass.status_code == 401
    assert bypass.json()["detail"]["code"] == "unauthenticated"

    ok = _lease(client, settings.burst_shared_token)
    assert ok.status_code == 200
    assert ok.json()["job"] is None
    assert ok.json()["item"] is None

    # Verify constant-time comparison helper is actually used.
    import app.api.burst as burst_module

    calls: list[tuple[str, str]] = []
    real_compare = burst_module.hmac.compare_digest

    def spy(left: str, right: str) -> bool:
        calls.append((left, right))
        return real_compare(left, right)

    burst_module.hmac.compare_digest = spy
    try:
        response = _lease(client, settings.burst_shared_token)
        assert response.status_code == 200
        assert calls
    finally:
        burst_module.hmac.compare_digest = real_compare


# ---------------------------------------------------------------------------
# Lease / upload / fail semantics
# ---------------------------------------------------------------------------


def test_burst_lease_only_index_media_no_duplicate_active_lease_and_stale_reclaim(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    queue = JobQueue(db_session, settings=settings)
    other = queue.enqueue("other_type", {"x": 1}, dedupe_key="other:1")
    db_session.commit()

    empty = _lease(client, settings.burst_shared_token)
    assert empty.status_code == 200
    assert empty.json()["job"] is None
    db_session.expire_all()
    assert db_session.get(Job, other.id).status == "queued"

    item, job = _seed_item_and_job(db_session, settings)
    leased = _lease(client, settings.burst_shared_token)
    body = leased.json()
    assert body["job"]["id"] == str(job.id)
    assert body["job"]["type"] == "index_media"
    assert body["job"]["attempts"] == 1
    assert body["job"]["max_attempts"] == 3
    assert body["job"]["payload"] == {
        "drive_file_id": item.drive_file_id,
        "drive_id": "drive-main",
        "revision": "rev-1",
    }
    assert body["item"]["file_id"] == item.drive_file_id
    assert body["item"]["drive_file_id"] == item.drive_file_id
    assert body["item"]["drive_id"] == "drive-main"
    assert body["item"]["revision"] == "rev-1"
    assert body["item"]["name"] == "photo.jpg"
    assert body["item"]["mime"] == "image/jpeg"
    assert body["item"]["size"] == 4096
    assert body["item"]["created_time"].startswith("2024-01-02T03:04:05")
    assert body["item"]["modified_time"].startswith("2024-01-03T04:05:06")
    assert body["item"]["md5"] == "a" * 32
    assert body["item"]["parent_path"] == "/Media/2024"
    assert body["item"]["trashed"] is False
    worker_id = body["worker_id"]
    assert worker_id.startswith("burst-")

    # No duplicate active lease while the job is running.
    second = _lease(client, settings.burst_shared_token)
    assert second.json()["job"] is None

    # Stale lease is reclaimed with a new worker id and incremented attempts.
    db_session.expire_all()
    row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    row.locked_at = utcnow().replace(year=2020)
    db_session.commit()
    reclaimed = _lease(client, settings.burst_shared_token)
    reclaimed_body = reclaimed.json()
    assert reclaimed_body["job"]["id"] == str(job.id)
    assert reclaimed_body["job"]["attempts"] == 2
    new_worker_id = reclaimed_body["worker_id"]
    assert new_worker_id != worker_id

    # Old owner can no longer complete or fail the reclaimed job.
    old_complete = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers={
            BURST_TOKEN_HEADER: settings.burst_shared_token,
            BURST_WORKER_HEADER: worker_id,
        },
        json=_complete_payload(item.drive_file_id, "irrelevant/path.jpg"),
    )
    assert old_complete.status_code in {403, 409}
    old_fail = client.post(
        f"/internal/burst/jobs/{job.id}/fail",
        headers={
            BURST_TOKEN_HEADER: settings.burst_shared_token,
            BURST_WORKER_HEADER: worker_id,
        },
        json={"error": "old worker"},
    )
    assert old_fail.status_code in {403, 409}

    # New owner can fail retryably.
    fail = client.post(
        f"/internal/burst/jobs/{job.id}/fail",
        headers={
            BURST_TOKEN_HEADER: settings.burst_shared_token,
            BURST_WORKER_HEADER: new_worker_id,
        },
        json={"error": "temporary failure"},
    )
    assert fail.status_code == 200
    assert fail.json()["job"]["status"] == "queued"


def test_burst_lease_skips_superseded_revision(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job = _seed_item_and_job(db_session, settings, revision="rev-1")
    item.revision = "rev-2"
    db_session.commit()

    response = _lease(client, settings.burst_shared_token)
    assert response.status_code == 200
    assert response.json()["job"] is None
    db_session.expire_all()
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "succeeded"
    assert job_row.result_json == {"skipped": True, "reason": "revision_superseded"}


def test_burst_upload_rejects_auth_original_traversal_and_oversize(
    client: TestClient,
    db_session: Session,
    settings: Settings,
) -> None:
    item, job = _seed_item_and_job(db_session, settings)
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    base_headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    url = f"/internal/burst/jobs/{job.id}/artifacts"

    assert (
        client.put(f"{url}/thumbnail/thumb.jpg", content=b"jpeg").status_code
        == 401
    )
    wrong = client.put(
        f"{url}/thumbnail/thumb.jpg",
        headers={BURST_TOKEN_HEADER: "nope", BURST_WORKER_HEADER: worker_id},
        content=b"jpeg",
    )
    assert wrong.status_code == 401
    no_worker = client.put(
        f"{url}/thumbnail/thumb.jpg",
        headers={BURST_TOKEN_HEADER: settings.burst_shared_token},
        content=b"jpeg",
    )
    assert no_worker.status_code == 403
    wrong_worker = client.put(
        f"{url}/thumbnail/thumb.jpg",
        headers={
            BURST_TOKEN_HEADER: settings.burst_shared_token,
            BURST_WORKER_HEADER: "burst-other",
        },
        content=b"jpeg",
    )
    assert wrong_worker.status_code == 403

    for kind, filename in (
        ("original", "original.jpg"),
        ("source", "source.jpg"),
        ("thumbnail", "evil.txt"),
        ("thumbnail", "evil.jpg.exe"),
        ("thumbnail", "original.mp4"),
        ("video_proxy", "proxy.jpg"),
        ("thumbnail", "."),
    ):
        response = client.put(
            f"{url}/{kind}/{filename}",
            headers=base_headers,
            content=b"data",
        )
        assert response.status_code in {400, 404}, (kind, filename, response.text)

    traversal = client.put(
        f"{url}/thumbnail/..%2F..%2Fetc%2Fpasswd",
        headers=base_headers,
        content=b"data",
    )
    assert traversal.status_code in {400, 404}

    derived_root = settings.derived_root
    assert not derived_root.exists() or not any(
        p.is_file() for p in derived_root.rglob("*")
    )

    small = settings.model_copy(update={"artifact_max_bytes": 64})
    with override_settings(small):
        too_large = client.put(
            f"{url}/thumbnail/oversize.jpg",
            headers=base_headers,
            content=b"x" * 128,
        )
        assert too_large.status_code == 413
        # Chunked streaming without Content-Length is also bounded.
        streamed_too_large = client.put(
            f"{url}/thumbnail/stream-oversize.jpg",
            headers=base_headers,
            content=(b"x" * 16 for _ in range(8)),
        )
        assert streamed_too_large.status_code == 413
        assert not derived_root.exists() or not any(
            p.is_file() for p in derived_root.rglob("*")
        )
        ok = client.put(
            f"{url}/thumbnail/thumb.jpg",
            headers=base_headers,
            content=b"tiny-jpeg",
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["kind"] == "thumbnail"
        assert body["path"].startswith(f"{item.id}/")
        assert "/thumbnail/" in body["path"]
        assert body["size"] == len(b"tiny-jpeg")
        store = ArtifactStore(derived_root, max_bytes=small.artifact_max_bytes)
        assert store.kinds(item.id) == ["thumbnail"]

    # Completed job rejects further uploads.
    complete = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=base_headers,
        json=_complete_payload(item.drive_file_id, body["path"]),
    )
    assert complete.status_code == 200
    after = client.put(
        f"{url}/thumbnail/again.jpg",
        headers=base_headers,
        content=b"more",
    )
    assert after.status_code == 409


def test_burst_fail_sanitizes_token_and_respects_retry_terminal_and_idempotency(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-fail-1", max_attempts=2
    )
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    upload = client.put(
        f"/internal/burst/jobs/{job.id}/artifacts/thumbnail/partial.jpg",
        headers=headers,
        content=b"partial",
    )
    assert upload.status_code == 200
    uploaded_path = upload.json()["path"]

    wrong = client.post(
        f"/internal/burst/jobs/{job.id}/fail",
        headers={
            BURST_TOKEN_HEADER: settings.burst_shared_token,
            BURST_WORKER_HEADER: "burst-wrong",
        },
        json={"error": "x"},
    )
    assert wrong.status_code == 403

    secret_error = f"boom with token {settings.burst_shared_token}"
    failed = client.post(
        f"/internal/burst/jobs/{job.id}/fail",
        headers=headers,
        json={"error": secret_error},
    )
    assert failed.status_code == 200
    body = failed.json()
    assert body["job"]["status"] == "queued"
    assert settings.burst_shared_token not in body["job"]["last_error"]
    assert "[redacted]" in body["job"]["last_error"]
    assert settings.burst_shared_token not in failed.text

    db_session.expire_all()
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.attempts == 1
    assert job_row.available_at > utcnow()
    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item.id)
        .execution_options(populate_existing=True)
    )
    assert item_row.status == "indexing"
    assert item_row.last_error
    assert settings.burst_shared_token not in item_row.last_error

    store = ArtifactStore(settings.derived_root)
    assert not store.exists(uploaded_path)

    # Requeued job is not running: uploads/complete/fail conflict.
    assert (
        client.post(
            f"/internal/burst/jobs/{job.id}/fail", headers=headers, json={"error": "x"}
        ).status_code
        == 409
    )

    # Make due, lease again, then force terminal failure (max_attempts=2).
    job_row.available_at = utcnow().replace(year=2020)
    db_session.commit()
    lease2 = _lease(client, settings.burst_shared_token).json()
    assert lease2["job"]["attempts"] == 2
    worker_id2 = lease2["worker_id"]
    headers2 = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id2,
    }
    terminal = client.post(
        f"/internal/burst/jobs/{job.id}/fail",
        headers=headers2,
        json={"error": "still failing"},
    )
    assert terminal.status_code == 200
    assert terminal.json()["job"]["status"] == "failed"
    assert terminal.json()["job"]["finished_at"] is not None

    # Idempotent repeated fail returns the same terminal job, including
    # without a worker lease header (locked_by was cleared).
    repeat = client.post(
        f"/internal/burst/jobs/{job.id}/fail",
        headers={BURST_TOKEN_HEADER: settings.burst_shared_token},
        json={"error": "repeat"},
    )
    assert repeat.status_code == 200
    assert repeat.json()["job"]["status"] == "failed"


# ---------------------------------------------------------------------------
# Complete validation / transactional import
# ---------------------------------------------------------------------------


def test_burst_complete_validation_rejects_bad_payloads_and_cleans_partial_files(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-invalid-1"
    )
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    store = ArtifactStore(settings.derived_root)

    def upload_and_payload() -> dict[str, Any]:
        upload = client.put(
            f"/internal/burst/jobs/{job.id}/artifacts/thumbnail/thumb.jpg",
            headers=headers,
            content=b"thumbnail-bytes",
        )
        assert upload.status_code == 200
        return _complete_payload(item.drive_file_id, upload.json()["path"])

    invalid_payloads = [
        _complete_payload(item.drive_file_id, "missing/path.jpg"),
        _complete_payload(item.drive_file_id, "x", media_type="audio"),
        _complete_payload(item.drive_file_id, "x", visual_embedding=[1.0, 0.0]),
        _complete_payload(item.drive_file_id, "x", duration_s=float("nan")),
        _complete_payload(item.drive_file_id, "x", duration_s=10**400),
        _complete_payload(item.drive_file_id, "x", width=True),
        _complete_payload(item.drive_file_id, "x", width=-5),
        _complete_payload(item.drive_file_id, "x", model_versions={"bad": 1}),
        _complete_payload(item.drive_file_id, "x", model_versions={}),
        _complete_payload(item.drive_file_id, "x", capture_time="not-a-date"),
        _complete_payload(
            item.drive_file_id,
            "x",
            annotations=[
                {
                    "segment_start_s": 5.0,
                    "segment_end_s": 1.0,
                    "description": "bad range",
                    "embedding": [1.0] + [0.0] * 511,
                    "model": "m",
                    "prompt_version": "1",
                }
            ],
        ),
        _complete_payload(
            item.drive_file_id,
            "x",
            annotations=[
                {
                    "segment_start_s": None,
                    "segment_end_s": None,
                    "description": "   ",
                    "embedding": [1.0] + [0.0] * 511,
                    "model": "m",
                    "prompt_version": "1",
                }
            ],
        ),
        _complete_payload(
            item.drive_file_id,
            "x",
            faces=[
                {
                    "frame_time_s": None,
                    "bbox_json": {"x": 1.5, "y": 0.0, "w": 0.1, "h": 0.1},
                    "det_score": 0.9,
                    "embedding": [1.0] + [0.0] * 511,
                    "model": "m",
                }
            ],
        ),
        _complete_payload(
            item.drive_file_id,
            "x",
            faces=[
                {
                    "frame_time_s": None,
                    "bbox_json": {"x": 0.0, "y": 0.0, "w": 0.1, "h": 0.1},
                    "det_score": 1.5,
                    "embedding": [1.0] + [0.0] * 511,
                    "model": "m",
                }
            ],
        ),
    ]

    for payload in invalid_payloads:
        valid_upload_path = upload_and_payload()["artifacts"][0]["path"]
        if payload["artifacts"][0]["path"] == "x":
            payload["artifacts"][0]["path"] = valid_upload_path
        elif payload["artifacts"][0]["path"] == "missing/path.jpg":
            payload["artifacts"][0]["path"] = "missing/path.jpg"
        response = client.post(
            f"/internal/burst/jobs/{job.id}/complete",
            headers={**headers, "Content-Type": "application/json"},
            content=json.dumps(payload),
        )
        assert response.status_code in {400, 409}, (payload, response.text)
        assert response.status_code == 400
        # Rejected complete leaves no partial derived rows/files.
        assert store.list_item(item.id) == []
        db_session.expire_all()
        assert db_session.scalar(
            select(func.count()).select_from(AutoAnnotation).where(
                AutoAnnotation.item_id == item.id
            )
        ) == 0
        assert db_session.scalar(
            select(func.count()).select_from(MediaArtifact).where(
                MediaArtifact.item_id == item.id
            )
        ) == 0

    # Wrong file_id / revision are conflicts and clean partial uploads.
    payload = upload_and_payload()
    wrong_file = dict(payload)
    wrong_file["file_id"] = "other-file"
    conflict = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=wrong_file,
    )
    assert conflict.status_code == 409
    assert store.list_item(item.id) == []

    payload = upload_and_payload()
    payload["revision"] = "rev-other"
    conflict = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=payload,
    )
    assert conflict.status_code == 409

    # Item revision changed while job was running -> conflict.
    payload = upload_and_payload()
    item.revision = "rev-2"
    db_session.commit()
    changed = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=payload,
    )
    assert changed.status_code == 409
    assert store.list_item(item.id) == []

    # No rows were created by any failed completion.
    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(AutoAnnotation)) == 0
    assert db_session.scalar(select(func.count()).select_from(FaceObservation)) == 0
    assert db_session.scalar(select(func.count()).select_from(MediaArtifact)) == 0
    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item.id)
        .execution_options(populate_existing=True)
    )
    assert item_row.status == "indexing"
    assert item_row.visual_embedding is None


def test_burst_complete_imports_derived_rows_atomically_and_is_idempotent(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-complete-1"
    )
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    upload = client.put(
        f"/internal/burst/jobs/{job.id}/artifacts/thumbnail/thumbnail.jpg",
        headers=headers,
        content=b"derived-thumb",
    )
    assert upload.status_code == 200
    path = upload.json()["path"]
    payload = _complete_payload(item.drive_file_id, path)

    response = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=payload,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["job"]["status"] == "succeeded"
    assert body["idempotent"] is False
    result = body["job"]["result"]
    assert result["item_id"] == str(item.id)
    assert result["annotation_count"] == 1
    assert result["face_count"] == 1

    _refresh(db_session)
    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item.id)
        .execution_options(populate_existing=True)
    )
    assert item_row.status == "ready"
    assert item_row.indexed_at is not None
    assert item_row.capture_time_source == "exif_datetime_original"
    assert item_row.visual_embedding is not None
    assert len(item_row.visual_embedding) == 512
    assert item_row.model_versions_json["embedding_model"] == "local/clip-image-text"
    assert item_row.last_error is None

    annotations = db_session.scalars(
        select(AutoAnnotation).where(AutoAnnotation.item_id == item.id)
    ).all()
    assert len(annotations) == 1
    assert annotations[0].description == "people singing at church"
    assert len(annotations[0].embedding) == 512

    faces = db_session.scalars(
        select(FaceObservation).where(FaceObservation.item_id == item.id)
    ).all()
    assert len(faces) == 1
    assert faces[0].bbox_json["x"] == 0.1
    assert faces[0].det_score == 0.92

    artifacts = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item.id)
    ).all()
    assert len(artifacts) == 1
    assert artifacts[0].kind == "thumbnail"
    assert artifacts[0].path == path
    store = ArtifactStore(settings.derived_root)
    assert store.open(path).read() == b"derived-thumb"

    # Complete does not touch human-only ChangeEvent or audience links.
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0
    assert db_session.scalar(select(func.count()).select_from(AudienceLink)) == 0

    # Immediate search sees the imported annotation.
    actor = User(
        email="viewer@example.org",
        role=Role.regular_member.value,
        status=UserStatus.active.value,
        approved_at=utcnow(),
    )
    db_session.add(actor)
    db_session.commit()
    analyzer = FakeAnalyzer(caption="people singing at church")
    page = SearchService(db_session, analyzer).search(
        SearchQuery(q="people singing at church"), actor=actor
    )
    assert any(hit.item.id == item.id for hit in page.items)

    # Idempotent retry after already complete returns same result, no dup rows.
    retry = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=payload,
    )
    assert retry.status_code == 200
    assert retry.json()["idempotent"] is True
    assert retry.json()["job"]["status"] == "succeeded"
    assert retry.json()["job"]["result"]["item_id"] == str(item.id)
    _refresh(db_session)
    assert (
        db_session.scalar(
            select(func.count()).select_from(AutoAnnotation).where(
                AutoAnnotation.item_id == item.id
            )
        )
        == 1
    )
    assert (
        db_session.scalar(
            select(func.count()).select_from(FaceObservation).where(
                FaceObservation.item_id == item.id
            )
        )
        == 1
    )
    assert (
        db_session.scalar(
            select(func.count()).select_from(MediaArtifact).where(
                MediaArtifact.item_id == item.id
            )
        )
        == 1
    )

    # Mismatched retry is rejected.
    mismatch = dict(payload)
    mismatch["file_id"] = "other-file"
    rejected = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=mismatch,
    )
    assert rejected.status_code == 409


# ---------------------------------------------------------------------------
# Worker end-to-end
# ---------------------------------------------------------------------------


def test_burst_worker_uploads_only_derived_artifacts_and_cleans_scratch(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    jpg = make_jpeg()
    item, job = _seed_item_and_job(db_session, settings, file_id="drive-worker-1")
    drive = FakeDriveSource({item.drive_file_id: jpg})
    analyzer = FakeAnalyzer(
        caption="people singing together at church",
        detections=[_face_detection()],
    )
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    scratch = tmp_path / "burst-scratch"
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        drive,
        analyzer,
        transport=transport,
        settings=settings,
        scratch_root=scratch,
    )

    result = worker.run_once()
    assert isinstance(result, ProcessedPayload)
    assert result.file_id == item.drive_file_id
    assert transport.lease_calls == 1
    assert drive.download_calls == [item.drive_file_id]
    assert drive.streams[0].was_closed

    # Only derived artifacts are uploaded/stored; original bytes never are.
    assert [record[1] for record in transport.uploaded] == ["thumbnail"]
    assert [record[2] for record in transport.uploaded] == ["thumbnail.jpg"]
    store = ArtifactStore(settings.derived_root)
    records = store.list_item(item.id)
    assert {record.kind for record in records} == {"thumbnail"}
    assert len(records) == 1
    assert records[0].path.read_bytes() != jpg
    assert not any(
        path.read_bytes() == jpg
        for path in settings.derived_root.rglob("*")
        if path.is_file()
    )
    assert not scratch.exists() or not any(scratch.rglob("*"))

    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "succeeded"
    assert job_row.attempts == 1
    assert job_row.result_json["annotation_count"] == 1
    assert job_row.result_json["face_count"] == 1

    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item.id)
        .execution_options(populate_existing=True)
    )
    assert item_row.status == "ready"
    assert item_row.indexed_at is not None
    assert item_row.visual_embedding is not None
    assert item_row.model_versions_json["device"] == "cpu"
    assert (
        db_session.scalar(
            select(func.count()).select_from(AutoAnnotation).where(
                AutoAnnotation.item_id == item.id
            )
        )
        == 1
    )
    assert (
        db_session.scalar(
            select(func.count()).select_from(FaceObservation).where(
                FaceObservation.item_id == item.id
            )
        )
        == 1
    )
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0
    assert db_session.scalar(select(func.count()).select_from(AudienceLink)) == 0

    # No more work and no duplicate lease.
    assert worker.run_once() is None
    assert transport.lease_calls == 2


@pytest.mark.skipif(
    not FFMPEG or not FFPROBE, reason="ffmpeg/ffprobe required for video test"
)
def test_burst_worker_video_streams_proxy_and_poster_uploads(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "sample.mp4"
    video_bytes = _make_video(video_path)
    item, job = _seed_item_and_job(
        db_session,
        settings,
        file_id="drive-video-1",
        name="clip.mp4",
        mime="video/mp4",
        revision="rev-v1",
        media_type="video",
    )
    drive = FakeDriveSource({item.drive_file_id: video_bytes})
    analyzer = FakeAnalyzer(caption="worship team on stage")
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    scratch = tmp_path / "scratch"
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        drive,
        analyzer,
        transport=transport,
        settings=settings,
        scratch_root=scratch,
        frame_count=2,
    )
    result = worker.run_once()
    assert isinstance(result, ProcessedPayload)
    assert result.media_type == "video"
    uploaded_kinds = {record[1] for record in transport.uploaded}
    assert uploaded_kinds == {"video_proxy", "poster"}
    store = ArtifactStore(settings.derived_root)
    records = store.list_item(item.id)
    assert {record.kind for record in records} == {"video_proxy", "poster"}
    assert max(record.size for record in records) < len(video_bytes)
    assert not scratch.exists() or not any(scratch.rglob("*"))
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "succeeded"
    assert (
        db_session.scalar(
            select(func.count()).select_from(AutoAnnotation).where(
                AutoAnnotation.item_id == item.id
            )
        )
        == 2
    )


def test_burst_worker_retries_idempotent_complete_without_duplicating_rows(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    jpg = make_jpeg()
    item, job = _seed_item_and_job(db_session, settings, file_id="drive-retry-1")
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    transport.drop_first_complete_response = True
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource({item.drive_file_id: jpg}),
        FakeAnalyzer(caption="retry caption"),
        transport=transport,
        settings=settings,
        scratch_root=tmp_path / "scratch",
        complete_retries=2,
    )
    result = worker.run_once()
    assert isinstance(result, ProcessedPayload)
    assert len(transport.complete_calls) == 2
    assert transport.fail_calls == []
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "succeeded"
    assert (
        db_session.scalar(
            select(func.count()).select_from(AutoAnnotation).where(
                AutoAnnotation.item_id == item.id
            )
        )
        == 1
    )
    store = ArtifactStore(settings.derived_root)
    assert store.kinds(item.id) == ["thumbnail"]
    assert transport.uploaded and len(transport.uploaded) == 1


def test_burst_worker_invalid_media_fails_permanently_and_cleans_up(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    item, job = _seed_item_and_job(
        db_session,
        settings,
        file_id="drive-bad-1",
        name="bad.jpg",
        mime="image/jpeg",
    )
    scratch = tmp_path / "scratch"
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource({item.drive_file_id: b"not actually a jpeg"}),
        FakeAnalyzer(),
        transport=transport,
        settings=settings,
        scratch_root=scratch,
    )
    assert worker.run_once() is None
    assert len(transport.fail_calls) == 1
    _, error, permanent = transport.fail_calls[0]
    assert permanent is True
    assert error
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "failed"
    assert job_row.attempts == 1
    assert job_row.last_error
    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item.id)
        .execution_options(populate_existing=True)
    )
    assert item_row.status == "failed"
    assert item_row.last_error
    assert ArtifactStore(settings.derived_root).list_item(item.id) == []
    assert not scratch.exists() or not any(scratch.rglob("*"))


def test_burst_worker_transient_failure_retries_with_backoff_then_succeeds(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    jpg = make_jpeg()
    item, job = _seed_item_and_job(db_session, settings, file_id="drive-flaky-1")

    class FlakyAnalyzer(FakeAnalyzer):
        def __init__(self) -> None:
            super().__init__(caption="flaky caption")
            self.failures = 1

        def embed_image(self, img: Any) -> list[float]:
            if self.failures > 0:
                self.failures -= 1
                raise ConnectionError(
                    f"transient model error with {settings.burst_shared_token}"
                )
            return super().embed_image(img)

    scratch = tmp_path / "scratch"
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource({item.drive_file_id: jpg}),
        FlakyAnalyzer(),
        transport=transport,
        settings=settings,
        scratch_root=scratch,
    )
    assert worker.run_once() is None
    assert len(transport.fail_calls) == 1
    assert transport.fail_calls[0][2] is False
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "queued"
    assert job_row.attempts == 1
    assert job_row.last_error and settings.burst_shared_token not in job_row.last_error
    assert job_row.last_error and "[redacted]" in job_row.last_error
    assert job_row.available_at > utcnow()
    assert ArtifactStore(settings.derived_root).list_item(item.id) == []
    assert scratch.exists() is False or not any(scratch.rglob("*"))
    assert transport.uploaded == []

    job_row.available_at = utcnow().replace(year=2020)
    db_session.commit()
    result = worker.run_once()
    assert isinstance(result, ProcessedPayload)
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "succeeded"
    assert job_row.attempts == 2
    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item.id)
        .execution_options(populate_existing=True)
    )
    assert item_row.status == "ready"
    assert ArtifactStore(settings.derived_root).kinds(item.id) == ["thumbnail"]


def test_burst_worker_cleans_scratch_on_abrupt_interrupt(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    jpg = make_jpeg()
    item, job = _seed_item_and_job(db_session, settings, file_id="drive-int-1")

    class InterruptingAnalyzer(FakeAnalyzer):
        def embed_image(self, img: Any) -> list[float]:
            raise KeyboardInterrupt()

    scratch = tmp_path / "scratch"
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource({item.drive_file_id: jpg}),
        InterruptingAnalyzer(),
        transport=transport,
        settings=settings,
        scratch_root=scratch,
    )
    with pytest.raises(KeyboardInterrupt):
        worker.run_once()
    assert transport.fail_calls == []
    assert not scratch.exists() or not any(scratch.rglob("*"))
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "running"


def test_burst_worker_local_only_analyzer_guard_does_not_lease(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    item, job = _seed_item_and_job(db_session, settings, file_id="drive-guard-1")
    bad_settings = settings.model_copy(
        update={"model_embedding_id": "https://external.example/clip"}
    )
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource({item.drive_file_id: make_jpeg()}),
        None,
        transport=transport,
        settings=bad_settings,
        scratch_root=tmp_path / "scratch",
    )
    with pytest.raises(ModelConfigurationError):
        worker.run_once()
    assert transport.lease_calls == 0
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "queued"
    assert job_row.attempts == 0
    assert job_row.locked_by is None


def test_burst_worker_run_forever_stops_and_restores_signal_handlers(
    client: TestClient, settings: Settings, tmp_path: Path, monkeypatch
) -> None:
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource(),
        FakeAnalyzer(),
        transport=transport,
        settings=settings,
        scratch_root=tmp_path / "scratch",
    )
    stop = threading.Event()
    stop.set()
    worker.run_forever(
        stop_event=stop, poll_seconds=0.01, install_signal_handlers=True
    )
    assert transport.lease_calls == 0

    # Signal handler sets the stop event and handlers are restored.
    handlers: dict[int, Any] = {}

    def fake_signal(signum: int, handler: Any) -> Any:
        previous = handlers.get(signum, "default")
        if callable(handler):
            handlers[signum] = handler
        return previous

    monkeypatch.setattr("app.worker.burst_worker.signal.signal", fake_signal)
    monkeypatch.setattr(
        "app.worker.burst_worker.threading.current_thread",
        lambda: threading.main_thread(),
    )
    stop2 = threading.Event()

    def trigger() -> None:
        for signum in (15, 2):
            handler = handlers.get(signum)
            if callable(handler):
                handler(signum, None)
                break

    # Trigger inside a short-lived custom transport lease to prove stop is set.
    original_lease = transport.lease

    def lease_and_stop():
        trigger()
        return original_lease()

    transport.lease = lease_and_stop  # type: ignore[method-assign]
    worker.run_forever(
        stop_event=stop2, poll_seconds=0.01, install_signal_handlers=True
    )
    assert stop2.is_set()


# ---------------------------------------------------------------------------
# Stdlib HTTP transport
# ---------------------------------------------------------------------------


class FakeHTTPResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body


class FakeHTTPConnection:
    def __init__(self, responses: list[FakeHTTPResponse]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    def request(self, method: str, path: str, body: Any = None, headers: Any = None):
        data = None
        if body is not None:
            if hasattr(body, "read"):
                data = body.read()
            elif isinstance(body, (bytes, bytearray)):
                data = bytes(body)
            else:
                data = str(body).encode()
        self.requests.append(
            {
                "method": method,
                "path": path,
                "headers": dict(headers or {}),
                "body": data,
            }
        )

    def getresponse(self) -> FakeHTTPResponse:
        return self.responses.pop(0)

    def close(self) -> None:
        self.closed = True


def test_http_burst_transport_headers_streaming_and_errors() -> None:
    responses = [
        FakeHTTPResponse(
            200,
            json.dumps(
                {
                    "job": {
                        "id": "job-1",
                        "type": "index_media",
                        "payload": {},
                        "attempts": 1,
                        "max_attempts": 3,
                    },
                    "item": {},
                    "worker_id": "burst-worker-1",
                }
            ).encode(),
        ),
        FakeHTTPResponse(
            200,
            json.dumps({"path": "item/gen/thumbnail/x.jpg"}).encode(),
        ),
        FakeHTTPResponse(200, json.dumps({"job": {"status": "succeeded"}}).encode()),
        FakeHTTPResponse(200, json.dumps({"job": {"status": "queued"}}).encode()),
    ]
    connections: list[FakeHTTPConnection] = []

    def factory(scheme: str, host: str, port: int | None, timeout: float):
        conn = FakeHTTPConnection(responses)
        connections.append(conn)
        return conn

    transport = BurstHttpTransport(
        "https://burst.example/api",
        "secret-token",
        timeout=5.0,
        connection_factory=factory,
    )
    lease = transport.lease()
    assert lease["worker_id"] == "burst-worker-1"
    first = connections[0].requests[0]
    assert first["method"] == "POST"
    assert first["path"] == "/api/internal/burst/jobs/lease"
    assert first["headers"][BURST_TOKEN_HEADER] == "secret-token"
    assert BURST_WORKER_HEADER not in first["headers"]
    assert connections[0].closed

    upload_path = transport.push_artifact(
        "job-1", "thumbnail", "thumb.jpg", io.BytesIO(b"derived-bytes")
    )
    assert upload_path == "item/gen/thumbnail/x.jpg"
    second = connections[1].requests[0]
    assert second["method"] == "PUT"
    assert second["path"].endswith(
        "/internal/burst/jobs/job-1/artifacts/thumbnail/thumb.jpg"
    )
    assert second["headers"][BURST_TOKEN_HEADER] == "secret-token"
    assert second["headers"][BURST_WORKER_HEADER] == "burst-worker-1"
    assert second["headers"]["Content-Length"] == str(len(b"derived-bytes"))
    assert second["body"] == b"derived-bytes"

    transport.complete_job("job-1", {"file_id": "f1"})
    third = connections[2].requests[0]
    assert third["method"] == "POST"
    assert third["path"].endswith("/internal/burst/jobs/job-1/complete")
    assert third["headers"][BURST_WORKER_HEADER] == "burst-worker-1"
    assert json.loads(third["body"]) == {"file_id": "f1"}

    transport.fail_job("job-1", "bad", permanent=True)
    fourth = connections[3].requests[0]
    assert fourth["path"].endswith("/internal/burst/jobs/job-1/fail")
    assert json.loads(fourth["body"]) == {"error": "bad", "permanent": True}

    # HTTP errors never leak the shared token.
    error_connections: list[FakeHTTPConnection] = []

    def error_factory(scheme: str, host: str, port: int | None, timeout: float):
        conn = FakeHTTPConnection(
            [
                FakeHTTPResponse(
                    401,
                    json.dumps(
                        {"detail": {"code": "burst_unauthorized", "message": "bad"}}
                    ).encode(),
                )
            ]
        )
        error_connections.append(conn)
        return conn

    bad = BurstHttpTransport(
        "http://burst.internal",
        "super-secret-token",
        connection_factory=error_factory,
    )
    with pytest.raises(BurstHttpError) as excinfo:
        bad.lease()
    assert excinfo.value.status_code == 401
    assert "super-secret-token" not in str(excinfo.value)


def test_burst_complete_body_and_face_caps_are_bounded() -> None:
    import app.api.burst as burst_module

    with pytest.raises(HTTPException) as cap_exc:
        burst_module._limit_complete_body(
            SimpleNamespace(
                headers={
                    "content-length": str(
                        burst_module.MAX_COMPLETE_BODY_BYTES + 1
                    )
                }
            )
        )
    assert cap_exc.value.status_code == 413
    assert burst_module.MAX_FACES <= 10000


def test_burst_complete_rejects_non_burst_job(client, db_session, settings) -> None:
    queue = JobQueue(db_session, settings=settings)
    job = queue.enqueue("other_type", {"x": 1}, dedupe_key="other-complete:1")
    db_session.commit()
    response = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers={BURST_TOKEN_HEADER: settings.burst_shared_token},
        json={},
    )
    assert response.status_code in {400, 404, 409}


# ---------------------------------------------------------------------------
# Regression tests: committed generation preservation / concurrency
# ---------------------------------------------------------------------------


def _route_request(headers: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(headers=headers, app=app)


def _assert_committed_generation_preserved(
    db_session: Session,
    artifact_store: ArtifactStore,
    item_id: uuid.UUID,
    committed_path: str,
    committed_bytes: bytes,
) -> None:
    assert artifact_store.exists(committed_path)
    assert artifact_store.open(committed_path).read() == committed_bytes
    _refresh(db_session)
    item_row = db_session.scalar(
        select(DriveItem)
        .where(DriveItem.id == item_id)
        .execution_options(populate_existing=True)
    )
    assert item_row is not None
    assert item_row.status == "ready"
    assert item_row.indexed_at is not None
    assert item_row.visual_embedding is not None
    media_rows = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item_id)
    ).all()
    assert [row.path for row in media_rows] == [committed_path]
    annotations = db_session.scalars(
        select(AutoAnnotation).where(AutoAnnotation.item_id == item_id)
    ).all()
    assert len(annotations) == 1
    faces = db_session.scalars(
        select(FaceObservation).where(FaceObservation.item_id == item_id)
    ).all()
    assert len(faces) == 1


def test_burst_fail_revision_superseded_preserves_newer_committed_generation(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job_a = _seed_item_and_job(
        db_session, settings, file_id="drive-multigen-rev", revision="rev-1"
    )
    lease_a = _lease(client, settings.burst_shared_token).json()
    worker_a = lease_a["worker_id"]
    headers_a = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_a,
    }
    own_upload = client.put(
        f"/internal/burst/jobs/{job_a.id}/artifacts/thumbnail/partial-a.jpg",
        headers=headers_a,
        content=b"partial-a",
    )
    assert own_upload.status_code == 200
    own_path = own_upload.json()["path"]

    # Revision 2 arrives and another job B commits its generation.
    item.revision = "rev-2"
    db_session.commit()
    queue = JobQueue(db_session, settings=settings)
    job_b = queue.enqueue(
        "index_media",
        {
            "drive_file_id": item.drive_file_id,
            "drive_id": "drive-main",
            "revision": "rev-2",
        },
        dedupe_key=f"index_media:{item.drive_file_id}:rev-2",
        priority=60,
    )
    db_session.commit()
    lease_b = _lease(client, settings.burst_shared_token).json()
    assert lease_b["job"]["id"] == str(job_b.id)
    worker_b = lease_b["worker_id"]
    headers_b = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_b,
    }
    uploaded_b = client.put(
        f"/internal/burst/jobs/{job_b.id}/artifacts/thumbnail/committed-b.jpg",
        headers=headers_b,
        content=b"committed-b",
    )
    assert uploaded_b.status_code == 200
    path_b = uploaded_b.json()["path"]
    complete_b = client.post(
        f"/internal/burst/jobs/{job_b.id}/complete",
        headers=headers_b,
        json=_complete_payload(
            item.drive_file_id, path_b, revision="rev-2"
        ),
    )
    assert complete_b.status_code == 200
    assert complete_b.json()["job"]["status"] == "succeeded"

    # Old revision-1 attempt A fails; it must only remove its own generation
    # and preserve B's committed rows/files.
    failed_a = client.post(
        f"/internal/burst/jobs/{job_a.id}/fail",
        headers=headers_a,
        json={"error": "stale revision failed after newer import"},
    )
    assert failed_a.status_code == 200
    assert failed_a.json()["job"]["status"] == "queued"

    store = ArtifactStore(settings.derived_root)
    assert own_path != path_b
    assert not store.exists(own_path)
    _assert_committed_generation_preserved(
        db_session, store, item.id, path_b, b"committed-b"
    )
    _refresh(db_session)
    job_a_row = db_session.scalar(
        select(Job).where(Job.id == job_a.id).execution_options(populate_existing=True)
    )
    job_b_row = db_session.scalar(
        select(Job).where(Job.id == job_b.id).execution_options(populate_existing=True)
    )
    assert job_a_row.status == "queued"
    assert job_b_row.status == "succeeded"


def test_burst_fail_same_revision_other_committed_generation_preserved(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job_a = _seed_item_and_job(
        db_session, settings, file_id="drive-multigen-same", revision="rev-1"
    )
    queue = JobQueue(db_session, settings=settings)
    job_b = queue.enqueue(
        "index_media",
        {
            "drive_file_id": item.drive_file_id,
            "drive_id": "drive-main",
            "revision": "rev-1",
        },
        dedupe_key=f"index_media:{item.drive_file_id}:rev-1:concurrent",
        priority=60,
    )
    db_session.commit()

    lease_a = _lease(client, settings.burst_shared_token).json()
    assert lease_a["job"]["id"] == str(job_a.id)
    headers_a = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: lease_a["worker_id"],
    }
    own_upload = client.put(
        f"/internal/burst/jobs/{job_a.id}/artifacts/thumbnail/partial-a.jpg",
        headers=headers_a,
        content=b"partial-a",
    )
    assert own_upload.status_code == 200
    own_path = own_upload.json()["path"]

    lease_b = _lease(client, settings.burst_shared_token).json()
    assert lease_b["job"]["id"] == str(job_b.id)
    headers_b = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: lease_b["worker_id"],
    }
    uploaded_b = client.put(
        f"/internal/burst/jobs/{job_b.id}/artifacts/thumbnail/committed-b.jpg",
        headers=headers_b,
        content=b"committed-b-same-rev",
    )
    assert uploaded_b.status_code == 200
    path_b = uploaded_b.json()["path"]
    complete_b = client.post(
        f"/internal/burst/jobs/{job_b.id}/complete",
        headers=headers_b,
        json=_complete_payload(item.drive_file_id, path_b, revision="rev-1"),
    )
    assert complete_b.status_code == 200

    # A fails with the same item revision; B's committed generation must be
    # preserved because media_artifacts has other-generation rows.
    failed_a = client.post(
        f"/internal/burst/jobs/{job_a.id}/fail",
        headers=headers_a,
        json={"error": "same revision attempt lost race"},
    )
    assert failed_a.status_code == 200

    store = ArtifactStore(settings.derived_root)
    assert not store.exists(own_path)
    _assert_committed_generation_preserved(
        db_session, store, item.id, path_b, b"committed-b-same-rev"
    )


def test_burst_concurrent_fail_does_not_delete_committed_generation(
    engine,
    client: TestClient,
    db_session: Session,
    settings: Settings,
    monkeypatch,
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-concurrent-fail"
    )
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    committed_bytes = b"committed-concurrent-bytes"
    upload = client.put(
        f"/internal/burst/jobs/{job.id}/artifacts/thumbnail/thumb.jpg",
        headers=headers,
        content=committed_bytes,
    )
    assert upload.status_code == 200
    path = upload.json()["path"]
    payload = _complete_payload(item.drive_file_id, path)

    import app.api.burst as burst_module
    from app.api.burst import BurstFailRequest

    entered = threading.Event()
    release = threading.Event()
    original_purge = burst_module._purge_derived_rows

    def slow_purge(db: Session, item_id: uuid.UUID) -> None:
        entered.set()
        if not release.wait(10):
            raise RuntimeError("timed out waiting to release complete")
        original_purge(db, item_id)

    monkeypatch.setattr(burst_module, "_purge_derived_rows", slow_purge)
    fail_waiting = threading.Event()
    original_acquire = burst_module._acquire_generation_lock

    def tracking_acquire(db: Session, key: int):
        if threading.current_thread().name == "fail-thread":
            fail_waiting.set()
        return original_acquire(db, key)

    monkeypatch.setattr(burst_module, "_acquire_generation_lock", tracking_acquire)
    results: dict[str, Any] = {}

    def run_complete() -> None:
        session = Session(engine, expire_on_commit=False)
        try:
            results["complete"] = burst_module.complete_job(
                str(job.id),
                request=_route_request({BURST_WORKER_HEADER: worker_id}),
                payload=payload,
                settings=settings,
                _body_limit=None,
                db=session,
            )
        except Exception as exc:  # pragma: no cover - asserted below
            results["complete_error"] = exc
        finally:
            session.close()

    def run_fail() -> None:
        session = Session(engine, expire_on_commit=False)
        try:
            results["fail"] = burst_module.fail_job(
                str(job.id),
                request=_route_request({BURST_WORKER_HEADER: worker_id}),
                payload=BurstFailRequest(error="timed out complete"),
                settings=settings,
                db=session,
            )
        except Exception as exc:
            results["fail_exc"] = exc
        finally:
            session.close()

    complete_thread = threading.Thread(target=run_complete, name="complete-thread")
    complete_thread.start()
    assert entered.wait(10)
    fail_thread = threading.Thread(target=run_fail, name="fail-thread")
    fail_thread.start()
    assert fail_waiting.wait(10)
    release.set()
    complete_thread.join(10)
    fail_thread.join(10)
    assert not complete_thread.is_alive()
    assert not fail_thread.is_alive()

    assert "complete_error" not in results
    assert results["complete"]["job"]["status"] == "succeeded"
    fail_exc = results.get("fail_exc")
    assert isinstance(fail_exc, HTTPException)
    assert fail_exc.status_code == 409

    store = ArtifactStore(settings.derived_root)
    _assert_committed_generation_preserved(
        db_session, store, item.id, path, committed_bytes
    )
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "succeeded"


def test_burst_concurrent_invalid_complete_does_not_delete_committed_generation(
    engine,
    client: TestClient,
    db_session: Session,
    settings: Settings,
    monkeypatch,
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-concurrent-invalid"
    )
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    committed_bytes = b"committed-before-invalid-request"
    upload = client.put(
        f"/internal/burst/jobs/{job.id}/artifacts/thumbnail/thumb.jpg",
        headers=headers,
        content=committed_bytes,
    )
    assert upload.status_code == 200
    path = upload.json()["path"]
    valid_payload = _complete_payload(item.drive_file_id, path)
    invalid_payload = dict(valid_payload)
    invalid_payload["file_id"] = "wrong-file-id"

    import app.api.burst as burst_module

    entered = threading.Event()
    release = threading.Event()
    original_purge = burst_module._purge_derived_rows

    def slow_purge(db: Session, item_id: uuid.UUID) -> None:
        entered.set()
        if not release.wait(10):
            raise RuntimeError("timed out waiting to release complete")
        original_purge(db, item_id)

    monkeypatch.setattr(burst_module, "_purge_derived_rows", slow_purge)
    invalid_waiting = threading.Event()
    original_acquire = burst_module._acquire_generation_lock

    def tracking_acquire(db: Session, key: int):
        if threading.current_thread().name == "invalid-thread":
            invalid_waiting.set()
        return original_acquire(db, key)

    monkeypatch.setattr(burst_module, "_acquire_generation_lock", tracking_acquire)
    results: dict[str, Any] = {}

    def run_valid_complete() -> None:
        session = Session(engine, expire_on_commit=False)
        try:
            results["valid"] = burst_module.complete_job(
                str(job.id),
                request=_route_request({BURST_WORKER_HEADER: worker_id}),
                payload=valid_payload,
                settings=settings,
                _body_limit=None,
                db=session,
            )
        except Exception as exc:  # pragma: no cover - asserted below
            results["valid_error"] = exc
        finally:
            session.close()

    def run_invalid_complete() -> None:
        session = Session(engine, expire_on_commit=False)
        try:
            results["invalid"] = burst_module.complete_job(
                str(job.id),
                request=_route_request({BURST_WORKER_HEADER: worker_id}),
                payload=invalid_payload,
                settings=settings,
                _body_limit=None,
                db=session,
            )
        except Exception as exc:
            results["invalid_exc"] = exc
        finally:
            session.close()

    valid_thread = threading.Thread(target=run_valid_complete, name="valid-thread")
    valid_thread.start()
    assert entered.wait(10)
    invalid_thread = threading.Thread(
        target=run_invalid_complete, name="invalid-thread"
    )
    invalid_thread.start()
    assert invalid_waiting.wait(10)
    release.set()
    valid_thread.join(10)
    invalid_thread.join(10)
    assert not valid_thread.is_alive()
    assert not invalid_thread.is_alive()

    assert "valid_error" not in results
    assert results["valid"]["job"]["status"] == "succeeded"
    invalid_exc = results.get("invalid_exc")
    assert isinstance(invalid_exc, HTTPException)
    assert invalid_exc.status_code == 409

    store = ArtifactStore(settings.derived_root)
    _assert_committed_generation_preserved(
        db_session, store, item.id, path, committed_bytes
    )


def test_burst_complete_clusters_candidate_faces_without_auto_naming(
    client: TestClient, db_session: Session, settings: Settings
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-face-cluster-1"
    )
    lease = _lease(client, settings.burst_shared_token).json()
    worker_id = lease["worker_id"]
    headers = {
        BURST_TOKEN_HEADER: settings.burst_shared_token,
        BURST_WORKER_HEADER: worker_id,
    }
    upload = client.put(
        f"/internal/burst/jobs/{job.id}/artifacts/thumbnail/thumbnail.jpg",
        headers=headers,
        content=b"derived-thumb",
    )
    assert upload.status_code == 200
    path = upload.json()["path"]

    vec_a = [1.0] + [0.0] * 511
    vec_near = [0.9, math.sqrt(1.0 - 0.9 * 0.9)] + [0.0] * 510
    vec_b = [0.0, 1.0] + [0.0] * 510

    def face(
        x: float, *, score: float = 0.92, embedding: list[float]
    ) -> dict[str, Any]:
        return {
            "frame_time_s": None,
            "bbox_json": {"x": x, "y": 0.1, "w": 0.15, "h": 0.15},
            "det_score": score,
            "embedding": embedding,
            "model": "local/face-embedding",
        }

    payload = _complete_payload(
        item.drive_file_id,
        path,
        faces=[
            face(0.05, embedding=vec_a),
            face(0.25, embedding=vec_near),
            face(0.45, embedding=vec_b),
            face(0.65, score=0.2, embedding=vec_a),
        ],
    )
    response = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=payload,
    )
    assert response.status_code == 200, response.text
    assert response.json()["job"]["result"]["face_count"] == 4

    db_session.expire_all()
    observations = list(
        db_session.scalars(
            select(FaceObservation).where(FaceObservation.item_id == item.id)
        ).all()
    )
    assert len(observations) == 4
    by_x = {round(float(obs.bbox_json["x"]), 3): obs for obs in observations}
    clusters = list(db_session.scalars(select(FaceCluster)).all())
    assert len(clusters) == 2
    assert all(c.status == "candidate" for c in clusters)
    assert all(c.entity_id is None and c.suggested_entity_id is None for c in clusters)
    assert all(c.created_by_id is None for c in clusters)
    members = list(db_session.scalars(select(FaceClusterMember)).all())
    assert len(members) == 3
    cluster_by_observation = {
        member.observation_id: member.cluster_id for member in members
    }
    assert cluster_by_observation[by_x[0.05].id] == cluster_by_observation[by_x[0.25].id]
    assert cluster_by_observation[by_x[0.45].id] != cluster_by_observation[by_x[0.05].id]
    assert by_x[0.65].id not in cluster_by_observation
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0
    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == 0
    assert db_session.scalar(select(func.count()).select_from(AudienceLink)) == 0

    # Idempotent retry does not duplicate clusters or memberships.
    retry = client.post(
        f"/internal/burst/jobs/{job.id}/complete",
        headers=headers,
        json=payload,
    )
    assert retry.status_code == 200 and retry.json()["idempotent"] is True
    db_session.expire_all()
    assert db_session.scalar(select(func.count()).select_from(FaceCluster)) == 2
    assert db_session.scalar(select(func.count()).select_from(FaceClusterMember)) == 3


def test_burst_worker_malformed_lease_fails_job_and_cleans_scratch(
    client: TestClient, db_session: Session, settings: Settings, tmp_path: Path
) -> None:
    item, job = _seed_item_and_job(
        db_session, settings, file_id="drive-malformed-lease"
    )
    transport = TestClientBurstTransport(client, settings.burst_shared_token)
    original_lease = transport.lease

    def malformed_lease() -> dict[str, Any]:
        data = original_lease()
        return {"job": data["job"], "item": None, "worker_id": data["worker_id"]}

    transport.lease = malformed_lease  # type: ignore[method-assign]
    scratch = tmp_path / "scratch"
    worker = BurstWorker(
        "http://burst.internal",
        settings.burst_shared_token,
        FakeDriveSource({item.drive_file_id: make_jpeg()}),
        FakeAnalyzer(),
        transport=transport,
        settings=settings,
        scratch_root=scratch,
    )
    with pytest.raises(ValueError):
        worker.run_once()
    assert len(transport.fail_calls) == 1
    assert transport.fail_calls[0][2] is True
    _refresh(db_session)
    job_row = db_session.scalar(
        select(Job).where(Job.id == job.id).execution_options(populate_existing=True)
    )
    assert job_row.status == "failed"
    assert job_row.attempts == 1
    assert not scratch.exists() or not any(scratch.rglob("*"))
