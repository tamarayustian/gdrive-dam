"""Offline end-to-end acceptance flow for the Google Drive DAM workflow (Task 14).

These tests exercise the real HTTP API over the migrated test database with
offline fakes for Google OAuth, Google Drive and the local media analyzer.
No external network, credentials, model downloads or GPU are used.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.search import (
    get_artifact_store,
    get_drive_source,
    get_search_analyzer,
)
from app.auth import GoogleIdentity
from app.config import Settings
from app.drive.base import DriveChange, DriveItemInfo
from app.drive.sync import DatabaseJobQueue, SyncService
from app.main import app
from app.models import (
    AppSetting,
    AutoAnnotation,
    ChangeEvent,
    DriveItem,
    DriveItemStatus,
    FaceCluster,
    FaceClusterMember,
    FaceObservation,
    ItemTag,
    Job,
    MasterEntity,
    MediaArtifact,
    User,
    utcnow,
)
from app.worker.analyzer import (
    EMBEDDING_DIM,
    FACE_EMBEDDING_DIM,
    FaceDetection,
    FakeAnalyzer,
)
from app.worker.artifacts import ALLOWED_KINDS, ArtifactStore
from app.worker.local_worker import LocalWorker

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

pytestmark = pytest.mark.skipif(
    not FFMPEG or not FFPROBE,
    reason="ffmpeg/ffprobe are required for the offline media E2E flow",
)

UNAVAILABLE_BODY = {"detail": {"code": "link_unavailable"}}
VIDEO_CREATION_TIME = "2024-05-06T07:08:09Z"
PHOTO_CAPTURE_TIME = "2024:05:05 10:00:00"
TEST_VIDEO_SIZE = (160, 120)

EXPECTED_CAPABILITIES = {
    "maintainer": {
        "manage_allowlist": True,
        "manage_system": True,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    },
    "leader": {
        "manage_allowlist": True,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    },
    "team_member": {
        "manage_allowlist": False,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    },
    "regular_member": {
        "manage_allowlist": False,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": False,
        "undo": False,
    },
}

BOOTSTRAP_MAINTAINER_EMAIL = "maintainer@example.org"
LEADER_EMAIL = "leader@example.org"
TEAM_EMAIL = "team@example.org"
REGULAR_EMAIL = "regular@example.org"
SECOND_MAINTAINER_EMAIL = "maintainer2@example.org"


# ---------------------------------------------------------------------------
# Offline media/analyzer/Drive fakes
# ---------------------------------------------------------------------------


TOPIC_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "worship",
        (
            "worship",
            "choir",
            "singing",
            "hymn",
            "hymns",
            "congregation",
            "music",
            "service",
        ),
    ),
    ("baptism", ("baptism", "river", "water", "immers")),
    ("picnic", ("picnic", "outreach", "youth", "fellowship")),
    ("community", ("community", "volunteers", "volunteer", "building", "homes")),
)
TOPICS = tuple(topic for topic, _ in TOPIC_KEYWORDS)


def _one_hot(index: int) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    vector[index % EMBEDDING_DIM] = 1.0
    return vector


def _topic_for_text(text: str) -> str | None:
    lowered = text.lower()
    for topic, keywords in TOPIC_KEYWORDS:
        if any(keyword in lowered for keyword in keywords):
            return topic
    return None


def _topic_for_image(img: Any) -> str | None:
    size = getattr(img, "size", None)
    if size == TEST_VIDEO_SIZE:
        return "worship"
    try:
        pixel = img.getpixel((img.width // 2, img.height // 2))
    except Exception:
        return None
    if not isinstance(pixel, tuple) or len(pixel) < 3:
        return None
    red, green, blue = (int(value) for value in pixel[:3])
    if red > green + 40 and red > blue + 40:
        return "worship"
    if blue > red + 40 and blue > green + 40:
        return "baptism"
    if green > red + 40 and green > blue + 40:
        return "picnic"
    if red > blue + 60 and green > blue + 60:
        return "community"
    return None


def _caption_for_image(img: Any) -> str:
    topic = _topic_for_image(img)
    if topic == "worship":
        if getattr(img, "size", None) == TEST_VIDEO_SIZE:
            return "worship service video with singing congregation"
        return "choir singing at Sunday worship service"
    if topic == "baptism":
        return "baptism by the river"
    if topic == "picnic":
        return "youth group outreach picnic"
    if topic == "community":
        return "community volunteers building homes"
    return "community gathering"


class TopicFakeAnalyzer(FakeAnalyzer):
    """Deterministic offline analyzer with small orthogonal semantic topics.

    Captions/images in the same topic share a one-hot 512-d vector, so a
    natural-language query without lexical overlap ("hymns congregation
    music") matches the auto-caption "choir singing at Sunday worship
    service" purely through semantic similarity.
    """

    def __init__(self) -> None:
        super().__init__(
            caption=_caption_for_image,
            detections=[
                FaceDetection(
                    bbox=(0.1, 0.2, 0.3, 0.4),
                    score=0.93,
                    embedding=_one_hot(511),
                )
            ],
        )

    def embed_text(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        topic = _topic_for_text(text)
        if topic is not None:
            return _one_hot(TOPICS.index(topic))
        digest = hashlib.sha256(text.strip().lower().encode("utf-8")).digest()
        return _one_hot(400 + int.from_bytes(digest[:2], "big") % 100)

    def embed_image(self, img: Any) -> list[float]:
        topic = _topic_for_image(img)
        if topic is not None:
            return _one_hot(TOPICS.index(topic))
        return super().embed_image(img)


class E2ETrackingStream(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.was_closed = False

    def close(self) -> None:
        self.was_closed = True
        super().close()


class E2EDriveSource:
    """In-memory paginated DriveSource fake supporting full scan and delta."""

    def __init__(self, *, page_size: int = 50) -> None:
        self.page_size = page_size
        self.items: dict[str, DriveItemInfo] = {}
        self.files: dict[str, bytes] = {}
        self.changes: list[DriveChange] = []
        self.download_calls: list[str] = []
        self.streams: list[E2ETrackingStream] = []

    def add(self, info: DriveItemInfo, data: bytes) -> None:
        self.items[info.file_id] = info
        self.files[info.file_id] = data

    def upload(self, info: DriveItemInfo, data: bytes) -> None:
        self.add(info, data)
        self.changes.append(
            DriveChange(kind="upsert", item=info, file_id=info.file_id)
        )

    def trash(self, file_id: str) -> None:
        info = replace(self.items[file_id], trashed=True)
        self.items[file_id] = info
        self.changes.append(
            DriveChange(kind="upsert", item=info, file_id=file_id)
        )

    def delete(self, file_id: str) -> None:
        self.items.pop(file_id, None)
        self.files.pop(file_id, None)
        self.changes.append(
            DriveChange(kind="delete", item=None, file_id=file_id)
        )

    def list_media(
        self, drive_id: str, page_token: str | None = None
    ) -> tuple[list[DriveItemInfo], str | None]:
        items = [
            item for item in self.items.values() if item.drive_id == drive_id
        ]
        offset = (
            0 if page_token is None else int(page_token.removeprefix("list:"))
        )
        page = items[offset : offset + self.page_size]
        next_offset = offset + self.page_size
        next_token = (
            f"list:{next_offset}" if next_offset < len(items) else None
        )
        return page, next_token

    def get_changes(
        self, drive_id: str, start_page_token: str
    ) -> tuple[list[DriveChange], str | None]:
        _ = drive_id
        offset = int(start_page_token.removeprefix("change:"))
        return list(self.changes[offset:]), f"change:{len(self.changes)}"

    def get_start_page_token(self, drive_id: str) -> str:
        _ = drive_id
        return f"change:{len(self.changes)}"

    def download(self, file_id: str) -> E2ETrackingStream:
        self.download_calls.append(file_id)
        stream = E2ETrackingStream(self.files[file_id])
        self.streams.append(stream)
        return stream


def make_photo_bytes(
    color: tuple[int, int, int],
    *,
    width: int = 640,
    height: int = 360,
) -> bytes:
    image = Image.new("RGB", (width, height), color=color)
    exif = Image.Exif()
    exif[36867] = PHOTO_CAPTURE_TIME
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85, exif=exif)
    return buffer.getvalue()


def make_media_info(
    file_id: str,
    name: str,
    mime: str,
    data: bytes,
    *,
    revision: str = "1",
    trashed: bool = False,
    drive_id: str = "drive-main",
) -> DriveItemInfo:
    timestamp = datetime(2024, 5, 5, 9, 0, tzinfo=timezone.utc)
    return DriveItemInfo(
        file_id=file_id,
        drive_id=drive_id,
        name=name,
        mime=mime,
        size=len(data),
        created_time=timestamp,
        modified_time=timestamp,
        revision=revision,
        md5=hashlib.md5(data).hexdigest(),
        parent_path="/Library",
        trashed=trashed,
    )


@pytest.fixture(scope="session")
def video_bytes(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = tmp_path_factory.mktemp("e2e-media") / "service.mp4"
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
            "testsrc=size=160x120:rate=10:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-metadata",
            f"creation_time={VIDEO_CREATION_TIME}",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return path.read_bytes()


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any code path tries a real Google HTTP request."""

    import urllib.request

    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("external network access attempted in offline E2E test")

    monkeypatch.setattr(urllib.request, "urlopen", blocked)


@pytest.fixture
def e2e(
    client: TestClient,
    settings: Settings,
    tmp_path: Path,
) -> Any:
    analyzer = TopicFakeAnalyzer()
    drive = E2EDriveSource()
    artifacts = ArtifactStore(
        settings.derived_root, max_bytes=settings.artifact_max_bytes
    )
    app.dependency_overrides[get_search_analyzer] = lambda: analyzer
    app.dependency_overrides[get_drive_source] = lambda: drive
    app.dependency_overrides[get_artifact_store] = lambda: artifacts
    if hasattr(app.state, "public_search_rate_buckets"):
        delattr(app.state, "public_search_rate_buckets")
    context = SimpleNamespace(
        analyzer=analyzer,
        drive=drive,
        artifacts=artifacts,
        temp_root=tmp_path / "worker-temp",
    )
    try:
        yield context
    finally:
        app.dependency_overrides.pop(get_search_analyzer, None)
        app.dependency_overrides.pop(get_drive_source, None)
        app.dependency_overrides.pop(get_artifact_store, None)
        if hasattr(app.state, "public_search_rate_buckets"):
            delattr(app.state, "public_search_rate_buckets")


# ---------------------------------------------------------------------------
# HTTP/auth/worker helpers
# ---------------------------------------------------------------------------


@dataclass
class LoggedInUser:
    id: str
    email: str
    role: str
    csrf_token: str

    @property
    def headers(self) -> dict[str, str]:
        return {"X-CSRF-Token": self.csrf_token}


def seed_bootstrap_maintainer(
    db_session: Session, email: str = BOOTSTRAP_MAINTAINER_EMAIL
) -> User:
    user = User(
        email=email,
        display_name="Bootstrap Maintainer",
        role="maintainer",
        status="active",
        approved_at=utcnow(),
    )
    db_session.add(user)
    db_session.commit()
    return user


def google_login(
    client: TestClient,
    fake_oidc: Any,
    *,
    email: str,
    sub: str | None = None,
    name: str | None = None,
) -> Any:
    client.cookies.clear()
    fake_oidc.identity = GoogleIdentity(
        sub=sub or f"google-sub-{email}",
        email=email,
        name=name or email.split("@")[0].replace(".", " ").title(),
    )
    start = client.get("/auth/google/login", follow_redirects=False)
    assert start.status_code == 302, start.text
    query = parse_qs(urlparse(start.headers["location"]).query)
    state = query["state"][0]
    return client.get(
        "/auth/google/callback",
        params={"code": f"code-{email}", "state": state},
        follow_redirects=False,
    )


def login_ok(
    client: TestClient,
    fake_oidc: Any,
    email: str,
    *,
    sub: str | None = None,
) -> LoggedInUser:
    response = google_login(client, fake_oidc, email=email, sub=sub)
    assert response.status_code == 302, response.text
    assert response.headers["location"] == "/"
    me = client.get("/api/auth/me")
    assert me.status_code == 200, me.text
    body = me.json()
    return LoggedInUser(
        id=body["id"],
        email=body["email"],
        role=body["role"],
        csrf_token=body["csrf_token"],
    )


def create_user_via_admin(
    client: TestClient,
    actor: LoggedInUser,
    email: str,
    role: str,
) -> dict[str, Any]:
    response = client.post(
        "/api/admin/users",
        json={
            "email": email,
            "role": role,
            "display_name": role.replace("_", " ").title(),
        },
        headers=actor.headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


def setup_accounts(
    client: TestClient,
    db_session: Session,
    fake_oidc: Any,
) -> LoggedInUser:
    seed_bootstrap_maintainer(db_session)
    maintainer = login_ok(client, fake_oidc, BOOTSTRAP_MAINTAINER_EMAIL)
    for email, role in (
        (SECOND_MAINTAINER_EMAIL, "maintainer"),
        (LEADER_EMAIL, "leader"),
        (TEAM_EMAIL, "team_member"),
        (REGULAR_EMAIL, "regular_member"),
    ):
        created = create_user_via_admin(client, maintainer, email, role)
        assert created["email"] == email
        assert created["role"] == role
        assert created["status"] == "active"
        assert created["approved_at"] is not None
    return maintainer


def make_sample_library(
    drive: E2EDriveSource,
    video_bytes: bytes,
    *,
    include_video: bool = True,
) -> dict[str, bytes]:
    media: dict[str, bytes] = {
        "red": make_photo_bytes((220, 30, 30)),
        "blue": make_photo_bytes((30, 60, 220)),
        "green": make_photo_bytes((30, 180, 60)),
    }
    drive.add(
        make_media_info(
            "drive-red", "worship-photo.jpg", "image/jpeg", media["red"]
        ),
        media["red"],
    )
    drive.add(
        make_media_info(
            "drive-blue", "baptism-photo.jpg", "image/jpeg", media["blue"]
        ),
        media["blue"],
    )
    drive.add(
        make_media_info(
            "drive-green", "picnic-photo.jpg", "image/jpeg", media["green"]
        ),
        media["green"],
    )
    if include_video:
        media["video"] = video_bytes
        drive.add(
            make_media_info(
                "drive-video", "service.mp4", "video/mp4", video_bytes
            ),
            video_bytes,
        )
    return media


def drain_worker(
    db_session: Session,
    drive: E2EDriveSource,
    analyzer: Any,
    artifacts: ArtifactStore,
    settings: Settings,
    temp_root: Path,
) -> list[Any]:
    queue = DatabaseJobQueue(db_session, settings=settings)
    worker = LocalWorker(
        db_session,
        source=drive,
        analyzer=analyzer,
        artifacts=artifacts,
        settings=settings,
        queue=queue,
        temp_root=temp_root,
    )
    results: list[Any] = []
    while True:
        result = worker.run_once("e2e-worker")
        if result is None:
            break
        results.append(result)
    db_session.expire_all()
    return results


def full_sync_and_process(
    db_session: Session,
    e2e: Any,
    settings: Settings,
) -> tuple[Any, list[Any]]:
    queue = DatabaseJobQueue(db_session, settings=settings)
    sync = SyncService(db_session, e2e.drive, queue, settings=settings)
    downloads_before_sync = len(e2e.drive.download_calls)
    stats = sync.full_scan("drive-main")
    assert len(e2e.drive.download_calls) == downloads_before_sync
    db_session.expire_all()
    results = drain_worker(
        db_session,
        e2e.drive,
        e2e.analyzer,
        e2e.artifacts,
        settings,
        e2e.temp_root,
    )
    return stats, results


def delta_sync_and_process(
    db_session: Session,
    e2e: Any,
    settings: Settings,
) -> tuple[Any, list[Any]]:
    queue = DatabaseJobQueue(db_session, settings=settings)
    sync = SyncService(db_session, e2e.drive, queue, settings=settings)
    downloads_before_sync = len(e2e.drive.download_calls)
    stats = sync.sync_delta("drive-main")
    assert len(e2e.drive.download_calls) == downloads_before_sync
    db_session.expire_all()
    results = drain_worker(
        db_session,
        e2e.drive,
        e2e.analyzer,
        e2e.artifacts,
        settings,
        e2e.temp_root,
    )
    return stats, results


def bootstrap_indexed_library(
    client: TestClient,
    db_session: Session,
    fake_oidc: Any,
    e2e: Any,
    settings: Settings,
    video_bytes: bytes,
    *,
    include_video: bool = False,
) -> tuple[LoggedInUser, dict[str, bytes]]:
    maintainer = setup_accounts(client, db_session, fake_oidc)
    media = make_sample_library(
        e2e.drive, video_bytes, include_video=include_video
    )
    stats, results = full_sync_and_process(db_session, e2e, settings)
    expected_count = len(media)
    assert stats.scanned == expected_count
    assert stats.enqueued == expected_count
    assert len(results) == expected_count
    return maintainer, media


def item_by_file_id(db_session: Session, file_id: str) -> DriveItem:
    db_session.expire_all()
    item = db_session.scalar(
        select(DriveItem).where(DriveItem.drive_file_id == file_id)
    )
    assert item is not None, f"missing drive item {file_id}"
    return item


def assert_unavailable(response: Any) -> None:
    assert response.status_code == 404, response.text
    assert response.json() == UNAVAILABLE_BODY


def assert_derived_only(
    settings: Settings,
    artifacts: ArtifactStore,
    original_bytes: list[bytes],
    original_names: set[str],
) -> None:
    derived_files = sorted(
        path for path in settings.derived_root.rglob("*") if path.is_file()
    )
    assert derived_files, "expected derived artifacts after indexing"
    original_hashes = {hashlib.sha256(data).hexdigest() for data in original_bytes}
    for path in derived_files:
        rel = path.relative_to(settings.derived_root)
        assert any(part in ALLOWED_KINDS for part in rel.parts), rel
        assert path.name not in original_names
        assert hashlib.sha256(path.read_bytes()).hexdigest() not in original_hashes
    assert all(path.is_file() for path in derived_files)


def assert_db_artifacts_derived_only(
    db_session: Session, artifacts: ArtifactStore, settings: Settings
) -> None:
    rows = list(db_session.scalars(select(MediaArtifact)).all())
    for row in rows:
        assert row.kind in ALLOWED_KINDS
        rel = Path(row.path)
        assert rel.parts and rel.parts[0] == str(row.item_id)
        assert artifacts.exists(row.path)
    # No DB artifact row points outside the derived root.
    for path in settings.derived_root.rglob("*"):
        if path.is_file():
            assert path.resolve().is_relative_to(settings.derived_root.resolve())


def item_view(
    client: TestClient, item_id: Any
) -> dict[str, Any]:
    response = client.get(f"/api/items/{item_id}")
    assert response.status_code == 200, response.text
    return response.json()


def tag_keys_from_detail(detail: dict[str, Any]) -> set[tuple[str, str]]:
    return {(entry["kind"], entry["label"]) for entry in detail["tags"]}


# ---------------------------------------------------------------------------
# 1 + 7: Allowlist, OAuth login, CSRF and role matrix
# ---------------------------------------------------------------------------


def test_e2e_allowlist_roles_oauth_and_csrf(
    client: TestClient,
    db_session: Session,
    fake_oidc: Any,
) -> None:
    seed_bootstrap_maintainer(db_session)

    # Unapproved Google email is rejected and never auto-created.
    unapproved = google_login(
        client,
        fake_oidc,
        email="stranger@example.org",
        sub="google-stranger",
    )
    assert unapproved.status_code == 403
    assert unapproved.json()["detail"]["code"] == "not_approved"
    assert (
        db_session.scalar(
            select(User).where(User.email == "stranger@example.org")
        )
        is None
    )

    maintainer = login_ok(client, fake_oidc, BOOTSTRAP_MAINTAINER_EMAIL)
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["capabilities"] == EXPECTED_CAPABILITIES["maintainer"]

    # CSRF is enforced on unsafe mutations before anything is written.
    missing_csrf = client.post(
        "/api/admin/users",
        json={"email": "csrf-missing@example.org", "role": "team_member"},
    )
    assert missing_csrf.status_code == 403
    assert missing_csrf.json()["detail"]["code"] == "csrf_invalid"
    bad_csrf = client.post(
        "/api/admin/users",
        json={"email": "csrf-bad@example.org", "role": "team_member"},
        headers={"X-CSRF-Token": "not-the-token"},
    )
    assert bad_csrf.status_code == 403
    assert bad_csrf.json()["detail"]["code"] == "csrf_invalid"
    assert (
        db_session.scalar(
            select(User).where(
                User.email.in_(["csrf-missing@example.org", "csrf-bad@example.org"])
            )
        )
        is None
    )

    # Maintainer provisions allowlisted accounts for every role via admin API.
    for email, role in (
        (SECOND_MAINTAINER_EMAIL, "maintainer"),
        (LEADER_EMAIL, "leader"),
        (TEAM_EMAIL, "team_member"),
        (REGULAR_EMAIL, "regular_member"),
    ):
        created = create_user_via_admin(client, maintainer, email, role)
        assert created["role"] == role
        assert created["status"] == "active"
        assert created["approved_at"] is not None
        assert created["approved_by_id"] == maintainer.id
        assert "google_sub" not in created

    # Every approved role logs in through the fake Google callback with exact
    # capabilities; no passwords or auto-provisioning exist.
    for email, role in (
        (SECOND_MAINTAINER_EMAIL, "maintainer"),
        (LEADER_EMAIL, "leader"),
        (TEAM_EMAIL, "team_member"),
        (REGULAR_EMAIL, "regular_member"),
    ):
        session = login_ok(client, fake_oidc, email)
        assert session.role == role
        assert session.email == email
        assert client.get("/api/auth/me").json()["capabilities"] == (
            EXPECTED_CAPABILITIES[role]
        )

    # Leader can help allowlist non-maintainer accounts, but cannot create,
    # promote or modify a maintainer. Leader never has system capability.
    leader = login_ok(client, fake_oidc, LEADER_EMAIL)
    assert client.get("/api/auth/me").json()["capabilities"] == (
        EXPECTED_CAPABILITIES["leader"]
    )
    leader_created = create_user_via_admin(
        client, leader, "leader-created@example.org", "team_member"
    )
    assert leader_created["approved_by_id"] == leader.id
    leader_denied = client.post(
        "/api/admin/users",
        json={"email": "nope-maintainer@example.org", "role": "maintainer"},
        headers=leader.headers,
    )
    assert leader_denied.status_code == 403
    assert leader_denied.json()["detail"]["code"] == "forbidden"
    assert (
        db_session.scalar(
            select(User).where(User.email == "nope-maintainer@example.org")
        )
        is None
    )
    maintainer_row = db_session.scalar(
        select(User).where(User.email == BOOTSTRAP_MAINTAINER_EMAIL)
    )
    assert maintainer_row is not None
    for payload in ({"role": "team_member"}, {"status": "disabled"}):
        denied = client.patch(
            f"/api/admin/users/{maintainer_row.id}",
            json=payload,
            headers=leader.headers,
        )
        assert denied.status_code == 403
        assert denied.json()["detail"]["code"] == "forbidden"
    db_session.refresh(maintainer_row)
    assert maintainer_row.role == "maintainer" and maintainer_row.status == "active"

    # team_member and regular_member cannot use any allowlist/admin endpoint.
    target = db_session.scalar(
        select(User).where(User.email == LEADER_EMAIL)
    )
    assert target is not None
    for email in (TEAM_EMAIL, REGULAR_EMAIL):
        member = login_ok(client, fake_oidc, email)
        assert client.get("/api/admin/users").status_code == 403
        assert (
            client.post(
                "/api/admin/users",
                json={"email": "member-denied@example.org", "role": "team_member"},
                headers=member.headers,
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/admin/users/{target.id}",
                json={"role": "maintainer"},
                headers=member.headers,
            ).status_code
            == 403
        )
        assert client.get("/api/auth/me").json()["capabilities"]["manage_system"] is False

    # Maintainer has system capability and can create/hold any role; can
    # promote or disable non-maintainer accounts.
    maintainer = login_ok(client, fake_oidc, BOOTSTRAP_MAINTAINER_EMAIL)
    assert client.get("/api/auth/me").json()["capabilities"]["manage_system"] is True
    assert client.get("/api/auth/me").json()["capabilities"]["manage_allowlist"] is True
    role_change = create_user_via_admin(
        client, maintainer, "role-change@example.org", "regular_member"
    )
    for next_role in ("maintainer", "leader"):
        promoted = client.patch(
            f"/api/admin/users/{role_change['id']}",
            json={"role": next_role},
            headers=maintainer.headers,
        )
        assert promoted.status_code == 200 and promoted.json()["role"] == next_role
    disabled = client.patch(
        f"/api/admin/users/{role_change['id']}",
        json={"status": "disabled"},
        headers=maintainer.headers,
    )
    assert disabled.status_code == 200 and disabled.json()["status"] == "disabled"
    listed_default = client.get("/api/admin/users").json()
    assert all(user["email"] != "role-change@example.org" for user in listed_default)
    listed_all = client.get(
        "/api/admin/users", params={"include_disabled": "true"}
    ).json()
    assert any(
        user["email"] == "role-change@example.org" and user["status"] == "disabled"
        for user in listed_all
    )

    # Disabled accounts are rejected at Google login without binding a subject.
    disabled_callback = google_login(
        client,
        fake_oidc,
        email="role-change@example.org",
        sub="google-disabled",
    )
    assert disabled_callback.status_code == 403
    assert disabled_callback.json()["detail"]["code"] == "account_disabled"
    db_session.expire_all()
    disabled_user = db_session.scalar(
        select(User).where(User.email == "role-change@example.org")
    )
    assert disabled_user is not None
    assert disabled_user.google_sub is None
    assert disabled_user.last_login_at is None


# ---------------------------------------------------------------------------
# 2: Drive sync, automatic indexing, derived-only storage, delta lifecycle
# ---------------------------------------------------------------------------


def test_e2e_drive_ingest_search_delta_and_derived_only(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_oidc: Any,
    e2e: Any,
    video_bytes: bytes,
) -> None:
    maintainer, media = bootstrap_indexed_library(
        client,
        db_session,
        fake_oidc,
        e2e,
        settings,
        video_bytes,
        include_video=True,
    )
    _ = maintainer

    # Sync never downloads originals; only the worker streamed originals.
    assert set(e2e.drive.download_calls) == {
        "drive-red",
        "drive-blue",
        "drive-green",
        "drive-video",
    }
    red = item_by_file_id(db_session, "drive-red")
    blue = item_by_file_id(db_session, "drive-blue")
    green = item_by_file_id(db_session, "drive-green")
    video = item_by_file_id(db_session, "drive-video")
    assert {red.status, blue.status, green.status, video.status} == {"ready"}
    assert red.media_type == "photo" and video.media_type == "video"

    # Automatic captions/embeddings/faces with zero manual tags or mappings.
    # Detected faces are grouped into unnamed candidate clusters only.
    assert db_session.scalar(select(func.count()).select_from(ItemTag)) == 0
    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == 0
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0
    clusters = list(db_session.scalars(select(FaceCluster)).all())
    assert clusters
    assert all(cluster.status == "candidate" for cluster in clusters)
    assert all(cluster.entity_id is None for cluster in clusters)
    assert all(cluster.suggested_entity_id is None for cluster in clusters)
    assert all(cluster.created_by_id is None for cluster in clusters)
    total_observations = 0
    for item in (red, blue, green, video):
        assert item.indexed_at is not None
        assert item.visual_embedding is not None
        assert len(list(item.visual_embedding)) == EMBEDDING_DIM
        annotations = db_session.scalars(
            select(AutoAnnotation).where(AutoAnnotation.item_id == item.id)
        ).all()
        assert annotations
        faces = db_session.scalars(
            select(FaceObservation).where(FaceObservation.item_id == item.id)
        ).all()
        assert faces
        assert all(len(list(face.embedding)) == FACE_EMBEDDING_DIM for face in faces)
        total_observations += len(faces)
    assert (
        db_session.scalar(select(func.count()).select_from(FaceClusterMember))
        == total_observations
    )
    assert [(a.description) for a in db_session.scalars(
        select(AutoAnnotation).where(AutoAnnotation.item_id == red.id)
    ).all()] == ["choir singing at Sunday worship service"]
    assert e2e.artifacts.kinds(red.id) == ["thumbnail"]
    assert e2e.artifacts.kinds(video.id) == ["poster", "video_proxy"]
    assert all(
        job.status == "succeeded"
        for job in db_session.scalars(select(Job)).all()
    )

    # No original bytes or original filenames under the derived artifact root.
    assert_db_artifacts_derived_only(db_session, e2e.artifacts, settings)
    assert_derived_only(
        settings,
        e2e.artifacts,
        list(media.values()),
        {
            "worship-photo.jpg",
            "baptism-photo.jpg",
            "picnic-photo.jpg",
            "service.mp4",
        },
    )
    assert not e2e.temp_root.exists()

    # Natural-language HTTP search resolves unlabelled caption/semantic match.
    regular = login_ok(client, fake_oidc, REGULAR_EMAIL)
    semantic = client.post(
        "/api/search",
        json={"q": "hymns congregation music", "per_page": 100},
        headers=regular.headers,
    )
    assert semantic.status_code == 200, semantic.text
    semantic_body = semantic.json()
    assert semantic_body["total"] == 2
    assert {entry["id"] for entry in semantic_body["items"]} == {
        str(red.id),
        str(video.id),
    }
    for entry in semantic_body["items"]:
        assert entry["matched_description"] is not None
        assert "worship" in entry["matched_description"]
        assert entry["score"] > 0.0
    get_search = client.get(
        "/api/search",
        params={"q": "baptism river water", "per_page": 100},
    )
    assert get_search.status_code == 200
    assert [entry["id"] for entry in get_search.json()["items"]] == [str(blue.id)]
    video_search = client.post(
        "/api/search",
        json={"q": "hymns congregation music", "media_type": "video"},
        headers=regular.headers,
    )
    assert video_search.status_code == 200
    assert [entry["id"] for entry in video_search.json()["items"]] == [
        str(video.id)
    ]
    assert get_search.json()["items"][0]["tags"] == []

    # Item detail/media endpoints work for the approved regular member.
    detail = client.get(f"/api/items/{red.id}")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["annotations"][0]["description"] == (
        "choir singing at Sunday worship service"
    )
    assert detail_body["annotations"][0]["advisory"] is True
    # No auto face naming: candidates are unnamed and never matched as people.
    assert detail_body["faces"]
    assert all(face["confirmed_person"] is None for face in detail_body["faces"])
    assert all(face["cluster_status"] == "candidate" for face in detail_body["faces"])
    assert detail_body["people"] == []
    clusters_response = client.get("/api/people/clusters", headers=regular.headers)
    assert clusters_response.status_code == 200
    people_clusters = clusters_response.json()["clusters"]
    assert people_clusters
    assert all(entry["status"] == "candidate" for entry in people_clusters)
    assert all(entry["entity_id"] is None for entry in people_clusters)
    assert all(entry["entity_name"] is None for entry in people_clusters)
    assert all(
        entry["face_count"] >= 1 for entry in people_clusters
    )
    thumbnail = client.get(f"/api/items/{red.id}/thumbnail")
    assert thumbnail.status_code == 200
    assert thumbnail.headers["content-type"].startswith("image/jpeg")
    stream = client.get(f"/api/items/{red.id}/stream")
    assert stream.status_code == 200
    assert stream.content == media["red"]
    download = client.get(f"/api/items/{red.id}/download")
    assert download.status_code == 200
    assert download.content == media["red"]
    assert "attachment" in download.headers["content-disposition"]

    # New upload is discovered automatically through delta sync, enqueued and
    # indexed without any manual scan; search reflects it immediately.
    yellow = make_photo_bytes((230, 200, 30))
    new_info = make_media_info(
        "drive-new", "new-upload.jpg", "image/jpeg", yellow
    )
    e2e.drive.upload(new_info, yellow)
    delta_stats, delta_results = delta_sync_and_process(
        db_session, e2e, settings
    )
    assert delta_stats.scanned == 1 and delta_stats.enqueued == 1
    assert len(delta_results) == 1
    new_item = item_by_file_id(db_session, "drive-new")
    assert new_item.status == "ready"
    found_new = client.post(
        "/api/search",
        json={"q": "volunteers building homes"},
        headers=regular.headers,
    )
    assert found_new.status_code == 200
    assert [entry["id"] for entry in found_new.json()["items"]] == [
        str(new_item.id)
    ]

    # Trashing through delta removes it from search, media access and derived
    # artifact files at once.
    e2e.drive.trash("drive-new")
    trash_stats, trash_results = delta_sync_and_process(db_session, e2e, settings)
    assert trash_stats.scanned == 1 and trash_stats.enqueued == 0
    assert trash_results == []
    new_item = item_by_file_id(db_session, "drive-new")
    assert new_item.status == "deleted"
    assert new_item.visual_embedding is None
    assert e2e.artifacts.list_item(new_item.id) == []
    assert not (settings.derived_root / str(new_item.id)).exists()
    assert db_session.scalar(
        select(func.count())
        .select_from(AutoAnnotation)
        .where(AutoAnnotation.item_id == new_item.id)
    ) == 0
    gone_search = client.post(
        "/api/search",
        json={"q": "volunteers building homes"},
        headers=regular.headers,
    )
    assert gone_search.status_code == 200
    assert gone_search.json()["total"] == 0
    assert client.get(f"/api/items/{new_item.id}").status_code == 404
    assert client.get(f"/api/items/{new_item.id}/stream").status_code == 404
    assert client.get(f"/api/items/{new_item.id}/thumbnail").status_code == 404

    # A deleted change event behaves the same way.
    another_yellow = make_photo_bytes((235, 205, 35))
    delete_info = make_media_info(
        "drive-delete", "delete-upload.jpg", "image/jpeg", another_yellow
    )
    e2e.drive.upload(delete_info, another_yellow)
    delete_stats, delete_results = delta_sync_and_process(
        db_session, e2e, settings
    )
    assert delete_stats.enqueued == 1 and len(delete_results) == 1
    to_delete = item_by_file_id(db_session, "drive-delete")
    assert to_delete.status == "ready"
    e2e.drive.delete("drive-delete")
    delta_delete_stats, delta_delete_results = delta_sync_and_process(
        db_session, e2e, settings
    )
    assert delta_delete_stats.scanned == 1 and delta_delete_stats.enqueued == 0
    assert delta_delete_results == []
    to_delete = item_by_file_id(db_session, "drive-delete")
    assert to_delete.status == "deleted"
    assert e2e.artifacts.list_item(to_delete.id) == []
    assert not (settings.derived_root / str(to_delete.id)).exists()
    assert (
        client.post(
            "/api/search",
            json={"q": "volunteers building homes"},
            headers=regular.headers,
        ).json()["total"]
        == 0
    )
    assert client.get(f"/api/items/{to_delete.id}/stream").status_code == 404

    # Final derived-only check including all processed uploads.
    all_originals = [
        *media.values(),
        yellow,
        another_yellow,
    ]
    assert_db_artifacts_derived_only(db_session, e2e.artifacts, settings)
    assert_derived_only(
        settings,
        e2e.artifacts,
        all_originals,
        {
            "worship-photo.jpg",
            "baptism-photo.jpg",
            "picnic-photo.jpg",
            "service.mp4",
            "new-upload.jpg",
            "delete-upload.jpg",
        },
    )
    assert not e2e.temp_root.exists()


# ---------------------------------------------------------------------------
# 3: Regular member contributions, immediate search and denied capabilities
# ---------------------------------------------------------------------------


def test_e2e_regular_member_contributions_and_denials(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_oidc: Any,
    e2e: Any,
    video_bytes: bytes,
) -> None:
    bootstrap_indexed_library(
        client,
        db_session,
        fake_oidc,
        e2e,
        settings,
        video_bytes,
        include_video=False,
    )
    red = item_by_file_id(db_session, "drive-red")
    blue = item_by_file_id(db_session, "drive-blue")
    green = item_by_file_id(db_session, "drive-green")

    regular = login_ok(client, fake_oidc, REGULAR_EMAIL)
    assert regular.role == "regular_member"
    me = client.get("/api/auth/me").json()
    assert me["capabilities"] == EXPECTED_CAPABILITIES["regular_member"]

    # Approved regular member has full library search/browse/download access.
    assert client.get("/api/search").status_code == 200
    assert client.get("/api/search").json()["total"] == 3
    search_red = client.post(
        "/api/search",
        json={"q": "hymns congregation music"},
        headers=regular.headers,
    )
    assert search_red.status_code == 200
    assert [entry["id"] for entry in search_red.json()["items"]] == [str(red.id)]
    assert client.get(f"/api/items/{red.id}").status_code == 200
    assert client.get(f"/api/items/{red.id}/thumbnail").status_code == 200
    assert client.get(f"/api/items/{red.id}/stream").status_code == 200
    assert client.get(f"/api/items/{red.id}/download").status_code == 200
    assert client.get("/api/tags").status_code == 200
    assert client.get("/api/entities").status_code == 200
    assert client.get("/api/people/clusters").status_code == 200
    assert client.get("/api/history").status_code == 200
    # Indexing creates unnamed candidate clusters but never names/entities.
    assert client.get("/api/entities").json()["entities"] == []
    clusters_body = client.get(
        "/api/people/clusters", headers=regular.headers
    ).json()["clusters"]
    assert clusters_body
    assert all(entry["status"] == "candidate" for entry in clusters_body)
    assert all(entry["entity_id"] is None for entry in clusters_body)
    assert all(entry["entity_name"] is None for entry in clusters_body)
    detail = item_view(client, red.id)
    assert detail["people"] == [] and detail["faces"]
    assert all(face["confirmed_person"] is None for face in detail["faces"])
    assert all(face["cluster_status"] == "candidate" for face in detail["faces"])

    # Regular member creates speaker/group/person master mappings immediately.
    def create_entity(kind: str, name: str) -> dict[str, Any]:
        response = client.post(
            "/api/entities",
            json={"kind": kind, "name": name},
            headers=regular.headers,
        )
        assert response.status_code == 201, response.text
        return response.json()["entity"]

    alice = create_entity("person", "Alice Chen")
    alicia = create_entity("person", "Alicia Chen")
    speaker = create_entity("speaker", "Pastor Lee")
    youth = create_entity("ministry_group", "Youth Group")
    youth2 = create_entity("ministry_group", "Youth Fellowship")

    # Unnamed candidate face clusters are never matched by confirmed person filters.
    unmatched_person = client.post(
        "/api/search",
        json={"person_ids": [alice["id"]], "per_page": 100},
        headers=regular.headers,
    )
    assert unmatched_person.status_code == 200
    assert unmatched_person.json()["total"] == 0

    # Bulk tags event/action/person over a selection.
    tag_response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id), str(blue.id)],
            "add": [
                {"kind": "event", "label": "Sunday Service"},
                {"kind": "action", "label": "Baptism"},
                {"kind": "person", "entity_id": alicia["id"]},
            ],
            "remove": [],
        },
        headers=regular.headers,
    )
    assert tag_response.status_code == 200, tag_response.text
    tag_event_id = tag_response.json()["change_event_id"]
    assert tag_response.json()["change_event_id"]
    red_detail = item_view(client, red.id)
    assert ("event", "Sunday Service") in tag_keys_from_detail(red_detail)
    assert ("action", "Baptism") in tag_keys_from_detail(red_detail)
    assert red_detail["people"] == ["Alicia Chen"]

    # Merge person source into target; tags resolve and search updates at once.
    merge_person = client.post(
        "/api/entities/merge",
        json={"source_id": alicia["id"], "target_id": alice["id"]},
        headers=regular.headers,
    )
    assert merge_person.status_code == 200, merge_person.text
    assert "Alicia Chen" in merge_person.json()["entity"]["aliases"]
    assert item_view(client, red.id)["people"] == ["Alice Chen"]
    # Create/merge ministry group mapping too.
    merge_group = client.post(
        "/api/entities/merge",
        json={"source_id": youth2["id"], "target_id": youth["id"]},
        headers=regular.headers,
    )
    assert merge_group.status_code == 200, merge_group.text
    assert "Youth Fellowship" in merge_group.json()["entity"]["aliases"]
    groups = client.get("/api/entities", params={"kind": "ministry_group"}).json()
    assert [entry["id"] for entry in groups["entities"]] == [youth["id"]]

    # Regular member can add speaker/group entity tags too.
    entity_tag_response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id)],
            "add": [
                {"kind": "speaker", "entity_id": speaker["id"]},
                {"kind": "ministry_group", "entity_id": youth["id"]},
            ],
            "remove": [],
        },
        headers=regular.headers,
    )
    assert entity_tag_response.status_code == 200, entity_tag_response.text
    assert item_view(client, red.id)["speakers"] == ["Pastor Lee"]
    assert item_view(client, red.id)["groups"] == ["Youth Group"]

    # Changes are visible immediately to team search (including merged alias).
    team = login_ok(client, fake_oidc, TEAM_EMAIL)
    by_event = client.post(
        "/api/search",
        json={"event_tags": ["Sunday Service"], "per_page": 100},
        headers=team.headers,
    )
    assert by_event.status_code == 200
    assert {entry["id"] for entry in by_event.json()["items"]} == {
        str(red.id),
        str(blue.id),
    }
    by_person = client.post(
        "/api/search",
        json={"person_ids": [alice["id"]]},
        headers=team.headers,
    )
    assert {entry["id"] for entry in by_person.json()["items"]} == {
        str(red.id),
        str(blue.id),
    }
    for q in ("Alicia Chen", "Alice Chen"):
        alias_search = client.post(
            "/api/search", json={"q": q}, headers=team.headers
        )
        assert alias_search.status_code == 200
        assert {entry["id"] for entry in alias_search.json()["items"]} == {
            str(red.id),
            str(blue.id),
        }
    by_speaker = client.post(
        "/api/search",
        json={"speaker_ids": [speaker["id"]]},
        headers=team.headers,
    )
    assert [entry["id"] for entry in by_speaker.json()["items"]] == [str(red.id)]
    by_group = client.post(
        "/api/search",
        json={"ministry_group_ids": [youth["id"]]},
        headers=team.headers,
    )
    assert [entry["id"] for entry in by_group.json()["items"]] == [str(red.id)]

    # Team creates one audience link so regular denial covers every link op.
    link_response = client.post(
        "/api/links",
        json={"title": "Team Link", "item_ids": [str(red.id)]},
        headers=team.headers,
    )
    assert link_response.status_code == 201, link_response.text
    link_id = link_response.json()["id"]

    regular = login_ok(client, fake_oidc, REGULAR_EMAIL)
    # Regular member cannot manage share links, admin users, system or undo.
    assert client.get("/api/links").status_code == 403
    for method, path, payload in (
        ("post", "/api/links", {"title": "Nope", "item_ids": [str(red.id)]}),
        ("get", f"/api/links/{link_id}", None),
        ("patch", f"/api/links/{link_id}", {"title": "Nope"}),
        (
            "post",
            f"/api/links/{link_id}/selection",
            {"item_ids": [str(blue.id)]},
        ),
        ("post", f"/api/links/{link_id}/disable", {}),
        ("post", f"/api/links/{link_id}/enable", {}),
    ):
        kwargs: dict[str, Any] = {"headers": regular.headers}
        if payload is not None:
            kwargs["json"] = payload
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 403, (method, path, response.text)
    assert client.get("/api/admin/users").status_code == 403
    assert (
        client.post(
            "/api/admin/users",
            json={"email": "regular-created@example.org", "role": "regular_member"},
            headers=regular.headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/history/{tag_event_id}/undo",
            headers=regular.headers,
        ).status_code
        == 403
    )
    # Undo denial did not mutate tags or create a compensating event.
    assert ("action", "Baptism") in tag_keys_from_detail(item_view(client, red.id))
    assert client.get("/api/history").status_code == 200
    # CSRF still enforced for regular member mutations.
    no_csrf = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(green.id)],
            "add": [{"kind": "event", "label": "Should Not Apply"}],
            "remove": [],
        },
    )
    assert no_csrf.status_code == 403
    assert no_csrf.json()["detail"]["code"] == "csrf_invalid"
    assert ("event", "Should Not Apply") not in tag_keys_from_detail(
        item_view(client, green.id)
    )


# ---------------------------------------------------------------------------
# 4 + 5: Team tags/mappings, snapshots, public viewer and download toggle
# ---------------------------------------------------------------------------


def test_e2e_team_links_public_snapshot_and_download_toggle(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_oidc: Any,
    e2e: Any,
    video_bytes: bytes,
) -> None:
    bootstrap_indexed_library(
        client,
        db_session,
        fake_oidc,
        e2e,
        settings,
        video_bytes,
        include_video=True,
    )
    red = item_by_file_id(db_session, "drive-red")
    blue = item_by_file_id(db_session, "drive-blue")
    green = item_by_file_id(db_session, "drive-green")
    video = item_by_file_id(db_session, "drive-video")
    media = {
        "red": e2e.drive.files["drive-red"],
        "video": video_bytes,
    }
    team = login_ok(client, fake_oidc, TEAM_EMAIL)

    def create_entity(kind: str, name: str) -> dict[str, Any]:
        response = client.post(
            "/api/entities",
            json={"kind": kind, "name": name},
            headers=team.headers,
        )
        assert response.status_code == 201, response.text
        return response.json()["entity"]

    alice = create_entity("person", "Alice Chen")
    speaker = create_entity("speaker", "Pastor Lee")
    youth = create_entity("ministry_group", "Youth Group")

    def bulk_tags(item_ids: list[Any], add: list[dict[str, Any]]) -> dict[str, Any]:
        response = client.post(
            "/api/tags/bulk",
            json={
                "item_ids": [str(item_id) for item_id in item_ids],
                "add": add,
                "remove": [],
            },
            headers=team.headers,
        )
        assert response.status_code == 200, response.text
        return response.json()

    bulk_tags(
        [red.id],
        [
            {"kind": "event", "label": "Sunday Service"},
            {"kind": "action", "label": "Worship"},
            {"kind": "person", "entity_id": alice["id"]},
            {"kind": "speaker", "entity_id": speaker["id"]},
            {"kind": "ministry_group", "entity_id": youth["id"]},
        ],
    )
    bulk_tags(
        [blue.id],
        [
            {"kind": "event", "label": "Baptism Sunday"},
            {"kind": "action", "label": "Baptism"},
        ],
    )
    bulk_tags(
        [green.id],
        [
            {"kind": "event", "label": "Community Picnic"},
            {"kind": "action", "label": "Outreach"},
        ],
    )
    bulk_tags(
        [video.id],
        [
            {"kind": "event", "label": "Sunday Service"},
            {"kind": "action", "label": "Recording"},
        ],
    )

    def tags_snapshot() -> dict[str, set[tuple[str, str]]]:
        return {
            str(item.id): tag_keys_from_detail(item_view(client, item.id))
            for item in (red, blue, green, video)
        }

    events_before_links = db_session.scalar(
        select(func.count()).select_from(ChangeEvent)
    )
    _ = tags_snapshot()

    link_response = client.post(
        "/api/links",
        json={
            "title": "Sunday Highlights",
            "item_ids": [str(red.id), str(blue.id), str(video.id)],
            "note": "initial snapshot",
        },
        headers=team.headers,
    )
    assert link_response.status_code == 201, link_response.text
    link = link_response.json()
    link_id = link["id"]
    public_url = link["public_url"]
    token = public_url.removeprefix("/s/")
    assert public_url == f"/s/{token}"
    assert "public_token" not in link
    assert link["status"] == "active"
    assert link["download_enabled"] is True
    assert link["item_count"] == 3
    assert {entry["id"] for entry in link["items"]} == {
        str(red.id),
        str(blue.id),
        str(video.id),
    }
    assert "drive_file_id" not in str(link)
    snapshot_before_tag_change = {entry["id"] for entry in link["items"]}

    # Tag changes after link creation do not mutate the snapshot or link row.
    bulk_tags([red.id], [{"kind": "freeform", "label": "Featured"}])
    link_after_tags = client.get(f"/api/links/{link_id}")
    assert link_after_tags.status_code == 200
    assert link_after_tags.json()["public_url"] == public_url
    assert link_after_tags.json()["item_count"] == 3
    assert {
        entry["id"] for entry in link_after_tags.json()["items"]
    } == snapshot_before_tag_change

    # Replacing the link selection does not add/remove any tags.
    tags_before_replace = tags_snapshot()
    replaced = client.post(
        f"/api/links/{link_id}/selection",
        json={"item_ids": [str(red.id), str(video.id)], "note": "swap"},
        headers=team.headers,
    )
    assert replaced.status_code == 200, replaced.text
    assert replaced.json()["public_url"] == public_url
    assert replaced.json()["status"] == "active"
    assert replaced.json()["download_enabled"] is True
    assert {entry["id"] for entry in replaced.json()["items"]} == {
        str(red.id),
        str(video.id),
    }
    assert tags_snapshot() == tags_before_replace
    assert (
        db_session.scalar(select(func.count()).select_from(ChangeEvent))
        == events_before_links
        + 1  # only the explicit "Featured" tag action
    )

    # A new upload matching captions/tags is indexed but never auto-joins the
    # frozen snapshot.
    yellow = make_photo_bytes((230, 200, 30))
    e2e.drive.upload(
        make_media_info("drive-yellow", "new-community.jpg", "image/jpeg", yellow),
        yellow,
    )
    delta_stats, delta_results = delta_sync_and_process(
        db_session, e2e, settings
    )
    assert delta_stats.enqueued == 1 and len(delta_results) == 1
    yellow_item = item_by_file_id(db_session, "drive-yellow")
    assert yellow_item.status == "ready"
    bulk_tags(
        [yellow_item.id],
        [
            {"kind": "event", "label": "Community Day"},
            {"kind": "action", "label": "Volunteers"},
        ],
    )
    assert [
        entry["id"]
        for entry in client.post(
            "/api/search",
            json={"event_tags": ["Community Day"]},
            headers=team.headers,
        ).json()["items"]
    ] == [str(yellow_item.id)]
    link_after_upload = client.get(f"/api/links/{link_id}").json()
    assert {entry["id"] for entry in link_after_upload["items"]} == {
        str(red.id),
        str(video.id),
    }
    assert link_after_upload["item_count"] == 2

    # ---- Public viewer: no auth/session/CSRF ----
    client.cookies.clear()
    gallery = client.get(f"/api/public/links/{token}")
    assert gallery.status_code == 200, gallery.text
    gallery_body = gallery.json()
    assert gallery_body["title"] == "Sunday Highlights"
    assert gallery_body["download_enabled"] is True
    assert gallery_body["total"] == 2  # snapshot only, never library-wide count
    assert {entry["id"] for entry in gallery_body["items"]} == {
        str(red.id),
        str(video.id),
    }
    for entry in gallery_body["items"]:
        assert entry["thumbnail_url"] == (
            f"/api/public/links/{token}/items/{entry['id']}/thumbnail"
        )
        assert entry["stream_url"] == (
            f"/api/public/links/{token}/items/{entry['id']}/stream"
        )
        assert entry["download_url"] == (
            f"/api/public/links/{token}/items/{entry['id']}/download"
        )
        assert "drive_file_id" not in entry
        assert "drive_url" not in entry
    gallery_text = gallery.text
    for forbidden in (
        str(blue.id),
        str(green.id),
        str(yellow_item.id),
        "baptism-photo.jpg",
        "picnic-photo.jpg",
        "new-community.jpg",
        "Baptism Sunday",
        "Community Picnic",
        "Community Day",
        "drive-blue",
        "/api/items/",
    ):
        assert forbidden not in gallery_text

    # Natural-language scoped search only returns snapshot members.
    nl = client.post(
        f"/api/public/links/{token}/search",
        json={"q": "hymns congregation music", "per_page": 100},
    )
    assert nl.status_code == 200, nl.text
    nl_body = nl.json()
    assert nl_body["total"] == 2
    assert {entry["id"] for entry in nl_body["items"]} == {
        str(red.id),
        str(video.id),
    }
    assert all(entry["id"] in {str(red.id), str(video.id)} for entry in nl_body["items"])
    assert all("score" in entry for entry in nl_body["items"])

    # Searching for an outside item's caption never leaks it.
    outside_caption = client.post(
        f"/api/public/links/{token}/search",
        json={"q": "baptism river water", "per_page": 100},
    )
    assert outside_caption.status_code == 200
    assert outside_caption.json()["items"] == []
    assert outside_caption.json()["total"] == 0
    for forbidden in (str(blue.id), "baptism-photo.jpg", "baptism by the river"):
        assert forbidden not in outside_caption.text
    for query in (
        {"q": "volunteers building homes"},
        {"q": "picnic outreach"},
        {"event_tags": ["Community Picnic"]},
        {"event_tags": ["Community Day"]},
        {"event_tags": ["Baptism Sunday"]},
    ):
        leaked = client.post(
            f"/api/public/links/{token}/search", json=query
        )
        assert leaked.status_code == 200
        assert leaked.json()["total"] == 0, query
        assert leaked.json()["items"] == [], query

    # Scoped structured filters: event/person/speaker/group within snapshot.
    event_hits = client.post(
        f"/api/public/links/{token}/search",
        json={"event_tags": ["Sunday Service"], "per_page": 100},
    )
    assert event_hits.status_code == 200
    assert event_hits.json()["total"] == 2
    person_hits = client.post(
        f"/api/public/links/{token}/search",
        json={"person_ids": [alice["id"]]},
    )
    assert [entry["id"] for entry in person_hits.json()["items"]] == [str(red.id)]
    speaker_hits = client.post(
        f"/api/public/links/{token}/search",
        json={"speaker_ids": [speaker["id"]]},
    )
    assert [entry["id"] for entry in speaker_hits.json()["items"]] == [str(red.id)]
    group_hits = client.post(
        f"/api/public/links/{token}/search",
        json={"ministry_group_ids": [youth["id"]]},
    )
    assert [entry["id"] for entry in group_hits.json()["items"]] == [str(red.id)]
    assert (
        client.post(
            f"/api/public/links/{token}/search",
            json={"q": "worship", "person_ids": [alice["id"]]},
        ).json()["items"][0]["id"]
        == str(red.id)
    )

    # Snapshot item detail/stream/thumbnail/download work without login.
    red_detail = client.get(f"/api/public/links/{token}/items/{red.id}")
    assert red_detail.status_code == 200
    red_detail_body = red_detail.json()
    assert red_detail_body["people"] == ["Alice Chen"]
    assert red_detail_body["speakers"] == ["Pastor Lee"]
    assert red_detail_body["groups"] == ["Youth Group"]
    assert "drive_file_id" not in red_detail_body
    assert "drive_url" not in red_detail_body
    assert "/api/items/" not in red_detail.text
    thumb = client.get(
        f"/api/public/links/{token}/items/{red.id}/thumbnail"
    )
    assert thumb.status_code == 200
    assert thumb.headers["content-type"].startswith("image/jpeg")
    stream = client.get(
        f"/api/public/links/{token}/items/{video.id}/stream"
    )
    assert stream.status_code == 200
    assert stream.headers["content-type"].startswith("video/mp4")
    assert len(stream.content) > 0
    partial = client.get(
        f"/api/public/links/{token}/items/{video.id}/stream",
        headers={"Range": "bytes=0-9"},
    )
    assert partial.status_code == 206
    assert partial.content == stream.content[:10]
    download = client.get(
        f"/api/public/links/{token}/items/{red.id}/download"
    )
    assert download.status_code == 200
    assert download.content == media["red"]

    # Guessed/outside snapshot items are uniform 404, never leaked.
    for item in (blue, green, yellow_item):
        for suffix in ("", "/thumbnail", "/stream", "/download"):
            assert_unavailable(
                client.get(
                    f"/api/public/links/{token}/items/{item.id}{suffix}"
                )
            )
    assert_unavailable(client.get("/api/public/links/" + "A" * 43))
    assert_unavailable(
        client.post("/api/public/links/invalid/search", json={"q": "worship"})
    )
    # Public token access never grants an authenticated library session.
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/search").status_code == 401
    assert client.get("/api/links").status_code == 401

    # Turning download off denies only download; gallery/search/stream remain.
    team = login_ok(client, fake_oidc, TEAM_EMAIL)
    patched = client.patch(
        f"/api/links/{link_id}",
        json={
            "title": "Sunday Highlights Updated",
            "download_enabled": False,
            "note": "disable downloads",
        },
        headers=team.headers,
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["title"] == "Sunday Highlights Updated"
    assert patched.json()["download_enabled"] is False
    assert patched.json()["public_url"] == public_url
    client.cookies.clear()
    gallery_off = client.get(f"/api/public/links/{token}")
    assert gallery_off.status_code == 200
    assert gallery_off.json()["download_enabled"] is False
    assert all(entry["download_url"] is None for entry in gallery_off.json()["items"])
    assert (
        client.post(
            f"/api/public/links/{token}/search", json={"q": "worship"}
        ).status_code
        == 200
    )
    assert (
        client.get(f"/api/public/links/{token}/items/{red.id}").status_code
        == 200
    )
    assert (
        client.get(
            f"/api/public/links/{token}/items/{red.id}/thumbnail"
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/api/public/links/{token}/items/{video.id}/stream"
        ).status_code
        == 200
    )
    denied_download = client.get(
        f"/api/public/links/{token}/items/{red.id}/download"
    )
    assert denied_download.status_code == 403
    assert denied_download.json()["detail"]["code"] == "download_disabled"
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/{blue.id}/download")
    )

    # Disable keeps the list entry with audit status; public viewer is denied.
    team = login_ok(client, fake_oidc, TEAM_EMAIL)
    disabled = client.post(
        f"/api/links/{link_id}/disable",
        json={"note": "paused"},
        headers=team.headers,
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["status"] == "disabled"
    listed = client.get("/api/links")
    assert listed.status_code == 200
    listed_entry = next(
        entry for entry in listed.json()["links"] if entry["id"] == link_id
    )
    assert listed_entry["status"] == "disabled"
    assert listed_entry["public_url"] == public_url
    assert listed_entry["item_count"] == 2
    assert listed_entry["download_enabled"] is False
    client.cookies.clear()
    for path in (
        f"/api/public/links/{token}",
        f"/api/public/links/{token}/items/{red.id}",
        f"/api/public/links/{token}/items/{red.id}/thumbnail",
        f"/api/public/links/{token}/items/{video.id}/stream",
        f"/api/public/links/{token}/items/{red.id}/download",
    ):
        assert_unavailable(client.get(path))
    assert_unavailable(
        client.post(f"/api/public/links/{token}/search", json={"q": "worship"})
    )

    # Re-enable restores the same token, snapshot and settings.
    team = login_ok(client, fake_oidc, TEAM_EMAIL)
    enabled = client.post(
        f"/api/links/{link_id}/enable",
        json={"note": "resumed"},
        headers=team.headers,
    )
    assert enabled.status_code == 200, enabled.text
    enabled_body = enabled.json()
    assert enabled_body["status"] == "active"
    assert enabled_body["public_url"] == public_url
    assert enabled_body["title"] == "Sunday Highlights Updated"
    assert enabled_body["download_enabled"] is False
    assert {entry["id"] for entry in enabled_body["items"]} == {
        str(red.id),
        str(video.id),
    }
    client.cookies.clear()
    restored_gallery = client.get(f"/api/public/links/{token}")
    assert restored_gallery.status_code == 200
    restored_body = restored_gallery.json()
    assert restored_body["title"] == "Sunday Highlights Updated"
    assert restored_body["download_enabled"] is False
    assert restored_body["total"] == 2
    assert {entry["id"] for entry in restored_body["items"]} == {
        str(red.id),
        str(video.id),
    }
    assert (
        client.post(
            f"/api/public/links/{token}/search",
            json={"event_tags": ["Sunday Service"]},
        ).json()["total"]
        == 2
    )
    assert (
        client.get(f"/api/public/links/{token}/items/{red.id}").status_code
        == 200
    )
    still_denied = client.get(
        f"/api/public/links/{token}/items/{red.id}/download"
    )
    assert still_denied.status_code == 403
    assert still_denied.json()["detail"]["code"] == "download_disabled"

    # Link edits/settings changes never mutate tags or history.
    _ = login_ok(client, fake_oidc, TEAM_EMAIL)
    current_red_tags = tag_keys_from_detail(item_view(client, red.id))
    assert ("event", "Sunday Service") in current_red_tags
    assert ("action", "Worship") in current_red_tags
    assert ("person", "Alice Chen") in current_red_tags
    assert ("speaker", "Pastor Lee") in current_red_tags
    assert ("ministry_group", "Youth Group") in current_red_tags
    assert ("freeform", "Featured") in current_red_tags
    history = client.get("/api/history", params={"per_page": 100})
    assert history.status_code == 200
    link_flag_actions = {
        "create_link",
        "update_link",
        "replace_selection",
        "disable_link",
        "enable_link",
    }
    for event in history.json()["events"]:
        assert event["action"] not in link_flag_actions
        assert event["scope"] in {"tags", "master_mapping"}
    assert not e2e.temp_root.exists()


# ---------------------------------------------------------------------------
# 6: History snapshots, actionable undo, conflicts and excluded changes
# ---------------------------------------------------------------------------


def test_e2e_history_undo_conflicts_and_exclusions(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_oidc: Any,
    e2e: Any,
    video_bytes: bytes,
) -> None:
    bootstrap_indexed_library(
        client,
        db_session,
        fake_oidc,
        e2e,
        settings,
        video_bytes,
        include_video=False,
    )
    red = item_by_file_id(db_session, "drive-red")
    blue = item_by_file_id(db_session, "drive-blue")
    team = login_ok(client, fake_oidc, TEAM_EMAIL)

    # Provisioning + indexing never write history; a system setting write
    # also never appears in history.
    assert client.get("/api/history").json()["total"] == 0
    db_session.add(
        AppSetting(
            key="system.test_flag",
            value_json={"enabled": True},
            updated_by_id=None,
        )
    )
    db_session.commit()
    assert client.get("/api/history").json()["total"] == 0

    # ---- Bulk tag action undo removes only that action's tags ----
    first = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id), str(blue.id)],
            "add": [
                {"kind": "event", "label": "Action One"},
                {"kind": "action", "label": "Baptism"},
            ],
            "remove": [],
        },
        headers=team.headers,
    )
    assert first.status_code == 200, first.text
    first_event_id = first.json()["change_event_id"]
    later = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id)],
            "add": [{"kind": "freeform", "label": "LaterTag"}],
            "remove": [],
        },
        headers=team.headers,
    )
    assert later.status_code == 200, later.text
    later_event_id = later.json()["change_event_id"]

    history = client.get("/api/history", params={"per_page": 100})
    assert history.status_code == 200
    events_by_id = {entry["id"]: entry for entry in history.json()["events"]}
    first_view = events_by_id[first_event_id]
    assert first_view["scope"] == "tags"
    assert first_view["action"] == "apply_tags"
    assert first_view["actor"]["email"] == TEAM_EMAIL
    assert first_view["actor"]["role"] == "team_member"
    assert first_view["undoable"] is True
    assert first_view["undone"] is False
    assert set(first_view["before"]) == {"items"}
    assert set(first_view["after"]) == {"items"}
    assert first_view["before"]["items"][str(red.id)] == []
    after_labels = {
        (tag["kind"], tag["label"])
        for tag in first_view["after"]["items"][str(red.id)]
    }
    assert after_labels == {("event", "Action One"), ("action", "Baptism")}

    undo_first = client.post(
        f"/api/history/{first_event_id}/undo", headers=team.headers
    )
    assert undo_first.status_code == 200, undo_first.text
    undo_body = undo_first.json()
    assert undo_body["undone_change_event_id"] == first_event_id
    assert undo_body["event"]["undo_of_id"] == first_event_id
    for item in (red, blue):
        tags = tag_keys_from_detail(item_view(client, item.id))
        assert ("event", "Action One") not in tags
        assert ("action", "Baptism") not in tags
    red_tags = tag_keys_from_detail(item_view(client, red.id))
    assert ("freeform", "LaterTag") in red_tags

    # ---- Later conflicting tag change blocks undo with 409/no mutation ----
    add_conflict = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id)],
            "add": [{"kind": "event", "label": "ConflictEvent"}],
            "remove": [],
        },
        headers=team.headers,
    )
    assert add_conflict.status_code == 200
    conflict_add_id = add_conflict.json()["change_event_id"]
    remove_conflict = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id)],
            "add": [],
            "remove": [{"kind": "event", "label": "ConflictEvent"}],
        },
        headers=team.headers,
    )
    assert remove_conflict.status_code == 200
    conflict_remove_id = remove_conflict.json()["change_event_id"]
    event_count_before_conflict = db_session.scalar(
        select(func.count()).select_from(ChangeEvent)
    )
    blocked = client.post(
        f"/api/history/{conflict_add_id}/undo", headers=team.headers
    )
    assert blocked.status_code == 409, blocked.text
    blocked_detail = blocked.json()["detail"]
    assert blocked_detail["code"] == "undo_conflict"
    assert conflict_remove_id in blocked_detail["blocking_change_ids"]
    assert blocked_detail["conflicts"]
    assert "later" in blocked_detail["message"].lower()
    assert (
        db_session.scalar(select(func.count()).select_from(ChangeEvent))
        == event_count_before_conflict
    )
    assert ("event", "ConflictEvent") not in tag_keys_from_detail(
        item_view(client, red.id)
    )

    # ---- Merge conflict blocks undo; undo merge restores mapping in search ----
    def create_entity(kind: str, name: str) -> dict[str, Any]:
        response = client.post(
            "/api/entities",
            json={"kind": kind, "name": name},
            headers=team.headers,
        )
        assert response.status_code == 201, response.text
        return response.json()["entity"]

    alice = create_entity("person", "Alice")
    alicia = create_entity("person", "Alicia")
    person_tag = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(red.id)],
            "add": [{"kind": "person", "entity_id": alicia["id"]}],
            "remove": [],
        },
        headers=team.headers,
    )
    assert person_tag.status_code == 200
    merged = client.post(
        "/api/entities/merge",
        json={"source_id": alicia["id"], "target_id": alice["id"]},
        headers=team.headers,
    )
    assert merged.status_code == 200, merged.text
    merge_event_id = merged.json()["change_event_id"]
    after_merge = client.post(
        "/api/search", json={"person_ids": [alice["id"]]}, headers=team.headers
    )
    assert [entry["id"] for entry in after_merge.json()["items"]] == [str(red.id)]
    assert item_view(client, red.id)["people"] == ["Alice"]
    alias_search = client.post(
        "/api/search", json={"q": "Alicia"}, headers=team.headers
    )
    assert [entry["id"] for entry in alias_search.json()["items"]] == [str(red.id)]

    renamed = client.post(
        f"/api/entities/{alice['id']}/rename",
        json={"name": "Alice Renamed"},
        headers=team.headers,
    )
    assert renamed.status_code == 200, renamed.text
    rename_event_id = renamed.json()["change_event_id"]
    events_before_blocked_merge = db_session.scalar(
        select(func.count()).select_from(ChangeEvent)
    )
    blocked_merge = client.post(
        f"/api/history/{merge_event_id}/undo", headers=team.headers
    )
    assert blocked_merge.status_code == 409, blocked_merge.text
    assert blocked_merge.json()["detail"]["code"] == "undo_conflict"
    assert rename_event_id in blocked_merge.json()["detail"]["blocking_change_ids"]
    assert "later" in blocked_merge.json()["detail"]["message"].lower()
    assert (
        db_session.scalar(select(func.count()).select_from(ChangeEvent))
        == events_before_blocked_merge
    )
    db_session.expire_all()
    source_row = db_session.get(MasterEntity, uuid.UUID(alicia["id"]))
    assert source_row is not None and source_row.status == "merged"
    assert item_view(client, red.id)["people"] == ["Alice Renamed"]

    # Undo later rename first, then undo merge.
    undo_rename = client.post(
        f"/api/history/{rename_event_id}/undo", headers=team.headers
    )
    assert undo_rename.status_code == 200, undo_rename.text
    assert item_view(client, red.id)["people"] == ["Alice"]
    undo_merge = client.post(
        f"/api/history/{merge_event_id}/undo", headers=team.headers
    )
    assert undo_merge.status_code == 200, undo_merge.text
    db_session.expire_all()
    source_row = db_session.get(MasterEntity, uuid.UUID(alicia["id"]))
    target_row = db_session.get(MasterEntity, uuid.UUID(alice["id"]))
    assert source_row is not None and source_row.status == "active"
    assert source_row.name == "Alicia" and source_row.merged_into_id is None
    assert target_row is not None and target_row.name == "Alice"
    restored_detail = item_view(client, red.id)
    assert restored_detail["people"] == ["Alicia"]
    restored_search = client.post(
        "/api/search",
        json={"person_ids": [alicia["id"]]},
        headers=team.headers,
    )
    assert [entry["id"] for entry in restored_search.json()["items"]] == [
        str(red.id)
    ]
    assert [
        entry["id"]
        for entry in client.post(
            "/api/search", json={"q": "Alicia"}, headers=team.headers
        ).json()["items"]
    ] == [str(red.id)]

    # ---- Shared-link/system/index changes are absent from history ----
    events_before_links = db_session.scalar(
        select(func.count()).select_from(ChangeEvent)
    )
    link_create = client.post(
        "/api/links",
        json={"title": "History-free link", "item_ids": [str(red.id)]},
        headers=team.headers,
    )
    assert link_create.status_code == 201, link_create.text
    link_id = link_create.json()["id"]
    assert (
        client.patch(
            f"/api/links/{link_id}",
            json={"title": "History-free link updated", "download_enabled": False},
            headers=team.headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/links/{link_id}/selection",
            json={"item_ids": [str(blue.id)]},
            headers=team.headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/links/{link_id}/disable", headers=team.headers
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/links/{link_id}/enable", headers=team.headers
        ).status_code
        == 200
    )
    # System setting update and new indexed upload also add no history rows.
    setting = db_session.scalar(
        select(AppSetting).where(AppSetting.key == "system.test_flag")
    )
    assert setting is not None
    setting.value_json = {"enabled": False}
    db_session.commit()
    yellow = make_photo_bytes((230, 200, 30))
    e2e.drive.upload(
        make_media_info("drive-late", "late-upload.jpg", "image/jpeg", yellow),
        yellow,
    )
    sync_stats, sync_results = delta_sync_and_process(db_session, e2e, settings)
    assert sync_stats.enqueued == 1 and len(sync_results) == 1
    late_item = item_by_file_id(db_session, "drive-late")
    assert late_item.status == "ready"
    assert (
        db_session.scalar(select(func.count()).select_from(ChangeEvent))
        == events_before_links
    )
    history_after = client.get("/api/history", params={"per_page": 100})
    assert history_after.status_code == 200
    assert history_after.json()["total"] == events_before_links
    for event in history_after.json()["events"]:
        assert event["scope"] in {"tags", "master_mapping"}
        assert all(
            token not in event["action"].lower()
            for token in ("link", "system", "index", "drive", "job")
        )
    # The link lifecycle left tags untouched.
    current_red_tags = tag_keys_from_detail(item_view(client, red.id))
    assert ("freeform", "LaterTag") in current_red_tags
    assert ("person", "Alicia") in current_red_tags

    # ---- Regular member can read history but cannot undo ----
    fresh = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(blue.id)],
            "add": [{"kind": "event", "label": "Team Followup"}],
            "remove": [],
        },
        headers=team.headers,
    )
    assert fresh.status_code == 200
    fresh_event_id = fresh.json()["change_event_id"]
    regular = login_ok(client, fake_oidc, REGULAR_EMAIL)
    regular_history = client.get("/api/history", params={"per_page": 100})
    assert regular_history.status_code == 200
    assert regular_history.json()["total"] == events_before_links + 1
    fresh_view = next(
        entry
        for entry in regular_history.json()["events"]
        if entry["id"] == fresh_event_id
    )
    assert fresh_view["can_undo"] is False
    assert fresh_view["undoable"] is True
    assert fresh_view["actor"]["email"] == TEAM_EMAIL
    denied = client.post(
        f"/api/history/{fresh_event_id}/undo", headers=regular.headers
    )
    assert denied.status_code == 403
    assert denied.json()["detail"]["code"] == "forbidden"
    assert ("event", "Team Followup") in tag_keys_from_detail(
        item_view(client, blue.id)
    )
    assert (
        db_session.scalar(select(func.count()).select_from(ChangeEvent))
        == events_before_links + 1
    )
    assert not e2e.temp_root.exists()
