"""Token-scoped public viewer API tests (Task 10)."""

from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings
from app.drive.base import DriveChange, DriveItemInfo
from app.main import app
from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveItemStatus,
    EntityKind,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
    ItemTag,
    MasterEntity,
    MediaArtifact,
    User,
)
from app.services.links import (
    create_link,
    disable_link,
    enable_link,
    replace_selection,
    update_settings,
)
from app.worker.analyzer import (
    EMBEDDING_DIM,
    FACE_EMBEDDING_DIM,
    FakeAnalyzer,
    deterministic_vector,
)
from app.worker.artifacts import ArtifactStore

UNAVAILABLE_BODY = {"detail": {"code": "link_unavailable"}}


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


class TrackingStream(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.was_closed = False

    def close(self) -> None:
        self.was_closed = True
        super().close()


class FakeDriveSource:
    """Offline Drive source exposing original bytes only via streaming read."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.streams: dict[str, TrackingStream] = {}
        self.missing: set[str] = set()

    def add(self, file_id: str, data: bytes) -> None:
        self.files[file_id] = data

    def list_media(
        self, drive_id: str, page_token: str | None = None
    ) -> tuple[list[DriveItemInfo], str | None]:
        return [], None

    def get_changes(
        self, drive_id: str, start_page_token: str
    ) -> tuple[list[DriveChange], str | None]:
        return [], start_page_token

    def get_start_page_token(self, drive_id: str) -> str:
        return "start-token"

    def download(self, file_id: str) -> TrackingStream:
        if file_id in self.missing or file_id not in self.files:
            raise FileNotFoundError(file_id)
        stream = TrackingStream(self.files[file_id])
        self.streams[file_id] = stream
        return stream


@pytest.fixture
def fake_analyzer() -> FakeAnalyzer:
    return FakeAnalyzer()


@pytest.fixture
def fake_drive(client: TestClient) -> FakeDriveSource:
    from app.api.search import get_drive_source

    source = FakeDriveSource()
    app.dependency_overrides[get_drive_source] = lambda: source
    try:
        yield source
    finally:
        app.dependency_overrides.pop(get_drive_source, None)


@pytest.fixture
def api_analyzer(client: TestClient, fake_analyzer: FakeAnalyzer) -> FakeAnalyzer:
    from app.api.search import get_search_analyzer

    app.dependency_overrides[get_search_analyzer] = lambda: fake_analyzer
    try:
        yield fake_analyzer
    finally:
        app.dependency_overrides.pop(get_search_analyzer, None)


@pytest.fixture(autouse=True)
def reset_public_rate_buckets() -> Any:
    if hasattr(app.state, "public_search_rate_buckets"):
        delattr(app.state, "public_search_rate_buckets")
    yield
    if hasattr(app.state, "public_search_rate_buckets"):
        delattr(app.state, "public_search_rate_buckets")


def make_user(db: Session, role: str = "team_member") -> User:
    user = User(
        email=f"{role}-{uuid.uuid4().hex[:8]}@example.org",
        display_name=role.replace("_", " ").title(),
        role=role,
        status="active",
        approved_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.flush()
    return user


def make_item(
    db: Session,
    *,
    name: str = "photo.jpg",
    mime: str = "image/jpeg",
    media_type: str = "photo",
    status: str = DriveItemStatus.ready.value,
    drive_file_id: str | None = None,
    size_bytes: int | None = None,
) -> DriveItem:
    item = DriveItem(
        drive_file_id=drive_file_id or f"file-{uuid.uuid4().hex[:12]}",
        drive_id="drive-main",
        name=name,
        mime=mime,
        media_type=media_type,
        status=status,
        indexed_at=datetime.now(timezone.utc),
        size_bytes=size_bytes,
    )
    db.add(item)
    db.flush()
    return item


def add_annotation(
    db: Session,
    item: DriveItem,
    analyzer: FakeAnalyzer,
    description: str,
) -> AutoAnnotation:
    annotation = AutoAnnotation(
        item_id=item.id,
        description=description,
        embedding=analyzer.embed_text(description),
        model="fake-caption-v1",
        prompt_version="p1",
    )
    db.add(annotation)
    db.flush()
    return annotation


def add_artifact(
    db: Session,
    settings: Settings,
    item: DriveItem,
    kind: str,
    data: bytes,
    suffix: str,
) -> MediaArtifact:
    store = ArtifactStore(settings.derived_root, max_bytes=settings.artifact_max_bytes)
    record = store.save_bytes(item.id, kind, data, suffix=suffix)
    artifact = MediaArtifact(
        item_id=item.id,
        kind=kind,
        path=record.relpath,
        model_version="fake-v1",
    )
    db.add(artifact)
    db.flush()
    return artifact


def make_entity(db: Session, kind: str, name: str) -> MasterEntity:
    entity = MasterEntity(kind=kind, name=name, status="active")
    db.add(entity)
    db.flush()
    return entity


def make_cluster(
    db: Session,
    *,
    status: str = FaceClusterStatus.candidate.value,
    entity_id: uuid.UUID | None = None,
    suggested_entity_id: uuid.UUID | None = None,
) -> FaceCluster:
    cluster = FaceCluster(
        status=status,
        entity_id=entity_id,
        suggested_entity_id=suggested_entity_id,
    )
    db.add(cluster)
    db.flush()
    return cluster


def add_face(
    db: Session,
    item: DriveItem,
    *,
    cluster: FaceCluster | None = None,
    frame_time_s: float | None = None,
    analyzer: FakeAnalyzer | None = None,
) -> FaceObservation:
    embedding = (
        analyzer.embed_text(f"face-{item.id}")
        if analyzer is not None
        else deterministic_vector(f"face-{item.id}".encode(), FACE_EMBEDDING_DIM)
    )
    face = FaceObservation(
        item_id=item.id,
        frame_time_s=frame_time_s,
        bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
        det_score=0.95,
        embedding=embedding,
        model="fake-face-v1",
    )
    db.add(face)
    db.flush()
    if cluster is not None:
        db.add(FaceClusterMember(cluster_id=cluster.id, observation_id=face.id))
        db.flush()
    return face


def add_tag(
    db: Session,
    item: DriveItem,
    kind: str,
    label: str,
    *,
    entity_id: uuid.UUID | None = None,
) -> ItemTag:
    tag = ItemTag(item_id=item.id, kind=kind, label=label, entity_id=entity_id)
    db.add(tag)
    db.flush()
    return tag


def make_link(
    db: Session, item_ids: list[uuid.UUID], *, title: str = "Guest Gallery"
):
    team = make_user(db, "team_member")
    return create_link(db, team, title, item_ids)


def assert_unavailable(response: Any) -> None:
    assert response.status_code == 404, response.text
    assert response.json() == UNAVAILABLE_BODY


# ---------------------------------------------------------------------------
# Public gallery, uniform 404 and disabled/re-enabled links
# ---------------------------------------------------------------------------


def test_public_gallery_metadata_unauthenticated_and_uniform_unavailable(
    client: TestClient,
    db_session: Session,
) -> None:
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")
    link = make_link(db_session, [a.id, b.id])
    token = link.public_token
    client.cookies.clear()

    response = client.get(f"/api/public/links/{token}")
    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Guest Gallery"
    assert body["download_enabled"] is True
    assert body["total"] == 2
    assert body["page"] == 1
    assert body["per_page"] == 48
    assert body["has_more"] is False
    assert {item["id"] for item in body["items"]} == {str(a.id), str(b.id)}
    for item in body["items"]:
        assert item["thumbnail_url"] == (
            f"/api/public/links/{token}/items/{item['id']}/thumbnail"
        )
        assert item["stream_url"] == (
            f"/api/public/links/{token}/items/{item['id']}/stream"
        )
        assert item["download_url"] == (
            f"/api/public/links/{token}/items/{item['id']}/download"
        )
        assert "drive_file_id" not in item
        assert "drive_url" not in item
    assert "/api/items/" not in response.text

    # Pagination bounds and ordering stay inside the snapshot.
    page2 = client.get(
        f"/api/public/links/{token}", params={"page": 1, "per_page": 1}
    )
    assert page2.status_code == 200
    assert page2.json()["total"] == 2
    assert page2.json()["has_more"] is True
    assert len(page2.json()["items"]) == 1
    assert (
        client.get(
            f"/api/public/links/{token}", params={"per_page": 101}
        ).status_code
        == 422
    )

    # Invalid/unknown/empty tokens are identical; disabled is identical too.
    for path in (
        f"/api/public/links/{'A' * 43}",
        "/api/public/links/not-a-token",
        "/api/public/links",
        "/api/public/links/",
    ):
        assert_unavailable(client.get(path))
    assert_unavailable(
        client.get("/api/public/links/" + "x" * 43)
    )

    disable_link(db_session, make_user(db_session, "team_member"), link.id)
    assert_unavailable(client.get(f"/api/public/links/{token}"))
    assert_unavailable(client.post(f"/api/public/links/{token}/search", json={}))
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{a.id}"))
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/{a.id}/thumbnail")
    )
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{a.id}/stream"))
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{a.id}/download"))

    enable_link(db_session, make_user(db_session, "team_member"), link.id)
    reenabled = client.get(f"/api/public/links/{token}")
    assert reenabled.status_code == 200
    assert {item["id"] for item in reenabled.json()["items"]} == {
        str(a.id),
        str(b.id),
    }


# ---------------------------------------------------------------------------
# Snapshot immutability and deliberate replace
# ---------------------------------------------------------------------------


def test_snapshot_does_not_auto_include_new_uploads_and_replace_keeps_token(
    client: TestClient,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")
    add_annotation(db_session, a, fake_analyzer, "shared church service")
    add_annotation(db_session, b, fake_analyzer, "shared church service")
    link = make_link(db_session, [a.id, b.id])
    token = link.public_token
    original_url = f"/s/{token}"

    # A newly indexed/ready item never joins the existing snapshot.
    c = make_item(db_session, name="c.jpg")
    add_annotation(db_session, c, fake_analyzer, "secret outtake")
    db_session.flush()

    gallery = client.get(f"/api/public/links/{token}")
    assert gallery.json()["total"] == 2
    assert {item["id"] for item in gallery.json()["items"]} == {
        str(a.id),
        str(b.id),
    }
    hidden_search = client.post(
        f"/api/public/links/{token}/search",
        json={"q": "secret outtake", "per_page": 100},
    )
    assert hidden_search.status_code == 200
    assert hidden_search.json()["items"] == []
    assert hidden_search.json()["total"] == 0
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{c.id}"))
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{c.id}/download"))

    # Deliberate in-place replacement keeps token/title/settings; old item gone.
    update_settings(db_session, make_user(db_session, "team_member"), link.id, title="Still here", note="title")
    replace_selection(
        db_session, make_user(db_session, "team_member"), link.id, [a.id, c.id], note="swap"
    )
    assert original_url == f"/s/{token}"
    assert link.public_token == token
    replaced = client.get(f"/api/public/links/{token}")
    assert replaced.status_code == 200
    assert replaced.json()["title"] == "Still here"
    assert {item["id"] for item in replaced.json()["items"]} == {
        str(a.id),
        str(c.id),
    }
    found_search = client.post(
        f"/api/public/links/{token}/search", json={"q": "secret outtake"}
    )
    assert found_search.status_code == 200
    assert found_search.json()["total"] == 1
    assert [item["id"] for item in found_search.json()["items"]] == [str(c.id)]
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{b.id}"))
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{b.id}/download"))
    assert client.get(f"/api/public/links/{token}/items/{c.id}").status_code == 200


# ---------------------------------------------------------------------------
# Public search scoping, filters, pagination and no leaks
# ---------------------------------------------------------------------------


def test_public_search_scoped_hard_before_counts_filters_and_ignores_scope(
    client: TestClient,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    candidate = make_entity(db_session, "person", "Candidate Only")
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")
    outside = make_item(db_session, name="outside.jpg")
    for item in (a, b, outside):
        add_annotation(db_session, item, fake_analyzer, "old people holding hands")
    add_tag(db_session, a, "event", "Public Event")
    add_tag(db_session, outside, "event", "Secret Event")
    confirmed_cluster = make_cluster(
        db_session, status=FaceClusterStatus.confirmed.value, entity_id=alice.id
    )
    add_face(db_session, a, cluster=confirmed_cluster, frame_time_s=1.0)
    outside_cluster = make_cluster(
        db_session, status=FaceClusterStatus.confirmed.value, entity_id=alice.id
    )
    add_face(db_session, outside, cluster=outside_cluster, frame_time_s=1.0)
    candidate_cluster = make_cluster(
        db_session,
        status=FaceClusterStatus.candidate.value,
        suggested_entity_id=candidate.id,
    )
    add_face(db_session, a, cluster=candidate_cluster, frame_time_s=2.0)

    link = make_link(db_session, [a.id, b.id])
    token = link.public_token
    snapshot = {str(a.id), str(b.id)}

    # No session cookie/auth header and no CSRF token are needed.
    response = client.post(
        f"/api/public/links/{token}/search",
        json={
            "q": "old people holding hands",
            "scope_item_ids": [str(outside.id)],
            "per_page": 100,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert {item["id"] for item in body["items"]} == snapshot
    assert all(item["id"] in snapshot for item in body["items"])
    assert "Candidate Only" not in response.text
    assert str(candidate.id) not in response.text

    # Out-of-snapshot caption never matches; total is snapshot-scoped.
    outside_search = client.post(
        f"/api/public/links/{token}/search",
        json={"q": "old people holding hands", "page": 1, "per_page": 1},
    )
    assert outside_search.json()["total"] == 2
    assert len(outside_search.json()["items"]) == 1
    page2 = client.post(
        f"/api/public/links/{token}/search",
        json={"q": "old people holding hands", "page": 2, "per_page": 1},
    )
    assert page2.json()["total"] == 2
    assert {page2.json()["items"][0]["id"]} <= snapshot
    assert (
        client.post(
            f"/api/public/links/{token}/search", json={"per_page": 101}
        ).status_code
        == 422
    )

    # Filters apply inside the snapshot only.
    event_search = client.post(
        f"/api/public/links/{token}/search", json={"event_tags": ["public event"]}
    )
    assert event_search.json()["total"] == 1
    assert [item["id"] for item in event_search.json()["items"]] == [str(a.id)]
    secret_event_search = client.post(
        f"/api/public/links/{token}/search", json={"event_tags": ["secret event"]}
    )
    assert secret_event_search.json()["total"] == 0
    assert secret_event_search.json()["items"] == []

    person_search = client.post(
        f"/api/public/links/{token}/search",
        json={"person_ids": [str(alice.id)]},
    )
    assert person_search.status_code == 200
    assert person_search.json()["total"] == 1
    assert [item["id"] for item in person_search.json()["items"]] == [str(a.id)]

    # Empty q gallery page via search is also scoped.
    all_search = client.post(f"/api/public/links/{token}/search", json={})
    assert all_search.json()["total"] == 2
    assert {item["id"] for item in all_search.json()["items"]} == snapshot
    assert "score" in all_search.json()["items"][0]

    # Invalid token search is uniform 404 even for out-of-scope/guess ids.
    assert_unavailable(
        client.post("/api/public/links/invalid/search", json={"q": "anything"})
    )


# ---------------------------------------------------------------------------
# Media: detail, thumbnail, stream range, download toggle
# ---------------------------------------------------------------------------


def test_public_media_download_toggle_stream_ranges_and_no_persistence(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    original_bytes = b"ORIGINAL-DRIVE-BYTES-" + bytes(range(128))
    outside_bytes = b"OUTSIDE-DRIVE-BYTES"
    fake_drive.add("drive-photo", original_bytes)
    fake_drive.add("drive-outside", outside_bytes)
    photo = make_item(
        db_session,
        name="Sunday Service.jpg",
        mime="image/jpeg",
        media_type="photo",
        drive_file_id="drive-photo",
        size_bytes=len(original_bytes),
    )
    video = make_item(
        db_session,
        name="clip.mp4",
        mime="video/mp4",
        media_type="video",
        drive_file_id="drive-video",
        size_bytes=100,
    )
    outside = make_item(
        db_session,
        name="outside.jpg",
        mime="image/jpeg",
        media_type="photo",
        drive_file_id="drive-outside",
        size_bytes=len(outside_bytes),
    )
    thumb_bytes = b"\xff\xd8\xff\xe0thumbnail-jpeg"
    add_artifact(db_session, settings, photo, "thumbnail", thumb_bytes, ".jpg")
    proxy_bytes = b"0123456789abcdef-video-proxy"
    add_artifact(db_session, settings, video, "video_proxy", proxy_bytes, ".mp4")
    outside_thumb = b"\xff\xd8\xff\xe0outside-thumb"
    add_artifact(db_session, settings, outside, "thumbnail", outside_thumb, ".jpg")

    link = make_link(db_session, [photo.id, video.id])
    token = link.public_token
    client.cookies.clear()

    # Detail is public-safe and uses public URLs only.
    detail = client.get(f"/api/public/links/{token}/items/{photo.id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["id"] == str(photo.id)
    assert body["thumbnail_url"] == (
        f"/api/public/links/{token}/items/{photo.id}/thumbnail"
    )
    assert body["stream_url"] == (
        f"/api/public/links/{token}/items/{photo.id}/stream"
    )
    assert body["download_url"] == (
        f"/api/public/links/{token}/items/{photo.id}/download"
    )
    assert "drive_file_id" not in body
    assert "drive_url" not in body
    assert "/api/items/" not in str(body)
    assert "drive-photo" not in str(body)

    # Thumbnail bytes.
    thumb = client.get(f"/api/public/links/{token}/items/{photo.id}/thumbnail")
    assert thumb.status_code == 200
    assert thumb.content == thumb_bytes
    assert thumb.headers["content-type"].startswith("image/jpeg")

    # Stream proxy range 206/416 and full 200.
    stream_full = client.get(f"/api/public/links/{token}/items/{video.id}/stream")
    assert stream_full.status_code == 200
    assert stream_full.content == proxy_bytes
    partial = client.get(
        f"/api/public/links/{token}/items/{video.id}/stream",
        headers={"Range": "bytes=2-5"},
    )
    assert partial.status_code == 206
    assert partial.content == proxy_bytes[2:6]
    assert partial.headers["content-range"] == f"bytes 2-5/{len(proxy_bytes)}"
    assert partial.headers["accept-ranges"] == "bytes"
    unsatisfiable = client.get(
        f"/api/public/links/{token}/items/{video.id}/stream",
        headers={"Range": "bytes=999-1000"},
    )
    assert unsatisfiable.status_code == 416

    # Photo stream falls back to the Drive original with range support.
    photo_stream = client.get(f"/api/public/links/{token}/items/{photo.id}/stream")
    assert photo_stream.status_code == 200
    assert photo_stream.content == original_bytes
    assert fake_drive.streams["drive-photo"].was_closed is True

    # Download streams exact Drive bytes without persisting originals.
    derived_root = Path(settings.derived_root)
    before_files = set(derived_root.rglob("*")) if derived_root.exists() else set()
    download = client.get(f"/api/public/links/{token}/items/{photo.id}/download")
    assert download.status_code == 200
    assert download.content == original_bytes
    assert download.headers["content-type"].startswith("image/jpeg")
    assert "attachment" in download.headers["content-disposition"]
    assert "Sunday Service.jpg" in download.headers["content-disposition"]
    assert download.headers["content-length"] == str(len(original_bytes))
    assert fake_drive.streams["drive-photo"].was_closed is True
    after_files = set(derived_root.rglob("*")) if derived_root.exists() else set()
    assert after_files == before_files

    # Outside-snapshot item is rejected for every endpoint and never opens Drive.
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{outside.id}"))
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/{outside.id}/thumbnail")
    )
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/{outside.id}/stream")
    )
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/{outside.id}/download")
    )
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/not-a-uuid/download")
    )
    assert_unavailable(client.get(f"/api/public/links/{token}/items/{uuid.uuid4()}"))
    assert "drive-outside" not in fake_drive.streams

    # Disable download only; gallery/search/detail/thumbnail/stream remain.
    team = make_user(db_session, "team_member")
    update_settings(db_session, team, link.id, download_enabled=False)
    gallery = client.get(f"/api/public/links/{token}")
    assert gallery.status_code == 200
    assert gallery.json()["download_enabled"] is False
    assert all(item["download_url"] is None for item in gallery.json()["items"])
    assert (
        client.post(
            f"/api/public/links/{token}/search",
            json={"q": ""},
            headers={},
        ).status_code
        == 200
    )
    assert client.get(f"/api/public/links/{token}/items/{photo.id}").status_code == 200
    assert (
        client.get(f"/api/public/links/{token}/items/{photo.id}/thumbnail").status_code
        == 200
    )
    assert (
        client.get(f"/api/public/links/{token}/items/{video.id}/stream").status_code
        == 200
    )
    denied_download = client.get(
        f"/api/public/links/{token}/items/{photo.id}/download"
    )
    assert denied_download.status_code == 403
    assert denied_download.json()["detail"]["code"] == "download_disabled"
    assert_unavailable(
        client.get(f"/api/public/links/{token}/items/{outside.id}/download")
    )

    # Toggle back on: same token, download works again.
    update_settings(db_session, team, link.id, download_enabled=True)
    restored = client.get(f"/api/public/links/{token}/items/{photo.id}/download")
    assert restored.status_code == 200
    assert restored.content == original_bytes


def test_public_item_detail_hides_candidate_names_embeddings_and_paths(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    candidate_entity = make_entity(db_session, "person", "Candidate Name")
    item = make_item(db_session, name="detail.jpg")
    add_annotation(db_session, item, fake_analyzer, "people singing on stage")
    add_tag(db_session, item, "freeform", "Choir")
    add_tag(db_session, item, "person", "Alice", entity_id=alice.id)
    confirmed = make_cluster(
        db_session, status=FaceClusterStatus.confirmed.value, entity_id=alice.id
    )
    add_face(db_session, item, cluster=confirmed, frame_time_s=2.5)
    candidate = make_cluster(
        db_session,
        status=FaceClusterStatus.candidate.value,
        suggested_entity_id=candidate_entity.id,
    )
    add_face(db_session, item, cluster=candidate, frame_time_s=3.0)
    add_artifact(
        db_session, settings, item, "thumbnail", b"\xff\xd8\xff\xe0thumb", ".jpg"
    )
    add_artifact(
        db_session, settings, item, "video_proxy", b"proxy-bytes", ".mp4"
    )
    link = make_link(db_session, [item.id])

    response = client.get(f"/api/public/links/{link.public_token}/items/{item.id}")
    assert response.status_code == 200
    body = response.json()
    assert body["people"] == ["Alice"]
    assert {"kind": "freeform", "label": "Choir"} in body["tags"]
    assert body["annotations"][0]["description"] == "people singing on stage"
    assert body["annotations"][0]["advisory"] is True
    assert "embedding" not in str(body)
    assert "drive_file_id" not in body
    assert "drive_url" not in body
    assert "parent_path" not in body
    assert "model_versions_json" not in str(body)
    faces = body["faces"]
    confirmed_face = next(face for face in faces if face["frame_time_s"] == 2.5)
    candidate_face = next(face for face in faces if face["frame_time_s"] == 3.0)
    assert confirmed_face["confirmed_person"] == "Alice"
    assert confirmed_face["bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert candidate_face["confirmed_person"] is None
    assert "Candidate Name" not in response.text
    assert str(candidate_entity.id) not in response.text
    assert "suggested_entity_id" not in response.text
    assert all("path" not in artifact for artifact in body["artifacts"])
    assert all(
        artifact["url"] is None
        or artifact["url"].startswith(f"/api/public/links/{link.public_token}/items/")
        for artifact in body["artifacts"]
    )


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


def test_public_search_rate_limit_per_token_and_ip(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")
    first = make_link(db_session, [a.id], title="First")
    second = make_link(db_session, [b.id], title="Second")
    old_limit = settings.public_search_rate_limit
    old_window = settings.public_search_rate_window_seconds
    settings.public_search_rate_limit = 2
    settings.public_search_rate_window_seconds = 60
    try:
        for _ in range(2):
            ok = client.post(
                f"/api/public/links/{first.public_token}/search", json={}
            )
            assert ok.status_code == 200
        limited = client.post(
            f"/api/public/links/{first.public_token}/search", json={}
        )
        assert limited.status_code == 429
        assert limited.json()["detail"]["code"] == "rate_limited"
        assert "retry-after" in limited.headers

        # Different token has its own bucket.
        other = client.post(
            f"/api/public/links/{second.public_token}/search", json={}
        )
        assert other.status_code == 200

        # Disabled/invalid tokens still return uniform 404, not 429.
        assert_unavailable(
            client.post("/api/public/links/invalid/search", json={})
        )
    finally:
        settings.public_search_rate_limit = old_limit
        settings.public_search_rate_window_seconds = old_window


def test_public_item_detail_omits_model_fields_prompt_versions_and_paths(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="models.jpg")
    annotation = AutoAnnotation(
        item_id=item.id,
        description="safe description",
        embedding=fake_analyzer.embed_text("safe description"),
        model="/srv/models/caption/caption.onnx",
        prompt_version="/srv/models/prompts/caption-v9.txt",
    )
    db_session.add(annotation)
    face = FaceObservation(
        item_id=item.id,
        frame_time_s=1.0,
        bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
        det_score=0.9,
        embedding=deterministic_vector(b"face-model-path", FACE_EMBEDDING_DIM),
        model="/srv/models/faces/insightface.onnx",
    )
    db_session.add(face)
    db_session.flush()
    artifact = MediaArtifact(
        item_id=item.id,
        kind="thumbnail",
        path="safe/relpath.jpg",
        model_version="/srv/models/thumbnail-v7",
    )
    db_session.add(artifact)
    db_session.flush()
    link = make_link(db_session, [item.id])

    response = client.get(f"/api/public/links/{link.public_token}/items/{item.id}")
    assert response.status_code == 200
    body = response.json()
    assert body["annotations"][0]["description"] == "safe description"
    assert body["annotations"][0]["advisory"] is True
    assert "model" not in body["annotations"][0]
    assert "prompt_version" not in body["annotations"][0]
    assert body["faces"][0]["bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert "model" not in body["faces"][0]
    assert "model_version" not in body["artifacts"][0]
    assert "path" not in body["artifacts"][0]
    assert "/srv/models" not in response.text
    assert "prompt_version" not in response.text
    assert "model_version" not in response.text
    assert "insightface" not in response.text

    # Public gallery and public search items use the same safe payload shape.
    gallery = client.get(f"/api/public/links/{link.public_token}")
    assert gallery.status_code == 200
    assert "/srv/models" not in gallery.text
    searched = client.post(
        f"/api/public/links/{link.public_token}/search", json={"q": "safe"}
    )
    assert searched.status_code == 200
    assert "/srv/models" not in searched.text
    assert "model" not in searched.json()["items"][0]


def test_public_facets_are_ready_snapshot_scoped_and_search_forwards_all_filters(
    client: TestClient,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    outside_person = make_entity(db_session, "person", "Outside Person")
    candidate = make_entity(db_session, "person", "Candidate Only")
    speaker = make_entity(db_session, "speaker", "Pastor Chan")
    outside_speaker = make_entity(db_session, "speaker", "Outside Speaker")
    group = make_entity(db_session, "ministry_group", "Worship Team")
    outside_group = make_entity(db_session, "ministry_group", "Outside Group")

    a = make_item(db_session, name="photo.jpg", media_type="photo")
    b = make_item(db_session, name="clip.mp4", mime="video/mp4", media_type="video")
    outside = make_item(db_session, name="outside.jpg")
    a.capture_time = datetime(2024, 4, 1, 10, 0, tzinfo=timezone.utc)
    b.capture_time = datetime(2024, 5, 15, 10, 0, tzinfo=timezone.utc)
    outside.capture_time = datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
    db_session.flush()
    add_annotation(db_session, a, fake_analyzer, "shared church service")
    add_annotation(db_session, b, fake_analyzer, "shared church service")
    add_annotation(db_session, outside, fake_analyzer, "shared church service")

    add_tag(db_session, a, "person", "Alice", entity_id=alice.id)
    add_tag(db_session, a, "speaker", "Pastor Chan", entity_id=speaker.id)
    add_tag(db_session, a, "ministry_group", "Worship Team", entity_id=group.id)
    add_tag(db_session, a, "event", "Public Event")
    add_tag(db_session, b, "event", "Other Event")
    add_tag(db_session, outside, "person", "Outside Person", entity_id=outside_person.id)
    add_tag(db_session, outside, "speaker", "Outside Speaker", entity_id=outside_speaker.id)
    add_tag(db_session, outside, "ministry_group", "Outside Group", entity_id=outside_group.id)
    add_tag(db_session, outside, "event", "Secret Event")

    confirmed = make_cluster(
        db_session, status=FaceClusterStatus.confirmed.value, entity_id=alice.id
    )
    add_face(db_session, a, cluster=confirmed, frame_time_s=1.0)
    candidate_cluster = make_cluster(
        db_session,
        status=FaceClusterStatus.candidate.value,
        suggested_entity_id=candidate.id,
    )
    add_face(db_session, a, cluster=candidate_cluster, frame_time_s=2.0)
    outside_cluster = make_cluster(
        db_session, status=FaceClusterStatus.confirmed.value, entity_id=outside_person.id
    )
    add_face(db_session, outside, cluster=outside_cluster, frame_time_s=1.0)

    link = make_link(db_session, [a.id, b.id])
    token = link.public_token

    gallery = client.get(f"/api/public/links/{token}", params={"page": 1, "per_page": 1})
    assert gallery.status_code == 200
    body = gallery.json()
    facets = body["facets"]
    assert facets["people"] == [
        {"id": str(alice.id), "name": "Alice", "label": "Alice"}
    ]
    assert facets["speakers"] == [
        {"id": str(speaker.id), "name": "Pastor Chan", "label": "Pastor Chan"}
    ]
    assert facets["ministry_groups"] == [
        {"id": str(group.id), "name": "Worship Team", "label": "Worship Team"}
    ]
    assert set(facets["event_tags"]) == {"Public Event", "Other Event"}
    serialized = gallery.text
    for excluded in (
        "Outside Person",
        "Outside Speaker",
        "Outside Group",
        "Secret Event",
        "Candidate Only",
        str(outside_person.id),
        str(outside_speaker.id),
        str(outside_group.id),
        str(candidate.id),
    ):
        assert excluded not in serialized
    assert body["total"] == 2
    assert body["page"] == 1 and body["per_page"] == 1
    assert body["has_more"] is True
    assert len(body["items"]) == 1

    # Public POST search honors every SearchQuery filter, returns pagination
    # flags, and never widens beyond the snapshot.
    full = client.post(
        f"/api/public/links/{token}/search",
        json={
            "q": "shared church service",
            "person_ids": [str(alice.id)],
            "speaker_ids": [str(speaker.id)],
            "ministry_group_ids": [str(group.id)],
            "event_tags": ["public event"],
            "media_type": "photo",
            "date_from": "2024-01-01T00:00:00Z",
            "date_to": "2024-12-31T23:59:59Z",
            "page": 1,
            "per_page": 10,
        },
    )
    assert full.status_code == 200, full.text
    assert full.json()["total"] == 1
    assert [item["id"] for item in full.json()["items"]] == [str(a.id)]
    assert full.json()["page"] == 1 and full.json()["per_page"] == 10
    assert full.json()["has_more"] is False

    for payload, expected in (
        ({"person_ids": [str(alice.id)]}, [str(a.id)]),
        ({"speaker_ids": [str(speaker.id)]}, [str(a.id)]),
        ({"ministry_group_ids": [str(group.id)]}, [str(a.id)]),
        ({"event_tags": ["other event"]}, [str(b.id)]),
        ({"media_type": "video"}, [str(b.id)]),
        ({"date_from": "2024-05-01T00:00:00Z"}, [str(b.id)]),
        ({"date_to": "2024-04-30T23:59:59Z"}, [str(a.id)]),
        ({"person_ids": [str(outside_person.id)]}, []),
        ({"event_tags": ["secret event"]}, []),
    ):
        response = client.post(f"/api/public/links/{token}/search", json=payload)
        assert response.status_code == 200, (payload, response.text)
        assert [item["id"] for item in response.json()["items"]] == expected, payload
        assert response.json()["total"] == len(expected)

    first_page = client.post(
        f"/api/public/links/{token}/search", json={"page": 1, "per_page": 1}
    ).json()
    assert first_page["total"] == 2
    assert first_page["page"] == 1 and first_page["per_page"] == 1
    assert first_page["has_more"] is True
    second_page = client.post(
        f"/api/public/links/{token}/search", json={"page": 2, "per_page": 1}
    ).json()
    assert second_page["total"] == 2
    assert second_page["has_more"] is False
    assert {first_page["items"][0]["id"], second_page["items"][0]["id"]} == {
        str(a.id),
        str(b.id),
    }


def test_public_rate_limit_invalid_token_guessing_and_public_search_caps(
    client: TestClient,
    db_session: Session,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="a.jpg")
    link = make_link(db_session, [item.id])
    token = link.public_token
    old_limit = settings.public_search_rate_limit
    old_window = settings.public_search_rate_window_seconds
    settings.public_search_rate_limit = 2
    settings.public_search_rate_window_seconds = 60
    try:
        # Per-IP throttling must cover guessing distinct invalid tokens.
        invalid_tokens = ["A" * 43, "B" * 43, "C" * 43]
        for bad in invalid_tokens[:2]:
            response = client.post(f"/api/public/links/{bad}/search", json={})
            assert_unavailable(response)
        limited = client.post(
            f"/api/public/links/{invalid_tokens[2]}/search", json={}
        )
        assert limited.status_code == 429
        assert limited.json()["detail"]["code"] == "rate_limited"
        assert "retry-after" in limited.headers

        # Reset buckets and verify valid link caps/body caps.
        delattr(app.state, "public_search_rate_buckets")
        settings.public_search_rate_limit = 120
        ok = client.post(f"/api/public/links/{token}/search", json={})
        assert ok.status_code == 200
        for payload in (
            {"q": "x" * 501},
            {"event_tags": [f"event-{i}" for i in range(33)]},
            {"person_ids": [str(uuid.uuid4()) for _ in range(101)]},
            {"speaker_ids": [str(uuid.uuid4()) for _ in range(101)]},
            {"ministry_group_ids": [str(uuid.uuid4()) for _ in range(101)]},
            {"page": 0},
            {"page": 10001},
            {"per_page": 101},
        ):
            rejected = client.post(f"/api/public/links/{token}/search", json=payload)
            assert rejected.status_code == 422, (payload, rejected.status_code)
            assert token not in rejected.text
            assert rejected.json()["detail"] == {
                "code": "invalid_search",
                "message": "Invalid search request",
            }
        too_big = client.post(
            f"/api/public/links/{token}/search",
            content=b'{"q":"' + b"x" * (66 * 1024) + b'"}',
            headers={"Content-Type": "application/json"},
        )
        assert too_big.status_code == 413
        assert too_big.json()["detail"]["code"] == "request_too_large"
        assert token not in too_big.text
        # Invalid tokens stay uniform 404 even with an oversized body.
        assert_unavailable(
            client.post(
                "/api/public/links/" + "D" * 43 + "/search",
                content=b"x" * (66 * 1024),
                headers={"Content-Type": "application/json"},
            )
        )
    finally:
        settings.public_search_rate_limit = old_limit
        settings.public_search_rate_window_seconds = old_window
