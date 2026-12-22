"""Hybrid search, item detail and authenticated media streaming tests."""

from __future__ import annotations

import io
import socket
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.drive.base import DriveChange, DriveItemInfo
from app.main import app
from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveItemStatus,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
    ItemTag,
    MasterEntity,
    MediaArtifact,
    User,
)
from app.services.search import (
    SearchQuery,
    SearchService,
)
from app.worker.analyzer import (
    EMBEDDING_DIM,
    FACE_EMBEDDING_DIM,
    FakeAnalyzer,
    deterministic_vector,
)
from app.worker.artifacts import ArtifactStore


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
        if app.dependency_overrides.get(get_drive_source) is not None:
            app.dependency_overrides.pop(get_drive_source, None)


@pytest.fixture
def api_analyzer(client: TestClient, fake_analyzer: FakeAnalyzer) -> FakeAnalyzer:
    from app.api.search import get_search_analyzer

    app.dependency_overrides[get_search_analyzer] = lambda: fake_analyzer
    try:
        yield fake_analyzer
    finally:
        if app.dependency_overrides.get(get_search_analyzer) is not None:
            app.dependency_overrides.pop(get_search_analyzer, None)


def make_user(db: Session, role: str = "team_member", email: str | None = None) -> User:
    user = User(
        email=email or f"{role}@example.org",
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
    capture_time: datetime | None = None,
    indexed_at: datetime | None = None,
    size_bytes: int | None = None,
) -> DriveItem:
    item = DriveItem(
        drive_file_id=drive_file_id or f"file-{uuid.uuid4().hex[:12]}",
        drive_id="drive-main",
        name=name,
        mime=mime,
        media_type=media_type,
        status=status,
        capture_time=capture_time,
        indexed_at=indexed_at or datetime.now(timezone.utc),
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
    *,
    embedding: list[float] | None = None,
    model: str = "fake-caption-v1",
    prompt_version: str = "p1",
    segment_start_s: float | None = None,
    segment_end_s: float | None = None,
) -> AutoAnnotation:
    annotation = AutoAnnotation(
        item_id=item.id,
        description=description,
        embedding=embedding or analyzer.embed_text(description),
        model=model,
        prompt_version=prompt_version,
        segment_start_s=segment_start_s,
        segment_end_s=segment_end_s,
    )
    db.add(annotation)
    db.flush()
    return annotation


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


def make_entity(
    db: Session,
    kind: str,
    name: str,
    *,
    status: str = "active",
    merged_into_id: uuid.UUID | None = None,
) -> MasterEntity:
    entity = MasterEntity(
        kind=kind,
        name=name,
        status=status,
        merged_into_id=merged_into_id,
    )
    db.add(entity)
    db.flush()
    return entity


def add_face(
    db: Session,
    item: DriveItem,
    *,
    frame_time_s: float | None = None,
    cluster: FaceCluster | None = None,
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
        bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4, "bbox": [0.1, 0.2, 0.3, 0.4]},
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


def add_artifact(
    db: Session,
    settings: Settings,
    item: DriveItem,
    kind: str,
    data: bytes,
    suffix: str,
    *,
    duration_s: float | None = None,
    frame_time_s: float | None = None,
) -> MediaArtifact:
    store = ArtifactStore(settings.derived_root, max_bytes=settings.artifact_max_bytes)
    record = store.save_bytes(
        item.id, kind, data, suffix=suffix, frame_time_s=frame_time_s
    )
    artifact = MediaArtifact(
        item_id=item.id,
        kind=kind,
        path=record.relpath,
        duration_s=duration_s,
        frame_time_s=frame_time_s,
        model_version="fake-v1",
    )
    db.add(artifact)
    db.flush()
    return artifact


@pytest.fixture
def team_user(db_session: Session) -> User:
    return make_user(db_session, "team_member")


# ---------------------------------------------------------------------------
# Search service: natural language hybrid ranking
# ---------------------------------------------------------------------------


def test_natural_language_query_matches_unlabelled_auto_description(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    target = make_item(db_session, name="holding-hands.jpg")
    add_annotation(
        db_session,
        target,
        fake_analyzer,
        "old people holding hands at church",
    )
    unrelated = make_item(db_session, name="unrelated.jpg")
    add_annotation(
        db_session,
        unrelated,
        fake_analyzer,
        "a red sports car on a race track",
    )

    page = SearchService(db_session, fake_analyzer).search(
        SearchQuery(q="old people holding hands"), actor=team_user
    )
    assert page.total == 1
    assert [hit.item.id for hit in page.items] == [target.id]
    hit = page.items[0]
    assert hit.score > 0.0
    assert hit.matched_description == "old people holding hands at church"
    assert hit.matched_frame_time_s is None
    assert hit.matched_tags == []

    # No manual tags are needed for the item to be discoverable.
    assert db_session.query(ItemTag).filter(ItemTag.item_id == target.id).count() == 0


def test_semantic_similarity_ranks_without_lexical_overlap(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    target = make_item(db_session, name="semantic.jpg")
    # Semantic embedding matches the query; description has no query words.
    add_annotation(
        db_session,
        target,
        fake_analyzer,
        "elderly congregation in a sanctuary",
        embedding=fake_analyzer.embed_text("old people holding hands"),
    )
    other = make_item(db_session, name="other.jpg")
    add_annotation(
        db_session,
        other,
        fake_analyzer,
        "something completely different",
    )

    page = SearchService(db_session, fake_analyzer).search(
        SearchQuery(q="old people holding hands"), actor=team_user
    )
    assert [hit.item.id for hit in page.items] == [target.id]
    assert page.items[0].matched_description == "elderly congregation in a sanctuary"


def test_visual_embedding_can_match_without_annotations_or_tags(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    target = make_item(
        db_session,
        name="visual-only.jpg",
        indexed_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
    )
    target.visual_embedding = fake_analyzer.embed_text("old people holding hands")
    db_session.flush()
    other = make_item(
        db_session,
        name="visual-other.jpg",
        indexed_at=datetime(2024, 6, 2, tzinfo=timezone.utc),
    )
    other.visual_embedding = fake_analyzer.embed_text("a red sports car")
    db_session.flush()

    page = SearchService(db_session, fake_analyzer).search(
        SearchQuery(q="old people holding hands"), actor=team_user
    )
    assert [hit.item.id for hit in page.items] == [target.id]
    assert page.items[0].matched_description is None


def test_video_annotation_returns_matching_frame_time_and_best_annotation(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    video = make_item(
        db_session,
        name="service.mp4",
        mime="video/mp4",
        media_type="video",
    )
    add_annotation(
        db_session,
        video,
        fake_analyzer,
        "empty stage before the service",
        segment_start_s=0.0,
        segment_end_s=5.0,
    )
    add_annotation(
        db_session,
        video,
        fake_analyzer,
        "singing and playing guitar on stage",
        segment_start_s=5.0,
        segment_end_s=10.0,
    )

    page = SearchService(db_session, fake_analyzer).search(
        SearchQuery(q="singing playing guitar"), actor=team_user
    )
    assert [hit.item.id for hit in page.items] == [video.id]
    assert page.items[0].matched_description == "singing and playing guitar on stage"
    assert page.items[0].matched_frame_time_s == 5.0


def test_query_matches_manual_tag_labels_and_explains_match(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    item = make_item(db_session)
    add_annotation(db_session, item, fake_analyzer, "people gathered indoors")
    add_tag(db_session, item, "event", "Baptism Sunday")

    page = SearchService(db_session, fake_analyzer).search(
        SearchQuery(q="baptism"), actor=team_user
    )
    assert [hit.item.id for hit in page.items] == [item.id]
    assert page.items[0].matched_tags == ["Baptism Sunday"]


def test_search_does_not_make_network_calls(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = make_item(db_session)
    add_annotation(db_session, item, fake_analyzer, "old people holding hands")
    db_session.flush()

    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access is forbidden during search")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)

    page = SearchService(db_session, fake_analyzer).search(
        SearchQuery(q="old people holding hands"), actor=team_user
    )
    assert [hit.item.id for hit in page.items] == [item.id]


# ---------------------------------------------------------------------------
# Structured filters, entities, ordering and pagination
# ---------------------------------------------------------------------------


def test_person_filter_uses_only_confirmed_mappings_and_resolves_merges(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    merged = make_entity(
        db_session, "person", "Alicia Old", status="merged", merged_into_id=alice.id
    )

    tagged = make_item(db_session, name="tagged.jpg")
    add_annotation(db_session, tagged, fake_analyzer, "a person smiling")
    add_tag(db_session, tagged, "person", "Alice", entity_id=alice.id)

    merged_tagged = make_item(db_session, name="merged-tag.jpg")
    add_annotation(db_session, merged_tagged, fake_analyzer, "another person")
    add_tag(db_session, merged_tagged, "person", "Alicia Old", entity_id=merged.id)

    confirmed_cluster = make_cluster(
        db_session,
        status=FaceClusterStatus.confirmed.value,
        entity_id=alice.id,
    )
    confirmed_face_item = make_item(db_session, name="confirmed.jpg")
    add_annotation(db_session, confirmed_face_item, fake_analyzer, "portrait one")
    add_face(db_session, confirmed_face_item, cluster=confirmed_cluster)

    candidate_cluster = make_cluster(
        db_session,
        status=FaceClusterStatus.candidate.value,
        suggested_entity_id=alice.id,
    )
    candidate_item = make_item(db_session, name="candidate.jpg")
    add_annotation(db_session, candidate_item, fake_analyzer, "portrait two")
    add_face(db_session, candidate_item, cluster=candidate_cluster)

    service = SearchService(db_session, fake_analyzer)
    page = service.search(SearchQuery(person_ids=[alice.id]), actor=team_user)
    ids = {hit.item.id for hit in page.items}
    assert ids == {tagged.id, merged_tagged.id, confirmed_face_item.id}
    assert candidate_item.id not in ids

    # Filtering by a merged source id resolves to the canonical active entity.
    resolved = service.search(SearchQuery(person_ids=[merged.id]), actor=team_user)
    assert {hit.item.id for hit in resolved.items} == ids

    # Unknown ids never widen the result set.
    unknown = service.search(SearchQuery(person_ids=[uuid.uuid4()]), actor=team_user)
    assert unknown.items == []
    assert unknown.total == 0


def test_speaker_group_event_media_type_and_date_filters(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    speaker = make_entity(db_session, "speaker", "Pastor Chan")
    group = make_entity(db_session, "ministry_group", "Worship Team")
    speaker_merged = make_entity(
        db_session,
        "speaker",
        "Pr Chan",
        status="merged",
        merged_into_id=speaker.id,
    )

    t1 = datetime(2024, 1, 10, 9, 0, tzinfo=timezone.utc)
    t2 = datetime(2024, 2, 20, 9, 0, tzinfo=timezone.utc)
    t3 = datetime(2024, 3, 30, 9, 0, tzinfo=timezone.utc)

    photo = make_item(
        db_session,
        name="sunday.jpg",
        media_type="photo",
        mime="image/jpeg",
        capture_time=t1,
        indexed_at=t1,
    )
    add_annotation(db_session, photo, fake_analyzer, "worship singing")
    add_tag(db_session, photo, "event", "Sunday Celebration")
    add_tag(db_session, photo, "speaker", "Pastor Chan", entity_id=speaker_merged.id)
    add_tag(db_session, photo, "ministry_group", "Worship Team", entity_id=group.id)

    video = make_item(
        db_session,
        name="sermon.mp4",
        media_type="video",
        mime="video/mp4",
        capture_time=t2,
        indexed_at=t2,
    )
    add_annotation(db_session, video, fake_analyzer, "preaching on stage")
    add_tag(db_session, video, "event", "Sunday Celebration")
    add_tag(db_session, video, "speaker", "Pastor Chan", entity_id=speaker.id)

    other = make_item(
        db_session,
        name="outing.jpg",
        media_type="photo",
        mime="image/jpeg",
        capture_time=t3,
        indexed_at=t3,
    )
    add_annotation(db_session, other, fake_analyzer, "picnic in the park")
    add_tag(db_session, other, "event", "Church Picnic")

    service = SearchService(db_session, fake_analyzer)

    # Event label filter is case-insensitive and trimmed.
    by_event = service.search(
        SearchQuery(event_tags=["  sunday celebration "]), actor=team_user
    )
    assert {hit.item.id for hit in by_event.items} == {photo.id, video.id}

    by_speaker = service.search(SearchQuery(speaker_ids=[speaker.id]), actor=team_user)
    assert {hit.item.id for hit in by_speaker.items} == {photo.id, video.id}
    by_merged_speaker = service.search(
        SearchQuery(speaker_ids=[speaker_merged.id]), actor=team_user
    )
    assert {hit.item.id for hit in by_merged_speaker.items} == {photo.id, video.id}

    by_group = service.search(
        SearchQuery(ministry_group_ids=[group.id]), actor=team_user
    )
    assert [hit.item.id for hit in by_group.items] == [photo.id]

    by_media = service.search(SearchQuery(media_type="video"), actor=team_user)
    assert [hit.item.id for hit in by_media.items] == [video.id]

    by_date = service.search(
        SearchQuery(date_from=t1, date_to=t2), actor=team_user
    )
    assert {hit.item.id for hit in by_date.items} == {photo.id, video.id}

    combined = service.search(
        SearchQuery(
            event_tags=["sunday celebration"],
            media_type="photo",
            date_from=t1,
            date_to=t1 + timedelta(days=1),
        ),
        actor=team_user,
    )
    assert [hit.item.id for hit in combined.items] == [photo.id]


def test_empty_query_ordering_and_pagination(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    items = []
    for index in range(5):
        item = make_item(
            db_session,
            name=f"item-{index}.jpg",
            capture_time=base + timedelta(days=index),
            indexed_at=base + timedelta(hours=index),
        )
        add_annotation(db_session, item, fake_analyzer, f"scene number {index}")
        items.append(item)

    # Null capture_time sorts last in capture_time-desc ordering.
    no_capture = make_item(
        db_session,
        name="no-capture.jpg",
        capture_time=None,
        indexed_at=base + timedelta(days=10),
    )
    add_annotation(db_session, no_capture, fake_analyzer, "no capture time")

    service = SearchService(db_session, fake_analyzer)
    page1 = service.search(SearchQuery(page=1, per_page=2), actor=team_user)
    page2 = service.search(SearchQuery(page=2, per_page=2), actor=team_user)
    page3 = service.search(SearchQuery(page=3, per_page=2), actor=team_user)

    assert page1.total == 6
    assert page1.page == 1 and page1.per_page == 2
    assert [hit.item.id for hit in page1.items] == [items[4].id, items[3].id]
    assert [hit.item.id for hit in page2.items] == [items[2].id, items[1].id]
    assert [hit.item.id for hit in page3.items] == [items[0].id, no_capture.id]
    assert page1.items[0].matched_description is None
    assert page1.items[0].matched_tags == []


def test_query_results_paginate_with_stable_tie_break(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    stamp = datetime(2024, 5, 1, tzinfo=timezone.utc)
    same_time_items = []
    for index in range(4):
        item = make_item(
            db_session,
            name=f"tie-{index}.jpg",
            capture_time=stamp,
            indexed_at=stamp,
        )
        add_annotation(
            db_session,
            item,
            fake_analyzer,
            "old people holding hands",
            embedding=fake_analyzer.embed_text("old people holding hands"),
        )
        same_time_items.append(item)

    service = SearchService(db_session, fake_analyzer)
    first = service.search(
        SearchQuery(q="old people holding hands", page=1, per_page=2),
        actor=team_user,
    )
    second = service.search(
        SearchQuery(q="old people holding hands", page=2, per_page=2),
        actor=team_user,
    )
    expected = sorted(same_time_items, key=lambda item: str(item.id))
    ranked_ids = [hit.item.id for hit in first.items] + [
        hit.item.id for hit in second.items
    ]
    assert first.total == 4
    # All scores tie; deterministic tie-break is indexed_at desc, id asc.
    assert ranked_ids == [item.id for item in expected]


def test_scope_item_ids_is_applied_before_count_and_pagination(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    items = []
    for index in range(3):
        item = make_item(db_session, name=f"scoped-{index}.jpg")
        add_annotation(db_session, item, fake_analyzer, "old people holding hands")
        items.append(item)

    service = SearchService(db_session, fake_analyzer)
    scoped = service.search(
        SearchQuery(
            q="old people holding hands",
            scope_item_ids={items[1].id},
            page=1,
            per_page=1,
        ),
        actor=team_user,
    )
    assert scoped.total == 1
    assert [hit.item.id for hit in scoped.items] == [items[1].id]

    # A scope that matches no ready item never leaks outside the scope.
    empty_scope = service.search(
        SearchQuery(
            q="old people holding hands",
            scope_item_ids={uuid.uuid4()},
        ),
        actor=team_user,
    )
    assert empty_scope.items == []
    assert empty_scope.total == 0

    empty_set = service.search(
        SearchQuery(q="old people holding hands", scope_item_ids=set()),
        actor=team_user,
    )
    assert empty_set.items == []
    assert empty_set.total == 0


def test_deleted_and_non_ready_items_are_excluded(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    team_user: User,
) -> None:
    ready = make_item(db_session, name="ready.jpg")
    add_annotation(db_session, ready, fake_analyzer, "old people holding hands")
    add_tag(db_session, ready, "event", "Baptism")

    hidden_statuses = [
        DriveItemStatus.deleted.value,
        DriveItemStatus.trashed.value,
        DriveItemStatus.indexing.value,
        DriveItemStatus.failed.value,
        DriveItemStatus.active.value,
    ]
    for status in hidden_statuses:
        hidden = make_item(db_session, name=f"{status}.jpg", status=status)
        add_annotation(db_session, hidden, fake_analyzer, "old people holding hands")
        add_tag(db_session, hidden, "event", "Baptism")

    service = SearchService(db_session, fake_analyzer)
    for query in (
        SearchQuery(),
        SearchQuery(q="old people holding hands"),
        SearchQuery(event_tags=["baptism"]),
    ):
        page = service.search(query, actor=team_user)
        assert page.total == 1
        assert [hit.item.id for hit in page.items] == [ready.id]


def test_search_service_requires_active_library_actor(
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
) -> None:
    from fastapi import HTTPException

    active = make_user(db_session, "regular_member")
    SearchService(db_session, fake_analyzer).search(SearchQuery(), actor=active)

    disabled = make_user(db_session, "regular_member", "disabled@example.org")
    disabled.status = "disabled"
    db_session.flush()
    with pytest.raises(HTTPException) as exc:
        SearchService(db_session, fake_analyzer).search(
            SearchQuery(), actor=disabled
        )
    assert exc.value.status_code == 403

    invalid = User(email="x@example.org", role="link_viewer", status="active")
    with pytest.raises(HTTPException) as exc:
        SearchService(db_session, fake_analyzer).search(SearchQuery(), actor=invalid)
    assert exc.value.status_code == 403


def test_search_query_validation() -> None:
    with pytest.raises(ValidationError):
        SearchQuery(page=0)
    with pytest.raises(ValidationError):
        SearchQuery(per_page=0)
    with pytest.raises(ValidationError):
        SearchQuery(per_page=101)
    with pytest.raises(ValidationError):
        SearchQuery(
            date_from=datetime(2024, 2, 1, tzinfo=timezone.utc),
            date_to=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
    with pytest.raises(ValidationError):
        SearchQuery(media_type="audio")

    query = SearchQuery(q="   ")
    assert query.q is None
    assert query.page == 1
    assert query.per_page == 48


# ---------------------------------------------------------------------------
# API: search auth, search response shape and detail
# ---------------------------------------------------------------------------


def test_search_api_requires_auth_and_allows_all_library_roles(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="api.jpg", media_type="photo")
    add_annotation(db_session, item, fake_analyzer, "old people holding hands")

    # Anonymous caller is rejected.
    anonymous = client.post("/api/search", json={"q": "old people holding hands"})
    assert anonymous.status_code == 401
    assert client.get("/api/search").status_code == 401

    # Disabled user is rejected.
    disabled = login_as("team_member", email="disabled@example.org", status="disabled")
    denied = client.post(
        "/api/search",
        json={"q": "old people holding hands"},
        headers=disabled.csrf_headers,
    )
    assert denied.status_code == 403

    # Every active library role can search the whole library.
    for role in ("maintainer", "leader", "team_member", "regular_member"):
        session = login_as(role)
        response = client.post(
            "/api/search",
            json={"q": "old people holding hands"},
            headers=session.csrf_headers,
        )
        assert response.status_code == 200, (role, response.text)
        body = response.json()
        assert body["total"] == 1
        assert [entry["id"] for entry in body["items"]] == [str(item.id)]
        entry = body["items"][0]
        assert entry["drive_file_id"] == item.drive_file_id
        assert entry["drive_url"].startswith("https://drive.google.com/")
        assert item.drive_file_id in entry["drive_url"]
        assert entry["thumbnail_url"] == f"/api/items/{item.id}/thumbnail"
        assert entry["stream_url"] == f"/api/items/{item.id}/stream"
        assert entry["download_url"] == f"/api/items/{item.id}/download"
        assert entry["matched_description"] == "old people holding hands"

        # GET search variant works too and is CSRF-free.
        get_response = client.get(
            "/api/search", params={"q": "old people holding hands"}
        )
        assert get_response.status_code == 200
        assert get_response.json()["total"] == 1


def test_search_api_ignores_caller_supplied_scope(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    item_a = make_item(db_session)
    add_annotation(db_session, item_a, fake_analyzer, "old people holding hands")
    item_b = make_item(db_session)
    add_annotation(db_session, item_b, fake_analyzer, "old people holding hands")
    session = login_as("regular_member")

    response = client.post(
        "/api/search",
        json={
            "q": "old people holding hands",
            "scope_item_ids": [str(item_a.id)],
        },
        headers=session.csrf_headers,
    )
    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert {entry["id"] for entry in response.json()["items"]} == {
        str(item_a.id),
        str(item_b.id),
    }


def test_search_response_people_only_include_confirmed_faces(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    suggested = make_entity(db_session, "person", "Suggested Only")
    confirmed_item = make_item(db_session, name="confirmed.jpg")
    add_annotation(db_session, confirmed_item, fake_analyzer, "old people holding hands")
    confirmed = make_cluster(
        db_session, status=FaceClusterStatus.confirmed.value, entity_id=alice.id
    )
    add_face(db_session, confirmed_item, cluster=confirmed)

    candidate_item = make_item(db_session, name="candidate.jpg")
    add_annotation(db_session, candidate_item, fake_analyzer, "old people holding hands")
    candidate = make_cluster(
        db_session,
        status=FaceClusterStatus.candidate.value,
        suggested_entity_id=suggested.id,
    )
    add_face(db_session, candidate_item, cluster=candidate)

    session = login_as("team_member")
    response = client.post(
        "/api/search",
        json={"q": "old people holding hands"},
        headers=session.csrf_headers,
    )
    assert response.status_code == 200
    by_id = {entry["id"]: entry for entry in response.json()["items"]}
    assert by_id[str(confirmed_item.id)]["people"] == ["Alice"]
    assert by_id[str(candidate_item.id)]["people"] == []
    assert "Suggested Only" not in response.text


def test_item_detail_returns_safe_metadata_annotations_tags_faces_and_urls(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    pastor = make_entity(db_session, "speaker", "Pastor Chan")
    group = make_entity(db_session, "ministry_group", "Worship Team")
    candidate_entity = make_entity(db_session, "person", "Candidate Name")

    item = make_item(
        db_session,
        name="service.mp4",
        mime="video/mp4",
        media_type="video",
        capture_time=datetime(2024, 4, 1, 10, 0, tzinfo=timezone.utc),
    )
    add_annotation(
        db_session,
        item,
        fake_analyzer,
        "people singing on stage",
        model="caption-model-x",
        prompt_version="prompt-7",
        segment_start_s=2.0,
        segment_end_s=4.0,
    )
    add_tag(db_session, item, "event", "Sunday Celebration")
    add_tag(db_session, item, "person", "Alice", entity_id=alice.id)
    add_tag(db_session, item, "speaker", "Pastor Chan", entity_id=pastor.id)
    add_tag(db_session, item, "ministry_group", "Worship Team", entity_id=group.id)
    add_tag(db_session, item, "freeform", "Choir")

    confirmed = make_cluster(
        db_session,
        status=FaceClusterStatus.confirmed.value,
        entity_id=alice.id,
    )
    add_face(db_session, item, frame_time_s=2.5, cluster=confirmed)
    candidate = make_cluster(
        db_session,
        status=FaceClusterStatus.candidate.value,
        suggested_entity_id=candidate_entity.id,
    )
    add_face(db_session, item, frame_time_s=3.0, cluster=candidate)

    proxy_bytes = b"\x00\x00\x00\x18ftypmp42-proxy-bytes"
    add_artifact(
        db_session, settings, item, "video_proxy", proxy_bytes, ".mp4", duration_s=12.5
    )
    poster_bytes = b"\xff\xd8\xff\xe0poster-jpeg"
    add_artifact(db_session, settings, item, "poster", poster_bytes, ".jpg")

    session = login_as("team_member")
    # Detail does not require CSRF (GET).
    response = client.get(f"/api/items/{item.id}")
    assert response.status_code == 200
    body = response.json()

    for field in (
        "id",
        "drive_file_id",
        "name",
        "mime",
        "media_type",
        "capture_time",
        "duration_s",
        "drive_url",
        "thumbnail_url",
        "stream_url",
        "download_url",
        "tags",
        "people",
        "speakers",
        "groups",
        "events",
    ):
        assert field in body, field
    assert body["id"] == str(item.id)
    assert body["media_type"] == "video"
    assert body["duration_s"] == 12.5
    assert item.drive_file_id in body["drive_url"]
    assert body["thumbnail_url"] == f"/api/items/{item.id}/thumbnail"
    assert body["stream_url"] == f"/api/items/{item.id}/stream"
    assert body["download_url"] == f"/api/items/{item.id}/download"

    assert body["people"] == ["Alice"]
    assert body["speakers"] == ["Pastor Chan"]
    assert body["groups"] == ["Worship Team"]
    assert body["events"] == ["Sunday Celebration"]
    assert {"kind": "event", "label": "Sunday Celebration"} in body["tags"]
    assert {"kind": "freeform", "label": "Choir"} in body["tags"]

    assert len(body["annotations"]) == 1
    annotation = body["annotations"][0]
    assert annotation["description"] == "people singing on stage"
    assert annotation["segment_start_s"] == 2.0
    assert annotation["segment_end_s"] == 4.0
    assert annotation["model"] == "caption-model-x"
    assert annotation["prompt_version"] == "prompt-7"
    assert annotation["advisory"] is True
    assert "embedding" not in annotation

    assert len(body["faces"]) == 2
    confirmed_face = next(face for face in body["faces"] if face["frame_time_s"] == 2.5)
    candidate_face = next(face for face in body["faces"] if face["frame_time_s"] == 3.0)
    assert confirmed_face["confirmed_person"] == "Alice"
    assert confirmed_face["bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert candidate_face["confirmed_person"] is None
    # Candidate/unnamed faces never reveal suggested entity names or ids.
    serialized = str(body)
    assert "Candidate Name" not in serialized
    assert str(candidate_entity.id) not in serialized
    assert "embedding" not in serialized
    for face in body["faces"]:
        assert "embedding" not in face
        assert "suggested_entity_id" not in face

    artifact_kinds = {artifact["kind"] for artifact in body["artifacts"]}
    assert {"video_proxy", "poster"} <= artifact_kinds
    proxy_artifact = next(
        artifact for artifact in body["artifacts"] if artifact["kind"] == "video_proxy"
    )
    assert proxy_artifact["url"] == f"/api/items/{item.id}/stream"
    assert "path" not in proxy_artifact
    assert "model_versions_json" not in serialized

    # Unknown and non-ready items return 404. Detail requires library auth.
    assert client.get(f"/api/items/{uuid.uuid4()}").status_code == 404
    hidden = make_item(db_session, name="hidden.jpg", status=DriveItemStatus.deleted.value)
    assert client.get(f"/api/items/{hidden.id}").status_code == 404
    client.cookies.clear()
    assert client.get(f"/api/items/{item.id}").status_code == 401


# ---------------------------------------------------------------------------
# API: thumbnail, stream and download
# ---------------------------------------------------------------------------


def test_thumbnail_serves_derived_artifact_and_handles_missing(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    settings: Settings,
) -> None:
    item = make_item(db_session, mime="image/jpeg", media_type="photo")
    thumb_bytes = b"\xff\xd8\xff\xe0thumbnail-jpeg-bytes"
    add_artifact(db_session, settings, item, "thumbnail", thumb_bytes, ".jpg")

    login_as("regular_member")
    response = client.get(f"/api/items/{item.id}/thumbnail")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/jpeg")
    assert response.content == thumb_bytes

    # Item without a thumbnail artifact -> 404.
    no_thumb = make_item(db_session)
    assert client.get(f"/api/items/{no_thumb.id}/thumbnail").status_code == 404

    # Artifact row exists but file is missing -> clean 404.
    removed = make_item(db_session)
    artifact = add_artifact(db_session, settings, removed, "thumbnail", b"x", ".jpg")
    Path(settings.derived_root, artifact.path).unlink()
    assert client.get(f"/api/items/{removed.id}/thumbnail").status_code == 404

    # Unsafe path traversal stored in DB is rejected -> 404.
    traversal = make_item(db_session)
    db_session.add(
        MediaArtifact(item_id=traversal.id, kind="thumbnail", path="../escape.jpg")
    )
    db_session.flush()
    assert client.get(f"/api/items/{traversal.id}/thumbnail").status_code == 404

    # Deleted item -> 404 even if artifact exists.
    deleted = make_item(db_session, status=DriveItemStatus.deleted.value)
    add_artifact(db_session, settings, deleted, "thumbnail", thumb_bytes, ".jpg")
    assert client.get(f"/api/items/{deleted.id}/thumbnail").status_code == 404

    # Auth enforced.
    client.cookies.clear()
    assert client.get(f"/api/items/{item.id}/thumbnail").status_code == 401


def test_stream_proxy_supports_byte_ranges_and_original_fallback(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
) -> None:
    item = make_item(
        db_session,
        name="clip.mp4",
        mime="video/mp4",
        media_type="video",
        size_bytes=20,
    )
    proxy_bytes = b"0123456789abcdefghij"
    add_artifact(db_session, settings, item, "video_proxy", proxy_bytes, ".mp4")

    session = login_as("team_member")
    full = client.get(f"/api/items/{item.id}/stream")
    assert full.status_code == 200
    assert full.content == proxy_bytes
    assert full.headers["content-type"].startswith("video/mp4")
    assert full.headers["accept-ranges"] == "bytes"

    partial = client.get(
        f"/api/items/{item.id}/stream", headers={"Range": "bytes=2-5"}
    )
    assert partial.status_code == 206
    assert partial.content == proxy_bytes[2:6]
    assert partial.headers["content-range"] == f"bytes 2-5/{len(proxy_bytes)}"
    assert partial.headers["accept-ranges"] == "bytes"
    assert partial.headers["content-length"] == "4"

    open_ended = client.get(
        f"/api/items/{item.id}/stream", headers={"Range": "bytes=15-"}
    )
    assert open_ended.status_code == 206
    assert open_ended.content == proxy_bytes[15:]
    assert open_ended.headers["content-range"] == f"bytes 15-19/{len(proxy_bytes)}"

    suffix = client.get(
        f"/api/items/{item.id}/stream", headers={"Range": "bytes=-4"}
    )
    assert suffix.status_code == 206
    assert suffix.content == proxy_bytes[-4:]

    unsatisfiable = client.get(
        f"/api/items/{item.id}/stream", headers={"Range": "bytes=50-60"}
    )
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(proxy_bytes)}"

    # Photo without proxy falls back to the Drive original stream (range-capable).
    original_bytes = b"ORIGINAL-PHOTO-BYTES"
    fake_drive.add("photo-file-id", original_bytes)
    photo = make_item(
        db_session,
        name="photo.jpg",
        mime="image/jpeg",
        media_type="photo",
        drive_file_id="photo-file-id",
        size_bytes=len(original_bytes),
    )
    photo_full = client.get(f"/api/items/{photo.id}/stream")
    assert photo_full.status_code == 200
    assert photo_full.content == original_bytes
    assert photo_full.headers["content-type"].startswith("image/jpeg")
    assert fake_drive.streams["photo-file-id"].was_closed is True

    photo_partial = client.get(
        f"/api/items/{photo.id}/stream", headers={"Range": "bytes=9-14"}
    )
    assert photo_partial.status_code == 206
    assert photo_partial.content == original_bytes[9:15]
    assert (
        photo_partial.headers["content-range"]
        == f"bytes 9-14/{len(original_bytes)}"
    )
    assert fake_drive.streams["photo-file-id"].was_closed is True

    # Range also works for a seekable fake stream when size_bytes is omitted.
    fake_drive.add("photo-file-id-2", original_bytes)
    no_size_photo = make_item(
        db_session,
        name="no-size.jpg",
        mime="image/jpeg",
        media_type="photo",
        drive_file_id="photo-file-id-2",
    )
    no_size_range = client.get(
        f"/api/items/{no_size_photo.id}/stream", headers={"Range": "bytes=2-4"}
    )
    assert no_size_range.status_code == 206
    assert no_size_range.content == original_bytes[2:5]
    assert (
        no_size_range.headers["content-range"]
        == f"bytes 2-4/{len(original_bytes)}"
    )

    # Missing proxy file -> clean 404 (does not silently serve original).
    broken = make_item(
        db_session,
        name="broken.mp4",
        mime="video/mp4",
        media_type="video",
        drive_file_id="broken-file-id",
    )
    artifact = add_artifact(db_session, settings, broken, "video_proxy", b"abc", ".mp4")
    Path(settings.derived_root, artifact.path).unlink()
    assert client.get(f"/api/items/{broken.id}/stream").status_code == 404

    # Auth enforced.
    client.cookies.clear()
    assert client.get(f"/api/items/{item.id}/stream").status_code == 401


def test_download_streams_original_drive_bytes_without_persisting(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
) -> None:
    original_bytes = b"ORIGINAL-JPEG-BYTES-" + bytes(range(256))
    fake_drive.add("drive-original-1", original_bytes)
    item = make_item(
        db_session,
        name="Sunday Service.jpg",
        mime="image/jpeg",
        media_type="photo",
        drive_file_id="drive-original-1",
        size_bytes=len(original_bytes),
    )
    login_as("regular_member")
    derived_root = Path(settings.derived_root)
    before_files = set(derived_root.rglob("*")) if derived_root.exists() else set()

    response = client.get(f"/api/items/{item.id}/download")
    assert response.status_code == 200
    assert response.content == original_bytes
    assert response.headers["content-type"].startswith("image/jpeg")
    assert "attachment" in response.headers["content-disposition"]
    assert "Sunday Service.jpg" in response.headers["content-disposition"]
    assert response.headers["content-length"] == str(len(original_bytes))
    assert fake_drive.streams["drive-original-1"].was_closed is True

    # Never writes originals or temp files under the derived root.
    after_files = set(derived_root.rglob("*")) if derived_root.exists() else set()
    assert after_files == before_files
    assert not any(path.name.endswith(".jpg") for path in derived_root.rglob("*"))

    # Missing Drive file -> clean 404; stream closed on errors.
    fake_drive.missing.add("missing-drive-id")
    missing_item = make_item(
        db_session, name="missing.jpg", drive_file_id="missing-drive-id"
    )
    assert client.get(f"/api/items/{missing_item.id}/download").status_code == 404

    # Non-ready item -> 404; auth enforced.
    deleted = make_item(
        db_session,
        name="deleted.jpg",
        drive_file_id="deleted-file-id",
        status=DriveItemStatus.deleted.value,
    )
    assert client.get(f"/api/items/{deleted.id}/download").status_code == 404
    client.cookies.clear()
    assert client.get(f"/api/items/{item.id}/download").status_code == 401


def test_download_streams_large_original_in_chunks_without_buffering(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    fake_drive: FakeDriveSource,
) -> None:
    # Larger than the streaming chunk size to exercise multiple chunks.
    original_bytes = b"0123456789abcdef" * 16384  # 256 KiB
    fake_drive.add("drive-large-1", original_bytes)
    item = make_item(
        db_session,
        name="large.bin",
        mime="application/octet-stream",
        media_type="photo",
        drive_file_id="drive-large-1",
        size_bytes=len(original_bytes),
    )
    login_as("maintainer")
    response = client.get(f"/api/items/{item.id}/download")
    assert response.status_code == 200
    assert response.content == original_bytes
    assert fake_drive.streams["drive-large-1"].was_closed is True
