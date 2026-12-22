"""Master identities, face cluster review and merge/split tests (Task 8)."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import (
    AudienceLink,
    AudienceLinkItem,
    AutoAnnotation,
    ChangeEvent,
    DriveItem,
    DriveItemStatus,
    EntityAlias,
    EntityKind,
    EntityStatus,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
    ItemTag,
    MasterEntity,
    User,
)
from app.services.entities import (
    EntityConflictError,
    EntityError,
    EntityNotFoundError,
    EntityValidationError,
    assign_cluster,
    confirm_cluster,
    create_entity,
    ignore_cluster,
    list_entities,
    list_face_clusters,
    merge_entities,
    rename_entity,
    resolve_entity,
    split_cluster,
)
from app.services.search import (
    SearchQuery,
    SearchService,
    serialize_item_detail,
)
from app.services.tags import TagOp, apply_tags
from app.worker.analyzer import (
    FACE_EMBEDDING_DIM,
    FakeAnalyzer,
    deterministic_vector,
)


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


def make_user(
    db: Session,
    role: str = "regular_member",
    *,
    email: str | None = None,
    status: str = "active",
) -> User:
    user = User(
        email=email or f"{role}-{uuid.uuid4().hex[:8]}@example.org",
        display_name=role.replace("_", " ").title(),
        role=role,
        status=status,
        approved_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.flush()
    return user


def make_item(
    db: Session,
    *,
    name: str = "photo.jpg",
    status: str = DriveItemStatus.ready.value,
    media_type: str = "photo",
) -> DriveItem:
    item = DriveItem(
        drive_file_id=f"file-{uuid.uuid4().hex[:12]}",
        drive_id="drive-main",
        name=name,
        mime="image/jpeg" if media_type == "photo" else "video/mp4",
        media_type=media_type,
        status=status,
        indexed_at=datetime.now(timezone.utc),
    )
    db.add(item)
    db.flush()
    return item


def make_entity(
    db: Session,
    kind: str = EntityKind.person.value,
    name: str = "Alice",
    *,
    status: str = EntityStatus.active.value,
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
    cluster: FaceCluster | None = None,
    *,
    frame_time_s: float | None = None,
) -> FaceObservation:
    observation = FaceObservation(
        item_id=item.id,
        frame_time_s=frame_time_s,
        bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
        det_score=0.95,
        embedding=deterministic_vector(
            f"face-{uuid.uuid4().hex}".encode(), FACE_EMBEDDING_DIM
        ),
        model="fake-face-v1",
    )
    db.add(observation)
    db.flush()
    if cluster is not None:
        db.add(FaceClusterMember(cluster_id=cluster.id, observation_id=observation.id))
        db.flush()
    return observation


def add_annotation(
    db: Session, item: DriveItem, analyzer: FakeAnalyzer, description: str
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


def make_link(db: Session, actor: User, items: list[DriveItem]) -> AudienceLink:
    link = AudienceLink(
        public_token=f"token-{uuid.uuid4().hex}",
        title="Sunday",
        status="active",
        download_enabled=True,
        created_by_id=actor.id,
    )
    db.add(link)
    db.flush()
    for item in items:
        db.add(
            AudienceLinkItem(
                link_id=link.id, item_id=item.id, added_by_id=actor.id
            )
        )
    db.flush()
    return link


def link_snapshot(db: Session) -> dict[str, Any]:
    links = db.scalars(select(AudienceLink).order_by(AudienceLink.id.asc())).all()
    rows = db.scalars(
        select(AudienceLinkItem).order_by(
            AudienceLinkItem.link_id.asc(), AudienceLinkItem.item_id.asc()
        )
    ).all()
    return {
        "links": [
            (
                str(link.id),
                link.public_token,
                link.title,
                link.status,
                link.download_enabled,
                link.updated_at.isoformat() if link.updated_at else None,
                link.last_change_note,
            )
            for link in links
        ],
        "items": [
            (
                str(row.link_id),
                str(row.item_id),
                str(row.added_by_id) if row.added_by_id else None,
            )
            for row in rows
        ],
    }


def change_events(db: Session) -> list[ChangeEvent]:
    return list(
        db.scalars(
            select(ChangeEvent).order_by(ChangeEvent.created_at.asc(), ChangeEvent.id.asc())
        ).all()
    )


def cluster_observation_ids(db: Session, cluster: FaceCluster) -> list[uuid.UUID]:
    return list(
        db.scalars(
            select(FaceClusterMember.observation_id).where(
                FaceClusterMember.cluster_id == cluster.id
            )
        ).all()
    )


def cluster_for_observation(
    db: Session, observation: FaceObservation
) -> FaceCluster | None:
    return db.scalar(
        select(FaceCluster)
        .join(FaceClusterMember, FaceClusterMember.cluster_id == FaceCluster.id)
        .where(FaceClusterMember.observation_id == observation.id)
    )


def tags_for_item(db: Session, item: DriveItem) -> list[ItemTag]:
    return list(
        db.scalars(
            select(ItemTag)
            .where(ItemTag.item_id == item.id)
            .order_by(ItemTag.kind.asc(), ItemTag.label.asc(), ItemTag.id.asc())
        ).all()
    )


def assert_single_master_event(
    db: Session, action: str, *, count: int = 1
) -> ChangeEvent:
    events = change_events(db)
    assert len(events) == count
    event = events[-1]
    assert event.scope == "master_mapping"
    assert event.scope_json["scope"] == "master_mapping"
    assert event.scope_json["action"] == action
    assert set(event.scope_json) == {"scope", "action", "payload"}
    assert isinstance(event.scope_json["payload"], dict)
    assert event.before_json is not None
    assert event.after_json is not None
    return event


@pytest.fixture
def fake_analyzer() -> FakeAnalyzer:
    return FakeAnalyzer()


@pytest.fixture
def api_analyzer(client: TestClient, fake_analyzer: FakeAnalyzer) -> FakeAnalyzer:
    from app.main import app
    from app.api.search import get_search_analyzer

    app.dependency_overrides[get_search_analyzer] = lambda: fake_analyzer
    try:
        yield fake_analyzer
    finally:
        if app.dependency_overrides.get(get_search_analyzer) is not None:
            app.dependency_overrides.pop(get_search_analyzer, None)


@pytest.fixture
def regular_member(db_session: Session) -> User:
    return make_user(db_session, "regular_member", email="regular@example.org")


@pytest.fixture
def team_user(db_session: Session) -> User:
    return make_user(db_session, "team_member", email="team@example.org")


@pytest.fixture
def candidate_cluster(
    db_session: Session, fake_analyzer: FakeAnalyzer
) -> FaceCluster:
    item = make_item(db_session, name="alice.jpg")
    add_annotation(db_session, item, fake_analyzer, "a smiling woman")
    cluster = make_cluster(db_session)
    add_face(db_session, item, cluster)
    add_face(db_session, make_item(db_session, name="alice2.jpg"), cluster)
    return cluster


# ---------------------------------------------------------------------------
# Entity create / rename / resolve
# ---------------------------------------------------------------------------


def test_create_entity_supported_kinds_unicode_and_event(
    db_session: Session, regular_member: User
) -> None:
    created = []
    for kind, name in (
        ("person", "  陳美玲  "),
        ("speaker", "Pastor Chan"),
        ("ministry_group", "Worship Team"),
    ):
        result = create_entity(db_session, regular_member, kind, name)
        assert result.entity.kind == kind
        assert result.entity.status == "active"
        assert result.entity.name == name.strip()
        assert result.entity.created_by_id == regular_member.id
        created.append(result)

    assert len(change_events(db_session)) == 3
    for result, kind in zip(created, ("person", "speaker", "ministry_group")):
        resolved = resolve_entity(db_session, result.entity.id)
        assert resolved.id == result.entity.id
        assert resolved.kind == kind
        assert resolved.name == result.entity.name
        assert list(resolved.aliases) == []
    event = change_events(db_session)[0]
    assert event.scope == "master_mapping"
    assert event.action_type == "create_entity"
    assert event.scope_json["scope"] == "master_mapping"
    assert event.scope_json["action"] == "create_entity"
    assert event.scope_json["payload"]["kind"] == "person"
    assert event.before_json["entities"] == []
    assert event.after_json["entities"][0]["name"] == "陳美玲"

    listed = list_entities(db_session, regular_member, kind="speaker")
    assert [(entry["kind"], entry["name"]) for entry in listed] == [
        ("speaker", "Pastor Chan")
    ]


def test_duplicate_active_names_case_insensitive_rejected_with_existing_id(
    db_session: Session, regular_member: User
) -> None:
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    with pytest.raises(EntityConflictError) as exc:
        create_entity(db_session, regular_member, "person", "  aLiCe ")
    assert exc.value.status_code == 409
    assert exc.value.existing_id == alice.id

    # Same name is allowed for a different kind.
    speaker = create_entity(db_session, regular_member, "speaker", "alice").entity
    assert speaker.kind == "speaker"

    # Unicode case-insensitive duplicate for Chinese exact name.
    chinese = create_entity(db_session, regular_member, "person", "陳美玲").entity
    with pytest.raises(EntityConflictError) as exc2:
        create_entity(db_session, regular_member, "person", "陳美玲")
    assert exc2.value.existing_id == chinese.id
    assert len(change_events(db_session)) == 3


def test_invalid_entity_names_and_kinds_leave_no_partial_state(
    db_session: Session, regular_member: User
) -> None:
    for kind, name in (
        ("event", "Sunday"),
        ("person", ""),
        ("person", "   "),
        ("person", "a\x00b"),
        ("person", "x" * 256),
        ("person", None),
    ):
        with pytest.raises((EntityValidationError, EntityError, ValueError)):
            create_entity(db_session, regular_member, kind, name)  # type: ignore[arg-type]
    assert change_events(db_session) == []
    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == 0


def test_rename_preserves_aliases_and_immediate_search_and_detail(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    db_session.add(EntityAlias(entity_id=alice.id, alias="Alicia"))
    db_session.flush()
    item = make_item(db_session, name="tagged.jpg")
    add_annotation(db_session, item, fake_analyzer, "portrait in hallway")
    add_tag(db_session, item, "person", "Alice", entity_id=alice.id)

    renamed = rename_entity(db_session, regular_member, alice.id, "陳美玲")
    assert renamed.entity.id == alice.id
    assert renamed.entity.name == "陳美玲"
    assert renamed.event.scope_json["action"] == "rename_entity"
    assert renamed.event.before_json["entities"][0]["name"] == "Alice"
    assert renamed.event.after_json["entities"][0]["name"] == "陳美玲"

    resolved = resolve_entity(db_session, alice.id)
    assert resolved.name == "陳美玲"
    assert "Alicia" in resolved.aliases

    # Immediate detail canonical name (tag label may be stale).
    detail = serialize_item_detail(db_session, item)
    assert detail["people"] == ["陳美玲"]

    service = SearchService(db_session, fake_analyzer)
    # Filter by id works immediately.
    assert [hit.item.id for hit in service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items] == [item.id]
    # New canonical name and old preserved name/alias are searchable immediately.
    for q in ("陳美玲", "Alice", "Alicia"):
        hits = service.search(SearchQuery(q=q), actor=team_user).items
        assert item.id in {hit.item.id for hit in hits}, q

    # Duplicate rename is rejected without mutating.
    bob = create_entity(db_session, regular_member, "person", "Bob").entity
    events_before = len(change_events(db_session))
    with pytest.raises(EntityConflictError) as exc:
        rename_entity(db_session, regular_member, bob.id, "  陳美玲  ")
    assert exc.value.status_code == 409
    assert len(change_events(db_session)) == events_before
    assert db_session.get(MasterEntity, bob.id).name == "Bob"


def test_rename_rejects_merged_or_unknown_entity(
    db_session: Session, regular_member: User
) -> None:
    a = create_entity(db_session, regular_member, "person", "A").entity
    b = create_entity(db_session, regular_member, "person", "B").entity
    merge_entities(db_session, regular_member, a.id, b.id)
    with pytest.raises(EntityConflictError):
        rename_entity(db_session, regular_member, a.id, "C")
    with pytest.raises(EntityNotFoundError):
        rename_entity(db_session, regular_member, uuid.uuid4(), "C")
    with pytest.raises(EntityNotFoundError):
        resolve_entity(db_session, uuid.uuid4())


# ---------------------------------------------------------------------------
# Merge, aliases, tags, clusters and search
# ---------------------------------------------------------------------------


def test_merge_people_aliases_tags_clusters_and_search_immediately(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    alice2 = create_entity(db_session, regular_member, "person", "Alicia Old").entity
    db_session.add(EntityAlias(entity_id=alice.id, alias="Ali"))
    db_session.add(EntityAlias(entity_id=alice2.id, alias="Licia"))
    db_session.flush()

    item_tagged = make_item(db_session, name="tagged.jpg")
    add_annotation(db_session, item_tagged, fake_analyzer, "woman singing")
    add_tag(db_session, item_tagged, "person", "Alice", entity_id=alice.id)
    # Legacy source tag plus an existing canonical target tag on the same item
    # that collides after reassignment (must dedupe safely).
    add_tag(db_session, item_tagged, "person", "Alicia Old", entity_id=alice2.id)
    item_face = make_item(db_session, name="face.jpg")
    add_annotation(db_session, item_face, fake_analyzer, "face close-up")
    source_cluster = make_cluster(
        db_session, status="confirmed", entity_id=alice2.id
    )
    obs = add_face(db_session, item_face, source_cluster)
    candidate_cluster = make_cluster(
        db_session, status="candidate", suggested_entity_id=alice2.id
    )
    item_candidate = make_item(db_session, name="cand.jpg")
    add_face(db_session, item_candidate, candidate_cluster)

    before_events = len(change_events(db_session))
    result = merge_entities(db_session, regular_member, alice2.id, alice.id)
    assert result.entity.id == alice.id
    assert result.source is not None and result.source.id == alice2.id

    merged_source = db_session.get(MasterEntity, alice2.id)
    assert merged_source is not None
    assert merged_source.status == "merged"
    assert merged_source.merged_into_id == alice.id
    assert resolve_entity(db_session, alice2.id).id == alice.id

    aliases = set(resolve_entity(db_session, alice.id).aliases)
    assert {"Ali", "Licia", "Alicia Old"}.issubset(aliases)

    # Tags referencing source resolve target and canonical label, deduped.
    item_tags = tags_for_item(db_session, item_tagged)
    person_tags = [t for t in item_tags if t.kind == "person"]
    assert len(person_tags) == 1
    assert person_tags[0].entity_id == alice.id
    assert person_tags[0].label == "Alice"

    # Confirmed face cluster reassigned to target; observations retained.
    source_cluster = db_session.get(FaceCluster, source_cluster.id)
    assert source_cluster.entity_id == alice.id
    assert source_cluster.status == "confirmed"
    assert obs.id is not None
    assert db_session.get(FaceObservation, obs.id) is not None
    assert cluster_observation_ids(db_session, source_cluster) == [obs.id]
    assert db_session.get(FaceCluster, candidate_cluster.id).suggested_entity_id == alice.id
    assert db_session.get(FaceCluster, candidate_cluster.id).entity_id is None
    assert cluster_observation_ids(db_session, candidate_cluster) == [
        db_session.scalar(
            select(FaceClusterMember.observation_id).where(
                FaceClusterMember.cluster_id == candidate_cluster.id
            )
        )
    ]

    service = SearchService(db_session, fake_analyzer)
    expected = {item_tagged.id, item_face.id}
    assert {h.item.id for h in service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items} == expected
    assert {h.item.id for h in service.search(SearchQuery(person_ids=[alice2.id]), actor=team_user).items} == expected
    assert {h.item.id for h in service.search(SearchQuery(q="Alicia Old"), actor=team_user).items} >= expected
    assert {h.item.id for h in service.search(SearchQuery(q="Licia"), actor=team_user).items} >= expected
    # Candidate cluster with suggested source remains unnamed/unmatched.
    assert item_candidate.id not in {
        h.item.id for h in service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items
    }
    detail = serialize_item_detail(db_session, item_face)
    assert detail["people"] == ["Alice"]
    assert detail["faces"][0]["confirmed_person"] == "Alice"
    report = serialize_item_detail(db_session, item_candidate)
    assert report["people"] == []
    assert report["faces"][0]["confirmed_person"] is None
    assert "Alicia Old" not in str(report)

    events = change_events(db_session)
    assert len(events) == before_events + 1
    event = events[-1]
    assert event.action_type == "merge_entities"
    assert event.scope == "master_mapping"
    assert event.actor_id == regular_member.id
    assert event.scope_json["scope"] == "master_mapping"
    assert event.scope_json["action"] == "merge_entities"
    assert event.before_json["entities"]
    assert event.after_json["entities"]
    # Source and affected tags/clusters are represented in snapshots.
    assert any(e["id"] == str(alice2.id) for e in event.before_json["entities"])
    assert event.after_json["item_tags"]
    assert event.after_json["clusters"]


def test_merge_speaker_and_group_aliases_are_searchable(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    speaker = create_entity(db_session, regular_member, "speaker", "Pastor Chan").entity
    speaker2 = create_entity(db_session, regular_member, "speaker", "Pr Chan").entity
    group = create_entity(db_session, regular_member, "ministry_group", "Worship Team").entity
    group2 = create_entity(db_session, regular_member, "ministry_group", "Worship").entity

    item = make_item(db_session, name="sermon.jpg")
    add_annotation(db_session, item, fake_analyzer, "preaching on stage")
    add_tag(db_session, item, "speaker", "Pr Chan", entity_id=speaker2.id)
    add_tag(db_session, item, "ministry_group", "Worship", entity_id=group2.id)

    merge_entities(db_session, regular_member, speaker2.id, speaker.id)
    merge_entities(db_session, regular_member, group2.id, group.id)

    assert resolve_entity(db_session, speaker2.id).id == speaker.id
    assert "Pr Chan" in resolve_entity(db_session, speaker.id).aliases
    assert resolve_entity(db_session, group2.id).id == group.id
    assert "Worship" in resolve_entity(db_session, group.id).aliases

    service = SearchService(db_session, fake_analyzer)
    for query, ids in (
        (SearchQuery(speaker_ids=[speaker.id]), {item.id}),
        (SearchQuery(speaker_ids=[speaker2.id]), {item.id}),
        (SearchQuery(ministry_group_ids=[group.id]), {item.id}),
        (SearchQuery(ministry_group_ids=[group2.id]), {item.id}),
        (SearchQuery(q="Pr Chan"), {item.id}),
        (SearchQuery(q="Worship"), {item.id}),
    ):
        assert {h.item.id for h in service.search(query, actor=team_user).items} == ids

    detail = serialize_item_detail(db_session, item)
    assert detail["speakers"] == ["Pastor Chan"]
    assert detail["groups"] == ["Worship Team"]


def test_merge_rejects_invalid_combinations_without_changes(
    db_session: Session, regular_member: User
) -> None:
    a = create_entity(db_session, regular_member, "person", "A").entity
    b = create_entity(db_session, regular_member, "person", "B").entity
    speaker = create_entity(db_session, regular_member, "speaker", "S").entity
    before = len(change_events(db_session))
    cases = [
        (a.id, a.id),  # self merge
        (a.id, speaker.id),  # cross-kind
        (a.id, uuid.uuid4()),  # unknown target
        (uuid.uuid4(), b.id),  # unknown source
    ]
    for source_id, target_id in cases:
        with pytest.raises(EntityError):
            merge_entities(db_session, regular_member, source_id, target_id)
    assert len(change_events(db_session)) == before
    assert db_session.get(MasterEntity, a.id).status == "active"
    assert db_session.get(MasterEntity, b.id).status == "active"

    merge_entities(db_session, regular_member, a.id, b.id)
    # Already merged source and merged target are rejected, including cycles.
    for source_id, target_id in ((a.id, b.id), (b.id, a.id)):
        with pytest.raises(EntityConflictError):
            merge_entities(db_session, regular_member, source_id, target_id)
    assert db_session.get(MasterEntity, b.id).status == "active"


def test_merge_alias_conflict_is_atomic_without_partial_changes(
    db_session: Session, regular_member: User
) -> None:
    a = create_entity(db_session, regular_member, "person", "Alice").entity
    b = create_entity(db_session, regular_member, "person", "Bob").entity
    other = create_entity(db_session, regular_member, "person", "Cara").entity
    db_session.add(EntityAlias(entity_id=other.id, alias="Bob"))
    db_session.flush()
    events_before = len(change_events(db_session))
    with pytest.raises(EntityConflictError):
        merge_entities(db_session, regular_member, b.id, a.id)
    assert len(change_events(db_session)) == events_before
    assert db_session.get(MasterEntity, b.id).status == "active"
    assert db_session.get(MasterEntity, b.id).merged_into_id is None


# ---------------------------------------------------------------------------
# Face clusters: confirm / assign / ignore / split
# ---------------------------------------------------------------------------


def test_confirm_cluster_links_all_faces_and_immediate_search(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
    candidate_cluster: FaceCluster,
) -> None:
    observations = list(
        db_session.scalars(
            select(FaceObservation)
            .join(FaceClusterMember)
            .where(FaceClusterMember.cluster_id == candidate_cluster.id)
        ).all()
    )
    assert len(observations) == 2
    items = {obs.item_id for obs in observations}

    result = confirm_cluster(db_session, regular_member, candidate_cluster.id, new_name="Alice")
    assert result.entity is not None
    assert result.entity.kind == "person"
    assert result.entity.status == "active"
    assert result.entity.name == "Alice"
    assert result.cluster.status == "confirmed"
    assert result.cluster.entity_id == result.entity.id
    assert db_session.get(FaceCluster, candidate_cluster.id).entity_id == result.entity.id

    # All cluster observations remain attached and resolve to the confirmed entity.
    assert set(cluster_observation_ids(db_session, candidate_cluster)) == {
        obs.id for obs in observations
    }
    for obs in observations:
        cluster = cluster_for_observation(db_session, obs)
        assert cluster is not None
        assert cluster.entity_id == result.entity.id
        assert cluster.status == "confirmed"

    service = SearchService(db_session, fake_analyzer)
    hits = service.search(
        SearchQuery(person_ids=[result.entity.id]), actor=team_user
    ).items
    assert {hit.item.id for hit in hits} == items
    assert service.search(
        SearchQuery(person_ids=[uuid.uuid4()]), actor=team_user
    ).items == []
    assert {hit.item.id for hit in service.search(SearchQuery(q="Alice"), actor=team_user).items} == items
    for item_id in items:
        detail = serialize_item_detail(db_session, db_session.get(DriveItem, item_id))
        assert detail["people"] == ["Alice"]
        assert detail["faces"][0]["confirmed_person"] == "Alice"

    assert_single_master_event(db_session, "confirm_cluster")
    event = change_events(db_session)[0]
    assert any(c["id"] == str(candidate_cluster.id) for c in event.after_json["clusters"])
    assert any(e["id"] == str(result.entity.id) for e in event.after_json["entities"])


def test_confirm_cluster_with_existing_entity_and_no_auto_name(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
    candidate_cluster: FaceCluster,
) -> None:
    existing = create_entity(db_session, regular_member, "person", "Bob").entity
    events_before = len(change_events(db_session))

    # No automatic naming: neither new_name nor existing_entity_id is invalid.
    for kwargs in ({}, {"new_name": "   "}):
        with pytest.raises(EntityValidationError):
            confirm_cluster(db_session, regular_member, candidate_cluster.id, **kwargs)
    with pytest.raises(EntityValidationError):
        confirm_cluster(
            db_session,
            regular_member,
            candidate_cluster.id,
            new_name="X",
            existing_entity_id=existing.id,
        )
    assert db_session.get(FaceCluster, candidate_cluster.id).status == "candidate"
    assert db_session.get(FaceCluster, candidate_cluster.id).entity_id is None
    assert len(change_events(db_session)) == events_before

    result = confirm_cluster(
        db_session, regular_member, candidate_cluster.id, existing_entity_id=existing.id
    )
    assert result.entity is not None and result.entity.id == existing.id
    assert result.cluster.status == "confirmed"
    assert result.cluster.entity_id == existing.id
    # No new entity created by assigning/confirming to existing.
    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == 1
    assert len(change_events(db_session)) == events_before + 1
    assert change_events(db_session)[-1].action_type == "confirm_cluster"

    # Confirmed cluster cannot be confirmed again.
    with pytest.raises(EntityConflictError):
        confirm_cluster(
            db_session, regular_member, candidate_cluster.id, new_name="Other"
        )

    # New person name confirmation rejects duplicate names with existing id.
    second = make_cluster(db_session)
    with pytest.raises(EntityConflictError) as exc:
        confirm_cluster(db_session, regular_member, second.id, new_name="bob")
    assert exc.value.existing_id == existing.id


def test_confirm_cluster_existing_entity_validation(
    db_session: Session, regular_member: User
) -> None:
    cluster = make_cluster(db_session)
    speaker = create_entity(db_session, regular_member, "speaker", "Pastor").entity
    merged_target = create_entity(db_session, regular_member, "person", "Alice").entity
    merged_source = create_entity(db_session, regular_member, "person", "Alicia").entity
    merge_entities(db_session, regular_member, merged_source.id, merged_target.id)
    events_before = len(change_events(db_session))

    with pytest.raises(EntityConflictError):
        confirm_cluster(
            db_session, regular_member, cluster.id, existing_entity_id=speaker.id
        )
    with pytest.raises(EntityNotFoundError):
        confirm_cluster(
            db_session,
            regular_member,
            cluster.id,
            existing_entity_id=uuid.uuid4(),
        )
    with pytest.raises(EntityNotFoundError):
        confirm_cluster(db_session, regular_member, uuid.uuid4(), new_name="Ghost")
    assert len(change_events(db_session)) == events_before
    assert db_session.get(FaceCluster, cluster.id).status == "candidate"

    # Merged source id resolves to canonical active target.
    result = confirm_cluster(
        db_session, regular_member, cluster.id, existing_entity_id=merged_source.id
    )
    assert result.entity is not None and result.entity.id == merged_target.id


def test_assign_cluster_to_existing_and_reassign(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
    candidate_cluster: FaceCluster,
) -> None:
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    bob = create_entity(db_session, regular_member, "person", "Bob").entity
    events_before = len(change_events(db_session))

    result = assign_cluster(db_session, regular_member, candidate_cluster.id, alice.id)
    assert result.cluster.status == "confirmed"
    assert result.cluster.entity_id == alice.id
    assert len(change_events(db_session)) == events_before + 1
    assert change_events(db_session)[-1].action_type == "assign_cluster"
    service = SearchService(db_session, fake_analyzer)
    item_ids = {
        db_session.get(FaceObservation, obs_id).item_id
        for obs_id in cluster_observation_ids(db_session, candidate_cluster)
    }
    assert {h.item.id for h in service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items} == item_ids
    assert service.search(SearchQuery(person_ids=[bob.id]), actor=team_user).items == []

    # Assign can correct a mapping to another existing active person.
    reassigned = assign_cluster(db_session, regular_member, candidate_cluster.id, bob.id)
    assert reassigned.cluster.entity_id == bob.id
    assert {h.item.id for h in service.search(SearchQuery(person_ids=[bob.id]), actor=team_user).items} == item_ids
    assert service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items == []

    with pytest.raises(EntityValidationError):
        assign_cluster(db_session, regular_member, candidate_cluster.id, None)  # type: ignore[arg-type]
    speaker = create_entity(db_session, regular_member, "speaker", "Pastor").entity
    with pytest.raises(EntityConflictError):
        assign_cluster(db_session, regular_member, candidate_cluster.id, speaker.id)


def test_ignore_cluster_remains_unnamed_and_unmatched(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
    candidate_cluster: FaceCluster,
) -> None:
    suggested = create_entity(db_session, regular_member, "person", "Suggested Secret").entity
    candidate_cluster.suggested_entity_id = suggested.id
    db_session.flush()
    item_id = db_session.scalar(
        select(FaceObservation.item_id)
        .join(FaceClusterMember)
        .where(FaceClusterMember.cluster_id == candidate_cluster.id)
        .limit(1)
    )
    assert item_id is not None

    events_before = len(change_events(db_session))
    result = ignore_cluster(db_session, regular_member, candidate_cluster.id)
    assert result.cluster.status == "ignored"
    assert result.cluster.entity_id is None
    events = change_events(db_session)
    assert len(events) == events_before + 1
    event = events[-1]
    assert event.scope == "master_mapping"
    assert event.scope_json["scope"] == "master_mapping"
    assert event.scope_json["action"] == "ignore_cluster"
    assert set(event.scope_json) == {"scope", "action", "payload"}
    assert event.before_json["clusters"][0]["status"] == "candidate"
    assert event.after_json["clusters"][0]["status"] == "ignored"

    service = SearchService(db_session, fake_analyzer)
    assert service.search(SearchQuery(person_ids=[suggested.id]), actor=team_user).items == []
    assert service.search(SearchQuery(q="Suggested Secret"), actor=team_user).items == []
    detail = serialize_item_detail(db_session, db_session.get(DriveItem, item_id))
    assert detail["people"] == []
    assert detail["faces"][0]["confirmed_person"] is None
    assert "Suggested Secret" not in str(detail)

    # Ignoring an ignored cluster is idempotent but records one event.
    again = ignore_cluster(db_session, regular_member, candidate_cluster.id)
    assert again.cluster.status == "ignored"
    assert len(change_events(db_session)) == events_before + 2

    # Confirmed cluster is protected from ignore.
    confirmed_cluster = make_cluster(
        db_session, status="confirmed", entity_id=suggested.id
    )
    with pytest.raises(EntityConflictError):
        ignore_cluster(db_session, regular_member, confirmed_cluster.id)


def test_split_cluster_moves_selected_faces_to_new_candidate_and_updates_search(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    item1 = make_item(db_session, name="one.jpg")
    item2 = make_item(db_session, name="two.jpg")
    add_annotation(db_session, item1, fake_analyzer, "first face")
    add_annotation(db_session, item2, fake_analyzer, "second face")
    cluster = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    obs1 = add_face(db_session, item1, cluster)
    obs2 = add_face(db_session, item2, cluster)

    service = SearchService(db_session, fake_analyzer)
    assert {h.item.id for h in service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items} == {item1.id, item2.id}

    result = split_cluster(db_session, regular_member, cluster.id, [obs2.id])
    assert result.new_cluster.id != cluster.id
    assert result.new_cluster.status == "candidate"
    assert result.new_cluster.entity_id is None
    assert result.new_cluster.suggested_entity_id is None
    assert result.cluster.status == "confirmed"
    assert result.cluster.entity_id == alice.id
    assert set(result.moved_observation_ids) == {obs2.id}
    assert cluster_observation_ids(db_session, cluster) == [obs1.id]
    assert cluster_observation_ids(db_session, result.new_cluster) == [obs2.id]
    assert cluster_for_observation(db_session, obs1).id == cluster.id
    assert cluster_for_observation(db_session, obs2).id == result.new_cluster.id
    # Observations themselves are retained intact.
    assert db_session.get(FaceObservation, obs1.id) is not None
    assert db_session.get(FaceObservation, obs2.id) is not None
    assert_item_members_uniqueness(db_session)

    # Immediate search: moved item no longer under Alice and not matched by new candidate.
    hits = service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items
    assert {hit.item.id for hit in hits} == {item1.id}
    assert service.search(SearchQuery(person_ids=[result.new_cluster.id]), actor=team_user).items == []
    detail2 = serialize_item_detail(db_session, item2)
    assert detail2["people"] == []
    assert detail2["faces"][0]["confirmed_person"] is None
    assert detail2["faces"][0]["cluster_status"] == "candidate"
    detail1 = serialize_item_detail(db_session, item1)
    assert detail1["people"] == ["Alice"]

    event = change_events(db_session)[-1]
    assert event.action_type == "split_cluster"
    assert event.scope == "master_mapping"
    assert any(c["id"] == str(result.new_cluster.id) for c in event.after_json["clusters"])
    assert any(
        m["cluster_id"] == str(result.new_cluster.id)
        and m["observation_id"] == str(obs2.id)
        for m in event.after_json["cluster_members"]
    )

    # Invalid split selections are rejected atomically.
    events_before = len(change_events(db_session))
    with pytest.raises(EntityValidationError):
        split_cluster(db_session, regular_member, cluster.id, [])
    with pytest.raises(EntityValidationError):
        split_cluster(db_session, regular_member, cluster.id, [obs2.id])
    with pytest.raises(EntityNotFoundError):
        split_cluster(db_session, regular_member, uuid.uuid4(), [obs1.id])
    assert len(change_events(db_session)) == events_before
    assert cluster_observation_ids(db_session, cluster) == [obs1.id]


def assert_item_members_uniqueness(db: Session) -> None:
    rows = db.execute(
        select(FaceClusterMember.observation_id, func.count())
        .group_by(FaceClusterMember.observation_id)
        .having(func.count() > 1)
    ).all()
    assert rows == []
    # DB unique constraint also rejects duplicate observation membership.
    existing = db.scalar(select(FaceClusterMember.observation_id).limit(1))
    assert existing is not None
    other_cluster = make_cluster(db)
    with pytest.raises(Exception):
        with db.begin_nested():
            db.add(
                FaceClusterMember(
                    cluster_id=other_cluster.id, observation_id=existing
                )
            )
            db.flush()


def test_confirmed_cluster_losing_all_faces_retains_entity_and_counts(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    item = make_item(db_session, name="only.jpg")
    add_annotation(db_session, item, fake_analyzer, "only face")
    cluster = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    obs = add_face(db_session, item, cluster)

    result = split_cluster(db_session, regular_member, cluster.id, [obs.id])
    assert cluster_observation_ids(db_session, cluster) == []
    assert cluster_observation_ids(db_session, result.new_cluster) == [obs.id]
    source = db_session.get(FaceCluster, cluster.id)
    assert source.status == "confirmed"
    assert source.entity_id == alice.id
    assert db_session.get(MasterEntity, alice.id).id == alice.id
    assert db_session.get(FaceObservation, obs.id) is not None

    service = SearchService(db_session, fake_analyzer)
    assert service.search(SearchQuery(person_ids=[alice.id]), actor=team_user).items == []
    assert service.search(SearchQuery(person_ids=[result.new_cluster.id]), actor=team_user).items == []
    detail = serialize_item_detail(db_session, item)
    assert detail["people"] == []
    assert detail["faces"][0]["confirmed_person"] is None

    clusters = list_face_clusters(db_session, regular_member, status=None)
    by_id = {c["id"]: c for c in clusters}
    assert by_id[str(cluster.id)]["face_count"] == 0
    assert by_id[str(cluster.id)]["item_count"] == 0
    assert by_id[str(result.new_cluster.id)]["face_count"] == 1
    assert by_id[str(result.new_cluster.id)]["item_count"] == 1


def test_list_face_clusters_safe_filters_and_permission(
    db_session: Session,
    regular_member: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    secret = create_entity(db_session, regular_member, "person", "Secret Suggested").entity
    item = make_item(db_session, name="a.jpg")
    add_annotation(db_session, item, fake_analyzer, "a face")
    candidate = make_cluster(db_session, suggested_entity_id=secret.id)
    obs = add_face(db_session, item, candidate)
    confirmed = make_cluster(db_session, status="confirmed")
    confirmed.entity_id = secret.id
    db_session.flush()
    item2 = make_item(db_session, name="b.jpg")
    add_face(db_session, item2, confirmed)

    candidates = list_face_clusters(db_session, regular_member)
    assert [c["id"] for c in candidates] == [str(candidate.id)]
    entry = candidates[0]
    assert entry["status"] == "candidate"
    assert entry["face_count"] == 1
    assert entry["item_count"] == 1
    assert entry["entity_id"] is None
    assert entry["entity_name"] is None
    assert entry["observations"][0]["id"] == str(obs.id)
    assert entry["observations"][0]["item_id"] == str(item.id)
    serialized = str(candidates)
    assert "Secret Suggested" not in serialized
    assert "suggested_entity_id" not in serialized
    assert str(secret.id) not in serialized
    assert "embedding" not in serialized

    ignored = make_cluster(db_session, status="ignored")
    assert [c["id"] for c in list_face_clusters(db_session, regular_member, status="ignored")] == [str(ignored.id)]
    confirmed_list = list_face_clusters(db_session, regular_member, status="confirmed")
    assert [c["id"] for c in confirmed_list] == [str(confirmed.id)]
    assert confirmed_list[0]["entity_name"] == "Secret Suggested"
    assert confirmed_list[0]["entity_id"] == str(secret.id)
    with pytest.raises(EntityValidationError):
        list_face_clusters(db_session, regular_member, status="bogus")

    disabled = make_user(db_session, "team_member", status="disabled")
    viewer = User(email="viewer@example.org", role="viewer", status="active")
    for actor in (disabled, viewer):
        with pytest.raises(Exception) as exc:
            list_face_clusters(db_session, actor)
        assert getattr(exc.value, "status_code", None) == 403


# ---------------------------------------------------------------------------
# Permissions, links, history and API
# ---------------------------------------------------------------------------


def test_permission_matrix_service_and_links_untouched(
    db_session: Session,
    regular_member: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="linked.jpg")
    add_annotation(db_session, item, fake_analyzer, "a face")
    link = make_link(db_session, regular_member, [item])
    before_links = link_snapshot(db_session)
    cluster = make_cluster(db_session)
    add_face(db_session, item, cluster)

    # Approved regular member allowed for every entity/cluster mutation.
    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    bob = create_entity(db_session, regular_member, "person", "Bob").entity
    rename_entity(db_session, regular_member, bob.id, "Bobby")
    assign_cluster(db_session, regular_member, cluster.id, alice.id)
    second = make_cluster(db_session)
    confirm_cluster(db_session, regular_member, second.id, new_name="Carol")
    ignore_cluster(db_session, regular_member, make_cluster(db_session).id)
    split_cluster(db_session, regular_member, cluster.id, [db_session.scalar(
        select(FaceClusterMember.observation_id).where(
            FaceClusterMember.cluster_id == cluster.id
        )
    )])
    merge_entities(db_session, regular_member, bob.id, alice.id)

    assert link_snapshot(db_session) == before_links
    assert link.id is not None

    disabled = make_user(db_session, "team_member", status="disabled")
    viewer = User(email="viewer@example.org", role="viewer", status="active")
    check_cluster = make_cluster(db_session)
    before_events = len(change_events(db_session))
    for actor in (disabled, viewer):
        calls = [
            lambda a=actor: create_entity(db_session, a, "person", "Denied"),
            lambda a=actor: rename_entity(db_session, a, alice.id, "Denied"),
            lambda a=actor: merge_entities(db_session, a, bob.id, alice.id),
            lambda a=actor: confirm_cluster(db_session, a, check_cluster.id, new_name="Denied"),
            lambda a=actor: assign_cluster(db_session, a, check_cluster.id, alice.id),
            lambda a=actor: ignore_cluster(db_session, a, check_cluster.id),
            lambda a=actor: split_cluster(db_session, a, check_cluster.id, [uuid.uuid4()]),
        ]
        for call in calls:
            with pytest.raises(Exception) as exc:
                call()
            assert getattr(exc.value, "status_code", None) == 403
    assert len(change_events(db_session)) == before_events
    assert db_session.get(FaceCluster, check_cluster.id).status == "candidate"
    assert link_snapshot(db_session) == before_links


def test_every_successful_mutation_records_exactly_one_standard_event(
    db_session: Session,
    regular_member: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session)
    add_annotation(db_session, item, fake_analyzer, "face")
    cluster = make_cluster(db_session)
    obs1 = add_face(db_session, item, cluster)
    obs2 = add_face(db_session, make_item(db_session), cluster)

    create_entity(db_session, regular_member, "person", "One")
    created = create_entity(db_session, regular_member, "person", "Two")
    rename_entity(db_session, regular_member, created.entity.id, "Uno")
    other = create_entity(db_session, regular_member, "person", "Three")
    merge_entities(db_session, regular_member, other.entity.id, created.entity.id)
    confirmed = confirm_cluster(
        db_session, regular_member, cluster.id, existing_entity_id=created.entity.id
    )
    assign_cluster(db_session, regular_member, cluster.id, created.entity.id)
    ignore_cluster(db_session, regular_member, make_cluster(db_session).id)
    split_cluster(db_session, regular_member, cluster.id, [obs1.id])

    events = change_events(db_session)
    actions = [e.action_type for e in events]
    assert actions == [
        "create_entity",
        "create_entity",
        "rename_entity",
        "create_entity",
        "merge_entities",
        "confirm_cluster",
        "assign_cluster",
        "ignore_cluster",
        "split_cluster",
    ]
    assert all(e.scope == "master_mapping" for e in events)
    assert all(e.actor_id == regular_member.id for e in events)
    for event in events:
        assert set(event.scope_json) == {"scope", "action", "payload"}
        assert event.scope_json["scope"] == "master_mapping"
        assert event.scope_json["action"] == event.action_type
        assert event.before_json is not None and event.after_json is not None
        for key in ("entities", "aliases", "clusters", "cluster_members", "item_tags"):
            assert key in event.before_json
            assert key in event.after_json
    split_event = events[-1]
    assert any(
        m["cluster_id"] == str(confirmed.cluster.id)
        for m in split_event.before_json["cluster_members"]
    )
    assert any(
        m["observation_id"] == str(obs1.id)
        for m in split_event.after_json["cluster_members"]
    )
    assert obs2.id is not None


def test_search_never_matches_or_leaks_unconfirmed_candidates(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    suggested = create_entity(db_session, regular_member, "person", "Hidden Candidate").entity
    item = make_item(db_session, name="candidate.jpg")
    add_annotation(db_session, item, fake_analyzer, "a person at church")
    cluster = make_cluster(db_session, suggested_entity_id=suggested.id)
    add_face(db_session, item, cluster)

    service = SearchService(db_session, fake_analyzer)
    for query in (
        SearchQuery(person_ids=[suggested.id]),
        SearchQuery(speaker_ids=[suggested.id]),
        SearchQuery(ministry_group_ids=[suggested.id]),
        SearchQuery(q="Hidden Candidate"),
    ):
        assert service.search(query, actor=team_user).items == []
    # Candidate-only item is only reachable via annotation/empty query, unnamed.
    page = service.search(SearchQuery(), actor=team_user)
    assert [hit.item.id for hit in page.items] == [item.id]
    q_page = service.search(SearchQuery(q="a person at church"), actor=team_user)
    assert [hit.item.id for hit in q_page.items] == [item.id]
    detail = serialize_item_detail(db_session, item)
    assert detail["people"] == []
    assert "Hidden Candidate" not in str(detail)
    assert str(suggested.id) not in str(detail)


def test_entities_api_full_flow_and_safe_responses(
    client: TestClient,
    login_as: Any,
    db_session: Session,
    fake_analyzer: FakeAnalyzer,
    api_analyzer: FakeAnalyzer,
) -> None:
    session = login_as("regular_member")
    item = make_item(db_session, name="face.jpg")
    add_annotation(db_session, item, fake_analyzer, "a smiling face")
    cluster = make_cluster(db_session)
    obs = add_face(db_session, item, cluster)

    # Create entities (regular member allowed), extra fields rejected.
    create = client.post(
        "/api/entities",
        json={"kind": "person", "name": "  Alice  "},
        headers=session.csrf_headers,
    )
    assert create.status_code == 201, create.text
    created = create.json()
    alice_id = created["entity"]["id"]
    assert created["entity"]["name"] == "Alice"
    assert created["entity"]["kind"] == "person"
    assert created["entity"]["aliases"] == []
    assert created["change_event_id"]

    dup = client.post(
        "/api/entities",
        json={"kind": "person", "name": "ALICE"},
        headers=session.csrf_headers,
    )
    assert dup.status_code == 409
    assert dup.json()["detail"]["code"] == "entity_conflict"
    assert dup.json()["detail"]["existing_id"] == alice_id

    extra = client.post(
        "/api/entities",
        json={"kind": "person", "name": "X", "actor_id": str(session.user.id)},
        headers=session.csrf_headers,
    )
    assert extra.status_code == 422
    invalid_kind = client.post(
        "/api/entities",
        json={"kind": "event", "name": "Sunday"},
        headers=session.csrf_headers,
    )
    assert invalid_kind.status_code == 422
    blank = client.post(
        "/api/entities",
        json={"kind": "person", "name": "   "},
        headers=session.csrf_headers,
    )
    assert blank.status_code == 422
    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == 1

    # List/filter entities requires edit library and returns aliases.
    listed = client.get("/api/entities", params={"kind": "person"})
    assert listed.status_code == 200, listed.text
    assert [e["id"] for e in listed.json()["entities"]] == [alice_id]
    assert client.get("/api/entities", params={"kind": "speaker"}).json()["entities"] == []

    # Rename endpoint.
    rename = client.post(
        f"/api/entities/{alice_id}/rename",
        json={"name": "Alicia"},
        headers=session.csrf_headers,
    )
    assert rename.status_code == 200, rename.text
    assert rename.json()["entity"]["name"] == "Alicia"
    assert "Alice" in rename.json()["entity"]["aliases"]
    assert rename.json()["change_event_id"]
    assert client.post(
        f"/api/entities/{alice_id}/rename",
        json={"name": "Bob"},
        headers=session.csrf_headers,
    ).json()["entity"]["name"] == "Bob"
    assert client.post(
        f"/api/entities/{alice_id}/rename",
        json={"name": "Bob", "extra": 1},
        headers=session.csrf_headers,
    ).status_code == 422

    # Create second entity and merge endpoints.
    create2 = client.post(
        "/api/entities",
        json={"kind": "person", "name": "Bobby"},
        headers=session.csrf_headers,
    )
    bob_id = create2.json()["entity"]["id"]
    merge = client.post(
        "/api/entities/merge",
        json={"source_id": bob_id, "target_id": alice_id},
        headers=session.csrf_headers,
    )
    assert merge.status_code == 200, merge.text
    assert merge.json()["entity"]["id"] == alice_id
    assert merge.json()["entity"]["aliases"]
    assert merge.json()["change_event_id"]
    assert client.post(
        "/api/entities/merge",
        json={"source_id": bob_id, "target_id": alice_id, "extra": True},
        headers=session.csrf_headers,
    ).status_code == 422
    assert client.post(
        "/api/entities/merge",
        json={"source_id": bob_id, "target_id": alice_id},
        headers=session.csrf_headers,
    ).status_code == 409

    # Cluster listing is safe and does not leak unconfirmed candidate names.
    clusters = client.get("/api/people/clusters")
    assert clusters.status_code == 200, clusters.text
    body = clusters.json()
    assert len(body["clusters"]) == 1
    entry = body["clusters"][0]
    assert entry["id"] == str(cluster.id)
    assert entry["face_count"] == 1
    assert entry["item_count"] == 1
    assert entry["entity_name"] is None
    assert entry["observations"][0]["id"] == str(obs.id)
    assert "embedding" not in clusters.text
    assert "suggested_entity_id" not in clusters.text

    # Confirm endpoint with new name -> immediate API search.
    confirm = client.post(
        f"/api/people/clusters/{cluster.id}/confirm",
        json={"new_name": "Carol"},
        headers=session.csrf_headers,
    )
    assert confirm.status_code == 200, confirm.text
    confirmed_body = confirm.json()
    carol_id = confirmed_body["entity"]["id"]
    assert confirmed_body["cluster"]["status"] == "confirmed"
    assert confirmed_body["cluster"]["entity_id"] == carol_id
    assert confirmed_body["cluster"]["entity_name"] == "Carol"
    assert confirmed_body["change_event_id"]

    search = client.post(
        "/api/search",
        json={"person_ids": [carol_id]},
        headers=session.csrf_headers,
    )
    assert search.status_code == 200, search.text
    assert [i["id"] for i in search.json()["items"]] == [str(item.id)]
    assert search.json()["items"][0]["people"] == ["Carol"]
    assert client.get(f"/api/items/{item.id}").json()["people"] == ["Carol"]
    # Alias/old name free-text search works via API for tagged entity.
    tag_response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(item.id)],
            "add": [{"kind": "person", "entity_id": alice_id}],
            "remove": [],
        },
        headers=session.csrf_headers,
    )
    assert tag_response.status_code == 200, tag_response.text
    assert [i["id"] for i in client.post(
        "/api/search", json={"q": "Bobby"}, headers=session.csrf_headers
    ).json()["items"]] == [str(item.id)]

    # Split endpoint: move all faces to candidate, immediately unnamed/unmatched.
    split = client.post(
        f"/api/people/clusters/{cluster.id}/split",
        json={"observation_ids": [str(obs.id)]},
        headers=session.csrf_headers,
    )
    assert split.status_code == 200, split.text
    split_body = split.json()
    new_cluster_id = split_body["new_cluster"]["id"]
    assert split_body["cluster"]["face_count"] == 0
    assert split_body["new_cluster"]["status"] == "candidate"
    assert split_body["change_event_id"]
    assert client.post(
        "/api/search",
        json={"person_ids": [carol_id]},
        headers=session.csrf_headers,
    ).json()["items"] == []
    split_detail = client.get(f"/api/items/{item.id}").json()
    assert split_detail["people"] == ["Bob"]
    assert split_detail["faces"][0]["confirmed_person"] is None

    # Assign and ignore endpoints.
    assign = client.post(
        f"/api/people/clusters/{new_cluster_id}/assign",
        json={"existing_entity_id": carol_id},
        headers=session.csrf_headers,
    )
    assert assign.status_code == 200, assign.text
    assert assign.json()["cluster"]["status"] == "confirmed"
    assert [i["id"] for i in client.post(
        "/api/search", json={"person_ids": [carol_id]}, headers=session.csrf_headers
    ).json()["items"]] == [str(item.id)]
    ignore_target = make_cluster(db_session)
    ignore = client.post(
        f"/api/people/clusters/{ignore_target.id}/ignore",
        json={},
        headers=session.csrf_headers,
    )
    assert ignore.status_code == 200, ignore.text
    assert ignore.json()["cluster"]["status"] == "ignored"
    assert client.post(
        f"/api/people/clusters/{ignore_target.id}/ignore",
        json={"extra": 1},
        headers=session.csrf_headers,
    ).status_code == 422
    assert client.post(
        f"/api/people/clusters/{uuid.uuid4()}/ignore",
        json={},
        headers=session.csrf_headers,
    ).status_code == 404
    assert client.post(
        f"/api/people/clusters/{ignore_target.id}/split",
        json={"observation_ids": []},
        headers=session.csrf_headers,
    ).status_code == 422
    assert client.post(
        f"/api/people/clusters/{ignore_target.id}/split",
        json={"observation_ids": [str(uuid.uuid4())]},
        headers=session.csrf_headers,
    ).status_code == 422
    assert client.post(
        f"/api/people/clusters/{ignore_target.id}/confirm",
        json={"new_name": "X", "extra": 1},
        headers=session.csrf_headers,
    ).status_code == 422
    assert client.post(
        f"/api/people/clusters/{ignore_target.id}/assign",
        json={"existing_entity_id": str(uuid.uuid4())},
        headers=session.csrf_headers,
    ).status_code == 404

    # Every successful entity/cluster API mutation recorded a master_mapping
    # event; only the explicit tag call recorded a tags-scope event.
    events = change_events(db_session)
    assert all(e.scope in {"master_mapping", "tags"} for e in events)
    master_events = [e for e in events if e.scope == "master_mapping"]
    assert len(master_events) == 9
    assert all(
        e.scope_json["scope"] == "master_mapping"
        and e.scope_json["action"] == e.action_type
        for e in master_events
    )
    # Link and audience tables were never touched (there were no links).
    assert link_snapshot(db_session) == {"links": [], "items": []}


def test_entities_api_permissions_csrf_auth_and_links_untouched(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    item = make_item(db_session)
    link = make_link(db_session, make_user(db_session), [item])
    before_links = link_snapshot(db_session)
    cluster = make_cluster(db_session)
    mutation = f"/api/people/clusters/{cluster.id}/ignore"

    assert client.post(
        "/api/entities", json={"kind": "person", "name": "Anon"}
    ).status_code == 401
    assert client.post(mutation, json={}).status_code == 401
    assert client.get("/api/entities").status_code == 401
    assert client.get("/api/people/clusters").status_code == 401

    session = login_as("regular_member")
    # Missing/bad CSRF on unsafe methods.
    assert client.post(
        "/api/entities", json={"kind": "person", "name": "NoCsrf"}
    ).status_code == 403
    assert client.post(
        mutation, json={}, headers={"X-CSRF-Token": "evil"}
    ).status_code == 403
    # GET requires edit_library too, regular member allowed.
    assert client.get("/api/entities").status_code == 200
    assert client.get("/api/people/clusters").status_code == 200

    # Disabled user denied with CSRF valid.
    disabled = login_as("team_member", email="disabled@example.org", status="disabled")
    denied = client.post(
        "/api/entities",
        json={"kind": "person", "name": "Disabled"},
        headers=disabled.csrf_headers,
    )
    assert denied.status_code == 403
    assert change_events(db_session) == []
    assert link_snapshot(db_session) == before_links
    assert link.id is not None


def test_auto_candidate_clustering_respects_quality_gates_and_workflow(
    db_session: Session, settings: Settings
) -> None:
    from app.services.face_clustering import (
        assign_candidate_clusters,
        reap_empty_candidate_clusters,
    )

    actor = make_user(db_session, "regular_member")
    item = make_item(db_session, name="group.jpg")
    vec_a = [1.0] + [0.0] * (FACE_EMBEDDING_DIM - 1)
    near_weight = 0.9
    vec_near = [near_weight, (1.0 - near_weight**2) ** 0.5] + [0.0] * (
        FACE_EMBEDDING_DIM - 2
    )
    vec_b = [0.0, 1.0] + [0.0] * (FACE_EMBEDDING_DIM - 2)

    def observation(
        *,
        embedding: list[float],
        score: float = 0.95,
        bbox: dict[str, float] | None = None,
    ) -> FaceObservation:
        row = FaceObservation(
            item_id=item.id,
            bbox_json=bbox or {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
            det_score=score,
            embedding=embedding,
            model="fake-face-v1",
        )
        db_session.add(row)
        db_session.flush()
        return row

    alice = make_entity(db_session, name="Alice")
    confirmed = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    confirmed_obs = observation(embedding=vec_a)
    db_session.add(
        FaceClusterMember(cluster_id=confirmed.id, observation_id=confirmed_obs.id)
    )
    ignored = make_cluster(db_session, status="ignored")
    ignored_obs = observation(embedding=vec_a)
    db_session.add(
        FaceClusterMember(cluster_id=ignored.id, observation_id=ignored_obs.id)
    )
    db_session.flush()

    shared_a = observation(embedding=vec_a)
    shared_near = observation(embedding=vec_near)
    distinct_b = observation(embedding=vec_b)
    low_score = observation(embedding=vec_a, score=0.2)
    tiny = observation(
        embedding=vec_a,
        bbox={"x": 0.1, "y": 0.2, "w": 0.01, "h": 0.01},
    )

    summary = assign_candidate_clusters(
        db_session,
        [shared_a, shared_near, distinct_b, low_score, tiny],
        settings=settings,
    )
    assert summary.clusters_created == 2
    assert summary.memberships_created == 3
    assert summary.observations_skipped_quality == 2
    assert change_events(db_session) == []

    candidate_clusters = list(
        db_session.scalars(
            select(FaceCluster).where(FaceCluster.status == "candidate")
        ).all()
    )
    assert len(candidate_clusters) == 2
    assert all(c.entity_id is None for c in candidate_clusters)
    assert all(c.suggested_entity_id is None for c in candidate_clusters)
    assert all(c.created_by_id is None for c in candidate_clusters)
    by_cluster: dict[uuid.UUID, set[uuid.UUID]] = {}
    for member in db_session.scalars(select(FaceClusterMember)).all():
        by_cluster.setdefault(member.cluster_id, set()).add(member.observation_id)
    assert shared_a.id in by_cluster[candidate_clusters[0].id] | by_cluster[
        candidate_clusters[1].id
    ]
    shared_cluster = next(
        c.id for c in candidate_clusters if shared_a.id in by_cluster.get(c.id, set())
    )
    assert shared_near.id in by_cluster[shared_cluster]
    distinct_cluster = next(
        c.id for c in candidate_clusters if distinct_b.id in by_cluster.get(c.id, set())
    )
    assert distinct_cluster != shared_cluster
    assert low_score.id not in {
        member.observation_id
        for member in db_session.scalars(select(FaceClusterMember)).all()
    }
    assert tiny.id not in {
        member.observation_id
        for member in db_session.scalars(select(FaceClusterMember)).all()
    }
    # Existing confirmed/ignored clusters are never extended automatically.
    assert by_cluster[confirmed.id] == {confirmed_obs.id}
    assert by_cluster[ignored.id] == {ignored_obs.id}
    assert low_score.id is not None and tiny.id is not None

    # People review lists unnamed candidates; approval workflow still works.
    listed = list_face_clusters(db_session, actor)
    assert {entry["id"] for entry in listed} == {str(c.id) for c in candidate_clusters}
    assert all(entry["status"] == "candidate" for entry in listed)
    assert all(entry["entity_id"] is None and entry["entity_name"] is None for entry in listed)
    confirmed_result = confirm_cluster(
        db_session, actor, shared_cluster, new_name="Bob"
    )
    assert confirmed_result.cluster.status == "confirmed"
    assert confirmed_result.entity.name == "Bob"
    assert len(change_events(db_session)) == 1

    # Reaping only removes empty candidate clusters, not confirmed/ignored ones.
    empty_candidate = make_cluster(db_session)
    assert reap_empty_candidate_clusters(db_session) == 1
    assert db_session.get(FaceCluster, empty_candidate.id) is None
    assert db_session.get(FaceCluster, confirmed.id) is not None
    assert db_session.get(FaceCluster, ignored.id) is not None


def _cluster_concurrency_fixture(db_session: Session) -> dict[str, Any]:
    item_a = make_item(db_session, name="concurrent-a.jpg")
    item_b = make_item(db_session, name="concurrent-b.jpg")
    item_other = make_item(db_session, name="concurrent-other.jpg")
    vec = [1.0] + [0.0] * (FACE_EMBEDDING_DIM - 1)

    def obs(item: DriveItem) -> FaceObservation:
        row = FaceObservation(
            item_id=item.id,
            bbox_json={"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
            det_score=0.95,
            embedding=vec,
            model="fake-face-v1",
        )
        db_session.add(row)
        db_session.flush()
        return row

    candidate = make_cluster(db_session)
    obs_b = obs(item_b)
    db_session.add(
        FaceClusterMember(cluster_id=candidate.id, observation_id=obs_b.id)
    )
    alice = make_entity(db_session, name="Concurrent Alice")
    confirmed = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    obs_confirmed = obs(item_other)
    db_session.add(
        FaceClusterMember(
            cluster_id=confirmed.id, observation_id=obs_confirmed.id
        )
    )
    ignored = make_cluster(db_session, status="ignored")
    obs_ignored = obs(item_other)
    db_session.add(
        FaceClusterMember(cluster_id=ignored.id, observation_id=obs_ignored.id)
    )
    obs_a = obs(item_a)
    db_session.commit()
    return {
        "item_b_id": item_b.id,
        "obs_a_id": obs_a.id,
        "obs_b_id": obs_b.id,
        "candidate_id": candidate.id,
        "confirmed_id": confirmed.id,
        "confirmed_obs_id": obs_confirmed.id,
        "ignored_id": ignored.id,
        "ignored_obs_id": obs_ignored.id,
    }


def _assert_cluster_concurrency_invariants(
    db_session: Session, data: dict[str, Any]
) -> None:
    db_session.expire_all()
    obs_a_memberships = list(
        db_session.scalars(
            select(FaceClusterMember).where(
                FaceClusterMember.observation_id == data["obs_a_id"]
            )
        ).all()
    )
    assert len(obs_a_memberships) == 1
    member_cluster = db_session.get(
        FaceCluster, obs_a_memberships[0].cluster_id
    )
    assert member_cluster is not None
    assert member_cluster.status == "candidate"
    assert member_cluster.entity_id is None
    assert member_cluster.suggested_entity_id is None

    # No empty candidate clusters survive (reaper leaves confirmed/ignored only).
    for candidate in db_session.scalars(
        select(FaceCluster).where(FaceCluster.status == "candidate")
    ).all():
        assert (
            db_session.scalar(
                select(func.count())
                .select_from(FaceClusterMember)
                .where(FaceClusterMember.cluster_id == candidate.id)
            )
            > 0
        )

    confirmed = db_session.get(FaceCluster, data["confirmed_id"])
    assert confirmed is not None and confirmed.status == "confirmed"
    assert {
        row.observation_id
        for row in db_session.scalars(
            select(FaceClusterMember).where(
                FaceClusterMember.cluster_id == data["confirmed_id"]
            )
        ).all()
    } == {data["confirmed_obs_id"]}
    ignored = db_session.get(FaceCluster, data["ignored_id"])
    assert ignored is not None and ignored.status == "ignored"
    assert {
        row.observation_id
        for row in db_session.scalars(
            select(FaceClusterMember).where(
                FaceClusterMember.cluster_id == data["ignored_id"]
            )
        ).all()
    } == {data["ignored_obs_id"]}
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0


def test_concurrent_sync_reap_and_item_clustering_no_cascade_loss(
    db_session: Session, engine, settings: Settings
) -> None:
    from app.drive.sync import SyncService
    from app.services.face_clustering import assign_candidate_clusters

    data = _cluster_concurrency_fixture(db_session)
    b_deleted = threading.Event()
    release_b = threading.Event()
    a_done = threading.Event()
    errors: list[BaseException] = []

    def run_sync_purge() -> None:
        session = Session(engine, expire_on_commit=False)
        listener = None
        try:

            def before_flush(
                target_session: Session, flush_context: Any, instances: Any
            ) -> None:
                if b_deleted.is_set():
                    return
                if any(
                    isinstance(obj, FaceCluster)
                    and obj.id == data["candidate_id"]
                    for obj in target_session.deleted
                ):
                    b_deleted.set()
                    release_b.wait(timeout=10)

            event.listen(session, "before_flush", before_flush)
            listener = before_flush
            item_b = session.get(DriveItem, data["item_b_id"])
            service = SyncService(
                session, SimpleNamespace(), SimpleNamespace()  # type: ignore[arg-type]
            )
            service._purge_derived(item_b)  # type: ignore[arg-type]
            session.commit()
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)
            session.rollback()
        finally:
            if listener is not None:
                event.remove(session, "before_flush", listener)
            session.close()

    def run_cluster() -> None:
        try:
            assert b_deleted.wait(timeout=10)
            session = Session(engine, expire_on_commit=False)
            try:
                obs = session.get(FaceObservation, data["obs_a_id"])
                assign_candidate_clusters(session, [obs], settings=settings)
                session.commit()
            finally:
                session.close()
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)
        finally:
            a_done.set()

    thread_b = threading.Thread(target=run_sync_purge, name="sync-purge-thread")
    thread_a = threading.Thread(target=run_cluster, name="cluster-join-thread")
    thread_b.start()
    assert b_deleted.wait(timeout=10)
    thread_a.start()
    # Pre-fix clustering finishes while the reaper is paused; post-fix it waits
    # on the shared candidate-cluster transaction lock until the purge commits.
    a_done.wait(timeout=1.0)
    release_b.set()
    thread_b.join(timeout=10)
    thread_a.join(timeout=10)
    assert not thread_b.is_alive()
    assert not thread_a.is_alive()
    assert errors == []
    _assert_cluster_concurrency_invariants(db_session, data)


def test_concurrent_purge_does_not_remove_just_populated_candidate(
    db_session: Session, engine, settings: Settings
) -> None:
    from app.drive.sync import SyncService
    from app.services.face_clustering import assign_candidate_clusters

    data = _cluster_concurrency_fixture(db_session)
    a_inserting = threading.Event()
    release_a = threading.Event()
    b_done = threading.Event()
    errors: list[BaseException] = []

    def run_cluster() -> None:
        session = Session(engine, expire_on_commit=False)
        listener = None
        try:

            def before_flush(
                target_session: Session, flush_context: Any, instances: Any
            ) -> None:
                if a_inserting.is_set():
                    return
                if any(
                    isinstance(obj, FaceClusterMember)
                    for obj in target_session.new
                ):
                    a_inserting.set()
                    release_a.wait(timeout=10)

            event.listen(session, "before_flush", before_flush)
            listener = before_flush
            obs = session.get(FaceObservation, data["obs_a_id"])
            assign_candidate_clusters(session, [obs], settings=settings)
            session.commit()
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)
            session.rollback()
        finally:
            if listener is not None:
                event.remove(session, "before_flush", listener)
            session.close()

    def run_sync_purge() -> None:
        try:
            assert a_inserting.wait(timeout=10)
            session = Session(engine, expire_on_commit=False)
            try:
                item_b = session.get(DriveItem, data["item_b_id"])
                service = SyncService(
                    session,
                    SimpleNamespace(),
                    SimpleNamespace(),  # type: ignore[arg-type]
                )
                service._purge_derived(item_b)  # type: ignore[arg-type]
                session.commit()
            finally:
                session.close()
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)
        finally:
            b_done.set()

    thread_a = threading.Thread(target=run_cluster, name="cluster-insert-thread")
    thread_b = threading.Thread(target=run_sync_purge, name="sync-reap-thread")
    thread_a.start()
    assert a_inserting.wait(timeout=10)
    thread_b.start()
    # Pre-fix the reaper sees the candidate as empty (uncommitted new membership
    # is invisible) and deletes it; post-fix it waits for the cluster commit and
    # re-checks memberships under the shared lock.
    b_done.wait(timeout=1.0)
    release_a.set()
    thread_a.join(timeout=10)
    thread_b.join(timeout=10)
    assert not thread_a.is_alive()
    assert not thread_b.is_alive()
    assert errors == []

    db_session.expire_all()
    candidate = db_session.get(FaceCluster, data["candidate_id"])
    assert candidate is not None and candidate.status == "candidate"
    assert db_session.get(FaceObservation, data["obs_b_id"]) is None
    memberships = list(
        db_session.scalars(
            select(FaceClusterMember).where(
                FaceClusterMember.observation_id == data["obs_a_id"]
            )
        ).all()
    )
    assert len(memberships) == 1
    assert memberships[0].cluster_id == data["candidate_id"]
    assert (
        db_session.scalar(
            select(func.count())
            .select_from(FaceClusterMember)
            .where(FaceClusterMember.observation_id == data["obs_b_id"])
        )
        == 0
    )
    _assert_cluster_concurrency_invariants(db_session, data)


def test_rename_updates_stored_entity_tag_labels_facets_and_cluster_bbox_list(
    db_session: Session,
    regular_member: User,
) -> None:
    from app.services.entities import cluster_payload
    from app.services.tags import TagService

    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    item = make_item(db_session, name="tagged.jpg")
    tag = add_tag(db_session, item, "person", "Alice", entity_id=alice.id)
    cluster = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    regular_face = add_face(db_session, item, cluster)
    legacy_face = FaceObservation(
        item_id=item.id,
        bbox_json={"legacy": "malformed"},
        det_score=0.5,
        embedding=deterministic_vector(b"legacy-face", FACE_EMBEDDING_DIM),
        model="fake-face-v1",
    )
    db_session.add(legacy_face)
    db_session.flush()
    db_session.add(
        FaceClusterMember(cluster_id=cluster.id, observation_id=legacy_face.id)
    )
    db_session.flush()

    payload = cluster_payload(db_session, cluster)
    by_id = {entry["id"]: entry for entry in payload["observations"]}
    assert by_id[str(regular_face.id)]["bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert by_id[str(legacy_face.id)]["bbox"] is None

    rename_entity(db_session, regular_member, alice.id, "Alicia")
    db_session.refresh(tag)
    assert tag.label == "Alicia"
    assert serialize_item_detail(db_session, item)["people"] == ["Alicia"]
    facets = TagService(db_session).list_tags(kind="person")
    assert [(facet.label, facet.item_count) for facet in facets] == [("Alicia", 1)]
    assert "Alice" not in {facet.label for facet in facets}


def test_rename_duplicate_canonical_entity_tag_collapses_without_conflict(
    db_session: Session,
    regular_member: User,
) -> None:
    from app.services.tags import TagService

    alice = create_entity(db_session, regular_member, "person", "Alice").entity
    item = make_item(db_session, name="dupe.jpg")
    old_tag = add_tag(db_session, item, "person", "Alice", entity_id=alice.id)
    existing_new = add_tag(
        db_session, item, "person", "Renamed", entity_id=alice.id
    )

    result = rename_entity(db_session, regular_member, alice.id, "Renamed")
    db_session.flush()
    person_tags = [
        tag
        for tag in db_session.scalars(select(ItemTag).where(ItemTag.item_id == item.id)).all()
        if tag.kind == "person"
    ]
    assert len(person_tags) == 1
    assert person_tags[0].label == "Renamed"
    assert person_tags[0].entity_id == alice.id
    assert {person_tags[0].id} == {existing_new.id}
    assert old_tag.id not in {tag.id for tag in person_tags}
    assert len(result.event.before_json["item_tags"]) == 2
    assert len(result.event.after_json["item_tags"]) == 1
    facets = TagService(db_session).list_tags(kind="person")
    assert [(facet.label, facet.item_count) for facet in facets] == [("Renamed", 1)]
