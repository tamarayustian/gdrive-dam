"""Single-change history and action-level undo tests (Task 9)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    AppSetting,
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
    Job,
    MasterEntity,
    User,
    utcnow,
)
from app.services.entities import (
    assign_cluster,
    confirm_cluster,
    create_entity,
    ignore_cluster,
    list_entities,
    merge_entities,
    rename_entity,
    resolve_entity,
    split_cluster,
)
from app.services.history import (
    ChangeNotFoundError,
    HistoryPermissionError,
    HistoryValidationError,
    UndoConflict,
    list_history,
    record_change,
    undo_change,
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
    approved: bool = True,
) -> User:
    user = User(
        email=email or f"{role}-{uuid.uuid4().hex[:8]}@example.org",
        display_name=role.replace("_", " ").title(),
        role=role,
        status=status,
        approved_at=datetime.now(timezone.utc) if approved else None,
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
        db.add(
            FaceClusterMember(cluster_id=cluster.id, observation_id=observation.id)
        )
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


def make_link(
    db: Session, actor: User, items: list[DriveItem], title: str = "Sunday"
) -> AudienceLink:
    link = AudienceLink(
        public_token=f"token-{uuid.uuid4().hex}",
        title=title,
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
                link.last_change_note,
                link.updated_by_id,
            )
            for link in links
        ],
        "items": [
            (str(row.link_id), str(row.item_id), str(row.added_by_id))
            for row in rows
        ],
    }


def change_events(db: Session) -> list[ChangeEvent]:
    return list(
        db.scalars(
            select(ChangeEvent).order_by(
                ChangeEvent.created_at.asc(), ChangeEvent.id.asc()
            )
        ).all()
    )


def tags_for_item(db: Session, item: DriveItem) -> list[ItemTag]:
    return list(
        db.scalars(
            select(ItemTag)
            .where(ItemTag.item_id == item.id)
            .order_by(ItemTag.kind.asc(), ItemTag.label.asc(), ItemTag.id.asc())
        ).all()
    )


def labels_for_item(db: Session, item: DriveItem) -> set[str]:
    return {tag.label for tag in tags_for_item(db, item)}


def keys_for_item(db: Session, item: DriveItem) -> set[tuple[str, str, str | None]]:
    return {
        (tag.kind, tag.label, str(tag.entity_id) if tag.entity_id else None)
        for tag in tags_for_item(db, item)
    }


def alias_rows(db: Session, entity_id: uuid.UUID) -> list[tuple[uuid.UUID, str]]:
    return [
        (row.id, row.alias)
        for row in db.scalars(
            select(EntityAlias).where(EntityAlias.entity_id == entity_id)
        ).all()
    ]


def cluster_observation_ids(db: Session, cluster: FaceCluster) -> list[uuid.UUID]:
    return list(
        db.scalars(
            select(FaceClusterMember.observation_id).where(
                FaceClusterMember.cluster_id == cluster.id
            )
        ).all()
    )


def entity_snapshot_fields(entity: MasterEntity) -> tuple[Any, ...]:
    return (
        str(entity.id),
        entity.kind,
        entity.name,
        entity.status,
        str(entity.merged_into_id) if entity.merged_into_id else None,
    )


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
        app.dependency_overrides.pop(get_search_analyzer, None)


@pytest.fixture
def regular_member(db_session: Session) -> User:
    return make_user(db_session, "regular_member", email="regular@example.org")


@pytest.fixture
def team_user(db_session: Session) -> User:
    return make_user(db_session, "team_member", email="team@example.org")


# ---------------------------------------------------------------------------
# Tag undo and conflict detection
# ---------------------------------------------------------------------------


def test_undo_removes_only_tags_from_one_bulk_action_leaving_later_tag(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    c1 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="action", label="baptism")],
        remove=[],
    )[0]
    c2 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="action", label="hugging")],
        remove=[],
    )[0]
    original_before = dict(c1.before_json or {})
    original_after = dict(c1.after_json or {})

    compensating = undo_change(db_session, team_user, c1.id)
    db_session.flush()

    assert "baptism" not in labels_for_item(db_session, item)
    assert "hugging" in labels_for_item(db_session, item)
    db_session.refresh(c1)
    assert c1.undone_by_id == compensating.id
    assert compensating.undo_of_id == c1.id
    assert compensating.scope == "tags"
    assert compensating.actor_id == team_user.id
    assert compensating.action_type.startswith("undo_")
    assert set(compensating.scope_json) == {"scope", "action", "payload"}
    assert compensating.scope_json["scope"] == "tags"
    assert compensating.scope_json["payload"]["undo_of_id"] == str(c1.id)
    assert compensating.before_json is not None and compensating.after_json is not None
    # Original snapshots are never mutated by undo.
    assert c1.before_json == original_before
    assert c1.after_json == original_after
    # The later event is untouched by this independent undo.
    db_session.refresh(c2)
    assert c2.undone_by_id is None


def test_undo_multi_item_tag_action_removes_exact_added_tags_and_keeps_other_item_changes(
    db_session: Session, team_user: User
) -> None:
    item1 = make_item(db_session, name="one.jpg")
    item2 = make_item(db_session, name="two.jpg")
    change = apply_tags(
        db_session,
        team_user,
        [item1.id, item2.id],
        add=[
            TagOp(kind="event", label="Sunday"),
            TagOp(kind="action", label="baptism"),
        ],
        remove=[],
    )[0]
    apply_tags(
        db_session,
        team_user,
        [item1.id],
        add=[TagOp(kind="freeform", label="keep-me")],
        remove=[],
    )

    undo_change(db_session, team_user, change.id)
    db_session.flush()

    assert labels_for_item(db_session, item1) == {"keep-me"}
    assert labels_for_item(db_session, item2) == set()


def test_undo_tag_removal_restores_removed_tags_and_ids(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    add = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[
            TagOp(kind="event", label="Sunday"),
            TagOp(kind="action", label="baptism"),
        ],
        remove=[],
    )[0]
    add_session = db_session.get(ChangeEvent, add.id)
    assert add_session is not None
    before_remove = tags_for_item(db_session, item)
    before_map = {str(t.id): (t.kind, t.label, t.entity_id) for t in before_remove}

    removal = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[],
        remove=[TagOp(kind="action", label="baptism")],
    )[0]
    assert labels_for_item(db_session, item) == {"Sunday"}

    undo_change(db_session, team_user, removal.id)
    db_session.flush()
    restored = tags_for_item(db_session, item)
    restored_map = {str(t.id): (t.kind, t.label, t.entity_id) for t in restored}
    assert restored_map == before_map


def test_undo_entity_tag_relabel_restores_previous_label_and_remove_restores_entity_tag(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    alice = make_entity(db_session, "person", "Alice")
    old_row = add_tag(db_session, item, "person", "Old Alice", entity_id=alice.id)
    canonical_row = add_tag(
        db_session, item, "person", "Alice", entity_id=alice.id
    )
    original_person_tags = {
        (str(t.id), t.label, str(t.entity_id)) for t in tags_for_item(db_session, item)
    }
    relabel = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )[0]
    assert len([t for t in tags_for_item(db_session, item) if t.kind == "person"]) == 1
    assert labels_for_item(db_session, item) == {"Alice"}

    undo_change(db_session, team_user, relabel.id)
    db_session.flush()
    person_tags = [t for t in tags_for_item(db_session, item) if t.kind == "person"]
    assert {
        (str(t.id), t.label, str(t.entity_id)) for t in person_tags
    } == original_person_tags
    assert {str(t.id) for t in person_tags} == {str(old_row.id), str(canonical_row.id)}

    removal = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[],
        remove=[TagOp(kind="person", entity_id=alice.id)],
    )[0]
    assert [t for t in tags_for_item(db_session, item) if t.kind == "person"] == []
    undo_change(db_session, team_user, removal.id)
    db_session.flush()
    assert {
        (t.label, str(t.entity_id))
        for t in tags_for_item(db_session, item)
        if t.kind == "person"
    } == {("Old Alice", str(alice.id)), ("Alice", str(alice.id))}


def test_undo_tag_conflict_later_dependent_same_key_blocks_with_no_mutation(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    c1 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="action", label="baptism")],
        remove=[],
    )[0]
    c2 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[],
        remove=[TagOp(kind="action", label="baptism")],
    )[0]
    # Later re-add is another dependent change on the same key.
    c3 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="action", label="baptism")],
        remove=[],
    )[0]

    events_before = len(change_events(db_session))
    tags_before = keys_for_item(db_session, item)
    with pytest.raises(UndoConflict) as exc:
        undo_change(db_session, team_user, c1.id)
    assert str(c2.id) in exc.value.blocking_change_ids or str(c3.id) in exc.value.blocking_change_ids
    assert str(c2.id) in exc.value.blocking_change_ids
    assert str(c3.id) in exc.value.blocking_change_ids
    assert exc.value.status_code == 409
    assert exc.value.conflicts
    assert all("change_id" in item and "reason" in item for item in exc.value.conflicts)

    db_session.refresh(c1)
    assert c1.undone_by_id is None
    assert len(change_events(db_session)) == events_before
    assert keys_for_item(db_session, item) == tags_before


def test_undo_tag_allowed_after_later_dependent_change_was_itself_undone(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    c1 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="action", label="baptism")],
        remove=[],
    )[0]
    c2 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[],
        remove=[TagOp(kind="action", label="baptism")],
    )[0]
    undo_change(db_session, team_user, c2.id)
    db_session.flush()
    assert "baptism" in labels_for_item(db_session, item)

    undo_change(db_session, team_user, c1.id)
    db_session.flush()
    assert "baptism" not in labels_for_item(db_session, item)


def test_double_undo_and_undo_of_undo_are_rejected(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    change = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Sunday")],
        remove=[],
    )[0]
    compensating = undo_change(db_session, team_user, change.id)
    db_session.flush()

    with pytest.raises(UndoConflict):
        undo_change(db_session, team_user, change.id)
    with pytest.raises(UndoConflict):
        undo_change(db_session, team_user, compensating.id)

    assert len(change_events(db_session)) == 2
    assert labels_for_item(db_session, item) == set()


def test_undo_search_reflects_tag_undo_immediately(
    db_session: Session,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="tagged.jpg")
    add_annotation(db_session, item, fake_analyzer, "a normal photo")
    change = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Sunday Celebration")],
        remove=[],
    )[0]
    service = SearchService(db_session, fake_analyzer)
    assert [
        hit.item.id
        for hit in service.search(
            SearchQuery(event_tags=["sunday celebration"]), actor=team_user
        ).items
    ] == [item.id]

    undo_change(db_session, team_user, change.id)
    db_session.flush()
    assert (
        service.search(
            SearchQuery(event_tags=["sunday celebration"]), actor=team_user
        ).items
        == []
    )
    assert item.id not in {
        hit.item.id
        for hit in service.search(
            SearchQuery(q="Sunday Celebration"), actor=team_user
        ).items
    }


# ---------------------------------------------------------------------------
# Master mapping undo: create / rename / merge
# ---------------------------------------------------------------------------


def test_undo_create_entity_deactivates_without_deleting_and_hides_from_search(
    db_session: Session,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="face.jpg")
    add_annotation(db_session, item, fake_analyzer, "a woman smiling")
    created = create_entity(db_session, team_user, "person", "Alice")
    apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="person", entity_id=created.entity.id)],
        remove=[],
    )
    # Tag action came after create and touches the same entity, so block first.
    with pytest.raises(UndoConflict) as exc:
        undo_change(db_session, team_user, created.event.id)
    assert exc.value.blocking_change_ids

    # Remove the dependent tag action (it is its own undoable event).
    tag_event = change_events(db_session)[-1]
    assert tag_event.scope == "tags"
    undo_change(db_session, team_user, tag_event.id)
    db_session.flush()
    undo_change(db_session, team_user, created.event.id)
    db_session.flush()

    row = db_session.get(MasterEntity, created.entity.id)
    assert row is not None
    assert row.status == "merged"
    assert row.merged_into_id is None
    assert list_entities(db_session, team_user) == []
    assert item.id not in {
        hit.item.id
        for hit in SearchService(db_session, fake_analyzer)
        .search(SearchQuery(q="Alice"), actor=team_user)
        .items
    }


def test_undo_rename_restores_old_name_and_exact_aliases_immediately(
    db_session: Session,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    existing_alias = EntityAlias(entity_id=alice.id, alias="Alicia")
    db_session.add(existing_alias)
    db_session.flush()
    original_alias_rows = alias_rows(db_session, alice.id)
    item = make_item(db_session, name="renamed.jpg")
    add_annotation(db_session, item, fake_analyzer, "portrait at church")
    add_tag(db_session, item, "person", "Alice", entity_id=alice.id)
    rename = rename_entity(db_session, team_user, alice.id, "陳美玲")
    assert set(alias for _, alias in alias_rows(db_session, alice.id)) == {
        "Alicia",
        "Alice",
    }

    undo_change(db_session, team_user, rename.event.id)
    db_session.flush()

    restored = db_session.get(MasterEntity, alice.id)
    assert restored is not None
    assert restored.name == "Alice"
    assert alias_rows(db_session, alice.id) == original_alias_rows
    resolved = resolve_entity(db_session, alice.id)
    assert resolved.name == "Alice"
    assert resolved.aliases == ("Alicia",)
    # Detail/search immediately resolve to the restored canonical name.
    assert serialize_item_detail(db_session, item)["people"] == ["Alice"]
    service = SearchService(db_session, fake_analyzer)
    assert [
        hit.item.id
        for hit in service.search(
            SearchQuery(person_ids=[alice.id]), actor=team_user
        ).items
    ] == [item.id]
    assert item.id in {
        hit.item.id
        for hit in service.search(SearchQuery(q="Alice"), actor=team_user).items
    }
    assert item.id not in {
        hit.item.id
        for hit in service.search(SearchQuery(q="陳美玲"), actor=team_user).items
    }


def test_undo_merge_restores_identities_and_aliases_clusters_tags_and_search(
    db_session: Session,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    alice2 = create_entity(db_session, team_user, "person", "Alicia Old").entity
    db_session.add(EntityAlias(entity_id=alice.id, alias="Ali"))
    db_session.add(EntityAlias(entity_id=alice2.id, alias="Licia"))
    db_session.flush()

    item_tagged = make_item(db_session, name="tagged.jpg")
    add_annotation(db_session, item_tagged, fake_analyzer, "woman singing")
    source_tag = add_tag(
        db_session, item_tagged, "person", "Alicia Old", entity_id=alice2.id
    )
    target_tag = add_tag(
        db_session, item_tagged, "person", "Alice", entity_id=alice.id
    )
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

    source_before = entity_snapshot_fields(
        db_session.get(MasterEntity, alice2.id)  # type: ignore[arg-type]
    )
    target_before = entity_snapshot_fields(
        db_session.get(MasterEntity, alice.id)  # type: ignore[arg-type]
    )
    alice_aliases_before = set(alias_rows(db_session, alice.id))
    alice2_aliases_before = set(alias_rows(db_session, alice2.id))
    tags_before = {
        str(t.id): (t.item_id, t.kind, t.label, t.entity_id)
        for t in (
            source_tag,
            target_tag,
        )
    }
    cluster_before = (
        source_cluster.status,
        source_cluster.entity_id,
        source_cluster.suggested_entity_id,
    )
    candidate_before = (
        candidate_cluster.status,
        candidate_cluster.entity_id,
        candidate_cluster.suggested_entity_id,
    )

    merge = merge_entities(db_session, team_user, alice2.id, alice.id)
    assert db_session.get(MasterEntity, alice2.id).status == "merged"  # type: ignore[union-attr]

    undo_change(db_session, team_user, merge.event.id)
    db_session.flush()

    assert entity_snapshot_fields(
        db_session.get(MasterEntity, alice2.id)  # type: ignore[arg-type]
    ) == source_before
    assert entity_snapshot_fields(
        db_session.get(MasterEntity, alice.id)  # type: ignore[arg-type]
    ) == target_before
    assert set(alias_rows(db_session, alice.id)) == alice_aliases_before
    assert set(alias_rows(db_session, alice2.id)) == alice2_aliases_before
    restored_tags = {
        str(t.id): (t.item_id, t.kind, t.label, t.entity_id)
        for t in tags_for_item(db_session, item_tagged)
        if t.kind == "person"
    }
    assert restored_tags == tags_before
    source_cluster = db_session.get(FaceCluster, source_cluster.id)
    candidate_cluster = db_session.get(FaceCluster, candidate_cluster.id)
    assert (
        source_cluster.status,  # type: ignore[union-attr]
        source_cluster.entity_id,  # type: ignore[union-attr]
        source_cluster.suggested_entity_id,  # type: ignore[union-attr]
    ) == cluster_before
    assert (
        candidate_cluster.status,  # type: ignore[union-attr]
        candidate_cluster.entity_id,  # type: ignore[union-attr]
        candidate_cluster.suggested_entity_id,  # type: ignore[union-attr]
    ) == candidate_before
    # Observations are never deleted and keep cluster membership.
    assert db_session.get(FaceObservation, obs.id) is not None
    assert cluster_observation_ids(db_session, source_cluster) == [obs.id]  # type: ignore[arg-type]
    assert resolve_entity(db_session, alice2.id).id == alice2.id
    assert "Licia" in resolve_entity(db_session, alice2.id).aliases

    detail = serialize_item_detail(db_session, item_tagged)
    assert set(detail["people"]) == {"Alice", "Alicia Old"}
    service = SearchService(db_session, fake_analyzer)
    assert {
        hit.item.id
        for hit in service.search(
            SearchQuery(person_ids=[alice2.id]), actor=team_user
        ).items
    } == {item_tagged.id, item_face.id}
    assert item_face.id in {
        hit.item.id
        for hit in service.search(SearchQuery(q="Alicia Old"), actor=team_user).items
    }


def test_undo_merge_conflict_later_rename_same_entity_blocks_without_mutation(
    db_session: Session, team_user: User
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    bob = create_entity(db_session, team_user, "person", "Bob").entity
    merge = merge_entities(db_session, team_user, bob.id, alice.id)
    rename = rename_entity(db_session, team_user, alice.id, "Alice Renamed")

    events_before = len(change_events(db_session))
    with pytest.raises(UndoConflict) as exc:
        undo_change(db_session, team_user, merge.event.id)
    assert str(rename.event.id) in exc.value.blocking_change_ids
    assert exc.value.status_code == 409
    assert db_session.get(MasterEntity, bob.id).status == "merged"  # type: ignore[union-attr]
    db_session.refresh(merge.event)
    assert merge.event.undone_by_id is None
    assert len(change_events(db_session)) == events_before


def test_undo_merge_allows_unrelated_later_entity_change_and_preserves_it(
    db_session: Session, team_user: User
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    bob = create_entity(db_session, team_user, "person", "Bob").entity
    carol = create_entity(db_session, team_user, "person", "Carol").entity
    merge = merge_entities(db_session, team_user, bob.id, alice.id)
    rename_entity(db_session, team_user, carol.id, "Caroline")

    undo_change(db_session, team_user, merge.event.id)
    db_session.flush()
    assert db_session.get(MasterEntity, bob.id).status == "active"  # type: ignore[union-attr]
    assert db_session.get(MasterEntity, carol.id).name == "Caroline"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Master mapping undo: clusters
# ---------------------------------------------------------------------------


def test_undo_confirm_cluster_with_new_name_restores_cluster_and_deactivates_entity(
    db_session: Session,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="a.jpg")
    add_annotation(db_session, item, fake_analyzer, "a smiling woman")
    cluster = make_cluster(db_session)
    obs = add_face(db_session, item, cluster)
    result = confirm_cluster(db_session, team_user, cluster.id, new_name="Alice")
    entity_id = result.entity.id
    assert db_session.get(FaceCluster, cluster.id).status == "confirmed"  # type: ignore[union-attr]

    undo_change(db_session, team_user, result.event.id)
    db_session.flush()

    restored_cluster = db_session.get(FaceCluster, cluster.id)
    assert restored_cluster.status == "candidate"  # type: ignore[union-attr]
    assert restored_cluster.entity_id is None  # type: ignore[union-attr]
    assert cluster_observation_ids(db_session, restored_cluster) == [obs.id]  # type: ignore[arg-type]
    assert db_session.get(FaceObservation, obs.id) is not None
    entity = db_session.get(MasterEntity, entity_id)
    assert entity is not None
    assert entity.status == "merged"
    assert entity.merged_into_id is None
    assert list_entities(db_session, team_user) == []
    service = SearchService(db_session, fake_analyzer)
    assert (
        service.search(SearchQuery(person_ids=[entity_id]), actor=team_user).items
        == []
    )
    detail = serialize_item_detail(db_session, item)
    assert detail["people"] == []
    assert detail["faces"][0]["confirmed_person"] is None


def test_undo_confirm_cluster_with_existing_entity_leaves_entity_active(
    db_session: Session, team_user: User
) -> None:
    existing = create_entity(db_session, team_user, "person", "Bob").entity
    item = make_item(db_session)
    cluster = make_cluster(db_session)
    obs = add_face(db_session, item, cluster)
    result = confirm_cluster(
        db_session, team_user, cluster.id, existing_entity_id=existing.id
    )
    undo_change(db_session, team_user, result.event.id)
    db_session.flush()

    assert db_session.get(MasterEntity, existing.id).status == "active"  # type: ignore[union-attr]
    restored = db_session.get(FaceCluster, cluster.id)
    assert restored.status == "candidate"  # type: ignore[union-attr]
    assert restored.entity_id is None  # type: ignore[union-attr]
    assert cluster_observation_ids(db_session, restored) == [obs.id]  # type: ignore[arg-type]


def test_undo_assign_and_ignore_cluster_restore_previous_mapping(
    db_session: Session, team_user: User
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    bob = create_entity(db_session, team_user, "person", "Bob").entity
    item = make_item(db_session)
    cluster = make_cluster(db_session, suggested_entity_id=bob.id)
    obs = add_face(db_session, item, cluster)
    assigned = assign_cluster(db_session, team_user, cluster.id, alice.id)
    db_session.refresh(cluster)
    reassigned = assign_cluster(db_session, team_user, cluster.id, bob.id)

    undo_change(db_session, team_user, reassigned.event.id)
    db_session.flush()
    assert db_session.get(FaceCluster, cluster.id).entity_id == alice.id  # type: ignore[union-attr]
    assert db_session.get(FaceCluster, cluster.id).status == "confirmed"  # type: ignore[union-attr]

    undo_change(db_session, team_user, assigned.event.id)
    db_session.flush()
    restored = db_session.get(FaceCluster, cluster.id)
    assert restored.status == "candidate"  # type: ignore[union-attr]
    assert restored.entity_id is None  # type: ignore[union-attr]
    assert restored.suggested_entity_id == bob.id  # type: ignore[union-attr]
    assert cluster_observation_ids(db_session, restored) == [obs.id]  # type: ignore[arg-type]

    ignored = ignore_cluster(db_session, team_user, cluster.id)
    assert db_session.get(FaceCluster, cluster.id).status == "ignored"  # type: ignore[union-attr]
    undo_change(db_session, team_user, ignored.event.id)
    db_session.flush()
    restored_after_ignore = db_session.get(FaceCluster, cluster.id)
    assert restored_after_ignore.status == "candidate"  # type: ignore[union-attr]
    assert restored_after_ignore.suggested_entity_id == bob.id  # type: ignore[union-attr]


def test_undo_split_cluster_rejoins_members_removes_new_cluster_and_preserves_observations(
    db_session: Session,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    item1 = make_item(db_session, name="one.jpg")
    item2 = make_item(db_session, name="two.jpg")
    add_annotation(db_session, item1, fake_analyzer, "first face")
    add_annotation(db_session, item2, fake_analyzer, "second face")
    cluster = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    obs1 = add_face(db_session, item1, cluster)
    obs2 = add_face(db_session, item2, cluster)
    split = split_cluster(db_session, team_user, cluster.id, [obs2.id])
    new_cluster_id = split.new_cluster.id

    undo_change(db_session, team_user, split.event.id)
    db_session.flush()

    assert db_session.get(FaceCluster, new_cluster_id) is None
    source = db_session.get(FaceCluster, cluster.id)
    assert set(cluster_observation_ids(db_session, source)) == {obs1.id, obs2.id}  # type: ignore[arg-type]
    assert db_session.get(FaceObservation, obs1.id) is not None
    assert db_session.get(FaceObservation, obs2.id) is not None
    service = SearchService(db_session, fake_analyzer)
    assert {
        hit.item.id
        for hit in service.search(
            SearchQuery(person_ids=[alice.id]), actor=team_user
        ).items
    } == {item1.id, item2.id}


def test_undo_split_conflict_later_assign_of_new_cluster_blocks(
    db_session: Session, team_user: User
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    bob = create_entity(db_session, team_user, "person", "Bob").entity
    item = make_item(db_session)
    cluster = make_cluster(db_session, status="confirmed", entity_id=alice.id)
    obs1 = add_face(db_session, item, cluster)
    obs2 = add_face(db_session, make_item(db_session), cluster)
    split = split_cluster(db_session, team_user, cluster.id, [obs2.id])
    later = assign_cluster(db_session, team_user, split.new_cluster.id, bob.id)

    with pytest.raises(UndoConflict) as exc:
        undo_change(db_session, team_user, split.event.id)
    assert str(later.event.id) in exc.value.blocking_change_ids
    assert db_session.get(FaceCluster, split.new_cluster.id) is not None
    assert set(cluster_observation_ids(db_session, db_session.get(FaceCluster, cluster.id))) == {obs1.id}
    assert set(cluster_observation_ids(db_session, split.new_cluster)) == {obs2.id}


# ---------------------------------------------------------------------------
# Permissions, API, history listing, non-undoable writes
# ---------------------------------------------------------------------------


def test_regular_member_can_read_history_but_cannot_undo_service_or_api(
    db_session: Session,
    regular_member: User,
    team_user: User,
) -> None:
    item = make_item(db_session)
    change = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Sunday")],
        remove=[],
    )[0]

    with pytest.raises(PermissionError):
        undo_change(db_session, regular_member, change.id)
    with pytest.raises(HistoryPermissionError) as exc:
        undo_change(db_session, regular_member, change.id)
    assert exc.value.status_code == 403
    assert labels_for_item(db_session, item) == {"Sunday"}

    page = list_history(db_session, regular_member, page=1, per_page=20)
    assert [event.id for event in page.items] == [change.id]
    assert page.items[0].undoable is True
    assert page.items[0].can_undo is False
    assert page.items[0].undone is False
    assert page.items[0].actor_email == team_user.email
    assert "google_sub" not in page.items[0].as_dict()["actor"]

    team_page = list_history(db_session, team_user, page=1, per_page=20)
    assert team_page.items[0].can_undo is True


def test_permissions_deny_disabled_unapproved_viewer_and_missing_change(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    change = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Sunday")],
        remove=[],
    )[0]
    for actor in (
        make_user(db_session, "team_member", status="disabled"),
        User(email="viewer@example.org", role="viewer", status="active"),
    ):
        with pytest.raises(PermissionError):
            undo_change(db_session, actor, change.id)
        with pytest.raises(PermissionError):
            list_history(db_session, actor, page=1, per_page=10)

    # Active accounts are approved consistently with auth/permissions even if
    # legacy/seeded rows predate approved_at backfill.
    unapproved_team = make_user(db_session, "team_member", approved=False)
    assert unapproved_team.approved_at is None
    page = list_history(db_session, unapproved_team, page=1, per_page=10)
    assert [event.id for event in page.items] == [change.id]
    compensating = undo_change(db_session, unapproved_team, change.id)
    db_session.flush()
    assert compensating.undo_of_id == change.id

    with pytest.raises(ChangeNotFoundError) as exc:
        undo_change(db_session, team_user, uuid.uuid4())
    assert exc.value.status_code == 404


def test_team_leader_maintainer_can_undo_and_history_lists_compensating_events(
    db_session: Session,
) -> None:
    item = make_item(db_session)
    roles = ["team_member", "leader", "maintainer"]
    changes = []
    for idx, role in enumerate(roles):
        actor = make_user(db_session, role, email=f"{role}@example.org")
        change = apply_tags(
            db_session,
            actor,
            [item.id],
            add=[TagOp(kind="event", label=f"Event {idx}")],
            remove=[],
        )[0]
        changes.append((actor, change))

    for actor, change in changes:
        compensating = undo_change(db_session, actor, change.id)
        db_session.flush()
        assert compensating.actor_id == actor.id

    page = list_history(db_session, changes[-1][0], page=1, per_page=50)
    assert page.total == 6
    ids = [view.id for view in page.items]
    assert len(set(ids)) == 6
    # Newest-first deterministic order by created_at desc, id tie-break.
    keys = [(view.created_at, view.id) for view in page.items]
    assert keys == sorted(keys, reverse=True)
    originals = [view for view in page.items if view.undo_of_id is None]
    assert len(originals) == 3
    assert all(view.undone is True and view.undoable is False and view.can_undo is False for view in originals)
    compensations = [view for view in page.items if view.undo_of_id is not None]
    assert len(compensations) == 3
    assert all(view.undo_of_id is not None and view.undoable is False for view in compensations)


def test_history_pagination_validation_and_page_flags(
    db_session: Session, team_user: User
) -> None:
    item = make_item(db_session)
    changes = [
        apply_tags(
            db_session,
            team_user,
            [item.id],
            add=[TagOp(kind="event", label=f"Event {idx}")],
            remove=[],
        )[0]
        for idx in range(5)
    ]
    first = list_history(db_session, team_user, page=1, per_page=2)
    assert first.total == 5
    assert first.page == 1 and first.per_page == 2
    assert first.has_more is True
    assert len(first.items) == 2
    assert [view.id for view in first.items] == [changes[-1].id, changes[-2].id]
    last = list_history(db_session, team_user, page=3, per_page=2)
    assert len(last.items) == 1
    assert last.has_more is False
    assert last.items[0].id == changes[0].id
    for page, per_page in ((0, 10), (1, 0), (1, 101), ("x", 10)):  # type: ignore[arg-type]
        with pytest.raises(HistoryValidationError):
            list_history(db_session, team_user, page=page, per_page=per_page)  # type: ignore[arg-type]


def test_audience_links_and_non_history_writes_never_create_change_events(
    db_session: Session,
    regular_member: User,
    team_user: User,
    fake_analyzer: FakeAnalyzer,
) -> None:
    item = make_item(db_session, name="linked.jpg")
    add_annotation(db_session, item, fake_analyzer, "a face in a photo")
    link = make_link(db_session, regular_member, [item], title="Initial")
    link_row = db_session.get(AudienceLinkItem, (link.id, item.id))
    initial_link_snapshot = link_snapshot(db_session)

    # Direct link selection/disable/settings edits mimic Task 10 link edits.
    db_session.delete(link_row)  # type: ignore[arg-type]
    db_session.flush()
    link.title = "Changed"
    link.status = "disabled"
    link.download_enabled = False
    link.updated_by_id = team_user.id
    link.last_change_note = "manual edit"
    link.updated_at = utcnow()
    db_session.flush()
    edited_link_snapshot = link_snapshot(db_session)
    assert edited_link_snapshot != initial_link_snapshot
    assert change_events(db_session) == []

    # Indexing/model/system writes do not create history entries either.
    db_session.add(
        FaceObservation(
            item_id=item.id,
            bbox_json={"x": 0, "y": 0, "w": 1, "h": 1},
            det_score=0.9,
            embedding=deterministic_vector(b"face", FACE_EMBEDDING_DIM),
            model="fake-face-v1",
        )
    )
    db_session.add(
        AppSetting(key="system.note", value_json={"enabled": True})
    )
    db_session.add(
        Job(type="sync", payload_json={}, status="queued")
    )
    db_session.flush()
    assert change_events(db_session) == []

    # Tag and master-mapping actions work while links stay untouched.
    tag_event = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Sunday")],
        remove=[],
    )[0]
    entity = create_entity(db_session, team_user, "person", "Alice").entity
    assert link_snapshot(db_session) == edited_link_snapshot

    undo_change(db_session, team_user, tag_event.id)
    db_session.flush()
    assert link_snapshot(db_session) == edited_link_snapshot
    assert db_session.get(MasterEntity, entity.id) is not None


def test_failed_undo_rolls_back_and_leaves_no_compensating_event(
    db_session: Session,
    team_user: User,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = make_item(db_session)
    change = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Sunday")],
        remove=[],
    )[0]

    original_record = record_change

    def exploding_record(*args: Any, **kwargs: Any) -> ChangeEvent:
        raise RuntimeError("simulated history failure")

    import app.services.history as history_module

    monkeypatch.setattr(history_module, "record_change", exploding_record)
    with pytest.raises(RuntimeError):
        undo_change(db_session, team_user, change.id)
    monkeypatch.setattr(history_module, "record_change", original_record)
    db_session.flush()
    db_session.expire_all()

    refreshed = db_session.get(ChangeEvent, change.id)
    assert refreshed is not None
    assert refreshed.undone_by_id is None
    assert len(change_events(db_session)) == 1
    assert labels_for_item(db_session, item) == {"Sunday"}
    # The original action is still undoable after rollback.
    compensating = history_module.undo_change(db_session, team_user, change.id)
    db_session.flush()
    assert compensating.undo_of_id == change.id
    assert labels_for_item(db_session, item) == set()


def test_history_api_get_pagination_flags_and_auth(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    team = login_as("team_member")
    item = make_item(db_session)
    first = apply_tags(
        db_session,
        team.user,
        [item.id],
        add=[TagOp(kind="event", label="One")],
        remove=[],
    )[0]
    second = apply_tags(
        db_session,
        team.user,
        [item.id],
        add=[TagOp(kind="event", label="Two")],
        remove=[],
    )[0]
    db_session.commit()

    assert client.get("/api/history").status_code == 200
    client.cookies.clear()
    assert client.get("/api/history").status_code == 401

    regular = login_as("regular_member")
    response = client.get("/api/history", params={"page": 1, "per_page": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 2
    assert body["page"] == 1
    assert body["per_page"] == 1
    assert body["has_more"] is True
    assert len(body["events"]) == 1
    event = body["events"][0]
    assert event["id"] == str(second.id)
    assert event["undoable"] is True
    assert event["can_undo"] is False
    assert event["undone"] is False
    assert event["actor"]["email"] == team.user.email
    assert "google_sub" not in str(body)
    assert set(event["before"]) == {"items"}
    assert set(event["after"]) == {"items"}

    page2 = client.get("/api/history", params={"page": 2, "per_page": 1})
    assert page2.status_code == 200
    assert page2.json()["events"][0]["id"] == str(first.id)
    assert page2.json()["has_more"] is False
    assert client.get("/api/history", params={"page": 0}).status_code == 422
    assert client.get("/api/history", params={"per_page": 101}).status_code == 422
    assert client.get("/api/history", params={"page": "x"}).status_code == 422


def test_history_api_undo_permissions_csrf_errors_and_success(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    team = login_as("team_member")
    item = make_item(db_session)
    change1 = apply_tags(
        db_session,
        team.user,
        [item.id],
        add=[TagOp(kind="event", label="One")],
        remove=[],
    )[0]
    change2 = apply_tags(
        db_session,
        team.user,
        [item.id],
        add=[],
        remove=[TagOp(kind="event", label="One")],
    )[0]
    db_session.commit()

    # Unauthenticated POST -> 401.
    client.cookies.clear()
    assert client.post(f"/api/history/{change1.id}/undo").status_code == 401

    # Regular member can read but cannot undo (403).
    regular = login_as("regular_member")
    assert client.get("/api/history").status_code == 200
    denied = client.post(
        f"/api/history/{change2.id}/undo", headers=regular.csrf_headers
    )
    assert denied.status_code == 403
    assert denied.json()["detail"]["code"] == "forbidden"

    # Team member missing/bad CSRF -> 403; extra body field -> 422.
    team = login_as("team_member")
    assert client.post(f"/api/history/{change2.id}/undo").status_code == 403
    assert (
        client.post(
            f"/api/history/{change2.id}/undo",
            headers={"X-CSRF-Token": "bad"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/history/{change2.id}/undo",
            json={"extra": 1},
            headers=team.csrf_headers,
        ).status_code
        == 422
    )

    # Disabled team member denied, no event written.
    disabled = login_as(
        "team_member", email="disabled@example.org", status="disabled"
    )
    assert (
        client.post(
            f"/api/history/{change2.id}/undo",
            headers=disabled.csrf_headers,
        ).status_code
        == 403
    )
    assert "One" not in labels_for_item(db_session, item)
    assert len(change_events(db_session)) == 2

    # Dependent later change blocks undo with 409 blocking ids and no changes.
    team = login_as("team_member")
    conflict = client.post(
        f"/api/history/{change1.id}/undo", headers=team.csrf_headers
    )
    assert conflict.status_code == 409, conflict.text
    detail = conflict.json()["detail"]
    assert detail["code"] == "undo_conflict"
    assert str(change2.id) in detail["blocking_change_ids"]
    assert detail["conflicts"]
    assert "One" not in labels_for_item(db_session, item)

    # Undo the later change first (restores One), then undo original removes it.
    undo_later = client.post(
        f"/api/history/{change2.id}/undo", headers=team.csrf_headers
    )
    assert undo_later.status_code == 200, undo_later.text
    later_body = undo_later.json()
    assert later_body["change_event_id"]
    assert later_body["undone_change_event_id"] == str(change2.id)
    assert later_body["event"]["undo_of_id"] == str(change2.id)
    assert "One" in labels_for_item(db_session, item)

    undo_original = client.post(
        f"/api/history/{change1.id}/undo", headers=team.csrf_headers
    )
    assert undo_original.status_code == 200, undo_original.text
    assert "One" not in labels_for_item(db_session, item)

    # Double undo -> 409; unknown change -> 404.
    assert (
        client.post(
            f"/api/history/{change1.id}/undo", headers=team.csrf_headers
        ).status_code
        == 409
    )
    assert (
        client.post(
            f"/api/history/{uuid.uuid4()}/undo", headers=team.csrf_headers
        ).status_code
        == 404
    )

    # History shows original undone and compensating event; flags reflect state.
    listed = client.get("/api/history", params={"per_page": 100})
    assert listed.status_code == 200
    views = {entry["id"]: entry for entry in listed.json()["events"]}
    assert views[str(change1.id)]["undone"] is True
    assert views[str(change1.id)]["undoable"] is False
    assert views[str(change1.id)]["can_undo"] is False
    assert views[str(change1.id)]["undone_by_id"]
    comp_id = views[str(change1.id)]["undone_by_id"]
    assert views[comp_id]["undo_of_id"] == str(change1.id)
    assert views[comp_id]["undoable"] is False


def test_history_api_entity_rename_conflict_and_master_mapping_undo(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    team = login_as("team_member")
    alice = make_entity(db_session, "person", "Alice")
    bob = make_entity(db_session, "person", "Bob")
    db_session.commit()
    merge = merge_entities(db_session, team.user, bob.id, alice.id)
    db_session.commit()
    rename = rename_entity(db_session, team.user, alice.id, "Alicia")
    db_session.commit()

    blocked = client.post(
        f"/api/history/{merge.event.id}/undo", headers=team.csrf_headers
    )
    assert blocked.status_code == 409, blocked.text
    detail = blocked.json()["detail"]
    assert str(rename.event.id) in detail["blocking_change_ids"]

    # Undo rename then merge via API.
    assert (
        client.post(
            f"/api/history/{rename.event.id}/undo", headers=team.csrf_headers
        ).status_code
        == 200
    )
    assert db_session.get(MasterEntity, alice.id).name == "Alice"  # type: ignore[union-attr]
    success = client.post(
        f"/api/history/{merge.event.id}/undo", headers=team.csrf_headers
    )
    assert success.status_code == 200, success.text
    body = success.json()
    assert body["event"]["scope"] == "master_mapping"
    assert db_session.get(MasterEntity, bob.id).status == "active"  # type: ignore[union-attr]
    db_session.expire_all()
    assert db_session.get(MasterEntity, bob.id).merged_into_id is None  # type: ignore[union-attr]


def test_undo_merge_preserves_later_unrelated_tag_and_restores_single_source_tag(
    db_session: Session, team_user: User
) -> None:
    alice = create_entity(db_session, team_user, "person", "Alice").entity
    bob = create_entity(db_session, team_user, "person", "Bob").entity
    item = make_item(db_session)
    source_tag = add_tag(db_session, item, "person", "Bob", entity_id=bob.id)
    merge = merge_entities(db_session, team_user, bob.id, alice.id)
    keep = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="event", label="Keep")],
        remove=[],
    )[0]

    undo_change(db_session, team_user, merge.event.id)
    db_session.flush()
    rows = {str(tag.id): tag for tag in tags_for_item(db_session, item)}
    assert str(source_tag.id) in rows
    restored = rows[str(source_tag.id)]
    assert restored.entity_id == bob.id
    assert restored.label == "Bob"
    assert ("event", "Keep", None) in keys_for_item(db_session, item)
    # The unrelated later tag action remains an undoable, non-undone event.
    assert keep.undone_by_id is None


def test_undo_create_entity_blocks_on_later_rename_with_blocking_id(
    db_session: Session, team_user: User
) -> None:
    created = create_entity(db_session, team_user, "person", "Alice")
    renamed = rename_entity(db_session, team_user, created.entity.id, "Alicia")
    with pytest.raises(UndoConflict) as exc:
        undo_change(db_session, team_user, created.event.id)
    assert str(renamed.event.id) in exc.value.blocking_change_ids

    undo_change(db_session, team_user, renamed.event.id)
    db_session.flush()
    undo_change(db_session, team_user, created.event.id)
    db_session.flush()
    row = db_session.get(MasterEntity, created.entity.id)
    assert row is not None and row.status == "merged" and row.merged_into_id is None


def test_record_change_rejects_non_json_snapshots_and_unsupported_scopes(
    db_session: Session, team_user: User
) -> None:
    with pytest.raises(ValueError):
        record_change(
            db_session,
            team_user,
            "apply_tags",
            "tags",
            before={"bad": object()},
            after=None,
            targets=[],
        )
    with pytest.raises(ValueError):
        record_change(
            db_session,
            team_user,
            "apply_tags",
            "audience_links",
            before={},
            after={},
            targets=[],
        )


def test_undo_entity_tag_action_not_blocked_by_later_tag_of_same_entity_other_item(
    db_session: Session, team_user: User
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    item1 = make_item(db_session, name="one.jpg")
    item2 = make_item(db_session, name="two.jpg")
    c1 = apply_tags(
        db_session,
        team_user,
        [item1.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )[0]
    c2 = apply_tags(
        db_session,
        team_user,
        [item2.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )[0]

    compensating = undo_change(db_session, team_user, c1.id)
    db_session.flush()

    assert ("person", "Alice", str(alice.id)) not in keys_for_item(
        db_session, item1
    )
    assert ("person", "Alice", str(alice.id)) in keys_for_item(db_session, item2)
    db_session.refresh(c1)
    assert c1.undone_by_id == compensating.id
    db_session.refresh(c2)
    assert c2.undone_by_id is None


def test_undo_entity_tag_exact_same_item_key_conflict_still_blocks(
    db_session: Session, team_user: User
) -> None:
    alice = make_entity(db_session, "person", "Alice")
    item = make_item(db_session)
    c1 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )[0]
    c2 = apply_tags(
        db_session,
        team_user,
        [item.id],
        add=[],
        remove=[TagOp(kind="person", entity_id=alice.id)],
    )[0]

    events_before = len(change_events(db_session))
    tags_before = keys_for_item(db_session, item)
    with pytest.raises(UndoConflict) as exc:
        undo_change(db_session, team_user, c1.id)
    assert str(c2.id) in exc.value.blocking_change_ids
    db_session.refresh(c1)
    assert c1.undone_by_id is None
    assert len(change_events(db_session)) == events_before
    assert keys_for_item(db_session, item) == tags_before


def test_history_api_undo_response_attributes_original_actor_and_undoer(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    team = login_as("team_member")
    item = make_item(db_session)
    original = apply_tags(
        db_session,
        team.user,
        [item.id],
        add=[TagOp(kind="event", label="Actor Check")],
        remove=[],
    )[0]
    db_session.commit()

    leader = login_as("leader")
    response = client.post(
        f"/api/history/{original.id}/undo", headers=leader.csrf_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    original_actor = body["original_event"]["actor"]
    assert body["original_event"]["actor_id"] == str(team.user.id)
    assert original_actor["id"] == str(team.user.id)
    assert original_actor["display_name"] == team.user.display_name
    assert original_actor["email"] == team.user.email
    assert original_actor["role"] == "team_member"

    comp_actor = body["event"]["actor"]
    assert body["event"]["actor_id"] == str(leader.user.id)
    assert comp_actor["id"] == str(leader.user.id)
    assert comp_actor["display_name"] == leader.user.display_name
    assert comp_actor["email"] == leader.user.email
    assert comp_actor["role"] == "leader"

    # GET /api/history agrees on the original event actor attribution.
    listed = client.get("/api/history", params={"per_page": 100})
    assert listed.status_code == 200
    by_id = {entry["id"]: entry for entry in listed.json()["events"]}
    assert by_id[str(original.id)]["actor"]["id"] == str(team.user.id)
    assert by_id[str(original.id)]["actor"]["email"] == team.user.email


def test_undo_rename_restores_previous_tag_labels_and_merged_duplicate_rows(
    db_session: Session, team_user: User
) -> None:
    from app.services.tags import TagService

    alice = create_entity(db_session, team_user, "person", "Alice").entity
    item1 = make_item(db_session, name="one.jpg")
    item2 = make_item(db_session, name="two.jpg")
    old_tag1 = add_tag(db_session, item1, "person", "Alice", entity_id=alice.id)
    canonical_duplicate = add_tag(
        db_session, item1, "person", "Alicia", entity_id=alice.id
    )
    old_tag2 = add_tag(db_session, item2, "person", "Alice", entity_id=alice.id)
    original_rows = {
        row.id: (row.item_id, row.kind, row.label, row.entity_id)
        for row in [old_tag1, canonical_duplicate, old_tag2]
    }

    rename = rename_entity(db_session, team_user, alice.id, "Alicia")
    db_session.flush()
    # Duplicate canonical rows on item1 are deterministically collapsed to one;
    # item2's row is relabelled to the canonical name.
    item1_tags = [t for t in tags_for_item(db_session, item1) if t.kind == "person"]
    assert len(item1_tags) == 1
    assert item1_tags[0].label == "Alicia"
    assert item1_tags[0].entity_id == alice.id
    item2_tags = [t for t in tags_for_item(db_session, item2) if t.kind == "person"]
    assert len(item2_tags) == 1
    assert item2_tags[0].label == "Alicia"
    person_facets = TagService(db_session).list_tags(kind="person")
    assert {facet.label for facet in person_facets} == {"Alicia"}
    assert sum(facet.item_count for facet in person_facets) == 2
    assert rename.event.before_json["item_tags"]
    assert len(rename.event.before_json["item_tags"]) == 3
    assert len(rename.event.after_json["item_tags"]) == 2

    undo_change(db_session, team_user, rename.event.id)
    db_session.flush()
    restored_rows = {
        row.id: (row.item_id, row.kind, row.label, row.entity_id)
        for row in tags_for_item(db_session, item1) + tags_for_item(db_session, item2)
        if row.kind == "person"
    }
    # Undo restores the canonical Alice rows and drops the redundant target-name
    # duplicate so facets/search never show a stale label after undo.
    expected_restored = {
        key: value
        for key, value in original_rows.items()
        if key != canonical_duplicate.id
    }
    assert restored_rows == expected_restored
    after_undo_facets = TagService(db_session).list_tags(kind="person")
    assert {facet.label for facet in after_undo_facets} == {"Alice"}
    assert sum(facet.item_count for facet in after_undo_facets) == 2
