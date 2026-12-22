"""Manual descriptive tagging and bulk tagging tests (Task 7)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    AudienceLink,
    AudienceLinkItem,
    AutoAnnotation,
    ChangeEvent,
    DriveItem,
    DriveItemStatus,
    EntityKind,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
    ItemTag,
    ItemTagKind,
    MasterEntity,
    User,
    utcnow,
)
from app.services.history import record_change
from app.services.search import SearchQuery, SearchService
from app.services.tags import (
    TagFacet,
    TagItemNotFoundError,
    TagItemNotReadyError,
    TagOp,
    TagService,
    TagValidationError,
    apply_tags,
)
from app.worker.analyzer import (
    FACE_EMBEDDING_DIM,
    FakeAnalyzer,
    deterministic_vector,
)


# ---------------------------------------------------------------------------
# Helpers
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


def make_link(db: Session, actor: User, items: list[DriveItem], title: str = "Sunday") -> AudienceLink:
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
                link_id=link.id,
                item_id=item.id,
                added_by_id=actor.id,
            )
        )
    db.flush()
    return link


def link_snapshot(db: Session, link_id: uuid.UUID) -> dict[str, Any]:
    link = db.get(AudienceLink, link_id)
    assert link is not None
    items = db.scalars(
        select(AudienceLinkItem)
        .where(AudienceLinkItem.link_id == link_id)
        .order_by(AudienceLinkItem.item_id.asc())
    ).all()
    return {
        "link": {
            "id": str(link.id),
            "public_token": link.public_token,
            "title": link.title,
            "status": link.status,
            "download_enabled": link.download_enabled,
            "created_by_id": str(link.created_by_id) if link.created_by_id else None,
            "updated_by_id": str(link.updated_by_id) if link.updated_by_id else None,
            "last_change_note": link.last_change_note,
            "updated_at": link.updated_at.isoformat() if link.updated_at else None,
        },
        "items": [
            {
                "link_id": str(row.link_id),
                "item_id": str(row.item_id),
                "added_by_id": str(row.added_by_id) if row.added_by_id else None,
            }
            for row in items
        ],
    }


def all_link_snapshot(db: Session) -> dict[str, Any]:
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
            (str(row.link_id), str(row.item_id), str(row.added_by_id) if row.added_by_id else None)
            for row in rows
        ],
    }


def tags_for_item(db: Session, item: DriveItem) -> list[ItemTag]:
    return list(
        db.scalars(
            select(ItemTag)
            .where(ItemTag.item_id == item.id)
            .order_by(ItemTag.kind.asc(), ItemTag.label.asc(), ItemTag.id.asc())
        ).all()
    )


def tags_by_key(db: Session, item: DriveItem) -> set[tuple[str, str, uuid.UUID | None]]:
    return {(tag.kind, tag.label, tag.entity_id) for tag in tags_for_item(db, item)}


def event_tag_count(db: Session, item: DriveItem) -> int:
    return (
        db.scalar(
            select(func.count())
            .select_from(ItemTag)
            .where(
                ItemTag.item_id == item.id,
                ItemTag.kind == ItemTagKind.event.value,
            )
        )
        or 0
    )


def change_events(db: Session) -> list[ChangeEvent]:
    return list(
        db.scalars(select(ChangeEvent).order_by(ChangeEvent.created_at.asc(), ChangeEvent.id.asc())).all()
    )


@pytest.fixture
def regular_member(db_session: Session) -> User:
    return make_user(db_session, "regular_member", email="regular@example.org")


@pytest.fixture
def linked_item(db_session: Session, regular_member: User) -> DriveItem:
    item = make_item(db_session, name="linked.jpg")
    make_link(db_session, regular_member, [item])
    return item


# ---------------------------------------------------------------------------
# Service: bulk apply / remove and history
# ---------------------------------------------------------------------------


def test_bulk_tags_apply_to_selection_without_touching_links(
    db_session: Session,
    linked_item: DriveItem,
    regular_member: User,
) -> None:
    item1 = linked_item
    item2 = make_item(db_session, name="unlinked.jpg")
    link_id = db_session.scalar(select(AudienceLink.id))
    assert link_id is not None
    before = link_snapshot(db_session, link_id)
    before_all = all_link_snapshot(db_session)

    events = apply_tags(
        db_session,
        regular_member,
        [item1.id, item2.id],
        add=[
            TagOp(kind="event", label="Sunday Celebration"),
            TagOp(kind="action", label="baptism"),
        ],
        remove=[],
    )

    assert event_tag_count(db_session, item1) == 1
    assert event_tag_count(db_session, item2) == 1
    assert ("event", "Sunday Celebration", None) in tags_by_key(db_session, item1)
    assert ("action", "baptism", None) in tags_by_key(db_session, item1)
    assert ("event", "Sunday Celebration", None) in tags_by_key(db_session, item2)
    assert ("action", "baptism", None) in tags_by_key(db_session, item2)
    assert link_snapshot(db_session, link_id) == before
    assert all_link_snapshot(db_session) == before_all

    # All tags are attributed to the authenticated actor.
    for tag in tags_for_item(db_session, item1):
        assert tag.created_by_id == regular_member.id

    assert len(events) == 1
    event = events[0]
    assert event.id is not None
    assert event.scope == "tags"
    assert event.actor_id == regular_member.id
    assert event.action_type == "apply_tags"
    assert set(event.scope_json) == {"scope", "action", "payload"}
    assert event.scope_json["scope"] == "tags"
    assert event.scope_json["action"] == "apply_tags"
    payload = event.scope_json["payload"]
    assert payload["item_ids"] == [str(item1.id), str(item2.id)]
    assert payload["add"] == [
        {"kind": "event", "label": "Sunday Celebration", "entity_id": None},
        {"kind": "action", "label": "baptism", "entity_id": None},
    ]
    assert payload["remove"] == []
    assert len(payload["added"]) == 4
    assert payload["removed"] == []
    assert event.before_json is not None and event.after_json is not None
    assert event.before_json["items"][str(item1.id)] == []
    assert event.before_json["items"][str(item2.id)] == []
    after_item1 = event.after_json["items"][str(item1.id)]
    assert {(t["kind"], t["label"], t["entity_id"]) for t in after_item1} == {
        ("event", "Sunday Celebration", None),
        ("action", "baptism", None),
    }
    assert all(t["id"] for t in after_item1)
    assert event.undo_of_id is None and event.undone_by_id is None


def test_remove_tags_are_idempotent_and_one_event_per_call(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    first = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="event", label="Sunday Celebration")],
        remove=[],
    )
    assert len(first) == 1
    existing_tag_id = tags_for_item(db_session, item)[0].id

    remove = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="event", label="Sunday Celebration")],
    )
    assert len(remove) == 1
    assert db_session.get(ItemTag, existing_tag_id) is None
    assert tags_for_item(db_session, item) == []
    removed_event = remove[0]
    assert removed_event.scope == "tags"
    assert removed_event.scope_json["payload"]["removed"] == [
        {
            "id": str(existing_tag_id),
            "item_id": str(item.id),
            "kind": "event",
            "label": "Sunday Celebration",
            "entity_id": None,
        }
    ]
    assert removed_event.before_json is not None
    assert len(removed_event.before_json["items"][str(item.id)]) == 1
    assert removed_event.after_json is not None
    assert removed_event.after_json["items"][str(item.id)] == []

    # Removing a missing tag is a valid idempotent no-op action.
    again = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="event", label="Sunday Celebration")],
    )
    assert len(again) == 1
    assert again[0].scope_json["payload"]["removed"] == []
    assert tags_for_item(db_session, item) == []

    # Duplicate add ops and duplicate item ids are idempotent within one request.
    dup = apply_tags(
        db_session,
        regular_member,
        [item.id, item.id, item.id],
        add=[
            TagOp(kind="action", label="baptism"),
            TagOp(kind="action", label=" baptism "),
        ],
        remove=[],
    )
    assert len(dup) == 1
    assert tags_by_key(db_session, item) == {("action", "baptism", None)}
    payload = dup[0].scope_json["payload"]
    assert payload["item_ids"] == [str(item.id)]
    assert payload["add"] == [
        {"kind": "action", "label": "baptism", "entity_id": None}
    ]
    assert len(payload["added"]) == 1


def test_unchanged_idempotent_add_still_records_one_scope_tags_event(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="freeform", label="archive")],
        remove=[],
    )
    second = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="freeform", label="archive")],
        remove=[],
    )
    assert len(second) == 1
    assert tags_by_key(db_session, item) == {("freeform", "archive", None)}
    assert second[0].scope_json["payload"]["added"] == []
    assert len(change_events(db_session)) == 2


def test_only_allowed_kinds_and_entity_existence_are_accepted(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)

    bad_ops = [
        TagOp(kind="freeform", label=" "),
        TagOp(kind="freeform", label=""),
        TagOp(kind="freeform", label=None),
        TagOp(kind="event", label="\t\n"),
        TagOp(kind="not_a_kind", label="x"),
        TagOp(kind="event", label="ok", entity_id=uuid.uuid4()),
        TagOp(kind="person", label="Alice", entity_id=None),
        TagOp(kind="event", label="x" * 501),
        TagOp(kind="freeform", label="nul\x00byte"),
    ]
    for op in bad_ops:
        with pytest.raises(TagValidationError):
            apply_tags(db_session, regular_member, [item.id], add=[op], remove=[])
        assert tags_for_item(db_session, item) == []
        assert change_events(db_session) == []

    # Empty selection and empty operations are rejected.
    with pytest.raises(TagValidationError):
        apply_tags(db_session, regular_member, [], add=[TagOp(kind="event", label="x")], remove=[])
    with pytest.raises(TagValidationError):
        apply_tags(db_session, regular_member, [item.id], add=[], remove=[])

    # Adding and removing the same normalized key in one request is ambiguous.
    with pytest.raises(TagValidationError):
        apply_tags(
            db_session,
            regular_member,
            [item.id],
            add=[TagOp(kind="event", label=" Sunday "), TagOp(kind="action", label="baptism")],
            remove=[TagOp(kind="event", label="Sunday")],
        )
    assert tags_for_item(db_session, item) == []
    assert change_events(db_session) == []


def test_entity_tags_require_active_matching_entity_and_use_canonical_label(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    alice = make_entity(db_session, "person", "Alice Wong")
    speaker = make_entity(db_session, "speaker", "Pastor Mark")
    group = make_entity(db_session, "ministry_group", "Worship Team")
    merged_target = make_entity(db_session, "person", "Bob")
    merged = make_entity(
        db_session,
        "person",
        "Old Bob",
        status="merged",
        merged_into_id=merged_target.id,
    )

    events = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[
            TagOp(kind="person", entity_id=alice.id, label="Ignored Arbitrary Label"),
            TagOp(kind="speaker", entity_id=speaker.id),
            TagOp(kind="ministry_group", entity_id=group.id, label="  arbitrary  "),
        ],
        remove=[],
    )
    assert len(events) == 1
    keys = tags_by_key(db_session, item)
    assert ("person", "Alice Wong", alice.id) in keys
    assert ("speaker", "Pastor Mark", speaker.id) in keys
    assert ("ministry_group", "Worship Team", group.id) in keys
    assert not any(key[1] == "Ignored Arbitrary Label" for key in keys)
    # Canonical labels are stored, never arbitrary input labels.
    for tag in tags_for_item(db_session, item):
        assert tag.label in {"Alice Wong", "Pastor Mark", "Worship Team"}

    # Entity kinds must match, entities must be active/known.
    invalid_ops = [
        TagOp(kind="person", entity_id=speaker.id),
        TagOp(kind="speaker", entity_id=alice.id),
        TagOp(kind="person", entity_id=merged.id),
        TagOp(kind="person", entity_id=uuid.uuid4()),
    ]
    for op in invalid_ops:
        with pytest.raises(TagValidationError):
            apply_tags(db_session, regular_member, [item.id], add=[op], remove=[])

    # Removing by entity id resolves canonical label and removes the row.
    remove_event = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="person", entity_id=alice.id)],
    )
    assert len(remove_event) == 1
    assert ("person", "Alice Wong", alice.id) not in tags_by_key(db_session, item)
    assert ("speaker", "Pastor Mark", speaker.id) in tags_by_key(db_session, item)
    assert ("ministry_group", "Worship Team", group.id) in tags_by_key(db_session, item)


def test_renamed_entity_tag_remove_by_id_works_and_links_untouched(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    alice = make_entity(db_session, "person", "Alice")
    make_link(db_session, regular_member, [item])
    before_links = all_link_snapshot(db_session)

    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )
    alice.name = "Alice Wong"
    db_session.flush()

    events = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="person", entity_id=alice.id)],
    )
    assert len(events) == 1
    event = events[0]
    assert event.scope == "tags"
    assert tags_for_item(db_session, item) == []
    assert event.before_json is not None and event.after_json is not None
    before_tags = event.before_json["items"][str(item.id)]
    assert len(before_tags) == 1
    assert before_tags[0]["label"] == "Alice"  # stored legacy label
    assert before_tags[0]["entity_id"] == str(alice.id)
    assert event.after_json["items"][str(item.id)] == []
    assert event.scope_json["payload"]["removed"] == before_tags
    assert all_link_snapshot(db_session) == before_links


def test_renamed_entity_add_reconciles_label_without_duplicate(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    alice = make_entity(db_session, "person", "Alice")
    make_link(db_session, regular_member, [item])
    before_links = all_link_snapshot(db_session)
    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )
    original_tag = tags_for_item(db_session, item)[0]
    alice.name = "Alice Wong"
    db_session.flush()

    events = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )
    assert len(events) == 1
    event = events[0]
    tags = tags_for_item(db_session, item)
    assert len(tags) == 1
    assert tags[0].id == original_tag.id
    assert tags[0].label == "Alice Wong"
    assert tags[0].entity_id == alice.id
    assert event.before_json is not None and event.after_json is not None
    assert event.before_json["items"][str(item.id)][0]["label"] == "Alice"
    assert event.after_json["items"][str(item.id)][0]["label"] == "Alice Wong"
    payload = event.scope_json["payload"]
    assert payload["added"] == []
    assert payload["removed"] == []
    assert payload["updated"] == [
        {
            "before": {
                "id": str(original_tag.id),
                "item_id": str(item.id),
                "kind": "person",
                "label": "Alice",
                "entity_id": str(alice.id),
            },
            "after": {
                "id": str(original_tag.id),
                "item_id": str(item.id),
                "kind": "person",
                "label": "Alice Wong",
                "entity_id": str(alice.id),
            },
        }
    ]
    assert all_link_snapshot(db_session) == before_links

    # Search still resolves the entity tag immediately after reconciliation.
    hits = SearchService(db_session, FakeAnalyzer()).search(
        SearchQuery(person_ids=[alice.id]), actor=regular_member
    )
    assert [hit.item.id for hit in hits.items] == [item.id]

    # A repeated add is a pure idempotent no-op and still records one event.
    again = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )
    assert len(again) == 1
    assert len(tags_for_item(db_session, item)) == 1
    assert again[0].scope_json["payload"]["added"] == []
    assert again[0].scope_json["payload"]["updated"] == []


def test_merged_entity_tag_remove_by_id_works_but_add_rejected(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    source = make_entity(db_session, "person", "Old Bob")
    target = make_entity(db_session, "person", "Bob")
    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=source.id)],
        remove=[],
    )
    source.status = "merged"
    source.merged_into_id = target.id
    db_session.flush()

    # Removing a tag for a now-merged/inactive entity still works by id.
    removed = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="person", entity_id=source.id)],
    )
    assert len(removed) == 1
    assert tags_for_item(db_session, item) == []
    assert removed[0].scope_json["payload"]["removed"][0]["label"] == "Old Bob"
    assert removed[0].scope_json["payload"]["removed"][0]["entity_id"] == str(source.id)

    # Adding by a merged entity id is still a clear validation error.
    events_before = len(change_events(db_session))
    with pytest.raises(TagValidationError):
        apply_tags(
            db_session,
            regular_member,
            [item.id],
            add=[TagOp(kind="person", entity_id=source.id)],
            remove=[],
        )
    assert tags_for_item(db_session, item) == []
    assert len(change_events(db_session)) == events_before

    # The canonical active target remains addable.
    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=target.id)],
        remove=[],
    )
    assert tags_by_key(db_session, item) == {("person", "Bob", target.id)}


def test_entity_add_reconciles_legacy_duplicate_rows_for_same_entity(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    alice = make_entity(db_session, "person", "Alice")
    old_row = ItemTag(
        item_id=item.id, kind="person", label="Old Alice", entity_id=alice.id
    )
    canonical_row = ItemTag(
        item_id=item.id, kind="person", label="Alice", entity_id=alice.id
    )
    db_session.add_all([old_row, canonical_row])
    db_session.flush()

    events = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="person", entity_id=alice.id)],
        remove=[],
    )
    assert len(events) == 1
    event = events[0]
    tags = tags_for_item(db_session, item)
    assert len(tags) == 1
    assert tags[0].id == canonical_row.id
    assert tags[0].label == "Alice"
    assert len(event.before_json["items"][str(item.id)]) == 2
    assert len(event.after_json["items"][str(item.id)]) == 1
    assert [entry["id"] for entry in event.scope_json["payload"]["removed"]] == [
        str(old_row.id)
    ]
    assert event.scope_json["payload"]["added"] == []
    assert event.scope_json["payload"]["updated"] == []

    # And removing by id is no longer ambiguous.
    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="person", entity_id=alice.id)],
    )
    assert tags_for_item(db_session, item) == []


def test_unicode_and_edge_trimmed_labels_are_preserved(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    events = apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[
            TagOp(kind="event", label="  主日崇拜  "),
            TagOp(kind="action", label="  洗礼  "),
            TagOp(kind="moment", label="  worship  session  "),
        ],
        remove=[],
    )
    assert len(events) == 1
    assert ("event", "主日崇拜", None) in tags_by_key(db_session, item)
    assert ("action", "洗礼", None) in tags_by_key(db_session, item)
    # Edge whitespace trimmed; internal content preserved exactly.
    assert ("moment", "worship  session", None) in tags_by_key(db_session, item)

    # Removing works with the same trimmed Unicode label.
    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[],
        remove=[TagOp(kind="event", label=" 主日崇拜 ")],
    )
    assert ("event", "主日崇拜", None) not in tags_by_key(db_session, item)
    assert ("action", "洗礼", None) in tags_by_key(db_session, item)


def test_invalid_item_selection_rejects_without_mutating(
    db_session: Session,
    regular_member: User,
) -> None:
    ready = make_item(db_session)
    indexing = make_item(db_session, status=DriveItemStatus.indexing.value)
    trashed = make_item(db_session, status=DriveItemStatus.trashed.value)
    deleted = make_item(db_session, status=DriveItemStatus.deleted.value)
    existing = apply_tags(
        db_session,
        regular_member,
        [ready.id],
        add=[TagOp(kind="event", label="Existing")],
        remove=[],
    )
    assert len(existing) == 1
    events_before = len(change_events(db_session))
    tags_before = tags_for_item(db_session, ready)

    with pytest.raises(TagItemNotFoundError):
        apply_tags(
            db_session,
            regular_member,
            [ready.id, uuid.uuid4()],
            add=[TagOp(kind="action", label="baptism")],
            remove=[],
        )

    for not_ready in (indexing, trashed, deleted):
        with pytest.raises(TagItemNotReadyError):
            apply_tags(
                db_session,
                regular_member,
                [ready.id, not_ready.id],
                add=[TagOp(kind="action", label="baptism")],
                remove=[],
            )

    # Validation failure is atomic: unchanged valid item, no new tags/events.
    assert tags_for_item(db_session, ready) == tags_before
    assert len(change_events(db_session)) == events_before


def test_validation_failure_is_atomic_after_a_valid_operation(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    with pytest.raises(TagValidationError):
        apply_tags(
            db_session,
            regular_member,
            [item.id],
            add=[
                TagOp(kind="event", label="Valid"),
                TagOp(kind="person", entity_id=uuid.uuid4()),
            ],
            remove=[],
        )
    assert tags_for_item(db_session, item) == []
    assert change_events(db_session) == []


def test_duplicate_items_single_tag_but_multiple_requests_are_one_event_each(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    events = apply_tags(
        db_session,
        regular_member,
        [item.id, item.id],
        add=[
            TagOp(kind="event", label="Sunday"),
            TagOp(kind="event", label="Sunday"),
            TagOp(kind="action", label="baptism"),
        ],
        remove=[],
    )
    assert len(events) == 1
    assert len(tags_for_item(db_session, item)) == 2


def test_permission_matrix_for_apply_tags(db_session: Session) -> None:
    item = make_item(db_session)
    for role in ("maintainer", "leader", "team_member", "regular_member"):
        actor = make_user(db_session, role)
        events = apply_tags(
            db_session,
            actor,
            [item.id],
            add=[TagOp(kind="event", label=f"Event {role}")],
            remove=[],
        )
        assert len(events) == 1
        assert events[0].actor_id == actor.id

    disabled = make_user(db_session, "team_member", status="disabled")
    viewer = User(
        email="viewer@example.org", role="viewer", status="active"
    )
    for actor in (disabled, viewer):
        before_events = len(change_events(db_session))
        before_tags = len(tags_for_item(db_session, item))
        with pytest.raises(Exception) as exc:
            apply_tags(
                db_session,
                actor,
                [item.id],
                add=[TagOp(kind="event", label="Denied")],
                remove=[],
            )
        status_code = getattr(exc.value, "status_code", None)
        assert status_code == 403
        assert len(change_events(db_session)) == before_events
        assert len(tags_for_item(db_session, item)) == before_tags


def test_list_tags_facets(db_session: Session, regular_member: User) -> None:
    item1 = make_item(db_session)
    item2 = make_item(db_session)
    alice = make_entity(db_session, "person", "Alice")
    apply_tags(
        db_session,
        regular_member,
        [item1.id, item2.id],
        add=[TagOp(kind="event", label="Sunday Celebration")],
        remove=[],
    )
    apply_tags(
        db_session,
        regular_member,
        [item1.id],
        add=[
            TagOp(kind="person", entity_id=alice.id),
            TagOp(kind="freeform", label="archive"),
        ],
        remove=[],
    )

    facets = TagService(db_session).list_tags()
    assert all(isinstance(facet, TagFacet) for facet in facets)
    # Unbound-style shorthand also works and returns the same result.
    assert TagService.list_tags(db_session) == facets
    event_only = TagService(db_session).list_tags(kind="event")
    assert [(facet.kind, facet.label) for facet in event_only] == [
        ("event", "Sunday Celebration")
    ]
    assert TagService.list_tags(db_session, kind="event") == event_only
    with pytest.raises(TagValidationError):
        TagService(db_session).list_tags(kind="not_a_kind")
    keyed = {(facet.kind, facet.label, facet.entity_id): facet for facet in facets}
    event_facet = keyed[("event", "Sunday Celebration", None)]
    assert event_facet.item_count == 2
    person_facet = keyed[("person", "Alice", alice.id)]
    assert person_facet.item_count == 1
    freeform_facet = keyed[("freeform", "archive", None)]
    assert freeform_facet.item_count == 1
    assert len(facets) == 3


def test_manual_tag_does_not_create_entities_or_change_annotations_or_confirmed_mapping(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session)
    analyzer = FakeAnalyzer()
    annotation = AutoAnnotation(
        item_id=item.id,
        description="old people holding hands",
        embedding=analyzer.embed_text("old people holding hands"),
        model="fake-caption-v1",
        prompt_version="p1",
        segment_start_s=0.0,
        segment_end_s=2.0,
    )
    db_session.add(annotation)
    person = make_entity(db_session, "person", "Alice")
    cluster = FaceCluster(
        status=FaceClusterStatus.confirmed.value,
        entity_id=person.id,
    )
    db_session.add(cluster)
    db_session.flush()
    face = FaceObservation(
        item_id=item.id,
        frame_time_s=1.0,
        bbox_json={"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
        det_score=0.99,
        embedding=deterministic_vector(b"face", FACE_EMBEDDING_DIM),
        model="fake-face-v1",
    )
    db_session.add(face)
    db_session.flush()
    db_session.add(FaceClusterMember(cluster_id=cluster.id, observation_id=face.id))
    db_session.flush()

    entity_count_before = db_session.scalar(select(func.count()).select_from(MasterEntity))
    annotations_before = [
        (a.id, a.description, a.segment_start_s, a.segment_end_s, a.model, a.prompt_version)
        for a in db_session.scalars(select(AutoAnnotation).order_by(AutoAnnotation.id.asc())).all()
    ]
    clusters_before = [
        (c.id, c.status, c.entity_id, c.suggested_entity_id)
        for c in db_session.scalars(select(FaceCluster).order_by(FaceCluster.id.asc())).all()
    ]
    members_before = [
        (m.cluster_id, m.observation_id)
        for m in db_session.scalars(select(FaceClusterMember)).all()
    ]

    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[
            TagOp(kind="event", label="Sunday Celebration"),
            TagOp(kind="action", label="baptism"),
            TagOp(kind="person", entity_id=person.id),
        ],
        remove=[],
    )

    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == entity_count_before
    assert [
        (a.id, a.description, a.segment_start_s, a.segment_end_s, a.model, a.prompt_version)
        for a in db_session.scalars(select(AutoAnnotation).order_by(AutoAnnotation.id.asc())).all()
    ] == annotations_before
    assert [
        (c.id, c.status, c.entity_id, c.suggested_entity_id)
        for c in db_session.scalars(select(FaceCluster).order_by(FaceCluster.id.asc())).all()
    ] == clusters_before
    assert [
        (m.cluster_id, m.observation_id)
        for m in db_session.scalars(select(FaceClusterMember)).all()
    ] == members_before


def test_search_immediately_reflects_manual_event_tag(
    db_session: Session,
    regular_member: User,
) -> None:
    item = make_item(db_session, name="tagged.jpg")
    untagged = make_item(db_session, name="other.jpg")
    analyzer = FakeAnalyzer()
    other_user = make_user(db_session, "team_member")

    # Before tagging the event filter finds nothing.
    before = SearchService(db_session, analyzer).search(
        SearchQuery(event_tags=["sunday celebration"]), actor=other_user
    )
    assert before.items == []

    apply_tags(
        db_session,
        regular_member,
        [item.id],
        add=[TagOp(kind="event", label="Sunday Celebration")],
        remove=[],
    )

    after = SearchService(db_session, analyzer).search(
        SearchQuery(event_tags=["sunday celebration"]), actor=other_user
    )
    assert [hit.item.id for hit in after.items] == [item.id]
    assert untagged.id not in [hit.item.id for hit in after.items]

    # Natural-language/tag query also finds it immediately for regular members.
    tagged_search = SearchService(db_session, analyzer).search(
        SearchQuery(q="Sunday Celebration"), actor=regular_member
    )
    assert item.id in [hit.item.id for hit in tagged_search.items]


def test_record_change_helper_records_standard_context(
    db_session: Session,
    regular_member: User,
) -> None:
    event = record_change(
        db_session,
        regular_member,
        "example_action",
        "tags",
        before={"a": 1},
        after={"a": 2},
        targets=["target-1"],
        payload={"item_ids": ["target-1"]},
    )
    assert event.id is not None
    assert event.scope == "tags"
    assert event.action_type == "example_action"
    assert event.actor_id == regular_member.id
    assert event.before_json == {"a": 1}
    assert event.after_json == {"a": 2}
    assert event.scope_json == {
        "scope": "tags",
        "action": "example_action",
        "payload": {"item_ids": ["target-1"], "targets": ["target-1"]},
    }

    with pytest.raises(ValueError):
        record_change(
            db_session,
            regular_member,
            "bad",
            "audience_links",
            before=None,
            after=None,
            targets=None,
        )


# ---------------------------------------------------------------------------
# API tests
# ---------------------------------------------------------------------------


def test_bulk_tags_api_regular_member_allowed_and_links_untouched(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    session = login_as("regular_member")
    item1 = make_item(db_session, name="a.jpg")
    item2 = make_item(db_session, name="b.jpg")
    link = make_link(db_session, session.user, [item1])
    before_links = all_link_snapshot(db_session)

    response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(item1.id), str(item2.id)],
            "add": [
                {"kind": "event", "label": "Sunday Celebration"},
                {"kind": "action", "label": "baptism"},
            ],
            "remove": [],
        },
        headers=session.csrf_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["change_event_id"]
    assert body["item_ids"] == [str(item1.id), str(item2.id)]
    assert len(body["added"]) == 4
    assert body["removed"] == []
    assert set(body["tags"]) == {str(item1.id), str(item2.id)}
    assert {(t["kind"], t["label"]) for t in body["tags"][str(item1.id)]} == {
        ("event", "Sunday Celebration"),
        ("action", "baptism"),
    }
    assert len(change_events(db_session)) == 1
    assert change_events(db_session)[0].scope == "tags"
    assert all_link_snapshot(db_session) == before_links
    assert link.id is not None

    # Individual remove through the same bulk endpoint.
    remove_response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(item1.id)],
            "add": [],
            "remove": [{"kind": "action", "label": "baptism"}],
        },
        headers=session.csrf_headers,
    )
    assert remove_response.status_code == 200, remove_response.text
    remove_body = remove_response.json()
    assert remove_body["change_event_id"] != body["change_event_id"]
    assert len(remove_body["removed"]) == 1
    assert {(t["kind"], t["label"]) for t in remove_body["tags"][str(item1.id)]} == {
        ("event", "Sunday Celebration")
    }
    assert all_link_snapshot(db_session) == before_links
    assert len(change_events(db_session)) == 2


def test_bulk_tags_api_allowed_for_team_leader_maintainer(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    item = make_item(db_session)
    for role in ("maintainer", "leader", "team_member"):
        session = login_as(role)
        response = client.post(
            "/api/tags/bulk",
            json={
                "item_ids": [str(item.id)],
                "add": [{"kind": "moment", "label": f"{role} moment"}],
                "remove": [],
            },
            headers=session.csrf_headers,
        )
        assert response.status_code == 200, (role, response.text)
        assert ("moment", f"{role} moment", None) in tags_by_key(db_session, item)


def test_bulk_tags_api_permissions_csrf_and_auth(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    item = make_item(db_session)

    anonymous = client.post(
        "/api/tags/bulk",
        json={"item_ids": [str(item.id)], "add": [{"kind": "event", "label": "x"}]},
    )
    assert anonymous.status_code == 401

    session = login_as("team_member")
    missing_csrf = client.post(
        "/api/tags/bulk",
        json={"item_ids": [str(item.id)], "add": [{"kind": "event", "label": "x"}]},
    )
    assert missing_csrf.status_code == 403
    evil_csrf = client.post(
        "/api/tags/bulk",
        json={"item_ids": [str(item.id)], "add": [{"kind": "event", "label": "x"}]},
        headers={"X-CSRF-Token": "evil"},
    )
    assert evil_csrf.status_code == 403

    disabled = login_as("team_member", email="disabled@example.org", status="disabled")
    denied = client.post(
        "/api/tags/bulk",
        json={"item_ids": [str(item.id)], "add": [{"kind": "event", "label": "x"}]},
        headers=disabled.csrf_headers,
    )
    assert denied.status_code == 403
    assert tags_for_item(db_session, item) == []
    assert change_events(db_session) == []


def test_bulk_tags_api_validation_errors_and_no_link_fields(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    session = login_as("regular_member")
    item = make_item(db_session)
    indexing = make_item(db_session, status=DriveItemStatus.indexing.value)
    alice = make_entity(db_session, "person", "Alice")
    bob = make_entity(db_session, "speaker", "Bob")

    cases: list[tuple[int, dict[str, Any], str | None]] = [
        (
            422,
            {"item_ids": [str(item.id)], "add": [{"kind": "freeform", "label": "   "}]},
            "invalid_tag",
        ),
        (
            422,
            {"item_ids": [str(item.id)], "add": [{"kind": "not_a_kind", "label": "x"}]},
            None,
        ),
        (
            422,
            {"item_ids": [str(item.id)], "add": [{"kind": "event", "label": "x", "entity_id": str(alice.id)}]},
            "invalid_tag",
        ),
        (
            422,
            {"item_ids": [str(item.id)], "add": [{"kind": "person", "entity_id": str(bob.id)}]},
            "invalid_tag",
        ),
        (
            422,
            {"item_ids": [str(item.id)], "add": []},
            "invalid_tag",
        ),
        (
            422,
            {"item_ids": [], "add": [{"kind": "event", "label": "x"}]},
            None,
        ),
        (
            422,
            {
                "item_ids": [str(item.id)],
                "add": [{"kind": "event", "label": "x"}],
                "link_id": str(uuid.uuid4()),
            },
            None,
        ),
        (
            422,
            {
                "item_ids": [str(item.id)],
                "add": [{"kind": "event", "label": "x", "actor_id": str(session.user.id)}],
            },
            None,
        ),
        (
            404,
            {"item_ids": [str(uuid.uuid4())], "add": [{"kind": "event", "label": "x"}]},
            "item_not_found",
        ),
        (
            409,
            {"item_ids": [str(indexing.id)], "add": [{"kind": "event", "label": "x"}]},
            "item_not_ready",
        ),
    ]
    for status_code, payload, expected_code in cases:
        response = client.post(
            "/api/tags/bulk", json=payload, headers=session.csrf_headers
        )
        assert response.status_code == status_code, (payload, response.text)
        if expected_code is not None:
            detail = response.json()["detail"]
            assert detail["code"] == expected_code
            assert detail["message"]

    assert tags_for_item(db_session, item) == []
    assert tags_for_item(db_session, indexing) == []
    assert change_events(db_session) == []


def test_tags_api_lists_facets_and_search_immediately_finds_tagged_item(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    session = login_as("regular_member")
    item = make_item(db_session, name="service.jpg")

    response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(item.id)],
            "add": [{"kind": "event", "label": "Sunday Celebration"}],
            "remove": [],
        },
        headers=session.csrf_headers,
    )
    assert response.status_code == 200, response.text

    # Regular member can search immediately after tagging.
    search = client.post(
        "/api/search",
        json={"event_tags": ["sunday celebration"]},
        headers=session.csrf_headers,
    )
    assert search.status_code == 200, search.text
    assert [entry["id"] for entry in search.json()["items"]] == [str(item.id)]
    assert search.json()["items"][0]["events"] == ["Sunday Celebration"]

    facets = client.get("/api/tags")
    assert facets.status_code == 200, facets.text
    body = facets.json()
    assert body["tags"] == [
        {
            "kind": "event",
            "label": "Sunday Celebration",
            "entity_id": None,
            "item_count": 1,
        }
    ]

    assert client.get("/api/tags").status_code == 200
    client.cookies.clear()
    assert client.get("/api/tags").status_code == 401


def test_tags_api_kind_filter_and_validation(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    session = login_as("regular_member")
    item = make_item(db_session)
    response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(item.id)],
            "add": [
                {"kind": "event", "label": "Sunday Celebration"},
                {"kind": "action", "label": "baptism"},
            ],
            "remove": [],
        },
        headers=session.csrf_headers,
    )
    assert response.status_code == 200, response.text

    event_facets = client.get("/api/tags", params={"kind": "event"})
    assert event_facets.status_code == 200, event_facets.text
    assert event_facets.json()["tags"] == [
        {
            "kind": "event",
            "label": "Sunday Celebration",
            "entity_id": None,
            "item_count": 1,
        }
    ]
    invalid = client.get("/api/tags", params={"kind": "not_a_kind"})
    assert invalid.status_code == 422


def test_bulk_tags_api_entity_ops_and_unicode(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    session = login_as("regular_member")
    item = make_item(db_session)
    alice = make_entity(db_session, "person", "陳美玲")

    response = client.post(
        "/api/tags/bulk",
        json={
            "item_ids": [str(item.id)],
            "add": [
                {"kind": "person", "entity_id": str(alice.id), "label": "ignored"},
                {"kind": "event", "label": "主日崇拜"},
            ],
            "remove": [],
        },
        headers=session.csrf_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    keys = {(t["kind"], t["label"], t["entity_id"]) for t in body["tags"][str(item.id)]}
    assert ("person", "陳美玲", str(alice.id)) in keys
    assert ("event", "主日崇拜", None) in keys
