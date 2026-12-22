"""Manual descriptive tagging service.

Tags are the only human descriptive data owned by this module. They are
independent from audience links: nothing here reads or mutates
``audience_links`` or ``audience_link_items``. Events/actions/moments/freeform
values are plain labels; person/speaker/ministry_group tags reference an active
``master_entities`` row of the matching kind and always store its canonical
name. Every valid ``apply_tags`` call records exactly one ``ChangeEvent`` with
scope ``tags`` through :func:`app.services.history.record_change`.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    ChangeEvent,
    ChangeScope,
    DriveItem,
    DriveItemStatus,
    EntityStatus,
    ItemTag,
    ItemTagKind,
    MasterEntity,
    User,
)
from app.permissions import require_capability
from app.services.history import record_change

TagKind = Literal[
    "event", "action", "moment", "freeform", "person", "speaker", "ministry_group"
]

LABEL_KINDS = frozenset(
    {
        ItemTagKind.event.value,
        ItemTagKind.action.value,
        ItemTagKind.moment.value,
        ItemTagKind.freeform.value,
    }
)
ENTITY_KINDS = frozenset(
    {
        ItemTagKind.person.value,
        ItemTagKind.speaker.value,
        ItemTagKind.ministry_group.value,
    }
)
ALLOWED_TAG_KINDS = LABEL_KINDS | ENTITY_KINDS
MAX_LABEL_LENGTH = 500
TAGS_ACTION = "apply_tags"


class TagValidationError(ValueError):
    """Invalid tag operation, entity reference or selection."""

    code = "invalid_tag"
    status_code = 422

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code


class TagNotFoundError(TagValidationError):
    """A selected item id does not exist."""

    code = "item_not_found"
    status_code = 404


class TagItemNotFoundError(TagNotFoundError):
    """Alias kept explicit for callers selecting tags on missing items."""


class TagItemNotReadyError(TagValidationError):
    """A selected item exists but is not in the ``ready`` state."""

    code = "item_not_ready"
    status_code = 409


@dataclass(frozen=True)
class TagOp:
    """One tag mutation: descriptive label or master-entity reference.

    The class intentionally performs no I/O or validation in ``__init__`` so
    callers (including the HTTP layer) can pass raw values through
    :func:`apply_tags` and receive a uniform :class:`TagValidationError`.
    """

    kind: str
    label: str | None = None
    entity_id: uuid.UUID | None = None


@dataclass(frozen=True)
class _NormalizedTagOp:
    kind: str
    label: str
    entity_id: uuid.UUID | None

    @property
    def key(self) -> tuple[str, str, uuid.UUID | None]:
        return (self.kind, self.label, self.entity_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "entity_id": str(self.entity_id) if self.entity_id else None,
        }


@dataclass(frozen=True)
class TagFacet:
    """A distinct tag value with the number of items carrying it."""

    kind: str
    label: str
    entity_id: uuid.UUID | None
    item_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "entity_id": str(self.entity_id) if self.entity_id else None,
            "item_count": self.item_count,
        }


def _coerce_uuid(value: Any, *, field: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if isinstance(value, str):
        try:
            return uuid.UUID(value)
        except ValueError:
            pass
    raise TagValidationError(f"{field} must be a valid UUID")


def _coerce_sequence(value: Any, *, field: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    raise TagValidationError(f"{field} must be a list")


def _normalize_label(raw: Any, *, kind: str) -> str:
    if not isinstance(raw, str):
        raise TagValidationError(f"{kind} tag requires a non-empty label")
    cleaned = raw.strip()
    if not cleaned:
        raise TagValidationError(f"{kind} tag requires a non-empty label")
    if "\x00" in cleaned:
        raise TagValidationError(f"{kind} tag label must not contain NUL bytes")
    if len(cleaned) > MAX_LABEL_LENGTH:
        raise TagValidationError(
            f"{kind} tag label must be at most {MAX_LABEL_LENGTH} characters"
        )
    return cleaned


def _validate_op_shape(op: Any, *, field: str) -> tuple[str, str | None, uuid.UUID | None]:
    if not isinstance(op, TagOp):
        raise TagValidationError(f"{field} entries must be TagOp values")
    raw_kind = op.kind.value if isinstance(op.kind, ItemTagKind) else op.kind
    if not isinstance(raw_kind, str) or raw_kind not in ALLOWED_TAG_KINDS:
        raise TagValidationError(f"unsupported tag kind: {op.kind!r}")
    kind = raw_kind
    if kind in LABEL_KINDS:
        if op.entity_id is not None:
            raise TagValidationError(f"{kind} tag does not accept an entity_id")
        return kind, _normalize_label(op.label, kind=kind), None
    # Entity kinds always resolve their label from the canonical entity name;
    # a caller-provided label is ignored rather than trusted.
    if op.entity_id is None:
        raise TagValidationError(f"{kind} tag requires an entity_id")
    entity_id = _coerce_uuid(op.entity_id, field=f"{kind} entity_id")
    return kind, None, entity_id


def _normalize_ops(
    db: Session, ops: Any, *, field: str
) -> list[_NormalizedTagOp]:
    raw_ops = _coerce_sequence(ops, field=field)
    staged: list[tuple[str, str | None, uuid.UUID | None]] = [
        _validate_op_shape(op, field=field) for op in raw_ops
    ]

    entity_ids = {entity_id for _, _, entity_id in staged if entity_id is not None}
    entities: dict[uuid.UUID, MasterEntity] = {}
    if entity_ids:
        for entity in db.scalars(
            select(MasterEntity).where(MasterEntity.id.in_(entity_ids))
        ).all():
            entities[entity.id] = entity

    normalized: list[_NormalizedTagOp] = []
    seen: set[tuple[str, str, uuid.UUID | None]] = set()
    for kind, label, entity_id in staged:
        if kind in ENTITY_KINDS:
            assert entity_id is not None
            entity = entities.get(entity_id)
            if entity is None:
                raise TagValidationError(f"{kind} entity not found: {entity_id}")
            if entity.status != EntityStatus.active.value:
                raise TagValidationError(
                    f"{kind} entity is not active: {entity_id}"
                )
            if entity.kind != kind:
                raise TagValidationError(
                    f"entity {entity_id} has kind {entity.kind!r}, expected {kind!r}"
                )
            canonical = entity.name.strip() if isinstance(entity.name, str) else ""
            if not canonical:
                raise TagValidationError(
                    f"{kind} entity has no canonical name: {entity_id}"
                )
            if len(canonical) > MAX_LABEL_LENGTH:
                raise TagValidationError(
                    f"{kind} entity name must be at most {MAX_LABEL_LENGTH} characters"
                )
            norm = _NormalizedTagOp(kind=kind, label=canonical, entity_id=entity_id)
        else:
            assert label is not None
            norm = _NormalizedTagOp(kind=kind, label=label, entity_id=None)
        if norm.key in seen:
            continue
        seen.add(norm.key)
        normalized.append(norm)
    return normalized


def _tag_snapshot(tag: ItemTag) -> dict[str, Any]:
    return {
        "id": str(tag.id),
        "item_id": str(tag.item_id),
        "kind": tag.kind,
        "label": tag.label,
        "entity_id": str(tag.entity_id) if tag.entity_id else None,
    }


def _load_tags_by_item(
    db: Session, item_ids: list[uuid.UUID]
) -> dict[uuid.UUID, list[ItemTag]]:
    by_item: dict[uuid.UUID, list[ItemTag]] = defaultdict(list)
    if not item_ids:
        return by_item
    rows = db.scalars(
        select(ItemTag).where(ItemTag.item_id.in_(item_ids))
    ).all()
    for tag in rows:
        by_item[tag.item_id].append(tag)
    for tags in by_item.values():
        tags.sort(
            key=lambda tag: (
                tag.kind,
                tag.label,
                str(tag.entity_id) if tag.entity_id else "",
                str(tag.id),
            )
        )
    return by_item


def _tags_snapshot(
    tags_by_item: dict[uuid.UUID, list[ItemTag]],
    item_ids: list[uuid.UUID],
) -> dict[str, Any]:
    return {
        "items": {
            str(item_id): [
                _tag_snapshot(tag) for tag in tags_by_item.get(item_id, [])
            ]
            for item_id in item_ids
        }
    }


def _validate_items(
    db: Session, item_ids: list[uuid.UUID]
) -> dict[uuid.UUID, DriveItem]:
    items = {
        item.id: item
        for item in db.scalars(
            select(DriveItem).where(DriveItem.id.in_(item_ids))
        ).all()
    }
    missing = [item_id for item_id in item_ids if item_id not in items]
    if missing:
        raise TagItemNotFoundError(
            "Item not found: " + ", ".join(str(item_id) for item_id in missing)
        )
    not_ready = [
        item_id
        for item_id in item_ids
        if items[item_id].status != DriveItemStatus.ready.value
    ]
    if not_ready:
        raise TagItemNotReadyError(
            "Item is not ready for tagging: "
            + ", ".join(str(item_id) for item_id in not_ready)
        )
    return items


def apply_tags(
    db: Session,
    actor: User,
    item_ids: list[uuid.UUID],
    add: list[TagOp],
    remove: list[TagOp],
) -> list[ChangeEvent]:
    """Apply one atomic manual tag action to a selection of ready items.

    Validation happens completely before any row is written: unsupported
    kinds, blank/oversized labels, invalid or inactive entities, missing or
    non-ready items, empty selections/ops and add/remove conflicts all raise
    :class:`TagValidationError` (with narrower subclasses carrying HTTP status
    hints) without touching tags or history.

    Duplicate selected ids and duplicate add/remove operations are idempotent;
    adding an existing tag or removing an absent tag is a valid no-op. One
    ``ChangeEvent`` with scope ``tags`` is recorded per call. The caller owns
    the transaction; this function flushes but never commits.
    """
    require_capability("edit_library", actor)

    raw_item_ids = _coerce_sequence(item_ids, field="item_ids")
    if not raw_item_ids:
        raise TagValidationError("item_ids must not be empty")
    normalized_item_ids: list[uuid.UUID] = []
    seen_item_ids: set[uuid.UUID] = set()
    for raw_id in raw_item_ids:
        item_id = _coerce_uuid(raw_id, field="item id")
        if item_id not in seen_item_ids:
            seen_item_ids.add(item_id)
            normalized_item_ids.append(item_id)

    normalized_add = _normalize_ops(db, add, field="add")
    normalized_remove = _normalize_ops(db, remove, field="remove")
    if not normalized_add and not normalized_remove:
        raise TagValidationError("at least one add or remove operation is required")

    add_keys = {op.key for op in normalized_add}
    remove_keys = {op.key for op in normalized_remove}
    if add_keys & remove_keys:
        raise TagValidationError("cannot add and remove the same tag in one request")

    items = _validate_items(db, normalized_item_ids)

    existing = _load_tags_by_item(db, normalized_item_ids)
    before = _tags_snapshot(existing, normalized_item_ids)

    to_remove: list[ItemTag] = []
    removed_snapshots: list[dict[str, Any]] = []
    new_tags: list[ItemTag] = []
    for item_id in normalized_item_ids:
        item = items[item_id]
        item_existing = existing.get(item_id, [])
        by_key = {
            (tag.kind, tag.label, tag.entity_id): tag for tag in item_existing
        }
        for op in normalized_remove:
            tag = by_key.pop(op.key, None)
            if tag is None:
                continue
            removed_snapshots.append(_tag_snapshot(tag))
            to_remove.append(tag)
        for op in normalized_add:
            if op.key in by_key:
                continue
            tag = ItemTag(
                item_id=item.id,
                kind=op.kind,
                label=op.label,
                entity_id=op.entity_id,
                created_by_id=actor.id,
            )
            by_key[op.key] = tag
            new_tags.append(tag)

    if to_remove:
        for tag in to_remove:
            db.delete(tag)
    if new_tags:
        db.add_all(new_tags)
    if to_remove or new_tags:
        db.flush()

    after_tags = _load_tags_by_item(db, normalized_item_ids)
    after = _tags_snapshot(after_tags, normalized_item_ids)
    added_snapshots = [_tag_snapshot(tag) for tag in new_tags]

    payload = {
        "item_ids": [str(item_id) for item_id in normalized_item_ids],
        "add": [op.as_dict() for op in normalized_add],
        "remove": [op.as_dict() for op in normalized_remove],
        "added": added_snapshots,
        "removed": removed_snapshots,
    }
    event = record_change(
        db,
        actor,
        TAGS_ACTION,
        ChangeScope.tags.value,
        before=before,
        after=after,
        targets=[str(item_id) for item_id in normalized_item_ids],
        payload=payload,
    )
    return [event]


class TagService:
    """Read-only tag helpers (facets for filter/UI pickers)."""

    def __init__(self, db: Session | None = None) -> None:
        self.db = db

    def list_tags(
        self,
        db: Session | None = None,
        *,
        kind: str | None = None,
    ) -> list[TagFacet]:
        # Support both TagService(db).list_tags() and the unbound-style
        # TagService.list_tags(db) shorthand used in interface notes.
        if isinstance(self, Session):
            session = self
        elif db is not None:
            session = db
        elif isinstance(getattr(self, "db", None), Session):
            session = self.db  # type: ignore[assignment]
        else:
            raise TypeError("TagService.list_tags requires a database session")

        query = (
            select(
                ItemTag.kind,
                ItemTag.label,
                ItemTag.entity_id,
                func.count(func.distinct(ItemTag.item_id)).label("item_count"),
            )
            .group_by(ItemTag.kind, ItemTag.label, ItemTag.entity_id)
            .order_by(
                ItemTag.kind.asc(),
                func.lower(ItemTag.label).asc(),
                ItemTag.label.asc(),
                ItemTag.entity_id.asc().nulls_first(),
            )
        )
        if kind is not None:
            query = query.where(ItemTag.kind == kind)
        rows = session.execute(query).all()
        return [
            TagFacet(
                kind=row.kind,
                label=row.label,
                entity_id=row.entity_id,
                item_count=int(row.item_count),
            )
            for row in rows
        ]


__all__ = [
    "ALLOWED_TAG_KINDS",
    "ENTITY_KINDS",
    "LABEL_KINDS",
    "TAGS_ACTION",
    "TagFacet",
    "TagItemNotFoundError",
    "TagItemNotReadyError",
    "TagKind",
    "TagNotFoundError",
    "TagOp",
    "TagService",
    "TagValidationError",
    "apply_tags",
]
