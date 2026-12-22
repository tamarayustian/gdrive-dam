"""Stored entity-tag relabel/dedupe helpers shared by rename and undo."""

from __future__ import annotations

import uuid
from collections import defaultdict

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import ItemTag, ItemTagKind, MasterEntity

ENTITY_TAG_KINDS = frozenset(
    {
        ItemTagKind.person.value,
        ItemTagKind.speaker.value,
        ItemTagKind.ministry_group.value,
    }
)


def entity_tags_for_entity(db: Session, entity_id: uuid.UUID) -> list[ItemTag]:
    return list(
        db.scalars(
            select(ItemTag).where(
                ItemTag.kind.in_(sorted(ENTITY_TAG_KINDS)),
                ItemTag.entity_id == entity_id,
            )
        ).all()
    )


def merge_and_relabel_entity_tags(
    db: Session, tags: list[ItemTag], canonical_name: str
) -> None:
    """Relabel entity tags to ``canonical_name`` with deterministic dedupe.

    The unique index on ``(item_id, kind, label, entity_id)`` means two rows
    that would collapse to the same canonical label must be merged: extras are
    deleted first (flush), then keepers are relabelled. Prefer an existing
    canonical row, then a row with creator provenance, then stable id order.
    """

    if not tags:
        return
    groups: dict[tuple[uuid.UUID, str], list[ItemTag]] = defaultdict(list)
    for tag in tags:
        groups[(tag.item_id, tag.kind)].append(tag)
    to_delete: list[ItemTag] = []
    keepers: list[ItemTag] = []
    for group in groups.values():
        ordered = sorted(
            group,
            key=lambda tag: (
                0 if tag.label == canonical_name else 1,
                0 if tag.created_by_id is not None else 1,
                str(tag.id),
            ),
        )
        keep = ordered[0]
        extras = ordered[1:]
        if keep.created_by_id is None:
            inherited = next(
                (tag.created_by_id for tag in extras if tag.created_by_id is not None),
                None,
            )
            if inherited is not None:
                keep.created_by_id = inherited
        to_delete.extend(extras)
        keepers.append(keep)
    if to_delete:
        db.execute(delete(ItemTag).where(ItemTag.id.in_([tag.id for tag in to_delete])))
        db.flush()
    for tag in keepers:
        if tag.label != canonical_name:
            tag.label = canonical_name
    db.flush()


__all__ = [
    "ENTITY_TAG_KINDS",
    "entity_tags_for_entity",
    "merge_and_relabel_entity_tags",
]
