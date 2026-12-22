"""Human-approved master identities and face cluster mapping.

Entities are never deleted: a merge marks the source ``merged`` and points its
``merged_into_id`` at an active canonical target of the same kind while keeping
the old name (and any prior aliases) as aliases on the target. Face clusters are
only ever mapped by an explicit human action; nothing here auto-names a person
or auto-confirms a cluster. Every successful mutation records exactly one
``ChangeEvent`` with scope ``master_mapping`` through
:func:`app.services.history.record_change` inside the caller's transaction.
Audience link tables are never read or mutated by this module.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.models import (
    ChangeEvent,
    ChangeScope,
    EntityAlias,
    EntityKind,
    EntityStatus,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
    ItemTag,
    ItemTagKind,
    MasterEntity,
    User,
)
from app.permissions import require_capability
from app.services.bbox import serialize_bbox
from app.services.entity_tags import (
    entity_tags_for_entity,
    merge_and_relabel_entity_tags,
)
from app.services.face_clustering import acquire_candidate_cluster_lock
from app.services.history import record_change

MASTER_MAPPING_SCOPE = ChangeScope.master_mapping.value
ENTITY_KINDS = frozenset(kind.value for kind in EntityKind)
ENTITY_TAG_KINDS = frozenset(
    {
        ItemTagKind.person.value,
        ItemTagKind.speaker.value,
        ItemTagKind.ministry_group.value,
    }
)
CLUSTER_STATUSES = frozenset(status.value for status in FaceClusterStatus)
MAX_ENTITY_NAME_LENGTH = 255

ENTITY_CREATED_ACTION = "create_entity"
ENTITY_RENAMED_ACTION = "rename_entity"
ENTITY_MERGED_ACTION = "merge_entities"
CLUSTER_CONFIRMED_ACTION = "confirm_cluster"
CLUSTER_ASSIGNED_ACTION = "assign_cluster"
CLUSTER_IGNORED_ACTION = "ignore_cluster"
CLUSTER_SPLIT_ACTION = "split_cluster"


class EntityError(ValueError):
    """Base error with HTTP status/code hints for entity mapping operations."""

    code = "entity_error"
    status_code = 422

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        existing_id: uuid.UUID | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.existing_id = existing_id
        self.extra: dict[str, Any] = dict(extra or {})
        if existing_id is not None:
            self.extra.setdefault("existing_id", str(existing_id))


class EntityValidationError(EntityError):
    code = "invalid_entity"
    status_code = 422


class EntityNotFoundError(EntityError):
    code = "entity_not_found"
    status_code = 404


class FaceClusterNotFoundError(EntityNotFoundError):
    code = "cluster_not_found"


class EntityConflictError(EntityError):
    code = "entity_conflict"
    status_code = 409


@dataclass(frozen=True)
class ResolvedEntity:
    """Active canonical entity plus accumulated aliases."""

    entity: MasterEntity
    aliases: tuple[str, ...]

    @property
    def id(self) -> uuid.UUID:
        return self.entity.id

    @property
    def kind(self) -> str:
        return self.entity.kind

    @property
    def name(self) -> str:
        return self.entity.name

    @property
    def status(self) -> str:
        return self.entity.status


@dataclass(frozen=True)
class EntityMutationResult:
    entity: MasterEntity
    event: ChangeEvent
    source: MasterEntity | None = None


@dataclass(frozen=True)
class ClusterMutationResult:
    cluster: FaceCluster
    event: ChangeEvent
    entity: MasterEntity | None = None


@dataclass(frozen=True)
class SplitClusterResult:
    cluster: FaceCluster
    new_cluster: FaceCluster
    moved_observation_ids: list[uuid.UUID]
    event: ChangeEvent


# ---------------------------------------------------------------------------
# Validation / resolution helpers
# ---------------------------------------------------------------------------


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


def _coerce_uuid(value: Any, *, field: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if isinstance(value, str):
        try:
            return uuid.UUID(value)
        except ValueError:
            pass
    raise EntityValidationError(f"{field} must be a valid UUID")


def _normalize_kind(kind: Any) -> str:
    value = kind.value if isinstance(kind, EntityKind) else kind
    if not isinstance(value, str) or value not in ENTITY_KINDS:
        raise EntityValidationError(f"unsupported entity kind: {kind!r}")
    return value


def _normalize_name(name: Any, *, field: str = "name") -> str:
    if not isinstance(name, str):
        raise EntityValidationError(f"{field} must be a non-empty string")
    cleaned = name.strip()
    if not cleaned:
        raise EntityValidationError(f"{field} must not be empty")
    if "\x00" in cleaned:
        raise EntityValidationError(f"{field} must not contain NUL bytes")
    if len(cleaned) > MAX_ENTITY_NAME_LENGTH:
        raise EntityValidationError(
            f"{field} must be at most {MAX_ENTITY_NAME_LENGTH} characters"
        )
    return cleaned


def _resolve_from_map(
    by_id: dict[uuid.UUID, MasterEntity], entity_id: uuid.UUID | None
) -> MasterEntity | None:
    seen: set[uuid.UUID] = set()
    current = by_id.get(entity_id) if entity_id is not None else None
    while current is not None:
        if current.id in seen:
            return None
        seen.add(current.id)
        if current.status == EntityStatus.merged.value:
            if current.merged_into_id is None:
                return None
            current = by_id.get(current.merged_into_id)
            continue
        if current.status != EntityStatus.active.value:
            return None
        return current
    return None


def _load_entity_state(
    db: Session,
) -> tuple[
    dict[uuid.UUID, MasterEntity],
    dict[uuid.UUID, MasterEntity | None],
    dict[uuid.UUID, set[str]],
]:
    entities = list(db.scalars(select(MasterEntity)).all())
    by_id = {entity.id: entity for entity in entities}
    resolved = {entity.id: _resolve_from_map(by_id, entity.id) for entity in entities}
    aliases: dict[uuid.UUID, set[str]] = defaultdict(set)
    for row in db.scalars(select(EntityAlias)).all():
        canonical = resolved.get(row.entity_id)
        if canonical is not None:
            aliases[canonical.id].add(row.alias)
    return by_id, resolved, aliases


def _get_entity(db: Session, entity_id: Any) -> MasterEntity:
    eid = _coerce_uuid(entity_id, field="entity_id")
    entity = db.get(MasterEntity, eid)
    if entity is None:
        raise EntityNotFoundError(f"Entity not found: {eid}")
    return entity


def _get_cluster(db: Session, cluster_id: Any) -> FaceCluster:
    cid = _coerce_uuid(cluster_id, field="cluster_id")
    cluster = db.get(FaceCluster, cid)
    if cluster is None:
        raise FaceClusterNotFoundError(f"Face cluster not found: {cid}")
    return cluster


def _find_active_duplicate(
    db: Session,
    kind: str,
    name: str,
    *,
    exclude_id: uuid.UUID | None = None,
) -> MasterEntity | None:
    query = select(MasterEntity).where(
        MasterEntity.kind == kind,
        MasterEntity.status == EntityStatus.active.value,
        func.lower(MasterEntity.name) == name.lower(),
    )
    if exclude_id is not None:
        query = query.where(MasterEntity.id != exclude_id)
    return db.scalars(query.limit(1)).first()


def _resolve_active_entity(
    db: Session, entity_ref: Any, *, expected_kind: str | None = None
) -> MasterEntity:
    if entity_ref is None:
        raise EntityValidationError("entity id is required")
    eid = _coerce_uuid(entity_ref, field="entity_id")
    entity = db.get(MasterEntity, eid)
    if entity is None:
        raise EntityNotFoundError(f"Entity not found: {eid}")
    by_id, resolved, _ = _load_entity_state(db)
    canonical = resolved.get(eid)
    if canonical is None:
        raise EntityConflictError(
            f"Entity is not active or has no active merge target: {eid}",
            existing_id=eid,
        )
    if expected_kind is not None and canonical.kind != expected_kind:
        raise EntityConflictError(
            f"Entity {canonical.id} has kind {canonical.kind!r}, expected {expected_kind!r}",
            existing_id=canonical.id,
        )
    return canonical


def resolve_entity(db: Session, entity_id: Any) -> ResolvedEntity:
    """Resolve an id (including merged sources) to the active canonical entity."""

    eid = _coerce_uuid(entity_id, field="entity_id")
    by_id, resolved, aliases = _load_entity_state(db)
    canonical = resolved.get(eid)
    if canonical is None:
        raise EntityNotFoundError(f"Entity not found: {eid}")
    return ResolvedEntity(
        entity=canonical,
        aliases=tuple(sorted(aliases.get(canonical.id, set()))),
    )


# ---------------------------------------------------------------------------
# Snapshot helpers (before_json / after_json for Task 9 undo)
# ---------------------------------------------------------------------------


def _entity_snapshot(entity: MasterEntity) -> dict[str, Any]:
    return {
        "id": str(entity.id),
        "kind": entity.kind,
        "name": entity.name,
        "status": entity.status,
        "merged_into_id": str(entity.merged_into_id)
        if entity.merged_into_id
        else None,
        "created_by_id": str(entity.created_by_id) if entity.created_by_id else None,
        "updated_by_id": str(entity.updated_by_id) if entity.updated_by_id else None,
        "created_at": _iso(entity.created_at),
        "updated_at": _iso(entity.updated_at),
    }


def _alias_snapshot(alias: EntityAlias) -> dict[str, Any]:
    return {
        "id": str(alias.id),
        "entity_id": str(alias.entity_id),
        "alias": alias.alias,
        "created_at": _iso(alias.created_at),
    }


def _cluster_snapshot(cluster: FaceCluster) -> dict[str, Any]:
    return {
        "id": str(cluster.id),
        "status": cluster.status,
        "suggested_entity_id": str(cluster.suggested_entity_id)
        if cluster.suggested_entity_id
        else None,
        "entity_id": str(cluster.entity_id) if cluster.entity_id else None,
        "created_by_id": str(cluster.created_by_id)
        if cluster.created_by_id
        else None,
        "created_at": _iso(cluster.created_at),
        "updated_at": _iso(cluster.updated_at),
    }


def _member_snapshot(member: FaceClusterMember) -> dict[str, Any]:
    return {
        "cluster_id": str(member.cluster_id),
        "observation_id": str(member.observation_id),
    }


def _tag_snapshot(tag: ItemTag) -> dict[str, Any]:
    return {
        "id": str(tag.id),
        "item_id": str(tag.item_id),
        "kind": tag.kind,
        "label": tag.label,
        "entity_id": str(tag.entity_id) if tag.entity_id else None,
    }


def _snapshot(
    *,
    entities: list[MasterEntity] | None = None,
    aliases: list[EntityAlias] | None = None,
    clusters: list[FaceCluster] | None = None,
    cluster_members: list[FaceClusterMember] | None = None,
    item_tags: list[ItemTag] | None = None,
) -> dict[str, Any]:
    return {
        "entities": sorted(
            (_entity_snapshot(entity) for entity in entities or []),
            key=lambda entry: entry["id"],
        ),
        "aliases": sorted(
            (_alias_snapshot(alias) for alias in aliases or []),
            key=lambda entry: entry["id"],
        ),
        "clusters": sorted(
            (_cluster_snapshot(cluster) for cluster in clusters or []),
            key=lambda entry: entry["id"],
        ),
        "cluster_members": sorted(
            (_member_snapshot(member) for member in cluster_members or []),
            key=lambda entry: (entry["cluster_id"], entry["observation_id"]),
        ),
        "item_tags": sorted(
            (_tag_snapshot(tag) for tag in item_tags or []),
            key=lambda entry: entry["id"],
        ),
    }


def _record_master_mapping(
    db: Session,
    actor: User,
    action: str,
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    targets: list[str],
    payload: dict[str, Any],
) -> ChangeEvent:
    return record_change(
        db,
        actor,
        action,
        MASTER_MAPPING_SCOPE,
        before=before,
        after=after,
        targets=targets,
        payload=payload,
    )


def _cluster_members_for_clusters(
    db: Session, cluster_ids: list[uuid.UUID]
) -> list[FaceClusterMember]:
    if not cluster_ids:
        return []
    return list(
        db.scalars(
            select(FaceClusterMember).where(
                FaceClusterMember.cluster_id.in_(cluster_ids)
            )
        ).all()
    )


def _load_aliases_for_entity_ids(
    db: Session, entity_ids: list[uuid.UUID]
) -> list[EntityAlias]:
    if not entity_ids:
        return []
    return list(
        db.scalars(
            select(EntityAlias).where(EntityAlias.entity_id.in_(entity_ids))
        ).all()
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def entity_payload(db: Session, entity: MasterEntity) -> dict[str, Any]:
    _, _, aliases = _load_entity_state(db)
    return {
        "id": str(entity.id),
        "kind": entity.kind,
        "name": entity.name,
        "status": entity.status,
        "merged_into_id": str(entity.merged_into_id)
        if entity.merged_into_id
        else None,
        "aliases": sorted(aliases.get(entity.id, set())),
        "created_at": _iso(entity.created_at),
        "updated_at": _iso(entity.updated_at),
    }


def cluster_payload(db: Session, cluster: FaceCluster) -> dict[str, Any]:
    rows = db.execute(
        select(FaceClusterMember, FaceObservation)
        .join(
            FaceObservation,
            FaceObservation.id == FaceClusterMember.observation_id,
        )
        .where(FaceClusterMember.cluster_id == cluster.id)
        .order_by(
            FaceObservation.frame_time_s.asc().nulls_last(),
            FaceObservation.id.asc(),
        )
    ).all()
    observations = [observation for _, observation in rows]

    entity_id: str | None = None
    entity_name: str | None = None
    if cluster.status == FaceClusterStatus.confirmed.value and cluster.entity_id:
        by_id, resolved, _ = _load_entity_state(db)
        canonical = resolved.get(cluster.entity_id)
        if (
            canonical is not None
            and canonical.kind == EntityKind.person.value
            and canonical.status == EntityStatus.active.value
        ):
            entity_id = str(canonical.id)
            entity_name = canonical.name

    return {
        "id": str(cluster.id),
        "status": cluster.status,
        "entity_id": entity_id,
        "entity_name": entity_name,
        "face_count": len(observations),
        "item_count": len({obs.item_id for obs in observations}),
        "observations": [
            {
                "id": str(obs.id),
                "item_id": str(obs.item_id),
                "frame_time_s": obs.frame_time_s,
                "bbox": serialize_bbox(obs.bbox_json),
                "det_score": obs.det_score,
                "model": obs.model,
            }
            for obs in observations
        ],
        "created_at": _iso(cluster.created_at),
        "updated_at": _iso(cluster.updated_at),
    }


def list_entities(
    db: Session, actor: User, kind: str | EntityKind | None = None
) -> list[dict[str, Any]]:
    require_capability("edit_library", actor)
    normalized_kind = _normalize_kind(kind) if kind is not None else None
    query = select(MasterEntity).where(
        MasterEntity.status == EntityStatus.active.value
    )
    if normalized_kind is not None:
        query = query.where(MasterEntity.kind == normalized_kind)
    query = query.order_by(
        MasterEntity.kind.asc(),
        func.lower(MasterEntity.name).asc(),
        MasterEntity.name.asc(),
        MasterEntity.id.asc(),
    )
    entities = list(db.scalars(query).all())
    _, _, aliases = _load_entity_state(db)
    return [
        {
            "id": str(entity.id),
            "kind": entity.kind,
            "name": entity.name,
            "status": entity.status,
            "merged_into_id": str(entity.merged_into_id)
            if entity.merged_into_id
            else None,
            "aliases": sorted(aliases.get(entity.id, set())),
            "created_at": _iso(entity.created_at),
            "updated_at": _iso(entity.updated_at),
        }
        for entity in entities
    ]


# ---------------------------------------------------------------------------
# Entity mutations
# ---------------------------------------------------------------------------


def create_entity(
    db: Session, actor: User, kind: str | EntityKind, name: str
) -> EntityMutationResult:
    require_capability("edit_library", actor)
    normalized_kind = _normalize_kind(kind)
    normalized_name = _normalize_name(name)
    existing = _find_active_duplicate(db, normalized_kind, normalized_name)
    if existing is not None:
        raise EntityConflictError(
            f"{normalized_kind} entity named {normalized_name!r} already exists",
            existing_id=existing.id,
        )

    before = _snapshot()
    entity = MasterEntity(
        kind=normalized_kind,
        name=normalized_name,
        status=EntityStatus.active.value,
        created_by_id=actor.id,
        updated_by_id=actor.id,
    )
    db.add(entity)
    db.flush()
    after = _snapshot(entities=[entity])
    event = _record_master_mapping(
        db,
        actor,
        ENTITY_CREATED_ACTION,
        before=before,
        after=after,
        targets=[str(entity.id)],
        payload={
            "entity_id": str(entity.id),
            "kind": entity.kind,
            "name": entity.name,
        },
    )
    return EntityMutationResult(entity=entity, event=event)


def _add_alias_if_available(
    db: Session, entity: MasterEntity, alias_text: str, *, strict: bool
) -> EntityAlias | None:
    cleaned = _normalize_name(alias_text, field="alias")
    exact = db.scalars(
        select(EntityAlias).where(EntityAlias.alias == cleaned).limit(1)
    ).first()
    if exact is not None:
        if exact.entity_id == entity.id:
            return exact
        _, resolved, _ = _load_entity_state(db)
        owner = resolved.get(exact.entity_id)
        if owner is not None and owner.id == entity.id:
            return exact
        if strict:
            raise EntityConflictError(
                f"alias {cleaned!r} already exists",
                existing_id=exact.entity_id,
            )
        return None
    same_lower = db.scalars(
        select(EntityAlias)
        .where(func.lower(EntityAlias.alias) == cleaned.lower())
        .limit(1)
    ).first()
    if same_lower is not None:
        _, resolved, _ = _load_entity_state(db)
        owner = resolved.get(same_lower.entity_id)
        if owner is None or owner.id != entity.id:
            if strict:
                raise EntityConflictError(
                    f"alias {cleaned!r} already exists",
                    existing_id=same_lower.entity_id,
                )
            return None
    alias = EntityAlias(entity_id=entity.id, alias=cleaned)
    db.add(alias)
    return alias


def rename_entity(
    db: Session, actor: User, entity_id: uuid.UUID | str, name: str
) -> EntityMutationResult:
    require_capability("edit_library", actor)
    entity = _get_entity(db, entity_id)
    if entity.status != EntityStatus.active.value:
        raise EntityConflictError(
            f"Entity is not active: {entity.id}", existing_id=entity.id
        )
    normalized_name = _normalize_name(name)
    existing = _find_active_duplicate(
        db, entity.kind, normalized_name, exclude_id=entity.id
    )
    if existing is not None:
        raise EntityConflictError(
            f"{entity.kind} entity named {normalized_name!r} already exists",
            existing_id=existing.id,
        )

    old_name = entity.name
    aliases_before = _load_aliases_for_entity_ids(db, [entity.id])
    affected_tags = entity_tags_for_entity(db, entity.id)
    before = _snapshot(
        entities=[entity], aliases=aliases_before, item_tags=affected_tags
    )
    entity.name = normalized_name
    entity.updated_by_id = actor.id
    if (
        old_name.strip()
        and old_name.strip() != normalized_name
        and old_name.strip().lower() != normalized_name.lower()
    ):
        _add_alias_if_available(db, entity, old_name, strict=False)

    # Keep stored entity tag rows canonical so facets/filters never show stale
    # labels; colliding duplicate rows are collapsed deterministically.
    merge_and_relabel_entity_tags(db, affected_tags, normalized_name)
    affected_tag_ids = [tag.id for tag in affected_tags]
    after_tags = (
        list(
            db.scalars(
                select(ItemTag).where(ItemTag.id.in_(affected_tag_ids))
            ).all()
        )
        if affected_tag_ids
        else []
    )
    aliases_after = _load_aliases_for_entity_ids(db, [entity.id])
    after = _snapshot(
        entities=[entity], aliases=aliases_after, item_tags=after_tags
    )
    event = _record_master_mapping(
        db,
        actor,
        ENTITY_RENAMED_ACTION,
        before=before,
        after=after,
        targets=[str(entity.id)],
        payload={
            "entity_id": str(entity.id),
            "kind": entity.kind,
            "old_name": old_name,
            "name": entity.name,
        },
    )
    return EntityMutationResult(entity=entity, event=event)


def merge_entities(
    db: Session,
    actor: User,
    source_id: uuid.UUID | str,
    target_id: uuid.UUID | str,
) -> EntityMutationResult:
    require_capability("edit_library", actor)
    acquire_candidate_cluster_lock(db)
    source = _get_entity(db, source_id)
    target = _get_entity(db, target_id)
    if source.id == target.id:
        raise EntityConflictError("cannot merge an entity into itself", existing_id=source.id)
    if source.kind != target.kind:
        raise EntityConflictError(
            f"cannot merge different entity kinds: {source.kind!r} into {target.kind!r}"
        )
    if source.status != EntityStatus.active.value:
        raise EntityConflictError(
            f"source entity is not active: {source.id}", existing_id=source.id
        )
    if target.status != EntityStatus.active.value or target.merged_into_id is not None:
        raise EntityConflictError(
            f"target entity is not active: {target.id}", existing_id=target.id
        )

    alias_text = source.name.strip()
    # Validate alias ownership before mutating anything.
    _, resolved, _ = _load_entity_state(db)
    for row in db.scalars(
        select(EntityAlias).where(
            func.lower(EntityAlias.alias) == alias_text.lower()
        )
    ).all():
        owner = resolved.get(row.entity_id)
        if row.entity_id not in (source.id, target.id) and (
            owner is None or owner.id != target.id
        ):
            raise EntityConflictError(
                f"alias {alias_text!r} already exists", existing_id=row.entity_id
            )

    source_aliases = list(
        db.scalars(
            select(EntityAlias).where(EntityAlias.entity_id == source.id)
        ).all()
    )
    exact_alias_rows = list(
        db.scalars(
            select(EntityAlias).where(
                func.lower(EntityAlias.alias) == alias_text.lower()
            )
        ).all()
    )
    alias_before_rows = {
        row.id: row for row in [*source_aliases, *exact_alias_rows]
    }
    target_existing_aliases = list(
        db.scalars(
            select(EntityAlias).where(EntityAlias.entity_id == target.id)
        ).all()
    )
    for row in target_existing_aliases:
        alias_before_rows.setdefault(row.id, row)

    affected_tags = list(
        db.scalars(
            select(ItemTag).where(
                ItemTag.entity_id.in_([source.id, target.id])
            )
        ).all()
    )
    affected_clusters = list(
        db.scalars(
            select(FaceCluster).where(
                or_(
                    FaceCluster.entity_id == source.id,
                    FaceCluster.suggested_entity_id == source.id,
                )
            )
        ).all()
    )

    before = _snapshot(
        entities=[source, target],
        aliases=list(alias_before_rows.values()),
        clusters=affected_clusters,
        item_tags=affected_tags,
    )

    source.status = EntityStatus.merged.value
    source.merged_into_id = target.id
    source.updated_by_id = actor.id
    target.updated_by_id = actor.id

    # Move existing source aliases onto target and store source name as alias.
    for alias_row in source_aliases:
        alias_row.entity_id = target.id
    exact_after_move = db.scalars(
        select(EntityAlias).where(EntityAlias.alias == alias_text).limit(1)
    ).first()
    if exact_after_move is None:
        db.add(EntityAlias(entity_id=target.id, alias=alias_text))

    # Reassign tags referencing source to target with canonical label; dedupe
    # per (item, kind) so the unique tag index cannot collide.
    tag_groups: dict[tuple[uuid.UUID, str], list[ItemTag]] = defaultdict(list)
    for tag in affected_tags:
        tag_groups[(tag.item_id, tag.kind)].append(tag)

    to_delete: list[ItemTag] = []
    to_update: list[ItemTag] = []
    for group in tag_groups.values():
        group_sorted = sorted(
            group,
            key=lambda tag: (
                0
                if tag.entity_id == target.id and tag.label == target.name
                else 1
                if tag.entity_id == target.id
                else 2,
                str(tag.id),
            ),
        )
        keep = group_sorted[0]
        for extra in group_sorted[1:]:
            to_delete.append(extra)
        if keep.entity_id != target.id or keep.label != target.name:
            to_update.append(keep)

    if to_delete:
        for tag in to_delete:
            db.delete(tag)
        db.flush()
    for tag in to_update:
        tag.entity_id = target.id
        tag.label = target.name

    for cluster in affected_clusters:
        if cluster.entity_id == source.id:
            cluster.entity_id = target.id
        if cluster.suggested_entity_id == source.id:
            cluster.suggested_entity_id = target.id

    db.flush()

    after_aliases = list(
        db.scalars(
            select(EntityAlias).where(
                or_(
                    EntityAlias.entity_id.in_([source.id, target.id]),
                    func.lower(EntityAlias.alias) == alias_text.lower(),
                )
            )
        ).all()
    )
    tag_ids = [tag.id for tag in affected_tags]
    after_tags = (
        list(db.scalars(select(ItemTag).where(ItemTag.id.in_(tag_ids))).all())
        if tag_ids
        else []
    )
    after = _snapshot(
        entities=[source, target],
        aliases=after_aliases,
        clusters=affected_clusters,
        item_tags=after_tags,
    )
    event = _record_master_mapping(
        db,
        actor,
        ENTITY_MERGED_ACTION,
        before=before,
        after=after,
        targets=[str(source.id), str(target.id)],
        payload={
            "source_id": str(source.id),
            "target_id": str(target.id),
            "kind": source.kind,
            "source_name": source.name,
            "target_name": target.name,
            "alias": alias_text,
        },
    )
    return EntityMutationResult(entity=target, event=event, source=source)


# ---------------------------------------------------------------------------
# Face cluster review
# ---------------------------------------------------------------------------


def list_face_clusters(
    db: Session,
    actor: User,
    status: str | FaceClusterStatus | None = "candidate",
) -> list[dict[str, Any]]:
    require_capability("edit_library", actor)
    if status is None:
        normalized: str | None = None
    elif isinstance(status, str) and status.strip().lower() == "all":
        normalized = None
    else:
        value = status.value if isinstance(status, FaceClusterStatus) else status
        if not isinstance(value, str) or value not in CLUSTER_STATUSES:
            raise EntityValidationError(f"unsupported cluster status: {status!r}")
        normalized = value

    query = select(FaceCluster)
    if normalized is not None:
        query = query.where(FaceCluster.status == normalized)
    query = query.order_by(FaceCluster.created_at.asc(), FaceCluster.id.asc())
    clusters = list(db.scalars(query).all())
    return [cluster_payload(db, cluster) for cluster in clusters]


def confirm_cluster(
    db: Session,
    actor: User,
    cluster_id: uuid.UUID | str,
    *,
    new_name: str | None = None,
    existing_entity_id: uuid.UUID | str | None = None,
) -> ClusterMutationResult:
    require_capability("edit_library", actor)
    acquire_candidate_cluster_lock(db)
    cluster = _get_cluster(db, cluster_id)
    if cluster.status == FaceClusterStatus.confirmed.value:
        raise EntityConflictError(
            "face cluster is already confirmed",
            existing_id=cluster.entity_id,
        )
    if (new_name is None) == (existing_entity_id is None):
        raise EntityValidationError(
            "exactly one of new_name or existing_entity_id is required"
        )

    if new_name is not None:
        normalized_name = _normalize_name(new_name)
        duplicate = _find_active_duplicate(db, EntityKind.person.value, normalized_name)
        if duplicate is not None:
            raise EntityConflictError(
                f"person entity named {normalized_name!r} already exists",
                existing_id=duplicate.id,
            )
        entity = MasterEntity(
            kind=EntityKind.person.value,
            name=normalized_name,
            status=EntityStatus.active.value,
            created_by_id=actor.id,
            updated_by_id=actor.id,
        )
    else:
        entity = _resolve_active_entity(
            db, existing_entity_id, expected_kind=EntityKind.person.value
        )

    member_rows = _cluster_members_for_clusters(db, [cluster.id])
    before = _snapshot(clusters=[cluster], cluster_members=member_rows)

    if new_name is not None:
        db.add(entity)
        db.flush()
    cluster.status = FaceClusterStatus.confirmed.value
    cluster.entity_id = entity.id
    db.flush()

    after = _snapshot(
        entities=[entity],
        clusters=[cluster],
        cluster_members=member_rows,
    )
    event = _record_master_mapping(
        db,
        actor,
        CLUSTER_CONFIRMED_ACTION,
        before=before,
        after=after,
        targets=[str(cluster.id), str(entity.id)],
        payload={
            "cluster_id": str(cluster.id),
            "entity_id": str(entity.id),
            "entity_name": entity.name,
            "created_entity": new_name is not None,
        },
    )
    return ClusterMutationResult(cluster=cluster, entity=entity, event=event)


def assign_cluster(
    db: Session,
    actor: User,
    cluster_id: uuid.UUID | str,
    existing_entity_id: uuid.UUID | str | None = None,
) -> ClusterMutationResult:
    require_capability("edit_library", actor)
    acquire_candidate_cluster_lock(db)
    cluster = _get_cluster(db, cluster_id)
    if existing_entity_id is None:
        raise EntityValidationError("existing_entity_id is required")
    entity = _resolve_active_entity(
        db, existing_entity_id, expected_kind=EntityKind.person.value
    )
    member_rows = _cluster_members_for_clusters(db, [cluster.id])
    before = _snapshot(clusters=[cluster], cluster_members=member_rows)
    cluster.status = FaceClusterStatus.confirmed.value
    cluster.entity_id = entity.id
    db.flush()
    after = _snapshot(
        clusters=[cluster], cluster_members=member_rows
    )
    event = _record_master_mapping(
        db,
        actor,
        CLUSTER_ASSIGNED_ACTION,
        before=before,
        after=after,
        targets=[str(cluster.id), str(entity.id)],
        payload={
            "cluster_id": str(cluster.id),
            "entity_id": str(entity.id),
            "entity_name": entity.name,
        },
    )
    return ClusterMutationResult(cluster=cluster, entity=entity, event=event)


def ignore_cluster(
    db: Session, actor: User, cluster_id: uuid.UUID | str
) -> ClusterMutationResult:
    require_capability("edit_library", actor)
    acquire_candidate_cluster_lock(db)
    cluster = _get_cluster(db, cluster_id)
    if cluster.status == FaceClusterStatus.confirmed.value:
        raise EntityConflictError(
            "confirmed face cluster cannot be ignored",
            existing_id=cluster.entity_id,
        )
    member_rows = _cluster_members_for_clusters(db, [cluster.id])
    before = _snapshot(clusters=[cluster], cluster_members=member_rows)
    cluster.status = FaceClusterStatus.ignored.value
    cluster.entity_id = None
    db.flush()
    after = _snapshot(clusters=[cluster], cluster_members=member_rows)
    event = _record_master_mapping(
        db,
        actor,
        CLUSTER_IGNORED_ACTION,
        before=before,
        after=after,
        targets=[str(cluster.id)],
        payload={"cluster_id": str(cluster.id)},
    )
    return ClusterMutationResult(cluster=cluster, entity=None, event=event)


def split_cluster(
    db: Session,
    actor: User,
    cluster_id: uuid.UUID | str,
    observation_ids: list[uuid.UUID] | list[str],
) -> SplitClusterResult:
    require_capability("edit_library", actor)
    acquire_candidate_cluster_lock(db)
    cluster = _get_cluster(db, cluster_id)
    if not isinstance(observation_ids, (list, tuple)) or not observation_ids:
        raise EntityValidationError("observation_ids must be a non-empty list")
    ordered_ids: list[uuid.UUID] = []
    seen: set[uuid.UUID] = set()
    for raw in observation_ids:
        oid = _coerce_uuid(raw, field="observation_id")
        if oid not in seen:
            seen.add(oid)
            ordered_ids.append(oid)

    source_members = _cluster_members_for_clusters(db, [cluster.id])
    member_ids = {member.observation_id for member in source_members}
    missing = [str(oid) for oid in ordered_ids if oid not in member_ids]
    if missing:
        raise EntityValidationError(
            "observations do not belong to cluster: " + ", ".join(missing)
        )

    before = _snapshot(clusters=[cluster], cluster_members=source_members)
    new_cluster = FaceCluster(
        status=FaceClusterStatus.candidate.value,
        entity_id=None,
        suggested_entity_id=None,
        created_by_id=actor.id,
    )
    db.add(new_cluster)
    db.flush()

    selected = set(ordered_ids)
    moved_rows = [
        member for member in source_members if member.observation_id in selected
    ]
    for member in moved_rows:
        db.delete(member)
    db.flush()
    for oid in ordered_ids:
        db.add(
            FaceClusterMember(
                cluster_id=new_cluster.id,
                observation_id=oid,
            )
        )
    db.flush()

    after_members = _cluster_members_for_clusters(
        db, [cluster.id, new_cluster.id]
    )
    after = _snapshot(
        clusters=[cluster, new_cluster],
        cluster_members=after_members,
    )
    event = _record_master_mapping(
        db,
        actor,
        CLUSTER_SPLIT_ACTION,
        before=before,
        after=after,
        targets=[str(cluster.id), str(new_cluster.id)],
        payload={
            "cluster_id": str(cluster.id),
            "new_cluster_id": str(new_cluster.id),
            "observation_ids": [str(oid) for oid in ordered_ids],
        },
    )
    return SplitClusterResult(
        cluster=cluster,
        new_cluster=new_cluster,
        moved_observation_ids=ordered_ids,
        event=event,
    )


__all__ = [
    "CLUSTER_ASSIGNED_ACTION",
    "CLUSTER_CONFIRMED_ACTION",
    "CLUSTER_IGNORED_ACTION",
    "CLUSTER_SPLIT_ACTION",
    "ENTITY_CREATED_ACTION",
    "ENTITY_KINDS",
    "ENTITY_MERGED_ACTION",
    "ENTITY_RENAMED_ACTION",
    "MASTER_MAPPING_SCOPE",
    "ClusterMutationResult",
    "EntityConflictError",
    "EntityError",
    "EntityMutationResult",
    "EntityNotFoundError",
    "EntityValidationError",
    "FaceClusterNotFoundError",
    "ResolvedEntity",
    "SplitClusterResult",
    "assign_cluster",
    "cluster_payload",
    "confirm_cluster",
    "create_entity",
    "entity_payload",
    "ignore_cluster",
    "list_entities",
    "list_face_clusters",
    "merge_entities",
    "rename_entity",
    "resolve_entity",
    "split_cluster",
]
