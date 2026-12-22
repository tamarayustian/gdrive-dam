"""Single-change history and action-level undo for tags and master mappings.

History is intentionally limited to two human-authored scopes:

- ``tags``: one bulk manual tagging action (``apply_tags``).
- ``master_mapping``: one entity/cluster mapping action (create, rename,
  merge, cluster confirm/assign/ignore/split).

Audience-link edits, indexing/model/system writes and other background work
never call :func:`record_change` and therefore never appear in history.
``record_change`` validates the scope and JSON snapshots, flushes inside the
caller's transaction and never commits or rolls back.

:func:`undo_change` inverts exactly one original action using its before/after
snapshots:

- Only one action is undone per call. Later non-undone, non-compensating
  changes touching the same targets block the undo with :class:`UndoConflict`
  before any row is mutated.
- A successful undo creates exactly one compensating ``ChangeEvent`` with
  ``undo_of_id`` pointing at the original and marks the original's
  ``undone_by_id`` with the compensating event id. Original snapshots are
  never modified.
- Compensating events cannot themselves be undone (no "undo of undo"). To
  redo an action, perform the normal action again.
- Entities are never deleted. Undoing ``create_entity`` (or a cluster confirm
  that created a new person entity) marks the created row ``merged`` with
  ``merged_into_id = NULL`` so it is inactive, unresolvable and hidden from
  search/listing while the row itself remains. Undoing ``split_cluster``
  removes the candidate cluster created by that split after returning all
  observations to the source cluster; observations are never deleted.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import and_, desc, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import (
    ChangeEvent,
    ChangeScope,
    EntityAlias,
    EntityStatus,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    ItemTag,
    MasterEntity,
    User,
)
from app.permissions import can_undo, can_use_library
from app.auth import is_active_user
from app.services.entity_tags import (
    entity_tags_for_entity,
    merge_and_relabel_entity_tags,
)
from app.services.face_clustering import acquire_candidate_cluster_lock

ALLOWED_CHANGE_SCOPES = frozenset(scope.value for scope in ChangeScope)

TAGS_ACTION = "apply_tags"
ENTITY_CREATED_ACTION = "create_entity"
ENTITY_RENAMED_ACTION = "rename_entity"
ENTITY_MERGED_ACTION = "merge_entities"
CLUSTER_CONFIRMED_ACTION = "confirm_cluster"
CLUSTER_ASSIGNED_ACTION = "assign_cluster"
CLUSTER_IGNORED_ACTION = "ignore_cluster"
CLUSTER_SPLIT_ACTION = "split_cluster"

UNDOABLE_ACTIONS = {
    ChangeScope.tags.value: frozenset({TAGS_ACTION}),
    ChangeScope.master_mapping.value: frozenset(
        {
            ENTITY_CREATED_ACTION,
            ENTITY_RENAMED_ACTION,
            ENTITY_MERGED_ACTION,
            CLUSTER_CONFIRMED_ACTION,
            CLUSTER_ASSIGNED_ACTION,
            CLUSTER_IGNORED_ACTION,
            CLUSTER_SPLIT_ACTION,
        }
    ),
}

DEFAULT_HISTORY_PER_PAGE = 48
MAX_HISTORY_PER_PAGE = 100


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class HistoryError(Exception):
    """Base service error with HTTP hints."""

    code = "history_error"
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


class HistoryValidationError(HistoryError):
    code = "invalid_history_query"
    status_code = 422


class ChangeNotFoundError(HistoryError):
    code = "change_not_found"
    status_code = 404


class UndoConflict(HistoryError):
    code = "undo_conflict"
    status_code = 409

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        blocking_change_ids: list[str] | list[uuid.UUID] | None = None,
        conflicts: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=409)
        self.blocking_change_ids = [
            str(change_id) for change_id in (blocking_change_ids or [])
        ]
        self.conflicts = list(conflicts or [])


class HistoryPermissionError(PermissionError):
    """Raised when an actor may not view history or perform undo."""

    code = "forbidden"
    status_code = 403

    def __init__(self, message: str = "Missing required capability") -> None:
        super().__init__(message)
        self.message = message


# ---------------------------------------------------------------------------
# History views / pages
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChangeEventView:
    id: uuid.UUID
    actor_id: uuid.UUID
    actor_display_name: str | None
    actor_email: str | None
    actor_role: str | None
    action_type: str
    scope: str
    action: str
    target_summary: Any
    payload: dict[str, Any]
    before: dict[str, Any] | None
    after: dict[str, Any] | None
    undo_of_id: uuid.UUID | None
    undone_by_id: uuid.UUID | None
    created_at: datetime
    undoable: bool
    undone: bool
    can_undo: bool

    @property
    def targets(self) -> list[str]:
        payload = self.payload if isinstance(self.payload, dict) else {}
        raw = payload.get("targets", self.target_summary)
        if isinstance(raw, list):
            return [str(entry) for entry in raw]
        if raw is None:
            return []
        return [str(raw)]

    @property
    def before_json(self) -> dict[str, Any] | None:
        return self.before

    @property
    def after_json(self) -> dict[str, Any] | None:
        return self.after

    @property
    def scope_json(self) -> dict[str, Any]:
        return {"scope": self.scope, "action": self.action, "payload": self.payload}

    def actor_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.actor_id),
            "display_name": self.actor_display_name,
            "email": self.actor_email,
            "role": self.actor_role,
        }

    @property
    def actor(self) -> dict[str, Any]:
        return self.actor_dict()

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "scope": self.scope,
            "action_type": self.action_type,
            "action": self.action,
            "scope_json": self.scope_json,
            "actor": self.actor_dict(),
            "actor_id": str(self.actor_id),
            "targets": self.targets,
            "payload": self.payload,
            "before": self.before,
            "after": self.after,
            "undo_of_id": str(self.undo_of_id) if self.undo_of_id else None,
            "undone_by_id": str(self.undone_by_id) if self.undone_by_id else None,
            "undone": self.undone,
            "undoable": self.undoable,
            "can_undo": self.can_undo,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


@dataclass(frozen=True)
class HistoryPage:
    items: list[ChangeEventView]
    total: int
    page: int
    per_page: int

    @property
    def events(self) -> list[ChangeEventView]:
        return self.items

    @property
    def has_more(self) -> bool:
        return self.page * self.per_page < self.total

    def as_dict(self) -> dict[str, Any]:
        return {
            "events": [item.as_dict() for item in self.items],
            "total": self.total,
            "page": self.page,
            "per_page": self.per_page,
            "has_more": self.has_more,
        }


# ---------------------------------------------------------------------------
# record_change
# ---------------------------------------------------------------------------


def _validate_json_value(label: str, value: Any) -> None:
    if value is None:
        return
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON-serializable") from exc


def record_change(
    db: Session,
    actor: User,
    action_type: str,
    scope: ChangeScope | str,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
    targets: Any = None,
    *,
    payload: dict[str, Any] | None = None,
) -> ChangeEvent:
    """Insert one ``ChangeEvent`` in the caller's transaction.

    ``scope`` must be ``tags`` or ``master_mapping``. Snapshots/context must be
    JSON-serializable. The returned event is flushed so its id is available;
    the caller owns commit/rollback.
    """
    scope_value = scope.value if isinstance(scope, ChangeScope) else scope
    if scope_value not in ALLOWED_CHANGE_SCOPES:
        raise ValueError(f"unsupported change scope: {scope_value!r}")
    if not isinstance(action_type, str) or not action_type.strip():
        raise ValueError("action_type must be a non-empty string")
    if actor is None or actor.id is None:
        raise ValueError("actor must be a persisted user")
    if payload is not None and not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    _validate_json_value("before", before)
    _validate_json_value("after", after)
    _validate_json_value("targets", targets)

    context_payload: dict[str, Any] = dict(payload) if payload is not None else {}
    if targets is not None:
        context_payload.setdefault("targets", targets)
    _validate_json_value("payload", context_payload)

    event = ChangeEvent(
        actor_id=actor.id,
        action_type=action_type,
        scope=scope_value,
        scope_json={
            "scope": scope_value,
            "action": action_type,
            "payload": context_payload,
        },
        before_json=before,
        after_json=after,
    )
    db.add(event)
    db.flush()
    return event


# ---------------------------------------------------------------------------
# Permissions and listing
# ---------------------------------------------------------------------------


def _role_value(role: Any) -> str:
    return role.value if hasattr(role, "value") else str(role)


def _require_actor(actor: User | None, *, capability: str) -> User:
    if actor is None or actor.id is None:
        raise HistoryPermissionError("Authentication required")
    if not is_active_user(actor):
        raise HistoryPermissionError("Account is not active")
    check = can_undo if capability == "undo" else can_use_library
    if not check(actor.role):
        raise HistoryPermissionError(f"Missing required capability: {capability}")
    return actor


def _validate_positive_int(value: Any, *, field: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HistoryValidationError(f"{field} must be an integer")
    if value < 1:
        raise HistoryValidationError(f"{field} must be at least 1")
    if maximum is not None and value > maximum:
        raise HistoryValidationError(f"{field} must be at most {maximum}")
    return value


def _event_is_undoable(event: ChangeEvent) -> bool:
    if event.undo_of_id is not None or event.undone_by_id is not None:
        return False
    return event.action_type in UNDOABLE_ACTIONS.get(event.scope, frozenset())


def _view_for_event(
    event: ChangeEvent, actor: User | None, *, may_undo: bool
) -> ChangeEventView:
    context = event.scope_json if isinstance(event.scope_json, dict) else {}
    payload = context.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    action = context.get("action")
    if not isinstance(action, str) or not action:
        action = event.action_type
    undoable = _event_is_undoable(event)
    undone = event.undone_by_id is not None
    return ChangeEventView(
        id=event.id,
        actor_id=event.actor_id,
        actor_display_name=actor.display_name if actor is not None else None,
        actor_email=actor.email if actor is not None else None,
        actor_role=_role_value(actor.role) if actor is not None else None,
        action_type=event.action_type,
        scope=event.scope,
        action=action,
        target_summary=payload.get("targets"),
        payload=payload,
        before=event.before_json,
        after=event.after_json,
        undo_of_id=event.undo_of_id,
        undone_by_id=event.undone_by_id,
        created_at=event.created_at,
        undoable=undoable,
        undone=undone,
        can_undo=bool(may_undo and undoable),
    )


def serialize_change_event(
    db: Session,
    event: ChangeEvent,
    viewer: User | None,
    *,
    may_undo: bool | None = None,
) -> dict[str, Any]:
    """Serialize a change event using the event's own actor and viewer flags."""
    event_actor = db.get(User, event.actor_id) if event.actor_id else None
    if may_undo is None:
        may_undo = (
            can_undo(viewer.role) if viewer is not None else False
        )
    return _view_for_event(event, event_actor, may_undo=may_undo).as_dict()


def list_history(
    db: Session,
    actor: User,
    page: int = 1,
    per_page: int = DEFAULT_HISTORY_PER_PAGE,
) -> HistoryPage:
    _require_actor(actor, capability="use_library")
    page_value = _validate_positive_int(page, field="page")
    per_page_value = _validate_positive_int(
        per_page, field="per_page", maximum=MAX_HISTORY_PER_PAGE
    )
    total = int(db.scalar(select(func.count()).select_from(ChangeEvent)) or 0)
    rows = db.execute(
        select(ChangeEvent, User)
        .outerjoin(User, User.id == ChangeEvent.actor_id)
        .order_by(desc(ChangeEvent.created_at), desc(ChangeEvent.id))
        .offset((page_value - 1) * per_page_value)
        .limit(per_page_value)
    ).all()
    may_undo = can_undo(actor.role)
    items = [
        _view_for_event(event, user, may_undo=may_undo) for event, user in rows
    ]
    return HistoryPage(
        items=items,
        total=total,
        page=page_value,
        per_page=per_page_value,
    )


# ---------------------------------------------------------------------------
# Conflict detection (later non-undone changes touching the same targets)
# ---------------------------------------------------------------------------


def _uuid_or_none(value: Any) -> uuid.UUID | None:
    if value is None or value == "":
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def _tag_key_token(snapshot: dict[str, Any]) -> str:
    item_id = str(snapshot.get("item_id"))
    kind = str(snapshot.get("kind"))
    entity_id = snapshot.get("entity_id")
    if entity_id:
        return f"tag_key:{item_id}:{kind}:entity:{entity_id}"
    return f"tag_key:{item_id}:{kind}:label:{snapshot.get('label')}"


def _tag_snapshot_tokens(
    tokens: set[str],
    snapshot: Any,
    *,
    include_entity: bool = False,
) -> None:
    if not isinstance(snapshot, dict):
        return
    if snapshot.get("id"):
        tokens.add(f"tag_id:{snapshot['id']}")
    tokens.add(_tag_key_token(snapshot))
    if include_entity and snapshot.get("entity_id"):
        tokens.add(f"entity:{snapshot['entity_id']}")


def _mapping_snapshot_tokens(tokens: set[str], snapshot: Any) -> None:
    if not isinstance(snapshot, dict):
        return
    for entity in snapshot.get("entities", []) or []:
        if not isinstance(entity, dict):
            continue
        if entity.get("id"):
            tokens.add(f"entity:{entity['id']}")
        name = entity.get("name")
        kind = entity.get("kind")
        if isinstance(name, str) and name.strip():
            tokens.add(f"entity_name:{kind}:{name.strip().lower()}")
    for alias in snapshot.get("aliases", []) or []:
        if not isinstance(alias, dict):
            continue
        if alias.get("id"):
            tokens.add(f"alias_id:{alias['id']}")
        alias_value = alias.get("alias")
        if isinstance(alias_value, str) and alias_value.strip():
            tokens.add(f"alias:{alias_value.strip().lower()}")
        if alias.get("entity_id"):
            tokens.add(f"entity:{alias['entity_id']}")
    for cluster in snapshot.get("clusters", []) or []:
        if not isinstance(cluster, dict):
            continue
        if cluster.get("id"):
            tokens.add(f"cluster:{cluster['id']}")
        if cluster.get("entity_id"):
            tokens.add(f"entity:{cluster['entity_id']}")
        if cluster.get("suggested_entity_id"):
            tokens.add(f"entity:{cluster['suggested_entity_id']}")
    for member in snapshot.get("cluster_members", []) or []:
        if not isinstance(member, dict):
            continue
        if member.get("cluster_id"):
            tokens.add(f"cluster:{member['cluster_id']}")
        if member.get("observation_id"):
            tokens.add(f"observation:{member['observation_id']}")
    for tag in snapshot.get("item_tags", []) or []:
        _tag_snapshot_tokens(tokens, tag, include_entity=True)


def _event_tokens(
    event: ChangeEvent, *, include_tag_entity_tokens: bool = False
) -> set[str]:
    tokens: set[str] = set()
    context = event.scope_json if isinstance(event.scope_json, dict) else {}
    payload = context.get("payload")
    if not isinstance(payload, dict):
        payload = {}

    if event.scope == ChangeScope.tags.value:
        for key in ("added", "removed"):
            for entry in payload.get(key, []) or []:
                _tag_snapshot_tokens(
                    tokens, entry, include_entity=include_tag_entity_tokens
                )
        for update in payload.get("updated", []) or []:
            if not isinstance(update, dict):
                continue
            _tag_snapshot_tokens(
                tokens,
                update.get("before"),
                include_entity=include_tag_entity_tokens,
            )
            _tag_snapshot_tokens(
                tokens,
                update.get("after"),
                include_entity=include_tag_entity_tokens,
            )
        return tokens

    # master_mapping: derive target identifiers from both snapshots and payload.
    _mapping_snapshot_tokens(tokens, event.before_json)
    _mapping_snapshot_tokens(tokens, event.after_json)

    for key in ("entity_id", "source_id", "target_id"):
        if _uuid_or_none(payload.get(key)):
            tokens.add(f"entity:{payload[key]}")
    for key in ("cluster_id", "new_cluster_id"):
        if _uuid_or_none(payload.get(key)):
            tokens.add(f"cluster:{payload[key]}")
    for obs_id in payload.get("observation_ids", []) or []:
        if _uuid_or_none(obs_id):
            tokens.add(f"observation:{obs_id}")
    if isinstance(payload.get("alias"), str) and payload["alias"].strip():
        tokens.add(f"alias:{payload['alias'].strip().lower()}")
    if isinstance(payload.get("source_name"), str) and payload["source_name"].strip():
        kind = payload.get("kind")
        tokens.add(f"entity_name:{kind}:{payload['source_name'].strip().lower()}")
    if isinstance(payload.get("target_name"), str) and payload["target_name"].strip():
        kind = payload.get("kind")
        tokens.add(f"entity_name:{kind}:{payload['target_name'].strip().lower()}")
    return tokens


def _later_changes(db: Session, original: ChangeEvent) -> list[ChangeEvent]:
    return list(
        db.scalars(
            select(ChangeEvent)
            .where(
                ChangeEvent.id != original.id,
                ChangeEvent.scope.in_(sorted(ALLOWED_CHANGE_SCOPES)),
                ChangeEvent.undo_of_id.is_(None),
                ChangeEvent.undone_by_id.is_(None),
                or_(
                    ChangeEvent.created_at > original.created_at,
                    and_(
                        ChangeEvent.created_at == original.created_at,
                        ChangeEvent.id > original.id,
                    ),
                ),
            )
            .order_by(ChangeEvent.created_at.asc(), ChangeEvent.id.asc())
        ).all()
    )


def _check_no_later_conflicts(db: Session, original: ChangeEvent) -> None:
    original_tokens = _event_tokens(original)
    if not original_tokens:
        return
    expand_later_tag_entities = (
        original.scope == ChangeScope.master_mapping.value
    )
    blocking_ids: list[str] = []
    conflicts: list[dict[str, Any]] = []
    for later in _later_changes(db, original):
        later_tokens = _event_tokens(
            later,
            include_tag_entity_tokens=(
                expand_later_tag_entities
                and later.scope == ChangeScope.tags.value
            ),
        )
        overlap = original_tokens & later_tokens
        if not overlap:
            continue
        blocking_ids.append(str(later.id))
        sample = ", ".join(sorted(overlap)[:6])
        conflicts.append(
            {
                "change_id": str(later.id),
                "scope": later.scope,
                "action_type": later.action_type,
                "reason": (
                    f"Later change {later.id} ({later.action_type}) modifies "
                    f"overlapping targets: {sample}"
                ),
            }
        )
    if conflicts:
        raise UndoConflict(
            "Cannot undo because later changes depend on the same targets",
            blocking_change_ids=blocking_ids,
            conflicts=conflicts,
        )


# ---------------------------------------------------------------------------
# Snapshot helpers for compensating events
# ---------------------------------------------------------------------------


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _tag_snapshot(tag: ItemTag) -> dict[str, Any]:
    return {
        "id": str(tag.id),
        "item_id": str(tag.item_id),
        "kind": tag.kind,
        "label": tag.label,
        "entity_id": str(tag.entity_id) if tag.entity_id else None,
    }


def _tags_snapshot_for_items(
    db: Session, item_ids: list[uuid.UUID]
) -> dict[str, Any]:
    items: dict[str, list[dict[str, Any]]] = {}
    for item_id in item_ids:
        rows = list(
            db.scalars(
                select(ItemTag).where(ItemTag.item_id == item_id)
            ).all()
        )
        rows.sort(
            key=lambda tag: (
                tag.kind,
                tag.label,
                str(tag.entity_id) if tag.entity_id else "",
                str(tag.id),
            )
        )
        items[str(item_id)] = [_tag_snapshot(tag) for tag in rows]
    return {"items": items}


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


@dataclass
class _MappingScope:
    entity_ids: set[uuid.UUID]
    alias_ids: set[uuid.UUID]
    cluster_ids: set[uuid.UUID]
    observation_ids: set[uuid.UUID]
    tag_ids: set[uuid.UUID]
    tag_keys: set[tuple[str, str, str | None, str | None]]


def _collect_mapping_scope(event: ChangeEvent) -> _MappingScope:
    scope = _MappingScope(set(), set(), set(), set(), set(), set())
    for snapshot in (event.before_json, event.after_json):
        if not isinstance(snapshot, dict):
            continue
        for entity in snapshot.get("entities", []) or []:
            entity_id = _uuid_or_none(entity.get("id"))
            if entity_id:
                scope.entity_ids.add(entity_id)
        for alias in snapshot.get("aliases", []) or []:
            alias_id = _uuid_or_none(alias.get("id"))
            if alias_id:
                scope.alias_ids.add(alias_id)
            entity_id = _uuid_or_none(alias.get("entity_id"))
            if entity_id:
                scope.entity_ids.add(entity_id)
        for cluster in snapshot.get("clusters", []) or []:
            cluster_id = _uuid_or_none(cluster.get("id"))
            if cluster_id:
                scope.cluster_ids.add(cluster_id)
        for member in snapshot.get("cluster_members", []) or []:
            cluster_id = _uuid_or_none(member.get("cluster_id"))
            observation_id = _uuid_or_none(member.get("observation_id"))
            if cluster_id:
                scope.cluster_ids.add(cluster_id)
            if observation_id:
                scope.observation_ids.add(observation_id)
        for tag in snapshot.get("item_tags", []) or []:
            tag_id = _uuid_or_none(tag.get("id"))
            if tag_id:
                scope.tag_ids.add(tag_id)
            scope.tag_keys.add(_db_tag_key(tag))

    context = event.scope_json if isinstance(event.scope_json, dict) else {}
    payload = context.get("payload")
    if isinstance(payload, dict):
        for key in ("entity_id", "source_id", "target_id"):
            entity_id = _uuid_or_none(payload.get(key))
            if entity_id:
                scope.entity_ids.add(entity_id)
        for key in ("cluster_id", "new_cluster_id"):
            cluster_id = _uuid_or_none(payload.get(key))
            if cluster_id:
                scope.cluster_ids.add(cluster_id)
        for obs_id in payload.get("observation_ids", []) or []:
            parsed = _uuid_or_none(obs_id)
            if parsed:
                scope.observation_ids.add(parsed)
    return scope


def _capture_mapping_state(db: Session, scope: _MappingScope) -> dict[str, Any]:
    entities: list[MasterEntity] = []
    if scope.entity_ids:
        entities = list(
            db.scalars(
                select(MasterEntity).where(MasterEntity.id.in_(scope.entity_ids))
            ).all()
        )
    aliases: list[EntityAlias] = []
    alias_query = select(EntityAlias)
    alias_conditions = []
    if scope.alias_ids:
        alias_conditions.append(EntityAlias.id.in_(scope.alias_ids))
    if scope.entity_ids:
        alias_conditions.append(EntityAlias.entity_id.in_(scope.entity_ids))
    if alias_conditions:
        aliases = list(db.scalars(alias_query.where(or_(*alias_conditions))).all())
    clusters: list[FaceCluster] = []
    if scope.cluster_ids:
        clusters = list(
            db.scalars(
                select(FaceCluster).where(FaceCluster.id.in_(scope.cluster_ids))
            ).all()
        )
    members: list[FaceClusterMember] = []
    member_conditions = []
    if scope.cluster_ids:
        member_conditions.append(FaceClusterMember.cluster_id.in_(scope.cluster_ids))
    if scope.observation_ids:
        member_conditions.append(
            FaceClusterMember.observation_id.in_(scope.observation_ids)
        )
    if member_conditions:
        members = list(
            db.scalars(
                select(FaceClusterMember).where(or_(*member_conditions))
            ).all()
        )
    tags: list[ItemTag] = []
    tag_conditions = []
    if scope.tag_ids:
        tag_conditions.append(ItemTag.id.in_(scope.tag_ids))
    if scope.tag_keys:
        for item_id, kind, label, entity_id in scope.tag_keys:
            if item_id is None:
                continue
            parsed_item = _uuid_or_none(item_id)
            if parsed_item is None:
                continue
            parsed_entity = _uuid_or_none(entity_id)
            conditions = [
                ItemTag.item_id == parsed_item,
                ItemTag.kind == kind,
            ]
            if label is not None:
                conditions.append(ItemTag.label == label)
            else:
                conditions.append(ItemTag.label.is_(None))
            if parsed_entity is not None:
                conditions.append(ItemTag.entity_id == parsed_entity)
            else:
                conditions.append(ItemTag.entity_id.is_(None))
            tag_conditions.append(and_(*conditions))
    if tag_conditions:
        tags = list(db.scalars(select(ItemTag).where(or_(*tag_conditions))).all())

    return {
        "entities": sorted(
            (_entity_snapshot(entity) for entity in entities),
            key=lambda entry: entry["id"],
        ),
        "aliases": sorted(
            (_alias_snapshot(alias) for alias in aliases),
            key=lambda entry: entry["id"],
        ),
        "clusters": sorted(
            (_cluster_snapshot(cluster) for cluster in clusters),
            key=lambda entry: entry["id"],
        ),
        "cluster_members": sorted(
            (_member_snapshot(member) for member in members),
            key=lambda entry: (entry["cluster_id"], entry["observation_id"]),
        ),
        "item_tags": sorted(
            (_tag_snapshot(tag) for tag in tags),
            key=lambda entry: entry["id"],
        ),
    }


# ---------------------------------------------------------------------------
# Undo helpers
# ---------------------------------------------------------------------------


def _require_snapshot_uuid(value: Any, *, label: str) -> uuid.UUID:
    parsed = _uuid_or_none(value)
    if parsed is None:
        raise UndoConflict(f"Stored change snapshot is missing a valid {label}")
    return parsed


def _state_conflict(message: str) -> UndoConflict:
    return UndoConflict(message, code="undo_conflict")


def _db_tag_key(snapshot: dict[str, Any]) -> tuple[str, str, str | None, str | None]:
    entity_id = snapshot.get("entity_id")
    return (
        str(snapshot.get("item_id")),
        str(snapshot.get("kind")),
        str(snapshot.get("label")) if snapshot.get("label") is not None else None,
        str(entity_id) if entity_id else None,
    )


def _tag_matches_snapshot(tag: ItemTag, snapshot: dict[str, Any]) -> bool:
    return (
        str(tag.id) == str(snapshot.get("id"))
        and str(tag.item_id) == str(snapshot.get("item_id"))
        and tag.kind == snapshot.get("kind")
        and tag.label == snapshot.get("label")
        and (
            str(tag.entity_id) if tag.entity_id else None
        )
        == (str(snapshot.get("entity_id")) if snapshot.get("entity_id") else None)
    )


def _insert_tag_from_snapshot(
    db: Session,
    snapshot: dict[str, Any],
    *,
    created_by_id: uuid.UUID | None,
) -> ItemTag:
    tag = ItemTag(
        id=_require_snapshot_uuid(snapshot.get("id"), label="item tag id"),
        item_id=_require_snapshot_uuid(snapshot.get("item_id"), label="item id"),
        kind=str(snapshot.get("kind")),
        label=str(snapshot.get("label")),
        entity_id=_uuid_or_none(snapshot.get("entity_id")),
        created_by_id=created_by_id,
    )
    db.add(tag)
    return tag


def _find_other_tag_with_key(
    db: Session,
    snapshot: dict[str, Any],
    *,
    exclude_ids: set[uuid.UUID] | None = None,
) -> ItemTag | None:
    item_id = _require_snapshot_uuid(snapshot.get("item_id"), label="item id")
    entity_id = _uuid_or_none(snapshot.get("entity_id"))
    query = select(ItemTag).where(
        ItemTag.item_id == item_id,
        ItemTag.kind == str(snapshot.get("kind")),
        ItemTag.label == str(snapshot.get("label")),
    )
    if entity_id is None:
        query = query.where(ItemTag.entity_id.is_(None))
    else:
        query = query.where(ItemTag.entity_id == entity_id)
    if exclude_ids:
        query = query.where(~ItemTag.id.in_(exclude_ids))
    return db.scalars(query.limit(1)).first()


def _undo_tags(
    db: Session,
    actor: User,
    original: ChangeEvent,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    context = original.scope_json if isinstance(original.scope_json, dict) else {}
    payload = context.get("payload")
    if not isinstance(payload, dict):
        payload = {}
    added = [entry for entry in payload.get("added", []) or [] if isinstance(entry, dict)]
    removed = [entry for entry in payload.get("removed", []) or [] if isinstance(entry, dict)]
    updated = [entry for entry in payload.get("updated", []) or [] if isinstance(entry, dict)]

    raw_item_ids = payload.get("item_ids")
    if not isinstance(raw_item_ids, list) or not raw_item_ids:
        raw_item_ids = []
        for snap in (original.before_json, original.after_json):
            if isinstance(snap, dict) and isinstance(snap.get("items"), dict):
                raw_item_ids.extend(snap["items"].keys())
    item_ids: list[uuid.UUID] = []
    seen_items: set[uuid.UUID] = set()
    for raw in raw_item_ids:
        parsed = _uuid_or_none(raw)
        if parsed and parsed not in seen_items:
            seen_items.add(parsed)
            item_ids.append(parsed)

    before_complete = _tags_snapshot_for_items(db, item_ids)

    # Pre-validate and plan without mutating.
    deletions: list[ItemTag] = []
    updates: list[tuple[ItemTag, dict[str, Any]] | tuple[None, dict[str, Any]]] = []
    insertions: list[dict[str, Any]] = []
    handled_ids: set[uuid.UUID] = set()

    for snap in added:
        tag_id = _require_snapshot_uuid(snap.get("id"), label="item tag id")
        row = db.get(ItemTag, tag_id)
        if row is not None:
            if not _tag_matches_snapshot(row, snap):
                raise _state_conflict(
                    f"Tag {tag_id} changed after the action and cannot be removed safely"
                )
            deletions.append(row)
            handled_ids.add(tag_id)
        else:
            other = _find_other_tag_with_key(db, snap)
            if other is not None and other.id not in {
                _uuid_or_none(entry.get("id")) for entry in removed
            }:
                raise _state_conflict(
                    f"A different tag now occupies the same key as added tag {tag_id}"
                )

    for snap in removed:
        tag_id = _require_snapshot_uuid(snap.get("id"), label="item tag id")
        row = db.get(ItemTag, tag_id)
        if row is not None:
            if not _tag_matches_snapshot(row, snap):
                raise _state_conflict(
                    f"Tag {tag_id} changed after removal and cannot be restored safely"
                )
            handled_ids.add(tag_id)
            continue
        other = _find_other_tag_with_key(db, snap)
        if other is not None:
            raise _state_conflict(
                f"A different tag now occupies the key of removed tag {tag_id}"
            )
        insertions.append(snap)
        handled_ids.add(tag_id)

    for update in updated:
        before_snap = update.get("before")
        after_snap = update.get("after")
        if not isinstance(before_snap, dict) or not isinstance(after_snap, dict):
            continue
        tag_id = _require_snapshot_uuid(before_snap.get("id"), label="item tag id")
        row = db.get(ItemTag, tag_id)
        if row is None:
            other = _find_other_tag_with_key(db, before_snap)
            if other is not None:
                raise _state_conflict(
                    f"A different tag now occupies the key of updated tag {tag_id}"
                )
            insertions.append(before_snap)
            handled_ids.add(tag_id)
            continue
        if _tag_matches_snapshot(row, after_snap) or _tag_matches_snapshot(
            row, before_snap
        ):
            other = _find_other_tag_with_key(
                db, before_snap, exclude_ids={tag_id}
            )
            if other is not None:
                raise _state_conflict(
                    f"Restoring tag {tag_id} would collide with another tag"
                )
            updates.append((row, before_snap))
            handled_ids.add(tag_id)
            continue
        raise _state_conflict(
            f"Tag {tag_id} changed after the action and cannot be restored safely"
        )

    # Reject key collisions with unrelated current tags before mutating.
    planned_tuples = {
        _db_tag_key(snap) for snap in insertions
    } | {
        _db_tag_key(snap) for _, snap in updates
    }
    if planned_tuples:
        for item_id in item_ids:
            existing_rows = db.scalars(
                select(ItemTag).where(ItemTag.item_id == item_id)
            ).all()
            for row in existing_rows:
                if row.id in handled_ids:
                    continue
                current_key = (
                    str(row.item_id),
                    row.kind,
                    row.label,
                    str(row.entity_id) if row.entity_id else None,
                )
                if current_key in planned_tuples:
                    raise _state_conflict(
                        "Restoring tags would collide with an unrelated tag added later"
                    )

    # Apply mutations.
    for row in deletions:
        db.delete(row)
    if deletions:
        db.flush()
    for row, snap in updates:
        row.item_id = _require_snapshot_uuid(snap.get("item_id"), label="item id")
        row.kind = str(snap.get("kind"))
        row.label = str(snap.get("label"))
        row.entity_id = _uuid_or_none(snap.get("entity_id"))
    created_by_map = {row.id: row.created_by_id for row in deletions}
    for snap in insertions:
        tag_id = _require_snapshot_uuid(snap.get("id"), label="item tag id")
        _insert_tag_from_snapshot(
            db, snap, created_by_id=created_by_map.get(tag_id, actor.id)
        )
    db.flush()

    after_complete = _tags_snapshot_for_items(db, item_ids)
    comp_payload = {
        "undo_of_id": str(original.id),
        "original_action": original.action_type,
        "item_ids": [str(item_id) for item_id in item_ids],
        "removed": [_tag_snapshot(row) for row in deletions],
        "restored": list(insertions),
        "updated": [
            {"before": snap} for _, snap in updates
        ],
    }
    targets = [str(item_id) for item_id in item_ids]
    return before_complete, after_complete, comp_payload, targets


# ---------------------------------------------------------------------------
# Master mapping undo helpers
# ---------------------------------------------------------------------------


def _snapshot_entities(event: ChangeEvent, key: str) -> dict[str, dict[str, Any]]:
    snapshot = getattr(event, key)
    if not isinstance(snapshot, dict):
        return {}
    return {
        str(entry["id"]): entry
        for entry in snapshot.get("entities", []) or []
        if isinstance(entry, dict) and entry.get("id")
    }


def _snapshot_aliases(event: ChangeEvent, key: str) -> dict[str, dict[str, Any]]:
    snapshot = getattr(event, key)
    if not isinstance(snapshot, dict):
        return {}
    return {
        str(entry["id"]): entry
        for entry in snapshot.get("aliases", []) or []
        if isinstance(entry, dict) and entry.get("id")
    }


def _snapshot_clusters(event: ChangeEvent, key: str) -> dict[str, dict[str, Any]]:
    snapshot = getattr(event, key)
    if not isinstance(snapshot, dict):
        return {}
    return {
        str(entry["id"]): entry
        for entry in snapshot.get("clusters", []) or []
        if isinstance(entry, dict) and entry.get("id")
    }


def _snapshot_members(event: ChangeEvent, key: str) -> set[tuple[str, str]]:
    snapshot = getattr(event, key)
    if not isinstance(snapshot, dict):
        return set()
    return {
        (str(entry["cluster_id"]), str(entry["observation_id"]))
        for entry in snapshot.get("cluster_members", []) or []
        if isinstance(entry, dict)
        and entry.get("cluster_id")
        and entry.get("observation_id")
    }


def _snapshot_tags(event: ChangeEvent, key: str) -> dict[str, dict[str, Any]]:
    snapshot = getattr(event, key)
    if not isinstance(snapshot, dict):
        return {}
    return {
        str(entry["id"]): entry
        for entry in snapshot.get("item_tags", []) or []
        if isinstance(entry, dict) and entry.get("id")
    }


def _entity_matches(entity: MasterEntity, snapshot: dict[str, Any]) -> bool:
    return (
        entity.kind == snapshot.get("kind")
        and entity.name == snapshot.get("name")
        and entity.status == snapshot.get("status")
        and (
            str(entity.merged_into_id) if entity.merged_into_id else None
        )
        == (
            str(snapshot.get("merged_into_id"))
            if snapshot.get("merged_into_id")
            else None
        )
    )


def _assert_entity_matches_snapshot(
    entity: MasterEntity | None, snapshot: dict[str, Any], *, label: str
) -> MasterEntity:
    if entity is None:
        raise _state_conflict(f"{label} entity no longer exists")
    if not _entity_matches(entity, snapshot):
        raise _state_conflict(
            f"{label} entity {entity.id} changed after the original action"
        )
    return entity


def _restore_entity_from_snapshot(
    entity: MasterEntity, snapshot: dict[str, Any]
) -> None:
    entity.kind = str(snapshot.get("kind"))
    entity.name = str(snapshot.get("name"))
    entity.status = str(snapshot.get("status"))
    entity.merged_into_id = _uuid_or_none(snapshot.get("merged_into_id"))
    entity.updated_by_id = _uuid_or_none(snapshot.get("updated_by_id"))


def _cluster_matches(cluster: FaceCluster, snapshot: dict[str, Any]) -> bool:
    return (
        cluster.status == snapshot.get("status")
        and (
            str(cluster.entity_id) if cluster.entity_id else None
        )
        == (str(snapshot.get("entity_id")) if snapshot.get("entity_id") else None)
        and (
            str(cluster.suggested_entity_id)
            if cluster.suggested_entity_id
            else None
        )
        == (
            str(snapshot.get("suggested_entity_id"))
            if snapshot.get("suggested_entity_id")
            else None
        )
    )


def _restore_cluster_from_snapshot(
    cluster: FaceCluster, snapshot: dict[str, Any]
) -> None:
    cluster.status = str(snapshot.get("status"))
    cluster.entity_id = _uuid_or_none(snapshot.get("entity_id"))
    cluster.suggested_entity_id = _uuid_or_none(
        snapshot.get("suggested_entity_id")
    )


def _assert_cluster_matches_snapshot(
    cluster: FaceCluster | None, snapshot: dict[str, Any], *, label: str
) -> FaceCluster:
    if cluster is None:
        raise _state_conflict(f"{label} face cluster no longer exists")
    if not _cluster_matches(cluster, snapshot):
        raise _state_conflict(
            f"{label} face cluster {cluster.id} changed after the original action"
        )
    return cluster


def _assert_cluster_memberships(
    db: Session,
    expected: set[tuple[str, str]],
    *,
    cluster_ids: set[uuid.UUID],
    observation_ids: set[uuid.UUID],
) -> None:
    conditions = []
    if cluster_ids:
        conditions.append(FaceClusterMember.cluster_id.in_(cluster_ids))
    if observation_ids:
        conditions.append(FaceClusterMember.observation_id.in_(observation_ids))
    if not conditions:
        return
    rows = db.scalars(
        select(FaceClusterMember).where(or_(*conditions))
    ).all()
    current = {(str(row.cluster_id), str(row.observation_id)) for row in rows}
    if current != expected:
        raise _state_conflict(
            "Face cluster memberships changed after the original action"
        )


def _restore_aliases(
    db: Session,
    before_aliases: dict[str, dict[str, Any]],
    after_aliases: dict[str, dict[str, Any]],
) -> None:
    current_ids = set(before_aliases) | set(after_aliases)
    current_rows = {
        row.id: row
        for row in db.scalars(
            select(EntityAlias).where(EntityAlias.id.in_(
                [_uuid_or_none(entry) for entry in current_ids if _uuid_or_none(entry)]
            ))
        ).all()
    }
    for alias_id in list(current_rows):
        row = current_rows[alias_id]
        key = str(alias_id)
        if key not in before_aliases:
            db.delete(row)
    db.flush()
    for key, snapshot in before_aliases.items():
        alias_id = _require_snapshot_uuid(snapshot.get("id"), label="alias id")
        row = db.get(EntityAlias, alias_id)
        target_entity = _require_snapshot_uuid(
            snapshot.get("entity_id"), label="alias entity id"
        )
        alias_text = str(snapshot.get("alias"))
        if row is None:
            row = EntityAlias(
                id=alias_id,
                entity_id=target_entity,
                alias=alias_text,
            )
            db.add(row)
        else:
            row.entity_id = target_entity
            row.alias = alias_text
    db.flush()


def _restore_item_tags(
    db: Session,
    before_tags: dict[str, dict[str, Any]],
    after_tags: dict[str, dict[str, Any]],
    *,
    actor: User,
) -> None:
    affected_ids = {
        parsed
        for key in set(before_tags) | set(after_tags)
        if (parsed := _uuid_or_none(key)) is not None
    }
    current_rows = (
        list(
            db.scalars(
                select(ItemTag).where(ItemTag.id.in_(affected_ids))
            ).all()
        )
        if affected_ids
        else []
    )
    created_by_map = {row.id: row.created_by_id for row in current_rows}
    for row in current_rows:
        db.delete(row)
    if current_rows:
        db.flush()

    before_tuples = {_db_tag_key(snap) for snap in before_tags.values()}
    if before_tuples:
        existing_rows = list(db.scalars(select(ItemTag)).all())
        for row in existing_rows:
            current_key = (
                str(row.item_id),
                row.kind,
                row.label,
                str(row.entity_id) if row.entity_id else None,
            )
            if current_key in before_tuples:
                raise _state_conflict(
                    "Restoring item tags would collide with an unrelated later tag"
                )
    for key, snapshot in before_tags.items():
        tag_id = _require_snapshot_uuid(snapshot.get("id"), label="item tag id")
        _insert_tag_from_snapshot(
            db, snapshot, created_by_id=created_by_map.get(tag_id, actor.id)
        )
    if before_tags:
        db.flush()


def _deactivate_created_entity(db: Session, actor: User, entity: MasterEntity) -> None:
    entity.status = EntityStatus.merged.value
    entity.merged_into_id = None
    entity.updated_by_id = actor.id


def _undo_create_entity(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    after_entities = _snapshot_entities(original, "after_json")
    before_entities = _snapshot_entities(original, "before_json")
    context = original.scope_json if isinstance(original.scope_json, dict) else {}
    payload = context.get("payload") if isinstance(context.get("payload"), dict) else {}
    entity_id = _uuid_or_none(payload.get("entity_id"))
    if entity_id is None and after_entities:
        entity_id = _uuid_or_none(next(iter(after_entities.values())).get("id"))
    if entity_id is None or str(entity_id) not in after_entities:
        raise _state_conflict("Create event snapshot does not identify the entity")
    after_snap = after_entities[str(entity_id)]
    entity = _assert_entity_matches_snapshot(
        db.get(MasterEntity, entity_id), after_snap, label="Created"
    )
    if str(entity.id) in before_entities:
        _restore_entity_from_snapshot(entity, before_entities[str(entity.id)])
        return
    # A created entity must not have acquired aliases, tags or cluster links.
    has_alias = db.scalar(
        select(func.count()).select_from(EntityAlias).where(
            EntityAlias.entity_id == entity.id
        )
    )
    has_tags = db.scalar(
        select(func.count()).select_from(ItemTag).where(
            ItemTag.entity_id == entity.id
        )
    )
    has_clusters = db.scalar(
        select(func.count()).select_from(FaceCluster).where(
            or_(
                FaceCluster.entity_id == entity.id,
                FaceCluster.suggested_entity_id == entity.id,
            )
        )
    )
    if has_alias or has_tags or has_clusters:
        raise _state_conflict(
            "Created entity is referenced by later changes and cannot be deactivated"
        )
    _deactivate_created_entity(db, actor, entity)


def _undo_rename_entity(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    after_entities = _snapshot_entities(original, "after_json")
    before_entities = _snapshot_entities(original, "before_json")
    if not before_entities or not after_entities:
        raise _state_conflict("Rename event is missing entity snapshots")
    entity_key = next(iter(before_entities))
    before_ent = before_entities[entity_key]
    after_ent = after_entities.get(entity_key)
    if after_ent is None:
        raise _state_conflict("Rename event is missing the renamed entity")
    entity = _assert_entity_matches_snapshot(
        db.get(MasterEntity, _require_snapshot_uuid(entity_key, label="entity id")),
        after_ent,
        label="Renamed",
    )

    before_aliases = _snapshot_aliases(original, "before_json")
    after_aliases = _snapshot_aliases(original, "after_json")
    expected_alias_ids = set(after_aliases)
    current_aliases = {
        row.id: row
        for row in db.scalars(
            select(EntityAlias).where(EntityAlias.entity_id == entity.id)
        ).all()
    }
    current_map = {str(row.id): row for row in current_aliases.values()}
    if set(current_map) != expected_alias_ids:
        raise _state_conflict(
            "Entity aliases changed after the rename and cannot be restored safely"
        )
    for alias_key, snapshot in after_aliases.items():
        row = current_map.get(alias_key)
        if row is None or row.alias != snapshot.get("alias"):
            raise _state_conflict(
                "Entity aliases changed after the rename and cannot be restored safely"
            )

    # Active-name collision check before restoring the old canonical name.
    old_name = str(before_ent.get("name"))
    duplicate = db.scalars(
        select(MasterEntity).where(
            MasterEntity.kind == entity.kind,
            MasterEntity.status == EntityStatus.active.value,
            func.lower(MasterEntity.name) == old_name.lower(),
            MasterEntity.id != entity.id,
        ).limit(1)
    ).first()
    if duplicate is not None:
        raise _state_conflict(
            f"Cannot restore name {old_name!r}: another active entity uses it"
        )

    before_tags = _snapshot_tags(original, "before_json")
    after_tags = _snapshot_tags(original, "after_json")
    affected_tag_ids = {
        parsed
        for key in set(before_tags) | set(after_tags)
        if (parsed := _uuid_or_none(key)) is not None
    }
    current_tags = {
        str(row.id): row
        for row in (
            db.scalars(select(ItemTag).where(ItemTag.id.in_(affected_tag_ids))).all()
            if affected_tag_ids
            else []
        )
    }
    for tag_key, snapshot in after_tags.items():
        row = current_tags.get(tag_key)
        if row is None or not _tag_matches_snapshot(row, snapshot):
            raise _state_conflict(
                "Item tags changed after the rename and cannot be restored safely"
            )
    for tag_key in before_tags:
        if tag_key not in after_tags and tag_key in current_tags:
            raise _state_conflict(
                "Item tags changed after the rename and cannot be restored safely"
            )
    before_tag_tuples = {_db_tag_key(snap) for snap in before_tags.values()}
    if before_tag_tuples:
        for row in db.scalars(select(ItemTag)).all():
            if row.id in affected_tag_ids:
                continue
            current_key = (
                str(row.item_id),
                row.kind,
                row.label,
                str(row.entity_id) if row.entity_id else None,
            )
            if current_key in before_tag_tuples:
                raise _state_conflict(
                    "Restoring renamed tags would collide with a later unrelated tag"
                )

    _restore_aliases(db, before_aliases, after_aliases)
    _restore_entity_from_snapshot(entity, before_ent)
    db.flush()
    _restore_item_tags(db, before_tags, after_tags, actor=actor)
    # Restoring a pre-rename duplicate target-label row could leave a stale
    # label for the restored entity; canonicalize to the restored name again.
    restored_tags = entity_tags_for_entity(db, entity.id)
    merge_and_relabel_entity_tags(db, restored_tags, entity.name)
    db.flush()


def _undo_merge_entities(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    before_entities = _snapshot_entities(original, "before_json")
    after_entities = _snapshot_entities(original, "after_json")
    if len(before_entities) != 2 or not after_entities:
        raise _state_conflict("Merge event is missing entity snapshots")
    context = original.scope_json if isinstance(original.scope_json, dict) else {}
    payload = context.get("payload") if isinstance(context.get("payload"), dict) else {}
    source_id = _uuid_or_none(payload.get("source_id"))
    target_id = _uuid_or_none(payload.get("target_id"))
    if source_id is None or target_id is None:
        # Fall back to merged/active status in snapshots.
        for key, snapshot in after_entities.items():
            if snapshot.get("status") == EntityStatus.merged.value:
                source_id = _uuid_or_none(key)
            elif snapshot.get("status") == EntityStatus.active.value:
                target_id = _uuid_or_none(key)
    if source_id is None or target_id is None:
        raise _state_conflict("Merge event is missing source/target ids")

    source_before = before_entities.get(str(source_id))
    target_before = before_entities.get(str(target_id))
    source_after = after_entities.get(str(source_id))
    target_after = after_entities.get(str(target_id))
    if not source_before or not target_before or not source_after or not target_after:
        raise _state_conflict("Merge event is missing source/target snapshots")

    source = _assert_entity_matches_snapshot(
        db.get(MasterEntity, source_id), source_after, label="Merged source"
    )
    target = _assert_entity_matches_snapshot(
        db.get(MasterEntity, target_id), target_after, label="Merge target"
    )

    # Restoring active source name must not collide with another active row.
    source_name = str(source_before.get("name"))
    duplicate = db.scalars(
        select(MasterEntity).where(
            MasterEntity.kind == source_before.get("kind"),
            MasterEntity.status == EntityStatus.active.value,
            func.lower(MasterEntity.name) == source_name.lower(),
            MasterEntity.id != source.id,
        ).limit(1)
    ).first()
    if duplicate is not None:
        raise _state_conflict(
            f"Cannot restore entity name {source_name!r}: another active entity uses it"
        )

    before_aliases = _snapshot_aliases(original, "before_json")
    after_aliases = _snapshot_aliases(original, "after_json")
    current_aliases = list(
        db.scalars(
            select(EntityAlias).where(EntityAlias.entity_id.in_([source.id, target.id]))
        ).all()
    )
    current_alias_map = {str(row.id): row for row in current_aliases}
    if set(current_alias_map) != set(after_aliases):
        raise _state_conflict(
            "Entity aliases changed after the merge and cannot be restored safely"
        )
    for alias_key, snapshot in after_aliases.items():
        row = current_alias_map[alias_key]
        if str(row.entity_id) != str(snapshot.get("entity_id")) or row.alias != snapshot.get("alias"):
            raise _state_conflict(
                "Entity aliases changed after the merge and cannot be restored safely"
            )

    before_clusters = _snapshot_clusters(original, "before_json")
    after_clusters = _snapshot_clusters(original, "after_json")
    for cluster_key, snapshot in after_clusters.items():
        cluster = _assert_cluster_matches_snapshot(
            db.get(FaceCluster, _require_snapshot_uuid(cluster_key, label="cluster id")),
            snapshot,
            label="Merged",
        )
        if cluster_key not in before_clusters:
            raise _state_conflict("Merge event is missing cluster before snapshot")

    before_tags = _snapshot_tags(original, "before_json")
    after_tags = _snapshot_tags(original, "after_json")
    affected_tag_ids = {
        parsed
        for key in set(before_tags) | set(after_tags)
        if (parsed := _uuid_or_none(key)) is not None
    }
    current_tags = {
        str(row.id): row
        for row in (
            db.scalars(select(ItemTag).where(ItemTag.id.in_(affected_tag_ids))).all()
            if affected_tag_ids
            else []
        )
    }
    for tag_key, snapshot in after_tags.items():
        row = current_tags.get(tag_key)
        if row is None or not _tag_matches_snapshot(row, snapshot):
            raise _state_conflict(
                "Item tags changed after the merge and cannot be restored safely"
            )
    for tag_key in before_tags:
        if tag_key not in after_tags and tag_key in current_tags:
            raise _state_conflict(
                "Item tags changed after the merge and cannot be restored safely"
            )
    before_tag_tuples = {_db_tag_key(snap) for snap in before_tags.values()}
    if before_tag_tuples:
        for row in db.scalars(select(ItemTag)).all():
            if row.id in affected_tag_ids:
                continue
            current_key = (
                str(row.item_id),
                row.kind,
                row.label,
                str(row.entity_id) if row.entity_id else None,
            )
            if current_key in before_tag_tuples:
                raise _state_conflict(
                    "Restoring merged tags would collide with a later unrelated tag"
                )

    # Apply: aliases, entities, tags, clusters.
    _restore_aliases(db, before_aliases, after_aliases)
    _restore_entity_from_snapshot(source, source_before)
    _restore_entity_from_snapshot(target, target_before)
    db.flush()
    _restore_item_tags(db, before_tags, after_tags, actor=actor)
    for cluster_key, snapshot in before_clusters.items():
        cluster = db.get(
            FaceCluster, _require_snapshot_uuid(cluster_key, label="cluster id")
        )
        if cluster is None:
            raise _state_conflict("Merged face cluster no longer exists")
        _restore_cluster_from_snapshot(cluster, snapshot)
    db.flush()


def _undo_confirm_cluster(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    before_clusters = _snapshot_clusters(original, "before_json")
    after_clusters = _snapshot_clusters(original, "after_json")
    if not before_clusters or not after_clusters:
        raise _state_conflict("Confirm event is missing cluster snapshots")
    cluster_key = next(iter(before_clusters))
    cluster_id = _require_snapshot_uuid(cluster_key, label="cluster id")
    cluster = _assert_cluster_matches_snapshot(
        db.get(FaceCluster, cluster_id),
        after_clusters[cluster_key],
        label="Confirmed",
    )
    before_members = _snapshot_members(original, "before_json")
    after_members = _snapshot_members(original, "after_json")
    _assert_cluster_memberships(
        db,
        after_members,
        cluster_ids={cluster_id},
        observation_ids={
            _uuid_or_none(obs)
            for _, obs in (before_members | after_members)
            if _uuid_or_none(obs)
        },
    )

    context = original.scope_json if isinstance(original.scope_json, dict) else {}
    payload = context.get("payload") if isinstance(context.get("payload"), dict) else {}
    entity_id = _uuid_or_none(payload.get("entity_id"))
    created_entity = bool(payload.get("created_entity"))
    if entity_id is not None:
        after_entities = _snapshot_entities(original, "after_json")
        entity_snap = after_entities.get(str(entity_id))
        if entity_snap is not None:
            entity = _assert_entity_matches_snapshot(
                db.get(MasterEntity, entity_id), entity_snap, label="Confirmed"
            )
        else:
            entity = db.get(MasterEntity, entity_id)
            if entity is None or entity.status != EntityStatus.active.value:
                raise _state_conflict(
                    "Confirmed entity changed after cluster confirmation"
                )
        if created_entity:
            aliases = db.scalar(
                select(func.count()).select_from(EntityAlias).where(
                    EntityAlias.entity_id == entity.id
                )
            )
            tags = db.scalar(
                select(func.count()).select_from(ItemTag).where(
                    ItemTag.entity_id == entity.id
                )
            )
            other_clusters = db.scalar(
                select(func.count()).select_from(FaceCluster).where(
                    FaceCluster.id != cluster.id,
                    or_(
                        FaceCluster.entity_id == entity.id,
                        FaceCluster.suggested_entity_id == entity.id,
                    ),
                )
            )
            if aliases or tags or other_clusters:
                raise _state_conflict(
                    "Created entity is referenced by later changes and cannot be deactivated"
                )
            _deactivate_created_entity(db, actor, entity)

    _restore_cluster_from_snapshot(cluster, before_clusters[cluster_key])
    db.flush()


def _undo_assign_cluster(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    del actor
    before_clusters = _snapshot_clusters(original, "before_json")
    after_clusters = _snapshot_clusters(original, "after_json")
    if not before_clusters or not after_clusters:
        raise _state_conflict("Assign event is missing cluster snapshots")
    cluster_key = next(iter(before_clusters))
    cluster_id = _require_snapshot_uuid(cluster_key, label="cluster id")
    cluster = _assert_cluster_matches_snapshot(
        db.get(FaceCluster, cluster_id),
        after_clusters[cluster_key],
        label="Assigned",
    )
    context = original.scope_json if isinstance(original.scope_json, dict) else {}
    payload = context.get("payload") if isinstance(context.get("payload"), dict) else {}
    entity_id = _uuid_or_none(payload.get("entity_id"))
    if entity_id is not None and db.get(MasterEntity, entity_id) is None:
        raise _state_conflict("Assigned entity no longer exists")
    before_members = _snapshot_members(original, "before_json")
    after_members = _snapshot_members(original, "after_json")
    _assert_cluster_memberships(
        db,
        after_members,
        cluster_ids={cluster_id},
        observation_ids={
            _uuid_or_none(obs)
            for _, obs in (before_members | after_members)
            if _uuid_or_none(obs)
        },
    )
    _restore_cluster_from_snapshot(cluster, before_clusters[cluster_key])
    db.flush()


def _undo_ignore_cluster(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    del actor
    before_clusters = _snapshot_clusters(original, "before_json")
    after_clusters = _snapshot_clusters(original, "after_json")
    if not before_clusters or not after_clusters:
        raise _state_conflict("Ignore event is missing cluster snapshots")
    cluster_key = next(iter(before_clusters))
    cluster_id = _require_snapshot_uuid(cluster_key, label="cluster id")
    cluster = _assert_cluster_matches_snapshot(
        db.get(FaceCluster, cluster_id),
        after_clusters[cluster_key],
        label="Ignored",
    )
    before_members = _snapshot_members(original, "before_json")
    after_members = _snapshot_members(original, "after_json")
    _assert_cluster_memberships(
        db,
        after_members,
        cluster_ids={cluster_id},
        observation_ids={
            _uuid_or_none(obs)
            for _, obs in (before_members | after_members)
            if _uuid_or_none(obs)
        },
    )
    _restore_cluster_from_snapshot(cluster, before_clusters[cluster_key])
    db.flush()


def _undo_split_cluster(
    db: Session, actor: User, original: ChangeEvent
) -> None:
    del actor
    before_clusters = _snapshot_clusters(original, "before_json")
    after_clusters = _snapshot_clusters(original, "after_json")
    before_members = _snapshot_members(original, "before_json")
    after_members = _snapshot_members(original, "after_json")
    if not before_clusters or len(after_clusters) < 2:
        raise _state_conflict("Split event is missing cluster snapshots")
    context = original.scope_json if isinstance(original.scope_json, dict) else {}
    payload = context.get("payload") if isinstance(context.get("payload"), dict) else {}
    source_id = _uuid_or_none(payload.get("cluster_id"))
    new_id = _uuid_or_none(payload.get("new_cluster_id"))
    if source_id is None or new_id is None:
        before_ids = set(before_clusters)
        after_ids = set(after_clusters)
        new_keys = after_ids - before_ids
        if len(new_keys) == 1:
            new_id = _uuid_or_none(next(iter(new_keys)))
        elif len(after_ids) == 2:
            # Fall back only when ids are unambiguous in snapshots.
            new_id = None
        source_id = source_id or (
            _uuid_or_none(next(iter(before_clusters))) if len(before_clusters) == 1 else None
        )
    if source_id is None or new_id is None:
        raise _state_conflict("Split event is missing source/new cluster ids")

    source_after = after_clusters.get(str(source_id))
    new_after = after_clusters.get(str(new_id))
    source_before = before_clusters.get(str(source_id))
    if not source_after or not new_after or not source_before:
        raise _state_conflict("Split event is missing source/new cluster snapshots")
    source = _assert_cluster_matches_snapshot(
        db.get(FaceCluster, source_id), source_after, label="Split source"
    )
    new_cluster = _assert_cluster_matches_snapshot(
        db.get(FaceCluster, new_id), new_after, label="Split candidate"
    )

    observation_ids = {
        _uuid_or_none(obs)
        for _, obs in (before_members | after_members)
        if _uuid_or_none(obs)
    }
    _assert_cluster_memberships(
        db,
        after_members,
        cluster_ids={source_id, new_id},
        observation_ids=observation_ids,
    )

    # Rejoin any observation currently in the new cluster back to the source.
    moved_back: list[uuid.UUID] = []
    for cluster_key, obs_key in sorted(after_members):
        if _uuid_or_none(cluster_key) != new_id:
            continue
        obs_id = _require_snapshot_uuid(obs_key, label="observation id")
        member = db.get(FaceClusterMember, (new_id, obs_id))
        if member is not None:
            db.delete(member)
            moved_back.append(obs_id)
    if moved_back:
        db.flush()
    existing_members_by_obs = {
        row.observation_id: row
        for row in db.scalars(
            select(FaceClusterMember).where(
                FaceClusterMember.observation_id.in_(moved_back)
            )
        ).all()
    } if moved_back else {}
    for obs_id in moved_back:
        if obs_id in existing_members_by_obs:
            existing_members_by_obs[obs_id].cluster_id = source_id
        else:
            db.add(
                FaceClusterMember(cluster_id=source_id, observation_id=obs_id)
            )
    db.flush()

    _restore_cluster_from_snapshot(source, source_before)
    db.delete(new_cluster)
    db.flush()


_MAPPING_ADAPTERS = {
    ENTITY_CREATED_ACTION: _undo_create_entity,
    ENTITY_RENAMED_ACTION: _undo_rename_entity,
    ENTITY_MERGED_ACTION: _undo_merge_entities,
    CLUSTER_CONFIRMED_ACTION: _undo_confirm_cluster,
    CLUSTER_ASSIGNED_ACTION: _undo_assign_cluster,
    CLUSTER_IGNORED_ACTION: _undo_ignore_cluster,
    CLUSTER_SPLIT_ACTION: _undo_split_cluster,
}


# ---------------------------------------------------------------------------
# undo_change
# ---------------------------------------------------------------------------


def _record_compensating_event(
    db: Session,
    actor: User,
    original: ChangeEvent,
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    payload: dict[str, Any],
    targets: list[str],
) -> ChangeEvent:
    compensating = record_change(
        db,
        actor,
        f"undo_{original.action_type}",
        original.scope,
        before=before,
        after=after,
        targets=targets,
        payload=payload,
    )
    compensating.undo_of_id = original.id
    original.undone_by_id = compensating.id
    db.flush()
    return compensating


def undo_change(
    db: Session,
    actor: User,
    change_id: uuid.UUID | str,
) -> ChangeEvent:
    """Undo exactly one tag or master-mapping ChangeEvent.

    Requires the ``undo`` capability (team_member, leader, maintainer) for an
    active, approved account. A successful call flushes (never commits) the
    inverse mutations, marks the original ``undone_by_id`` and inserts one
    compensating event with ``undo_of_id = original.id``. On any conflict or
    error the savepoint is rolled back and no row/event is changed.
    """
    _require_actor(actor, capability="undo")
    parsed_id = _uuid_or_none(change_id)
    if parsed_id is None:
        raise HistoryValidationError("change_id must be a valid UUID")

    acquire_candidate_cluster_lock(db)
    original = db.scalar(
        select(ChangeEvent)
        .where(ChangeEvent.id == parsed_id)
        .with_for_update()
    )
    if original is None:
        raise ChangeNotFoundError(f"Change event not found: {parsed_id}")
    if original.scope not in ALLOWED_CHANGE_SCOPES:
        raise UndoConflict(
            f"Change scope {original.scope!r} is not undoable",
            code="undo_not_supported",
        )
    if original.undo_of_id is not None:
        raise UndoConflict(
            "Compensating undo events cannot be undone",
            code="undo_not_allowed",
        )
    if original.undone_by_id is not None:
        raise UndoConflict(
            "This change has already been undone",
            code="already_undone",
        )
    if original.action_type not in UNDOABLE_ACTIONS.get(original.scope, frozenset()):
        raise UndoConflict(
            f"Action {original.action_type!r} is not undoable",
            code="undo_not_supported",
        )

    _check_no_later_conflicts(db, original)

    try:
        with db.begin_nested():
            if original.scope == ChangeScope.tags.value:
                before, after, payload, targets = _undo_tags(
                    db, actor, original
                )
            else:
                adapter = _MAPPING_ADAPTERS.get(original.action_type)
                if adapter is None:
                    raise UndoConflict(
                        f"Action {original.action_type!r} is not undoable",
                        code="undo_not_supported",
                    )
                scope = _collect_mapping_scope(original)
                before = _capture_mapping_state(db, scope)
                adapter(db, actor, original)
                after = _capture_mapping_state(db, scope)
                context = (
                    original.scope_json
                    if isinstance(original.scope_json, dict)
                    else {}
                )
                orig_payload = (
                    context.get("payload")
                    if isinstance(context.get("payload"), dict)
                    else {}
                )
                raw_targets = orig_payload.get("targets")
                if isinstance(raw_targets, list):
                    targets = [str(entry) for entry in raw_targets]
                else:
                    targets = [str(entity_id) for entity_id in sorted(scope.entity_ids, key=str)]
                payload = {
                    "undo_of_id": str(original.id),
                    "original_action": original.action_type,
                    "original_payload": orig_payload,
                    "original_targets": targets,
                }
            compensating = _record_compensating_event(
                db,
                actor,
                original,
                before=before,
                after=after,
                payload=payload,
                targets=targets,
            )
            db.flush()
    except UndoConflict:
        db.expire_all()
        raise
    except IntegrityError as exc:
        db.expire_all()
        raise UndoConflict(
            "Undo failed due to a database uniqueness/integrity conflict",
            conflicts=[
                {
                    "change_id": str(original.id),
                    "reason": "Database integrity constraint prevented the inverse "
                    "restoration; later changes must be undone first",
                }
            ],
        ) from exc
    except Exception:
        db.expire_all()
        raise
    return compensating


__all__ = [
    "ALLOWED_CHANGE_SCOPES",
    "CLUSTER_ASSIGNED_ACTION",
    "CLUSTER_CONFIRMED_ACTION",
    "CLUSTER_IGNORED_ACTION",
    "CLUSTER_SPLIT_ACTION",
    "ChangeEventView",
    "ChangeNotFoundError",
    "DEFAULT_HISTORY_PER_PAGE",
    "ENTITY_CREATED_ACTION",
    "ENTITY_MERGED_ACTION",
    "ENTITY_RENAMED_ACTION",
    "HistoryError",
    "HistoryPage",
    "HistoryPermissionError",
    "HistoryValidationError",
    "MAX_HISTORY_PER_PAGE",
    "TAGS_ACTION",
    "UNDOABLE_ACTIONS",
    "UndoConflict",
    "list_history",
    "record_change",
    "serialize_change_event",
    "undo_change",
]
