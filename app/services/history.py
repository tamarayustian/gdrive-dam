"""Change history helper seam for undoable tag and master-mapping mutations.

Task 7 introduces this minimal single-event recorder so tag mutations already
write durable, structured history rows. Task 9 will build the full history /
undo service on top of the same ``record_change`` boundary and the snapshots
stored here:

- Callers own the transaction. ``record_change`` only ``flush``es; it never
  commits or rolls back, so the mutation and its history row succeed or fail
  atomically together.
- ``scope_json`` always has the standard shape
  ``{"scope": ..., "action": ..., "payload": {...}}``. ``payload`` carries the
  action-specific context (for tags: item_ids, normalized add/remove ops,
  targets and affected added/removed entries).
- ``before_json`` / ``after_json`` hold complete snapshots sufficient for
  Task 9 undo adapters to invert exactly one action without touching unrelated
  later edits.
- Only ``tags`` and ``master_mapping`` are undoable scopes. Audience link
  edits are intentionally excluded and must never call ``record_change``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.models import ChangeEvent, ChangeScope, User

ALLOWED_CHANGE_SCOPES = frozenset(scope.value for scope in ChangeScope)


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

    ``targets`` is an optional JSON-serializable list/object identifying the
    affected records; when supplied it is nested under ``payload["targets"]``
    (unless the caller already set it in ``payload``). The returned event has
    been flushed so its id and timestamps are available to the caller; the
    caller remains responsible for committing or rolling back.
    """
    scope_value = scope.value if isinstance(scope, ChangeScope) else scope
    if scope_value not in ALLOWED_CHANGE_SCOPES:
        raise ValueError(f"unsupported change scope: {scope_value!r}")
    if not isinstance(action_type, str) or not action_type.strip():
        raise ValueError("action_type must be a non-empty string")
    if actor is None or actor.id is None:
        raise ValueError("actor must be a persisted user")

    context_payload: dict[str, Any] = dict(payload) if payload is not None else {}
    if targets is not None:
        context_payload.setdefault("targets", targets)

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


__all__ = ["ALLOWED_CHANGE_SCOPES", "record_change"]
