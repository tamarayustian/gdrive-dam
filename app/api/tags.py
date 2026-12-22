"""Manual descriptive tagging API (independent from audience links)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import User
from app.permissions import require_library_editor, require_library_user
from app.services.tags import (
    TagKind,
    TagOp,
    TagService,
    TagValidationError,
    apply_tags,
)

router = APIRouter(prefix="/api", tags=["tags"])


class TagOpRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: TagKind
    label: str | None = None
    entity_id: uuid.UUID | None = None

    def to_op(self) -> TagOp:
        return TagOp(kind=self.kind, label=self.label, entity_id=self.entity_id)


class BulkTagsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_ids: list[uuid.UUID] = Field(min_length=1)
    add: list[TagOpRequest] = Field(default_factory=list)
    remove: list[TagOpRequest] = Field(default_factory=list)


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


@router.post("/tags/bulk")
def bulk_tags(
    payload: BulkTagsRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    add = [op.to_op() for op in payload.add]
    remove = [op.to_op() for op in payload.remove]
    try:
        events = apply_tags(db, actor, payload.item_ids, add, remove)
        event = next(iter(events), None)
        if event is None or len(events) != 1:
            raise _error(
                500,
                "history_error",
                "Tag action did not record exactly one change event",
            )
        db.commit()
    except TagValidationError as exc:
        # apply_tags validates before mutating, so there is nothing to undo.
        raise _error(exc.status_code, exc.code, exc.message) from exc
    except HTTPException:
        db.rollback()
        raise
    except Exception:
        db.rollback()
        raise
    context = event.scope_json
    action_payload = context.get("payload", {})
    return {
        "change_event_id": str(event.id),
        "item_ids": list(action_payload.get("item_ids", [])),
        # ``created`` and ``added`` are aliases for the same affected entries.
        "created": list(action_payload.get("added", [])),
        "added": list(action_payload.get("added", [])),
        "removed": list(action_payload.get("removed", [])),
        "tags": (event.after_json or {}).get("items", {}),
    }


@router.get("/tags")
def list_tags(
    kind: TagKind | None = None,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    _ = actor
    facets = TagService(db).list_tags(kind=kind)
    return {"tags": [facet.as_dict() for facet in facets]}


__all__ = [
    "BulkTagsRequest",
    "TagOpRequest",
    "router",
]
