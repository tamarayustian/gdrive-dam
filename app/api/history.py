"""Change history and action-level undo API."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import User
from app.permissions import require_library_user, require_undoer
from app.services.history import (
    DEFAULT_HISTORY_PER_PAGE,
    MAX_HISTORY_PER_PAGE,
    ChangeNotFoundError,
    HistoryError,
    HistoryPermissionError,
    HistoryValidationError,
    UndoConflict,
    list_history,
    serialize_change_event,
    undo_change,
)

router = APIRouter(prefix="/api", tags=["history"])


class UndoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


@router.get("/history")
def get_history(
    page: int = Query(default=1, ge=1),
    per_page: int = Query(
        default=DEFAULT_HISTORY_PER_PAGE, ge=1, le=MAX_HISTORY_PER_PAGE
    ),
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = list_history(db, actor, page=page, per_page=per_page)
    except HistoryPermissionError as exc:
        raise _error(403, exc.code, exc.message) from exc
    except HistoryValidationError as exc:
        raise _error(exc.status_code, exc.code, exc.message) from exc
    return result.as_dict()


@router.post("/history/{change_id}/undo")
def post_undo_change(
    change_id: uuid.UUID,
    payload: UndoRequest | None = None,
    actor: User = Depends(require_undoer),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    _ = payload
    try:
        compensating = undo_change(db, actor, change_id)
        original_id = compensating.undo_of_id
        original = (
            db.get(type(compensating), original_id) if original_id else None
        )
        db.commit()
    except UndoConflict as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": exc.code,
                "message": exc.message,
                "blocking_change_ids": exc.blocking_change_ids,
                "conflicts": exc.conflicts,
            },
        ) from exc
    except ChangeNotFoundError as exc:
        raise _error(404, exc.code, exc.message) from exc
    except HistoryValidationError as exc:
        raise _error(exc.status_code, exc.code, exc.message) from exc
    except (HistoryPermissionError, PermissionError) as exc:
        raise _error(
            403,
            getattr(exc, "code", "forbidden"),
            getattr(exc, "message", str(exc)),
        ) from exc
    except HistoryError as exc:
        raise _error(exc.status_code, exc.code, exc.message) from exc
    except Exception:
        db.rollback()
        raise

    event_view = serialize_change_event(db, compensating, actor, may_undo=False)
    original_view = (
        serialize_change_event(db, original, actor, may_undo=False)
        if original is not None
        else None
    )
    return {
        "change_event_id": str(compensating.id),
        "new_event_id": str(compensating.id),
        "compensating_event_id": str(compensating.id),
        "undone_change_event_id": str(original_id) if original_id else None,
        "undo_of_id": str(original_id) if original_id else None,
        "event": event_view,
        "original_event": original_view,
    }


__all__ = ["UndoRequest", "router"]
