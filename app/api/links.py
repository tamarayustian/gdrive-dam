"""Authenticated audience-link management API (no tag/history coupling)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import User
from app.permissions import require_link_manager
from app.services.links import (
    LinkError,
    create_link,
    disable_link,
    enable_link,
    get_link,
    list_links,
    replace_selection,
    update_settings,
)

router = APIRouter(prefix="/api", tags=["audience-links"])


class LinkCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    item_ids: list[uuid.UUID] = Field(min_length=1)
    note: str | None = None


class LinkSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_ids: list[uuid.UUID] = Field(min_length=1)
    note: str | None = None


class LinkUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    download_enabled: bool | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _require_any_field(self) -> "LinkUpdateRequest":
        if self.title is None and self.download_enabled is None and self.note is None:
            raise ValueError(
                "At least one of title, download_enabled or note is required"
            )
        return self


class LinkActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str | None = None


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def _link_error(exc: LinkError) -> HTTPException:
    return _error(exc.status_code, exc.code, exc.message)


@router.get("/links")
def get_links(
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        summaries = list_links(db, actor)
    except LinkError as exc:
        raise _link_error(exc) from exc
    return {"links": [summary.as_dict() for summary in summaries]}


@router.post("/links", status_code=201)
def post_link(
    payload: LinkCreateRequest,
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        link = create_link(
            db,
            actor,
            payload.title,
            payload.item_ids,
            note=payload.note,
        )
        detail = get_link(db, actor, link.id).as_dict()
        db.commit()
    except LinkError as exc:
        raise _link_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    return detail


@router.get("/links/{link_id}")
def get_link_detail(
    link_id: uuid.UUID,
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        return get_link(db, actor, link_id).as_dict()
    except LinkError as exc:
        raise _link_error(exc) from exc


@router.patch("/links/{link_id}")
def patch_link(
    link_id: uuid.UUID,
    payload: LinkUpdateRequest,
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        link = update_settings(
            db,
            actor,
            link_id,
            title=payload.title,
            download_enabled=payload.download_enabled,
            note=payload.note,
        )
        detail = get_link(db, actor, link.id).as_dict()
        db.commit()
    except LinkError as exc:
        raise _link_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    return detail


@router.post("/links/{link_id}/selection")
@router.put("/links/{link_id}/selection")
def post_link_selection(
    link_id: uuid.UUID,
    payload: LinkSelectionRequest,
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        link = replace_selection(
            db,
            actor,
            link_id,
            payload.item_ids,
            note=payload.note,
        )
        detail = get_link(db, actor, link.id).as_dict()
        db.commit()
    except LinkError as exc:
        raise _link_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    return detail


@router.post("/links/{link_id}/disable")
def post_link_disable(
    link_id: uuid.UUID,
    payload: LinkActionRequest | None = None,
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        link = disable_link(
            db,
            actor,
            link_id,
            note=payload.note if payload is not None else None,
        )
        detail = get_link(db, actor, link.id).as_dict()
        db.commit()
    except LinkError as exc:
        raise _link_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    return detail


@router.post("/links/{link_id}/enable")
def post_link_enable(
    link_id: uuid.UUID,
    payload: LinkActionRequest | None = None,
    actor: User = Depends(require_link_manager),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        link = enable_link(
            db,
            actor,
            link_id,
            note=payload.note if payload is not None else None,
        )
        detail = get_link(db, actor, link.id).as_dict()
        db.commit()
    except LinkError as exc:
        raise _link_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    return detail


__all__ = [
    "LinkActionRequest",
    "LinkCreateRequest",
    "LinkSelectionRequest",
    "LinkUpdateRequest",
    "router",
]
