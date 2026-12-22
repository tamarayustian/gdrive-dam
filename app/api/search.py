"""Authenticated search, item detail and media streaming routes."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import ConfigDict, ValidationError
from sqlalchemy.orm import Session

from app.api.media import serve_download, serve_stream, serve_thumbnail
from app.config import Settings, get_settings
from app.db import get_session
from app.drive.base import DriveSource
from app.models import DriveItem, DriveItemStatus, User
from app.permissions import require_library_user
from app.services.search import (
    SearchQuery,
    SearchQueryFields,
    SearchService,
    serialize_item_detail,
    serialize_search_page,
)
from app.worker.analyzer import MediaAnalyzer
from app.worker.artifacts import ArtifactStore

router = APIRouter(prefix="/api", tags=["library"])


class SearchRequest(SearchQueryFields):
    """Public HTTP search body; caller-supplied scope fields are ignored."""

    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------------------
# Dependencies (lazy production wiring; tests can override or inject state)
# ---------------------------------------------------------------------------


def get_search_analyzer(
    request: Request, settings: Settings = Depends(get_settings)
) -> MediaAnalyzer:
    for attribute in ("search_analyzer", "analyzer", "media_analyzer"):
        candidate = getattr(request.app.state, attribute, None)
        if candidate is not None:
            return candidate
    cached = getattr(request.app.state, "default_search_analyzer", None)
    cached_settings = getattr(
        request.app.state, "default_search_analyzer_settings", None
    )
    if cached is not None and cached_settings is settings:
        return cached
    from app.worker.analyzer import LocalModelAnalyzer

    analyzer = LocalModelAnalyzer(settings)
    request.app.state.default_search_analyzer = analyzer
    request.app.state.default_search_analyzer_settings = settings
    return analyzer


def get_drive_source(
    request: Request, settings: Settings = Depends(get_settings)
) -> DriveSource:
    for attribute in ("drive_source", "drive"):
        candidate = getattr(request.app.state, attribute, None)
        if candidate is not None:
            return candidate
    cached = getattr(request.app.state, "default_drive_source", None)
    cached_settings = getattr(request.app.state, "default_drive_source_settings", None)
    if cached is not None and cached_settings is settings:
        return cached
    from app.drive.google import GoogleDriveSource

    # Constructor performs no network/credential access; credentials and the
    # Drive client are resolved lazily on the first actual Drive call.
    source = GoogleDriveSource(settings)
    request.app.state.default_drive_source = source
    request.app.state.default_drive_source_settings = settings
    return source


def get_artifact_store(
    request: Request, settings: Settings = Depends(get_settings)
) -> ArtifactStore:
    for attribute in ("artifact_store", "artifacts"):
        candidate = getattr(request.app.state, attribute, None)
        if candidate is not None:
            return candidate
    return ArtifactStore(
        settings.derived_root,
        max_bytes=settings.artifact_max_bytes,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def _ready_item_or_404(db: Session, item_id: uuid.UUID) -> DriveItem:
    item = db.get(DriveItem, item_id)
    if item is None or item.status != DriveItemStatus.ready.value:
        raise _error(404, "item_not_found", "Item not found")
    return item


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/search")
def search_items(
    payload: SearchRequest,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
    analyzer: MediaAnalyzer = Depends(get_search_analyzer),
) -> dict[str, Any]:
    # Only public fields are copied; scope_item_ids is internal-only.
    query = SearchQuery(**payload.model_dump())
    page = SearchService(db, analyzer).search(query, actor)
    return serialize_search_page(db, page)


@router.get("/search")
def search_items_get(
    q: str | None = None,
    person_ids: list[uuid.UUID] | None = Query(default=None),
    speaker_ids: list[uuid.UUID] | None = Query(default=None),
    ministry_group_ids: list[uuid.UUID] | None = Query(default=None),
    event_tags: list[str] | None = Query(default=None),
    media_type: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    page: int = 1,
    per_page: int = 48,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
    analyzer: MediaAnalyzer = Depends(get_search_analyzer),
) -> dict[str, Any]:
    try:
        query = SearchQuery(
            q=q,
            person_ids=person_ids or [],
            speaker_ids=speaker_ids or [],
            ministry_group_ids=ministry_group_ids or [],
            event_tags=event_tags or [],
            media_type=media_type,
            date_from=date_from,
            date_to=date_to,
            page=page,
            per_page=per_page,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    result = SearchService(db, analyzer).search(query, actor)
    return serialize_search_page(db, result)


@router.get("/items/{item_id}")
def get_item_detail(
    item_id: uuid.UUID,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    _ = actor
    item = _ready_item_or_404(db, item_id)
    return serialize_item_detail(db, item)


@router.get("/items/{item_id}/thumbnail")
def get_item_thumbnail(
    item_id: uuid.UUID,
    request: Request,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_artifact_store),
) -> Response:
    _ = actor
    item = _ready_item_or_404(db, item_id)
    return serve_thumbnail(db, item, store, request.headers.get("range"))


@router.get("/items/{item_id}/stream")
def stream_item(
    item_id: uuid.UUID,
    request: Request,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_artifact_store),
    drive: DriveSource = Depends(get_drive_source),
) -> Response:
    _ = actor
    item = _ready_item_or_404(db, item_id)
    return serve_stream(db, item, store, drive, request.headers.get("range"))


@router.get("/items/{item_id}/download")
def download_item(
    item_id: uuid.UUID,
    request: Request,
    actor: User = Depends(require_library_user),
    db: Session = Depends(get_session),
    drive: DriveSource = Depends(get_drive_source),
) -> Response:
    _ = actor
    item = _ready_item_or_404(db, item_id)
    return serve_download(item, drive, request.headers.get("range"))


__all__ = [
    "get_artifact_store",
    "get_drive_source",
    "get_search_analyzer",
    "router",
]
