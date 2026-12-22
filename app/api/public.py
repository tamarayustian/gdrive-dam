"""Unauthenticated token-scoped public audience-link viewer API.

The random link token is the only capability: no session cookie, CSRF token
or user account is required. Every public endpoint resolves only active links
and restricts all reads/search to the frozen snapshot of ready items.
Invalid, empty, unknown and disabled tokens all produce the same exact
``404 {"detail":{"code":"link_unavailable"}}`` response. Tokens are never
logged or reflected in error messages; rate-limit buckets key on a hash.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import ConfigDict
from sqlalchemy.orm import Session

from app.api.media import serve_download, serve_stream, serve_thumbnail
from app.api.search import (
    get_artifact_store,
    get_drive_source,
    get_search_analyzer,
)
from app.config import Settings, get_settings
from app.db import get_session
from app.drive.base import DriveSource
from app.models import AudienceLink
from app.services.links import (
    LinkUnavailableError,
    get_public_item,
    get_public_snapshot_item_ids,
    resolve_public_link,
)
from app.services.search import (
    SearchQuery,
    SearchQueryFields,
    SearchService,
    serialize_public_item_detail,
    serialize_public_items,
    serialize_public_search_page,
)
from app.worker.analyzer import MediaAnalyzer
from app.worker.artifacts import ArtifactStore

router = APIRouter(prefix="/api", tags=["public-links"])


class PublicSearchRequest(SearchQueryFields):
    """Public HTTP search body; caller-supplied scope fields are ignored."""

    model_config = ConfigDict(extra="ignore")


def _unavailable() -> HTTPException:
    return HTTPException(status_code=404, detail={"code": "link_unavailable"})


def _resolve_link(db: Session, token: str | None) -> AudienceLink:
    try:
        return resolve_public_link(db, token)
    except LinkUnavailableError:
        raise _unavailable() from None


def _resolve_item(db: Session, link: AudienceLink, item_id: str):
    item = get_public_item(db, link.id, item_id)
    if item is None:
        raise _unavailable()
    return item


def _public_base(token: str) -> str:
    return f"/api/public/links/{token}"


def _enforce_search_rate_limit(
    request: Request, token: str, settings: Settings
) -> None:
    limit = settings.public_search_rate_limit
    window = settings.public_search_rate_window_seconds
    if limit <= 0 or window <= 0:
        return
    now = time.monotonic()
    token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    client_ip = request.client.host if request.client is not None else "unknown"
    key = (token_digest, client_ip)
    buckets = getattr(request.app.state, "public_search_rate_buckets", None)
    if buckets is None:
        buckets = {}
        request.app.state.public_search_rate_buckets = buckets
    timestamps = [
        stamp for stamp in buckets.get(key, []) if now - stamp < float(window)
    ]
    if len(timestamps) >= limit:
        buckets[key] = timestamps
        retry_after = max(1, int(float(window) - (now - timestamps[0])))
        raise HTTPException(
            status_code=429,
            detail={
                "code": "rate_limited",
                "message": "Too many search requests",
            },
            headers={"Retry-After": str(retry_after)},
        )
    timestamps.append(now)
    buckets[key] = timestamps
    if len(buckets) > 10000:
        for bucket_key in list(buckets):
            if not buckets[bucket_key] or now - buckets[bucket_key][-1] >= float(window):
                buckets.pop(bucket_key, None)


def _as_public_media_error(exc: HTTPException) -> HTTPException:
    if exc.status_code == 404:
        return _unavailable()
    return exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/public/links")
@router.get("/public/links/", include_in_schema=False)
def get_public_link_empty() -> dict[str, Any]:
    raise _unavailable()


@router.get("/public/links/{token}")
def get_public_link(
    token: str,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=48, ge=1, le=100),
    db: Session = Depends(get_session),
    analyzer: MediaAnalyzer = Depends(get_search_analyzer),
) -> dict[str, Any]:
    link = _resolve_link(db, token)
    snapshot_ids = get_public_snapshot_item_ids(db, link.id)
    query = SearchQuery(
        scope_item_ids=snapshot_ids,
        page=page,
        per_page=per_page,
    )
    result = SearchService(db, analyzer).search(query, actor=None)
    base = _public_base(token)
    return {
        "title": link.title,
        "download_enabled": bool(link.download_enabled),
        "total": result.total,
        "page": result.page,
        "per_page": result.per_page,
        "has_more": result.has_more,
        "items": serialize_public_items(
            db,
            [hit.item for hit in result.items],
            public_base=base,
            download_enabled=bool(link.download_enabled),
        ),
    }


@router.post("/public/links/{token}/search")
def search_public_link(
    token: str,
    payload: PublicSearchRequest,
    request: Request,
    db: Session = Depends(get_session),
    analyzer: MediaAnalyzer = Depends(get_search_analyzer),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    link = _resolve_link(db, token)
    _enforce_search_rate_limit(request, token, settings)
    snapshot_ids = get_public_snapshot_item_ids(db, link.id)
    query = SearchQuery(
        **payload.model_dump(),
        scope_item_ids=snapshot_ids,
    )
    result = SearchService(db, analyzer).search(query, actor=None)
    return serialize_public_search_page(
        db,
        result,
        public_base=_public_base(token),
        download_enabled=bool(link.download_enabled),
    )


@router.get("/public/links/{token}/items/{item_id}")
def get_public_item_detail(
    token: str,
    item_id: str,
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    link = _resolve_link(db, token)
    item = _resolve_item(db, link, item_id)
    return serialize_public_item_detail(
        db,
        item,
        public_base=_public_base(token),
        download_enabled=bool(link.download_enabled),
    )


@router.get("/public/links/{token}/items/{item_id}/thumbnail")
def get_public_item_thumbnail(
    token: str,
    item_id: str,
    request: Request,
    db: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_artifact_store),
) -> Response:
    link = _resolve_link(db, token)
    item = _resolve_item(db, link, item_id)
    try:
        return serve_thumbnail(db, item, store, request.headers.get("range"))
    except HTTPException as exc:
        raise _as_public_media_error(exc) from exc


@router.get("/public/links/{token}/items/{item_id}/stream")
def get_public_item_stream(
    token: str,
    item_id: str,
    request: Request,
    db: Session = Depends(get_session),
    store: ArtifactStore = Depends(get_artifact_store),
    drive: DriveSource = Depends(get_drive_source),
) -> Response:
    link = _resolve_link(db, token)
    item = _resolve_item(db, link, item_id)
    try:
        return serve_stream(
            db, item, store, drive, request.headers.get("range")
        )
    except HTTPException as exc:
        raise _as_public_media_error(exc) from exc


@router.get("/public/links/{token}/items/{item_id}/download")
def get_public_item_download(
    token: str,
    item_id: str,
    request: Request,
    db: Session = Depends(get_session),
    drive: DriveSource = Depends(get_drive_source),
) -> Response:
    link = _resolve_link(db, token)
    item = _resolve_item(db, link, item_id)
    if not link.download_enabled:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "download_disabled",
                "message": "Downloads are disabled for this link",
            },
        )
    try:
        return serve_download(item, drive, request.headers.get("range"))
    except HTTPException as exc:
        raise _as_public_media_error(exc) from exc


__all__ = ["PublicSearchRequest", "router"]
