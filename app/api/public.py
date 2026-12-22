"""Unauthenticated token-scoped public audience-link viewer API.

The random link token is the only capability: no session cookie, CSRF token
or user account is required. Every public endpoint resolves only active links
and restricts all reads/search to the frozen snapshot of ready items.
Invalid, empty, unknown and disabled tokens all produce the same exact
``404 {"detail":{"code":"link_unavailable"}}`` response. Tokens are never
logged or reflected in error messages; rate-limit buckets key on a hash.
Rate limiting is in-memory per process and guarded by a lock; public search
bodies and filter lists are bounded and rejected before any wide search runs.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import ConfigDict, ValidationError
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
    MAX_PAGE,
    MAX_PER_PAGE,
    SearchQuery,
    SearchQueryFields,
    SearchService,
    serialize_public_facets,
    serialize_public_item_detail,
    serialize_public_items,
    serialize_public_search_page,
)
from app.worker.analyzer import MediaAnalyzer
from app.worker.artifacts import ArtifactStore

router = APIRouter(prefix="/api", tags=["public-links"])

# In-memory, per-process rate-limit state. Buckets are guarded by a process
# lock for thread-safe sync route execution; they reset on process restart and
# are intentionally scoped per app instance via ``app.state``.
RATE_BUCKETS_ATTR = "public_search_rate_buckets"
RATE_LIMIT_LOCK = threading.Lock()
MAX_PUBLIC_SEARCH_BODY_BYTES = 64 * 1024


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


def _rate_buckets(request: Request) -> dict[tuple[Any, ...], list[float]]:
    buckets = getattr(request.app.state, RATE_BUCKETS_ATTR, None)
    if buckets is None:
        buckets = {}
        setattr(request.app.state, RATE_BUCKETS_ATTR, buckets)
    return buckets


def _client_ip(request: Request) -> str:
    return request.client.host if request.client is not None else "unknown"


def _prune(
    buckets: dict[tuple[Any, ...], list[float]], now: float, window: float
) -> None:
    for bucket_key in list(buckets):
        if not buckets[bucket_key] or now - buckets[bucket_key][-1] >= window:
            buckets.pop(bucket_key, None)


def _too_many(timestamps: list[float], now: float, window: float) -> HTTPException:
    retry_after = max(1, int(window - (now - timestamps[0])))
    return HTTPException(
        status_code=429,
        detail={
            "code": "rate_limited",
            "message": "Too many search requests",
        },
        headers={"Retry-After": str(retry_after)},
    )


def _enforce_search_rate_limit(
    request: Request, token: str, settings: Settings
) -> None:
    """Pre-resolution limiter: token+IP request bucket and IP invalid-token bucket.

    Runs before token resolution and before request body parsing so guessing
    invalid tokens and large-body requests are bounded early. Invalid-token
    attempts are recorded separately per client IP so distinct-token guessing
    from one IP is throttled while valid links keep independent buckets.
    """

    limit = settings.public_search_rate_limit
    window = settings.public_search_rate_window_seconds
    if limit <= 0 or window <= 0:
        return
    now = time.monotonic()
    window_float = float(window)
    token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    client_ip = _client_ip(request)
    token_key = ("token", token_digest, client_ip)
    invalid_key = ("invalid_ip", client_ip)
    with RATE_LIMIT_LOCK:
        buckets = _rate_buckets(request)
        token_timestamps = [
            stamp for stamp in buckets.get(token_key, []) if now - stamp < window_float
        ]
        if len(token_timestamps) >= limit:
            buckets[token_key] = token_timestamps
            raise _too_many(token_timestamps, now, window_float)
        invalid_timestamps = [
            stamp for stamp in buckets.get(invalid_key, []) if now - stamp < window_float
        ]
        if len(invalid_timestamps) >= limit:
            buckets[invalid_key] = invalid_timestamps
            raise _too_many(invalid_timestamps, now, window_float)
        token_timestamps.append(now)
        buckets[token_key] = token_timestamps
        if len(buckets) > 10000:
            _prune(buckets, now, window_float)


def _record_invalid_token_attempt(
    request: Request, token: str, settings: Settings
) -> None:
    limit = settings.public_search_rate_limit
    window = settings.public_search_rate_window_seconds
    if limit <= 0 or window <= 0:
        return
    now = time.monotonic()
    window_float = float(window)
    invalid_key = ("invalid_ip", _client_ip(request))
    _ = token
    with RATE_LIMIT_LOCK:
        buckets = _rate_buckets(request)
        timestamps = [
            stamp for stamp in buckets.get(invalid_key, []) if now - stamp < window_float
        ]
        timestamps.append(now)
        buckets[invalid_key] = timestamps
        if len(buckets) > 10000:
            _prune(buckets, now, window_float)


async def _read_bounded_body(request: Request) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            declared = 0
        if declared > MAX_PUBLIC_SEARCH_BODY_BYTES:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "request_too_large",
                    "message": "Request body is too large",
                },
            )
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_PUBLIC_SEARCH_BODY_BYTES:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "request_too_large",
                    "message": "Request body is too large",
                },
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _invalid_search_error() -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={"code": "invalid_search", "message": "Invalid search request"},
    )


def _parse_public_search_payload(raw: bytes) -> PublicSearchRequest:
    if not raw.strip():
        data: Any = {}
    else:
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise _invalid_search_error() from None
        if not isinstance(data, dict):
            raise _invalid_search_error()
    try:
        return PublicSearchRequest.model_validate(data)
    except ValidationError:
        raise _invalid_search_error() from None


async def _public_search_preflight(
    request: Request,
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> tuple[AudienceLink, PublicSearchRequest]:
    token_param = request.path_params.get("token")
    token = token_param if isinstance(token_param, str) else ""
    _enforce_search_rate_limit(request, token, settings)
    try:
        link = resolve_public_link(db, token)
    except LinkUnavailableError:
        _record_invalid_token_attempt(request, token, settings)
        raise _unavailable() from None
    raw = await _read_bounded_body(request)
    payload = _parse_public_search_payload(raw)
    return link, payload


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
    page: int = Query(default=1, ge=1, le=MAX_PAGE),
    per_page: int = Query(default=48, ge=1, le=MAX_PER_PAGE),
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
        "facets": serialize_public_facets(db, snapshot_ids),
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
    preflight: tuple[AudienceLink, PublicSearchRequest] = Depends(
        _public_search_preflight
    ),
    db: Session = Depends(get_session),
    analyzer: MediaAnalyzer = Depends(get_search_analyzer),
) -> dict[str, Any]:
    _ = token
    link, payload = preflight
    snapshot_ids = get_public_snapshot_item_ids(db, link.id)
    query = SearchQuery(
        **payload.model_dump(),
        scope_item_ids=snapshot_ids,
    )
    result = SearchService(db, analyzer).search(query, actor=None)
    return serialize_public_search_page(
        db,
        result,
        public_base=_public_base(link.public_token),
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
