"""Authenticated search, item detail and media streaming routes."""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import ConfigDict, ValidationError
from sqlalchemy import case, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_session
from app.drive.base import DriveSource
from app.models import DriveItem, DriveItemStatus, MediaArtifact, User
from app.permissions import require_library_user
from app.services.search import (
    SearchQuery,
    SearchQueryFields,
    SearchService,
    serialize_item_detail,
    serialize_search_page,
)
from app.worker.analyzer import MediaAnalyzer
from app.worker.artifacts import ArtifactStore, ArtifactValidationError

router = APIRouter(prefix="/api", tags=["library"])

STREAM_CHUNK_SIZE = 64 * 1024
THUMBNAIL_KINDS = frozenset({"thumbnail", "poster"})
_RANGE_ERROR = object()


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


def _media_type_for_path(path: str | Path, default: str) -> str:
    suffix = Path(str(path)).suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
    }.get(suffix, default)


def _safe_close(handle: Any) -> None:
    close = getattr(handle, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _parse_range(
    header: str | None, total_size: int | None
) -> tuple[int, int] | None | object:
    """Parse a single HTTP byte range.

    Returns ``None`` for no/ignored range, ``(start, end)`` inclusive indexes,
    or ``_RANGE_ERROR`` when the range is malformed/unsatisfiable.
    """
    if not header:
        return None
    if total_size is None:
        # Without a known total size we cannot produce a valid Content-Range;
        # fall back to streaming the full response.
        return None
    value = header.strip()
    if not value.lower().startswith("bytes="):
        return _RANGE_ERROR
    spec = value[6:].strip()
    if not spec or "," in spec or "-" not in spec:
        return _RANGE_ERROR
    start_text, end_text = spec.split("-", 1)
    start_text = start_text.strip()
    end_text = end_text.strip()
    if total_size <= 0:
        return _RANGE_ERROR
    try:
        if start_text == "":
            if end_text == "":
                return _RANGE_ERROR
            suffix_length = int(end_text)
            if suffix_length <= 0:
                return _RANGE_ERROR
            start = max(total_size - suffix_length, 0)
            end = total_size - 1
        else:
            start = int(start_text)
            if start < 0 or start >= total_size:
                return _RANGE_ERROR
            if end_text == "":
                end = total_size - 1
            else:
                end = int(end_text)
                if end < start:
                    return _RANGE_ERROR
                end = min(end, total_size - 1)
    except ValueError:
        return _RANGE_ERROR
    return start, end


def _range_headers(
    total_size: int | None,
    range_value: tuple[int, int] | None,
) -> tuple[int, dict[str, str]]:
    headers: dict[str, str] = {"Accept-Ranges": "bytes"}
    if range_value is None:
        if total_size is not None:
            headers["Content-Length"] = str(total_size)
        return 200, headers
    start, end = range_value
    assert total_size is not None
    headers["Content-Range"] = f"bytes {start}-{end}/{total_size}"
    headers["Content-Length"] = str(end - start + 1)
    return 206, headers


def _unsatisfiable_range_response(total_size: int | None) -> Response:
    content_range = f"bytes */{total_size}" if total_size is not None else "bytes */*"
    return Response(
        status_code=416,
        headers={"Content-Range": content_range, "Accept-Ranges": "bytes"},
    )


def _iter_file_handle(
    handle: BinaryIO,
    *,
    start: int,
    length: int | None,
    chunk_size: int = STREAM_CHUNK_SIZE,
) -> Iterator[bytes]:
    try:
        if start:
            handle.seek(start)
        remaining = length
        while True:
            if remaining is not None and remaining <= 0:
                break
            read_size = chunk_size if remaining is None else min(chunk_size, remaining)
            chunk = handle.read(read_size)
            if not chunk:
                break
            data = bytes(chunk)
            if remaining is not None:
                remaining -= len(data)
            yield data
    finally:
        _safe_close(handle)


def _iter_drive_stream(
    stream: Any,
    *,
    start: int = 0,
    length: int | None = None,
    chunk_size: int = STREAM_CHUNK_SIZE,
) -> Iterator[bytes]:
    try:
        skip = start
        while skip > 0:
            chunk = stream.read(min(chunk_size, skip))
            if not chunk:
                return
            skip -= len(chunk)
        remaining = length
        while True:
            if remaining is not None and remaining <= 0:
                break
            read_size = chunk_size if remaining is None else min(chunk_size, remaining)
            chunk = stream.read(read_size)
            if not chunk:
                break
            data = bytes(chunk)
            if remaining is not None:
                remaining -= len(data)
            yield data
    finally:
        _safe_close(stream)


def _open_artifact_handle(
    store: ArtifactStore,
    item: DriveItem,
    artifact: MediaArtifact | None,
    allowed_kinds: frozenset[str],
) -> BinaryIO:
    if (
        artifact is None
        or artifact.item_id != item.id
        or artifact.kind not in allowed_kinds
    ):
        raise _error(404, "artifact_not_found", "Derived media not found")
    raw_path = str(artifact.path)
    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if not parts or parts[0] != str(item.id):
        raise _error(404, "artifact_not_found", "Derived media not found")
    try:
        return store.open(artifact.path)
    except (
        ArtifactValidationError,
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        PermissionError,
        OSError,
        ValueError,
        TypeError,
    ) as exc:
        raise _error(404, "artifact_not_found", "Derived media not found") from exc


def _file_size(handle: BinaryIO) -> int | None:
    try:
        return os.fstat(handle.fileno()).st_size
    except (AttributeError, OSError, ValueError):
        try:
            current = handle.tell()
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(current)
            return size
        except (AttributeError, OSError, ValueError):
            return None


def _artifact_file_response(
    handle: BinaryIO,
    artifact: MediaArtifact,
    *,
    default_media_type: str,
    range_header: str | None,
) -> Response:
    total_size = _file_size(handle)
    if range_header and total_size is None:
        try:
            payload = handle.read()
            total_size = len(payload)
            handle.close()
            from io import BytesIO

            handle = BytesIO(payload)
        except OSError as exc:
            _safe_close(handle)
            raise _error(404, "artifact_not_found", "Derived media not found") from exc
    parsed = _parse_range(range_header, total_size)
    if parsed is _RANGE_ERROR:
        _safe_close(handle)
        return _unsatisfiable_range_response(total_size)
    start = 0
    length = total_size
    if parsed is not None:
        assert isinstance(parsed, tuple)
        start, end = parsed
        length = end - start + 1
    status_code, headers = _range_headers(
        total_size, parsed if isinstance(parsed, tuple) else None
    )
    headers.setdefault(
        "Content-Type",
        _media_type_for_path(artifact.path, default_media_type),
    )
    headers["X-Content-Type-Options"] = "nosniff"
    return StreamingResponse(
        _iter_file_handle(handle, start=start, length=length),
        status_code=status_code,
        headers=headers,
        media_type=headers.get("Content-Type", default_media_type),
    )


def _stream_size_hint(stream: Any) -> int | None:
    try:
        getbuffer = getattr(stream, "getbuffer", None)
        if callable(getbuffer):
            return len(getbuffer())
    except (AttributeError, BufferError, TypeError, ValueError):
        pass
    try:
        seekable = getattr(stream, "seekable", None)
        if callable(seekable) and seekable():
            position = stream.tell()
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(position)
            return int(size)
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return None


def _drive_stream_response(
    stream: Any,
    item: DriveItem,
    *,
    range_header: str | None,
    disposition: str | None = None,
    content_type: str | None = None,
) -> Response:
    total_size = item.size_bytes
    if total_size is None:
        total_size = _stream_size_hint(stream)
    if range_header and total_size is None:
        # Unknown total size: safely fall back to a full 200 stream; the
        # generator closes the Drive stream in finally.
        range_header = None
    parsed = _parse_range(range_header, total_size)
    if parsed is _RANGE_ERROR:
        _safe_close(stream)
        return _unsatisfiable_range_response(total_size)
    start = 0
    length: int | None = None
    if parsed is not None:
        assert isinstance(parsed, tuple)
        start, end = parsed
        length = end - start + 1
    elif total_size is not None:
        length = total_size
    status_code, headers = _range_headers(
        total_size, parsed if isinstance(parsed, tuple) else None
    )
    media_type = content_type or item.mime or "application/octet-stream"
    headers.setdefault("Content-Type", media_type)
    headers["X-Content-Type-Options"] = "nosniff"
    if disposition is not None:
        headers["Content-Disposition"] = disposition
    return StreamingResponse(
        _iter_drive_stream(stream, start=start, length=length),
        status_code=status_code,
        headers=headers,
        media_type=media_type,
    )


def _content_disposition(filename: str) -> str:
    clean = Path(str(filename)).name.replace("\r", "").replace("\n", "").strip()
    if not clean:
        clean = "download"
    ascii_fallback = (
        clean.encode("ascii", "replace").decode("ascii").replace('"', "'")
    )
    encoded = quote(clean, safe="")
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


def _open_drive_stream(drive: DriveSource, item: DriveItem) -> Any:
    try:
        return drive.download(item.drive_file_id)
    except (FileNotFoundError, KeyError) as exc:
        raise _error(404, "media_unavailable", "Original media not found") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(502, "drive_unavailable", "Original media is unavailable") from exc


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
    artifacts = db.scalars(
        select(MediaArtifact)
        .where(
            MediaArtifact.item_id == item.id,
            MediaArtifact.kind.in_(sorted(THUMBNAIL_KINDS)),
        )
        .order_by(
            case((MediaArtifact.kind == "thumbnail", 0), else_=1),
            MediaArtifact.path.asc(),
        )
        .limit(1)
    ).all()
    artifact = artifacts[0] if artifacts else None
    handle = _open_artifact_handle(store, item, artifact, THUMBNAIL_KINDS)
    assert artifact is not None
    return _artifact_file_response(
        handle,
        artifact,
        default_media_type="application/octet-stream",
        range_header=request.headers.get("range"),
    )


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
    range_header = request.headers.get("range")
    artifacts = db.scalars(
        select(MediaArtifact)
        .where(
            MediaArtifact.item_id == item.id,
            MediaArtifact.kind == "video_proxy",
        )
        .order_by(MediaArtifact.path.asc())
        .limit(1)
    ).all()
    if artifacts:
        artifact = artifacts[0]
        handle = _open_artifact_handle(
            store, item, artifact, frozenset({"video_proxy"})
        )
        return _artifact_file_response(
            handle,
            artifact,
            default_media_type=item.mime or "video/mp4",
            range_header=range_header,
        )
    stream = _open_drive_stream(drive, item)
    return _drive_stream_response(
        stream,
        item,
        range_header=range_header,
        content_type=item.mime or "application/octet-stream",
    )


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
    stream = _open_drive_stream(drive, item)
    return _drive_stream_response(
        stream,
        item,
        range_header=request.headers.get("range"),
        disposition=_content_disposition(item.name),
        content_type=item.mime or "application/octet-stream",
    )


__all__ = [
    "get_artifact_store",
    "get_drive_source",
    "get_search_analyzer",
    "router",
]
