"""Shared artifact and Drive media response helpers.

Used by both the authenticated library routes and the token-scoped public
viewer. Callers must authorize/scope the ``DriveItem`` before calling these
helpers; this module performs no authentication itself and never persists
original Drive bytes.
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from urllib.parse import quote

from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import case, select
from sqlalchemy.orm import Session

from app.drive.base import DriveSource
from app.models import DriveItem, MediaArtifact
from app.worker.artifacts import ArtifactStore, ArtifactValidationError

STREAM_CHUNK_SIZE = 64 * 1024
THUMBNAIL_KINDS = frozenset({"thumbnail", "poster"})
_RANGE_ERROR = object()


def error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def media_type_for_path(path: str | Path, default: str) -> str:
    suffix = Path(str(path)).suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
    }.get(suffix, default)


def safe_close(handle: Any) -> None:
    close = getattr(handle, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def parse_range(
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


def range_headers(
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


def unsatisfiable_range_response(total_size: int | None) -> Response:
    content_range = f"bytes */{total_size}" if total_size is not None else "bytes */*"
    return Response(
        status_code=416,
        headers={"Content-Range": content_range, "Accept-Ranges": "bytes"},
    )


def iter_file_handle(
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
        safe_close(handle)


def iter_drive_stream(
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
        safe_close(stream)


def open_artifact_handle(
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
        raise error(404, "artifact_not_found", "Derived media not found")
    raw_path = str(artifact.path)
    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if not parts or parts[0] != str(item.id):
        raise error(404, "artifact_not_found", "Derived media not found")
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
        raise error(404, "artifact_not_found", "Derived media not found") from exc


def file_size(handle: BinaryIO) -> int | None:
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


def artifact_file_response(
    handle: BinaryIO,
    artifact: MediaArtifact,
    *,
    default_media_type: str,
    range_header: str | None,
) -> Response:
    total_size = file_size(handle)
    if range_header and total_size is None:
        try:
            payload = handle.read()
            total_size = len(payload)
            handle.close()
            handle = BytesIO(payload)
        except OSError as exc:
            safe_close(handle)
            raise error(404, "artifact_not_found", "Derived media not found") from exc
    parsed = parse_range(range_header, total_size)
    if parsed is _RANGE_ERROR:
        safe_close(handle)
        return unsatisfiable_range_response(total_size)
    start = 0
    length = total_size
    if parsed is not None:
        assert isinstance(parsed, tuple)
        start, end = parsed
        length = end - start + 1
    status_code, headers = range_headers(
        total_size, parsed if isinstance(parsed, tuple) else None
    )
    headers.setdefault(
        "Content-Type",
        media_type_for_path(artifact.path, default_media_type),
    )
    headers["X-Content-Type-Options"] = "nosniff"
    return StreamingResponse(
        iter_file_handle(handle, start=start, length=length),
        status_code=status_code,
        headers=headers,
        media_type=headers.get("Content-Type", default_media_type),
    )


def stream_size_hint(stream: Any) -> int | None:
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


def drive_stream_response(
    stream: Any,
    item: DriveItem,
    *,
    range_header: str | None,
    disposition: str | None = None,
    content_type: str | None = None,
) -> Response:
    total_size = item.size_bytes
    if total_size is None:
        total_size = stream_size_hint(stream)
    if range_header and total_size is None:
        # Unknown total size: safely fall back to a full 200 stream; the
        # generator closes the Drive stream in finally.
        range_header = None
    parsed = parse_range(range_header, total_size)
    if parsed is _RANGE_ERROR:
        safe_close(stream)
        return unsatisfiable_range_response(total_size)
    start = 0
    length: int | None = None
    if parsed is not None:
        assert isinstance(parsed, tuple)
        start, end = parsed
        length = end - start + 1
    elif total_size is not None:
        length = total_size
    status_code, headers = range_headers(
        total_size, parsed if isinstance(parsed, tuple) else None
    )
    media_type = content_type or item.mime or "application/octet-stream"
    headers.setdefault("Content-Type", media_type)
    headers["X-Content-Type-Options"] = "nosniff"
    if disposition is not None:
        headers["Content-Disposition"] = disposition
    return StreamingResponse(
        iter_drive_stream(stream, start=start, length=length),
        status_code=status_code,
        headers=headers,
        media_type=media_type,
    )


def content_disposition(filename: str) -> str:
    clean = Path(str(filename)).name.replace("\r", "").replace("\n", "").strip()
    if not clean:
        clean = "download"
    ascii_fallback = (
        clean.encode("ascii", "replace").decode("ascii").replace('"', "'")
    )
    encoded = quote(clean, safe="")
    return f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{encoded}'


def open_drive_stream(drive: DriveSource, item: DriveItem) -> Any:
    try:
        return drive.download(item.drive_file_id)
    except (FileNotFoundError, KeyError) as exc:
        raise error(404, "media_unavailable", "Original media not found") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise error(502, "drive_unavailable", "Original media is unavailable") from exc


def serve_thumbnail(
    db: Session,
    item: DriveItem,
    store: ArtifactStore,
    range_header: str | None,
) -> Response:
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
    handle = open_artifact_handle(store, item, artifact, THUMBNAIL_KINDS)
    assert artifact is not None
    return artifact_file_response(
        handle,
        artifact,
        default_media_type="application/octet-stream",
        range_header=range_header,
    )


def serve_stream(
    db: Session,
    item: DriveItem,
    store: ArtifactStore,
    drive: DriveSource,
    range_header: str | None,
) -> Response:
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
        handle = open_artifact_handle(
            store, item, artifact, frozenset({"video_proxy"})
        )
        return artifact_file_response(
            handle,
            artifact,
            default_media_type=item.mime or "video/mp4",
            range_header=range_header,
        )
    stream = open_drive_stream(drive, item)
    return drive_stream_response(
        stream,
        item,
        range_header=range_header,
        content_type=item.mime or "application/octet-stream",
    )


def serve_download(
    item: DriveItem,
    drive: DriveSource,
    range_header: str | None,
) -> Response:
    stream = open_drive_stream(drive, item)
    return drive_stream_response(
        stream,
        item,
        range_header=range_header,
        disposition=content_disposition(item.name),
        content_type=item.mime or "application/octet-stream",
    )
