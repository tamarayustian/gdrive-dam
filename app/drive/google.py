"""Google Drive API v3 read-only implementation of the DriveSource protocol.

The Google client libraries and credentials are loaded lazily on the first
Drive call so importing the app or running offline tests never requires
credentials or network access. No Drive write APIs are used.
"""

from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from app.config import Settings
from app.drive.base import (
    DriveChange,
    DriveItemInfo,
    DriveTokenExpired,
    is_token_expired_error,
)

DRIVE_READONLY_SCOPE = "https://www.googleapis.com/auth/drive.readonly"

ITEM_FIELDS = (
    "id,name,mimeType,size,createdTime,modifiedTime,version,md5Checksum,"
    "parents,trashed"
)
FILE_LIST_FIELDS = f"nextPageToken,files({ITEM_FIELDS})"
CHANGE_LIST_FIELDS = (
    "nextPageToken,newStartPageToken,"
    "changes(changeType,fileId,removed,"
    f"file({ITEM_FIELDS}))"
)
MEDIA_QUERY = (
    "trashed = false and "
    "(mimeType contains 'image/' or mimeType contains 'video/')"
)
FOLDER_MIME = "application/vnd.google-apps.folder"
MEDIA_MIME_PREFIXES = ("image/", "video/")
_FOLDER_STATE_VERSION = 1
_FOLDER_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class DriveConfigurationError(RuntimeError):
    """Raised when Drive credentials/client dependencies are missing."""


class DriveResponseError(RuntimeError):
    """Raised when the Drive API returns an unusable response."""


def _valid_folder_descriptor(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    folder_id = value.get("id")
    path = value.get("path")
    path_ids = value.get("path_ids")
    if not isinstance(folder_id, str) or not folder_id:
        return False
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    if (
        not isinstance(path_ids, list)
        or not path_ids
        or not all(isinstance(item, str) and item for item in path_ids)
    ):
        return False
    return folder_id in path_ids


def _encode_folder_state(state: dict[str, Any]) -> str:
    payload = json.dumps(
        state, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_folder_state(token: str, drive_id: str) -> dict[str, Any]:
    if not isinstance(token, str) or not token or not _FOLDER_TOKEN_RE.fullmatch(token):
        raise DriveResponseError("Invalid Drive folder pagination token")
    try:
        padding = "=" * (-len(token) % 4)
        raw = base64.urlsafe_b64decode((token + padding).encode("ascii"))
        state = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise DriveResponseError("Invalid Drive folder pagination token") from exc
    if (
        not isinstance(state, dict)
        or state.get("v") != _FOLDER_STATE_VERSION
        or state.get("drive_id") != drive_id
    ):
        raise DriveResponseError("Invalid Drive folder pagination token")
    pending = state.get("pending")
    current = state.get("current")
    if not isinstance(pending, list) or not all(
        _valid_folder_descriptor(folder) for folder in pending
    ):
        raise DriveResponseError("Invalid Drive folder pagination token")
    if current is not None:
        if not _valid_folder_descriptor(current):
            raise DriveResponseError("Invalid Drive folder pagination token")
        page_token = current.get("page_token")
        if page_token is not None and not isinstance(page_token, str):
            raise DriveResponseError("Invalid Drive folder pagination token")
    return state


def _parse_time(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_size(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _import_media_downloader() -> Any:
    """Lazy import hook so tests can substitute a fake downloader class."""
    try:
        from googleapiclient.http import MediaIoBaseDownload
    except ImportError as exc:  # pragma: no cover - depends on deployment env
        raise DriveConfigurationError(
            "Google Drive client dependencies are not installed "
            "(install google-api-python-client and google-auth)"
        ) from exc
    return MediaIoBaseDownload


class _ChunkSink:
    """Minimal write sink for MediaIoBaseDownload; never persists bytes."""

    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write(self, data: bytes | memoryview) -> int:
        if data:
            self.chunks.append(bytes(data))
        return len(data)


class _GoogleDownloadStream(io.BufferedIOBase):
    """BinaryIO that pulls Drive download chunks on demand.

    MediaIoBaseDownload pushes chunks into an in-memory sink; reads drain that
    sink and only then request the next chunk. No temp file or full-file buffer
    is created inside the source.
    """

    def __init__(
        self,
        request: Any,
        downloader_cls: Any,
        *,
        chunk_size: int = 1024 * 1024,
    ) -> None:
        self._sink = _ChunkSink()
        self._downloader = downloader_cls(self._sink, request, chunksize=chunk_size)
        self._buffer = bytearray()
        self._done = False
        self._closed = False

    def readable(self) -> bool:
        return True

    def _drain_sink(self) -> None:
        if self._sink.chunks:
            for chunk in self._sink.chunks:
                self._buffer.extend(chunk)
            self._sink.chunks.clear()

    def _fill(self) -> None:
        if self._done:
            return
        _, done = self._downloader.next_chunk()
        self._done = bool(done)
        self._drain_sink()

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("I/O operation on closed file")
        if size is None or size < 0:
            while not self._done:
                self._fill()
            data = bytes(self._buffer)
            self._buffer.clear()
            return data
        if size == 0:
            return b""
        while len(self._buffer) < size and not self._done:
            self._fill()
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._buffer.clear()
            self._sink.chunks.clear()
            super().close()


class GoogleDriveSource:
    """Read-only Drive API v3 source; supports Shared Drives."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        credentials: Any | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._credentials = credentials
        self._parent_cache: dict[str, dict[str, Any]] = {}
        self._folder_meta_cache: dict[str, dict[str, Any]] = {}
        self._folder_roots_cache: dict[str, list[dict[str, Any]]] = {}

    @property
    def folder_scoped(self) -> bool:
        return bool(getattr(self._settings, "drive_folder_ids", None))

    # Client / auth --------------------------------------------------------

    def _build_client(self) -> Any:
        settings = self._settings
        service_account_file = settings.google_service_account_file
        access_token = settings.google_drive_access_token

        if self._credentials is not None:
            credentials = self._credentials
        elif service_account_file is not None:
            path = Path(service_account_file)
            if not path.is_file():
                raise DriveConfigurationError(
                    f"Google service account file not found: {path}"
                )
            try:
                from google.oauth2 import service_account
            except ImportError as exc:
                raise DriveConfigurationError(
                    "Google Drive client dependencies are not installed "
                    "(install google-api-python-client and google-auth)"
                ) from exc
            credentials = service_account.Credentials.from_service_account_file(
                str(path), scopes=[DRIVE_READONLY_SCOPE]
            )
        elif access_token:
            try:
                from google.oauth2 import credentials as oauth_credentials
            except ImportError as exc:
                raise DriveConfigurationError(
                    "Google Drive client dependencies are not installed "
                    "(install google-api-python-client and google-auth)"
                ) from exc
            credentials = oauth_credentials.Credentials(token=access_token)
        else:
            raise DriveConfigurationError(
                "Google Drive credentials are not configured; set "
                "GOOGLE_SERVICE_ACCOUNT_FILE or GOOGLE_DRIVE_ACCESS_TOKEN"
            )

        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise DriveConfigurationError(
                "Google Drive client dependencies are not installed "
                "(install google-api-python-client and google-auth)"
            ) from exc

        try:
            return build(
                "drive",
                "v3",
                credentials=credentials,
                cache_discovery=False,
            )
        except Exception as exc:  # pragma: no cover - defensive wrapper
            raise DriveConfigurationError(
                f"Failed to initialize Google Drive client: {exc}"
            ) from exc

    def _ensure_client(self) -> Any:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    # Mapping helpers ------------------------------------------------------

    def _resolve_parent_path(self, raw: dict[str, Any]) -> str | None:
        parents = raw.get("parents")
        if not isinstance(parents, list) or not parents:
            return None
        parent_id = str(parents[0])
        names: list[str] = []
        current = parent_id
        try:
            client = self._ensure_client()
            for _ in range(8):
                parent = self._parent_cache.get(current)
                if parent is None:
                    parent = (
                        client.files()
                        .get(
                            fileId=current,
                            fields="id,name,parents",
                            supportsAllDrives=True,
                        )
                        .execute()
                    )
                    if isinstance(parent, dict):
                        self._parent_cache[current] = parent
                if not isinstance(parent, dict):
                    break
                name = parent.get("name")
                if isinstance(name, str) and name:
                    names.append(name)
                next_parents = parent.get("parents")
                if not isinstance(next_parents, list) or not next_parents:
                    break
                current = str(next_parents[0])
                if current in names:  # pragma: no cover - cycle guard
                    break
        except Exception:
            return parent_id
        if not names:
            return parent_id
        names.reverse()
        return "/" + "/".join(names)

    def _fetch_folder_meta(self, folder_id: str) -> dict[str, Any]:
        cached = self._folder_meta_cache.get(folder_id)
        if cached is not None:
            return cached
        client = self._ensure_client()
        try:
            meta = (
                client.files()
                .get(
                    fileId=folder_id,
                    fields="id,name,mimeType,driveId,trashed",
                    supportsAllDrives=True,
                )
                .execute()
            )
        except Exception as exc:
            raise DriveResponseError(
                f"Unable to read configured Drive folder {folder_id}: {exc}"
            ) from exc
        if not isinstance(meta, dict):
            raise DriveResponseError(
                f"Drive folder metadata for {folder_id} is invalid"
            )
        if bool(meta.get("trashed", False)):
            raise DriveResponseError(
                f"Configured Drive folder {folder_id} is trashed"
            )
        if str(meta.get("mimeType") or "") != FOLDER_MIME:
            raise DriveResponseError(
                f"Configured Drive ID {folder_id} is not a folder"
            )
        self._folder_meta_cache[folder_id] = meta
        return meta

    def _folder_roots_for_drive(self, drive_id: str) -> list[dict[str, Any]]:
        cached = self._folder_roots_cache.get(drive_id)
        if cached is not None:
            return cached
        folder_ids = list(
            dict.fromkeys(getattr(self._settings, "drive_folder_ids", []) or [])
        )
        drive_ids = list(getattr(self._settings, "drive_ids", []) or [])
        roots: list[dict[str, Any]] = []
        for folder_id in folder_ids:
            meta = self._fetch_folder_meta(folder_id)
            meta_drive = meta.get("driveId")
            if meta_drive is not None:
                if str(meta_drive) != str(drive_id):
                    continue
            elif not (
                len(drive_ids) == 1 and str(drive_ids[0]) == str(drive_id)
            ):
                continue
            name = str(meta.get("name") or folder_id)
            roots.append(
                {
                    "id": folder_id,
                    "path": f"/{name}",
                    "path_ids": [folder_id],
                }
            )
        if not roots:
            raise DriveResponseError(
                f"No configured DRIVE_FOLDER_IDS belong to Drive {drive_id}"
            )
        self._folder_roots_cache[drive_id] = roots
        return roots

    def _to_item_info(
        self, raw: dict[str, Any], drive_id: str, *, resolve_parent: bool = True
    ) -> DriveItemInfo:
        file_id = raw.get("id") or raw.get("fileId")
        if not file_id:
            raise DriveResponseError("Drive file metadata is missing an id")
        revision = raw.get("version")
        if revision is None or revision == "":
            revision = raw.get("md5Checksum") or raw.get("modifiedTime")
        parent_path = raw.get("parent_path")
        if not isinstance(parent_path, str) or not parent_path:
            parent_path = (
                self._resolve_parent_path(raw) if resolve_parent else None
            )
        return DriveItemInfo(
            file_id=str(file_id),
            drive_id=str(raw.get("driveId") or drive_id),
            name=str(raw.get("name") or file_id),
            mime=str(raw.get("mimeType") or raw.get("mime") or ""),
            size=_parse_size(raw.get("size")),
            created_time=_parse_time(raw.get("createdTime")),
            modified_time=_parse_time(raw.get("modifiedTime")),
            revision=str(revision) if revision is not None else None,
            md5=(
                str(raw["md5Checksum"])
                if raw.get("md5Checksum") is not None
                else None
            ),
            parent_path=parent_path,
            trashed=bool(raw.get("trashed", False)),
        )

    def _to_change(
        self, raw_change: dict[str, Any], drive_id: str
    ) -> DriveChange | None:
        raw_file = raw_change.get("file")
        if not isinstance(raw_file, dict):
            raw_file = None
        file_id = raw_change.get("fileId")
        if file_id is None and raw_file is not None:
            file_id = raw_file.get("id")
        removed = bool(raw_change.get("removed")) or raw_change.get(
            "changeType"
        ) == "removed"
        if removed or (raw_file is not None and raw_file.get("trashed")):
            return DriveChange(
                kind="delete",
                item=None,
                file_id=str(file_id) if file_id is not None else None,
            )
        if raw_file is None:
            # Shared-drive-level or otherwise non-file change: nothing to sync.
            return None
        item = self._to_item_info(raw_file, drive_id)
        return DriveChange(kind="upsert", item=item, file_id=item.file_id)

    # DriveSource protocol -------------------------------------------------

    def list_media(
        self, drive_id: str, page_token: str | None = None
    ) -> tuple[list[DriveItemInfo], str | None]:
        if self.folder_scoped:
            return self._list_folder_media(drive_id, page_token)
        client = self._ensure_client()
        params: dict[str, Any] = {
            "q": MEDIA_QUERY,
            "driveId": drive_id,
            "corpora": "drive",
            "includeItemsFromAllDrives": True,
            "supportsAllDrives": True,
            "pageSize": 1000,
            "fields": FILE_LIST_FIELDS,
        }
        if page_token:
            params["pageToken"] = page_token
        response = client.files().list(**params).execute()
        if not isinstance(response, dict):
            raise DriveResponseError("Drive files.list returned an invalid response")
        files = response.get("files") or []
        items = [
            self._to_item_info(raw, drive_id)
            for raw in files
            if isinstance(raw, dict)
        ]
        next_token = response.get("nextPageToken")
        return items, str(next_token) if next_token else None

    def _list_folder_media(
        self, drive_id: str, page_token: str | None
    ) -> tuple[list[DriveItemInfo], str | None]:
        client = self._ensure_client()
        if page_token:
            state = _decode_folder_state(page_token, drive_id)
        else:
            roots = self._folder_roots_for_drive(drive_id)
            state = {
                "v": _FOLDER_STATE_VERSION,
                "drive_id": drive_id,
                "pending": [
                    {
                        "id": root["id"],
                        "path": root["path"],
                        "path_ids": list(root["path_ids"]),
                    }
                    for root in reversed(roots)
                ],
                "current": None,
            }

        items: list[DriveItemInfo] = []
        while True:
            current = state.get("current")
            if current is None:
                if not state["pending"]:
                    return items, None
                folder = state["pending"].pop()
                current = {
                    "id": folder["id"],
                    "path": folder["path"],
                    "path_ids": list(folder["path_ids"]),
                    "page_token": None,
                }
            params: dict[str, Any] = {
                "q": f"'{current['id']}' in parents and trashed = false",
                "corpora": "allDrives",
                "includeItemsFromAllDrives": True,
                "supportsAllDrives": True,
                "pageSize": 1000,
                "fields": FILE_LIST_FIELDS,
            }
            if current.get("page_token"):
                params["pageToken"] = current["page_token"]
            try:
                response = client.files().list(**params).execute()
            except Exception as exc:
                raise DriveResponseError(
                    f"Drive folder listing failed for {current['id']}: {exc}"
                ) from exc
            if not isinstance(response, dict):
                raise DriveResponseError(
                    "Drive folder files.list returned an invalid response"
                )

            child_descriptors: list[dict[str, Any]] = []
            for raw in response.get("files") or []:
                if not isinstance(raw, dict):
                    continue
                mime = str(raw.get("mimeType") or "")
                if mime == FOLDER_MIME:
                    child_id = raw.get("id")
                    if not child_id:
                        continue
                    child_id = str(child_id)
                    if child_id in current["path_ids"]:
                        continue
                    child_name = str(raw.get("name") or child_id)
                    base = current["path"].rstrip("/")
                    child_descriptors.append(
                        {
                            "id": child_id,
                            "path": f"{base}/{child_name}" if base else f"/{child_name}",
                            "path_ids": [*current["path_ids"], child_id],
                        }
                    )
                    continue
                if bool(raw.get("trashed", False)):
                    continue
                if not mime.lower().startswith(MEDIA_MIME_PREFIXES):
                    continue
                raw_with_path = dict(raw)
                raw_with_path["parent_path"] = current["path"]
                items.append(self._to_item_info(raw_with_path, drive_id))

            if child_descriptors:
                state["pending"].extend(reversed(child_descriptors))
            next_page = response.get("nextPageToken")
            if next_page:
                current["page_token"] = str(next_page)
                state["current"] = current
                return items, _encode_folder_state(state)
            state["current"] = None
            if items:
                if state["pending"]:
                    return items, _encode_folder_state(state)
                return items, None

    def get_changes(
        self, drive_id: str, start_page_token: str
    ) -> tuple[list[DriveChange], str | None]:
        client = self._ensure_client()
        changes: list[DriveChange] = []
        page_token = start_page_token
        seen_tokens: set[str] = set()
        while True:
            params = {
                "pageToken": page_token,
                "driveId": drive_id,
                "includeItemsFromAllDrives": True,
                "supportsAllDrives": True,
                "includeRemoved": True,
                "pageSize": 1000,
                "fields": CHANGE_LIST_FIELDS,
            }
            try:
                response = client.changes().list(**params).execute()
            except Exception as exc:
                if is_token_expired_error(exc):
                    raise DriveTokenExpired(
                        f"Drive change page token expired or invalid for {drive_id}"
                    ) from exc
                raise
            if not isinstance(response, dict):
                raise DriveResponseError(
                    "Drive changes.list returned an invalid response"
                )
            for raw_change in response.get("changes") or []:
                if not isinstance(raw_change, dict):
                    continue
                mapped = self._to_change(raw_change, drive_id)
                if mapped is not None:
                    changes.append(mapped)
            next_page = response.get("nextPageToken")
            if next_page:
                next_page = str(next_page)
                if next_page in seen_tokens or next_page == page_token:
                    raise DriveResponseError(
                        "Drive changes pagination did not advance"
                    )
                seen_tokens.add(next_page)
                page_token = next_page
                continue
            new_start = response.get("newStartPageToken")
            if new_start:
                return changes, str(new_start)
            return changes, page_token

    def get_start_page_token(self, drive_id: str) -> str:
        client = self._ensure_client()
        response = (
            client.changes()
            .getStartPageToken(supportsAllDrives=True, driveId=drive_id)
            .execute()
        )
        if not isinstance(response, dict) or not response.get("startPageToken"):
            raise DriveResponseError(
                "Drive changes.getStartPageToken returned no token"
            )
        return str(response["startPageToken"])

    def download(self, file_id: str) -> BinaryIO:
        client = self._ensure_client()
        downloader_cls = _import_media_downloader()
        request = client.files().get_media(
            fileId=file_id, supportsAllDrives=True
        )
        return _GoogleDownloadStream(request, downloader_cls)
