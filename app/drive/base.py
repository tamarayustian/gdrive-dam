"""Read-only Drive source protocol and value objects shared by sync and pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import BinaryIO, Literal, Protocol, runtime_checkable


class DriveTokenExpired(RuntimeError):
    """Raised when a Drive change-feed page token is expired/invalid (410)."""


def is_token_expired_error(exc: Exception) -> bool:
    """Best-effort detection of Drive 410/invalid page-token errors."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "resp", None), "status", None)
    if str(status) == "410":
        return True
    text = str(exc).lower()
    if "410" in text and ("gone" in text or "page token" in text):
        return True
    if "invalid_page_token" in text or "invalid page token" in text:
        return True
    return "page token" in text and (
        "expired" in text or "invalid" in text or "no longer valid" in text
    )


@dataclass(frozen=True)
class DriveItemInfo:
    """Normalized metadata for one Google Drive file.

    ``created_time``/``modified_time`` are timezone-aware UTC datetimes when
    produced by :class:`app.drive.google.GoogleDriveSource`; sync also accepts
    ISO-8601 strings from simple fake sources. ``revision`` is the Drive file
    version (falling back to md5/modified time when a source omits it).
    """

    file_id: str
    drive_id: str
    name: str
    mime: str
    size: int | None = None
    created_time: datetime | None = None
    modified_time: datetime | None = None
    revision: str | None = None
    md5: str | None = None
    parent_path: str | None = None
    trashed: bool = False


@dataclass(frozen=True)
class DriveChange:
    """One change-feed event: an upsert with metadata or a delete/trash."""

    kind: Literal["upsert", "delete"]
    item: DriveItemInfo | None = None
    file_id: str | None = None


@runtime_checkable
class DriveSource(Protocol):
    """Read-only source of Drive media metadata, changes and original bytes."""

    def list_media(
        self, drive_id: str, page_token: str | None = None
    ) -> tuple[list[DriveItemInfo], str | None]:
        """Return one page of media items and the next page token (or None)."""
        ...

    def get_changes(
        self, drive_id: str, start_page_token: str
    ) -> tuple[list[DriveChange], str | None]:
        """Return all changes since ``start_page_token`` and the next start token."""
        ...

    def get_start_page_token(self, drive_id: str) -> str:
        """Return the current change-feed start token for the drive."""
        ...

    def download(self, file_id: str) -> BinaryIO:
        """Open a streaming, read-only byte stream for the original file."""
        ...
