"""Audience link snapshots and public viewer token resolution.

Audience links are independent from tags and history: no operation here reads
or mutates ``item_tags``, ``master_entities`` or ``change_events``. Mutations
only update the audience link's audit fields (``updated_by_id``,
``updated_at``, ``last_change_note``) and flush inside the caller's
transaction. New uploads/indexing changes never alter an existing snapshot;
only an explicit manager ``replace_selection`` edit changes membership, and it
keeps the same public token.
"""

from __future__ import annotations

import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import delete, func, nulls_last, select
from sqlalchemy.orm import Session

from app.models import (
    AudienceLink,
    AudienceLinkItem,
    AudienceLinkStatus,
    DriveItem,
    DriveItemStatus,
    User,
    utcnow,
)
from app.permissions import require_capability

TOKEN_BYTES = 32
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
MAX_TITLE_LENGTH = 500
MAX_NOTE_LENGTH = 2000
PUBLIC_LINK_PATH_PREFIX = "/s/"


class LinkError(ValueError):
    """Base audience link service error with HTTP status/code hints."""

    code = "link_error"
    status_code = 422

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code


class LinkValidationError(LinkError):
    code = "invalid_link"
    status_code = 422


class LinkNotFoundError(LinkError):
    code = "link_not_found"
    status_code = 404


class LinkItemNotFoundError(LinkValidationError):
    code = "item_not_found"
    status_code = 404


class LinkItemNotReadyError(LinkValidationError):
    code = "item_not_ready"
    status_code = 409


class LinkUnavailableError(LinkError):
    """Uniform public resolution failure for invalid, unknown or disabled tokens."""

    code = "link_unavailable"
    status_code = 404


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


@dataclass(frozen=True)
class LinkSummary:
    id: uuid.UUID
    title: str
    public_url: str
    item_count: int
    status: str
    download_enabled: bool
    created_by: uuid.UUID | None
    created_by_name: str | None
    created_at: datetime
    updated_by: uuid.UUID | None
    updated_by_name: str | None
    updated_at: datetime
    last_change_note: str | None
    unavailable_item_count: int = 0

    @property
    def created_by_id(self) -> uuid.UUID | None:
        return self.created_by

    @property
    def updated_by_id(self) -> uuid.UUID | None:
        return self.updated_by

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "title": self.title,
            "public_url": self.public_url,
            "item_count": self.item_count,
            "status": self.status,
            "download_enabled": self.download_enabled,
            "created_by": str(self.created_by) if self.created_by else None,
            "created_by_name": self.created_by_name,
            "created_at": _iso(self.created_at),
            "updated_by": str(self.updated_by) if self.updated_by else None,
            "updated_by_name": self.updated_by_name,
            "updated_at": _iso(self.updated_at),
            "last_change_note": self.last_change_note,
            "unavailable_item_count": self.unavailable_item_count,
        }


@dataclass(frozen=True)
class LinkSnapshotItem:
    id: uuid.UUID
    name: str
    mime: str
    media_type: str
    status: str
    capture_time: datetime | None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "mime": self.mime,
            "media_type": self.media_type,
            "status": self.status,
            "capture_time": _iso(self.capture_time),
        }


@dataclass(frozen=True)
class LinkDetail:
    id: uuid.UUID
    public_token: str
    title: str
    public_url: str
    item_count: int
    status: str
    download_enabled: bool
    created_by: uuid.UUID | None
    created_by_name: str | None
    created_at: datetime
    updated_by: uuid.UUID | None
    updated_by_name: str | None
    updated_at: datetime
    last_change_note: str | None
    items: tuple[LinkSnapshotItem, ...]
    unavailable_item_count: int = 0

    @property
    def created_by_id(self) -> uuid.UUID | None:
        return self.created_by

    @property
    def updated_by_id(self) -> uuid.UUID | None:
        return self.updated_by

    @property
    def item_ids(self) -> list[uuid.UUID]:
        return [item.id for item in self.items]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "title": self.title,
            "public_url": self.public_url,
            "item_count": self.item_count,
            "status": self.status,
            "download_enabled": self.download_enabled,
            "created_by": str(self.created_by) if self.created_by else None,
            "created_by_name": self.created_by_name,
            "created_at": _iso(self.created_at),
            "updated_by": str(self.updated_by) if self.updated_by else None,
            "updated_by_name": self.updated_by_name,
            "updated_at": _iso(self.updated_at),
            "last_change_note": self.last_change_note,
            "unavailable_item_count": self.unavailable_item_count,
            "items": [item.as_dict() for item in self.items],
        }


def _public_url(token: str) -> str:
    return f"{PUBLIC_LINK_PATH_PREFIX}{token}"


def _validate_title(title: Any) -> str:
    if not isinstance(title, str):
        raise LinkValidationError("title must be a string")
    cleaned = title.strip()
    if not cleaned:
        raise LinkValidationError("title must not be empty")
    if "\x00" in cleaned:
        raise LinkValidationError("title must not contain NUL bytes")
    if len(cleaned) > MAX_TITLE_LENGTH:
        raise LinkValidationError(
            f"title must be at most {MAX_TITLE_LENGTH} characters"
        )
    try:
        cleaned.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise LinkValidationError("title must be valid UTF-8") from exc
    return cleaned


def _normalize_note(note: Any) -> str | None:
    if note is None:
        return None
    if not isinstance(note, str):
        raise LinkValidationError("note must be a string")
    cleaned = note.strip()
    if not cleaned:
        return None
    if "\x00" in cleaned:
        raise LinkValidationError("note must not contain NUL bytes")
    if len(cleaned) > MAX_NOTE_LENGTH:
        raise LinkValidationError(
            f"note must be at most {MAX_NOTE_LENGTH} characters"
        )
    return cleaned


def _coerce_uuid(value: Any, *, field: str) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    if isinstance(value, str):
        try:
            return uuid.UUID(value)
        except ValueError:
            pass
    raise LinkValidationError(f"{field} must contain valid UUIDs")


def _coerce_link_id(link_id: Any) -> uuid.UUID:
    try:
        return _coerce_uuid(link_id, field="link_id")
    except LinkValidationError as exc:
        raise LinkNotFoundError("Audience link not found") from exc


def _normalize_item_ids(item_ids: Any) -> list[uuid.UUID]:
    if not isinstance(item_ids, (list, tuple)):
        raise LinkValidationError("item_ids must be a list")
    if not item_ids:
        raise LinkValidationError("item_ids must not be empty")
    normalized: list[uuid.UUID] = []
    seen: set[uuid.UUID] = set()
    for raw in item_ids:
        item_id = _coerce_uuid(raw, field="item_ids")
        if item_id in seen:
            raise LinkValidationError("item_ids must not contain duplicates")
        seen.add(item_id)
        normalized.append(item_id)
    return normalized


def _load_ready_items(
    db: Session, item_ids: list[uuid.UUID]
) -> dict[uuid.UUID, DriveItem]:
    items = {
        item.id: item
        for item in db.scalars(
            select(DriveItem).where(DriveItem.id.in_(item_ids))
        ).all()
    }
    missing = [item_id for item_id in item_ids if item_id not in items]
    if missing:
        raise LinkItemNotFoundError(
            "Item not found: " + ", ".join(str(item_id) for item_id in missing)
        )
    not_ready = [
        item_id
        for item_id in item_ids
        if items[item_id].status != DriveItemStatus.ready.value
    ]
    if not_ready:
        raise LinkItemNotReadyError(
            "Item is not ready: " + ", ".join(str(item_id) for item_id in not_ready)
        )
    return items


def _generate_unique_token(db: Session) -> str:
    for _ in range(10):
        token = secrets.token_urlsafe(TOKEN_BYTES)
        if not _TOKEN_RE.fullmatch(token):
            continue
        exists = db.scalar(
            select(AudienceLink.id).where(AudienceLink.public_token == token)
        )
        if exists is None:
            return token
    raise LinkError("Unable to generate a unique link token")


def _load_link_or_404(db: Session, link_id: uuid.UUID) -> AudienceLink:
    link = db.get(AudienceLink, link_id)
    if link is None:
        raise LinkNotFoundError("Audience link not found")
    return link


def _set_audit(
    link: AudienceLink,
    actor: User,
    *,
    note: str | None,
    touch_note: bool,
) -> None:
    link.updated_by_id = actor.id
    link.updated_at = utcnow()
    if touch_note:
        link.last_change_note = note


def _link_detail(
    db: Session, link: AudienceLink, user_names: dict[uuid.UUID, str] | None = None
) -> LinkDetail:
    rows = db.execute(
        select(DriveItem)
        .join(AudienceLinkItem, AudienceLinkItem.item_id == DriveItem.id)
        .where(
            AudienceLinkItem.link_id == link.id,
            DriveItem.status == DriveItemStatus.ready.value,
        )
        .order_by(
            nulls_last(DriveItem.capture_time.desc()),
            nulls_last(DriveItem.indexed_at.desc()),
            DriveItem.id.asc(),
        )
    ).scalars().all()
    items = tuple(
        LinkSnapshotItem(
            id=item.id,
            name=item.name,
            mime=item.mime,
            media_type=item.media_type,
            status=item.status,
            capture_time=item.capture_time,
        )
        for item in rows
    )
    total_members = int(
        db.scalar(
            select(func.count())
            .select_from(AudienceLinkItem)
            .where(AudienceLinkItem.link_id == link.id)
        )
        or 0
    )
    if user_names is None:
        user_names = _resolve_user_names(
            db, [link.created_by_id, link.updated_by_id]
        )
    return LinkDetail(
        id=link.id,
        public_token=link.public_token,
        title=link.title,
        public_url=_public_url(link.public_token),
        item_count=len(items),
        status=link.status,
        download_enabled=bool(link.download_enabled),
        created_by=link.created_by_id,
        created_by_name=user_names.get(link.created_by_id)
        if link.created_by_id
        else None,
        created_at=link.created_at,
        updated_by=link.updated_by_id,
        updated_by_name=user_names.get(link.updated_by_id)
        if link.updated_by_id
        else None,
        updated_at=link.updated_at,
        last_change_note=link.last_change_note,
        items=items,
        unavailable_item_count=max(0, total_members - len(items)),
    )


def _user_label(user: User | None, user_id: uuid.UUID) -> str:
    if user is not None:
        display_name = (user.display_name or "").strip()
        if display_name:
            return display_name
        email = (user.email or "").strip()
        if email:
            return email
    return str(user_id)


def _resolve_user_names(
    db: Session, user_ids: list[uuid.UUID | None]
) -> dict[uuid.UUID, str]:
    ids = {user_id for user_id in user_ids if user_id is not None}
    if not ids:
        return {}
    users = {
        user.id: user
        for user in db.scalars(select(User).where(User.id.in_(ids))).all()
    }
    return {user_id: _user_label(users.get(user_id), user_id) for user_id in ids}


# ---------------------------------------------------------------------------
# Management operations
# ---------------------------------------------------------------------------


def create_link(
    db: Session,
    actor: User,
    title: str,
    item_ids: list[uuid.UUID],
    *,
    note: str | None = None,
) -> AudienceLink:
    require_capability("manage_links", actor)
    clean_title = _validate_title(title)
    clean_note = _normalize_note(note)
    normalized_ids = _normalize_item_ids(item_ids)
    _load_ready_items(db, normalized_ids)
    token = _generate_unique_token(db)
    now = utcnow()
    link = AudienceLink(
        public_token=token,
        title=clean_title,
        status=AudienceLinkStatus.active.value,
        download_enabled=True,
        created_by_id=actor.id,
        created_at=now,
        updated_by_id=actor.id,
        updated_at=now,
        last_change_note=clean_note,
    )
    db.add(link)
    db.flush()
    for item_id in normalized_ids:
        db.add(
            AudienceLinkItem(
                link_id=link.id,
                item_id=item_id,
                added_by_id=actor.id,
                added_at=now,
            )
        )
    db.flush()
    return link


def list_links(db: Session, actor: User) -> list[LinkSummary]:
    require_capability("manage_links", actor)
    links = list(
        db.scalars(
            select(AudienceLink).order_by(
                AudienceLink.created_at.desc(), AudienceLink.id.asc()
            )
        ).all()
    )
    if not links:
        return []
    link_ids = [link.id for link in links]
    total_counts = dict(
        db.execute(
            select(AudienceLinkItem.link_id, func.count(AudienceLinkItem.item_id))
            .where(AudienceLinkItem.link_id.in_(link_ids))
            .group_by(AudienceLinkItem.link_id)
        ).all()
    )
    ready_counts = dict(
        db.execute(
            select(AudienceLinkItem.link_id, func.count(AudienceLinkItem.item_id))
            .join(DriveItem, DriveItem.id == AudienceLinkItem.item_id)
            .where(
                AudienceLinkItem.link_id.in_(link_ids),
                DriveItem.status == DriveItemStatus.ready.value,
            )
            .group_by(AudienceLinkItem.link_id)
        ).all()
    )
    user_names = _resolve_user_names(
        db,
        [
            user_id
            for link in links
            for user_id in (link.created_by_id, link.updated_by_id)
        ],
    )
    summaries: list[LinkSummary] = []
    for link in links:
        total = int(total_counts.get(link.id, 0))
        visible = int(ready_counts.get(link.id, 0))
        summaries.append(
            LinkSummary(
                id=link.id,
                title=link.title,
                public_url=_public_url(link.public_token),
                item_count=visible,
                status=link.status,
                download_enabled=bool(link.download_enabled),
                created_by=link.created_by_id,
                created_by_name=user_names.get(link.created_by_id)
                if link.created_by_id
                else None,
                created_at=link.created_at,
                updated_by=link.updated_by_id,
                updated_by_name=user_names.get(link.updated_by_id)
                if link.updated_by_id
                else None,
                updated_at=link.updated_at,
                last_change_note=link.last_change_note,
                unavailable_item_count=max(0, total - visible),
            )
        )
    return summaries


def get_link(db: Session, actor: User, link_id: uuid.UUID) -> LinkDetail:
    require_capability("manage_links", actor)
    link = _load_link_or_404(db, _coerce_link_id(link_id))
    return _link_detail(db, link)


def replace_selection(
    db: Session,
    actor: User,
    link_id: uuid.UUID,
    item_ids: list[uuid.UUID],
    *,
    note: str | None = None,
) -> AudienceLink:
    require_capability("manage_links", actor)
    link = _load_link_or_404(db, _coerce_link_id(link_id))
    clean_note = _normalize_note(note)
    normalized_ids = _normalize_item_ids(item_ids)
    _load_ready_items(db, normalized_ids)
    now = utcnow()
    db.execute(
        delete(AudienceLinkItem).where(AudienceLinkItem.link_id == link.id)
    )
    for item_id in normalized_ids:
        db.add(
            AudienceLinkItem(
                link_id=link.id,
                item_id=item_id,
                added_by_id=actor.id,
                added_at=now,
            )
        )
    _set_audit(link, actor, note=clean_note, touch_note=note is not None)
    db.flush()
    return link


def update_settings(
    db: Session,
    actor: User,
    link_id: uuid.UUID,
    *,
    title: str | None = None,
    download_enabled: bool | None = None,
    note: str | None = None,
) -> AudienceLink:
    require_capability("manage_links", actor)
    link = _load_link_or_404(db, _coerce_link_id(link_id))
    if title is None and download_enabled is None and note is None:
        raise LinkValidationError(
            "At least one of title, download_enabled or note is required"
        )
    clean_title = _validate_title(title) if title is not None else None
    if download_enabled is not None and not isinstance(download_enabled, bool):
        raise LinkValidationError("download_enabled must be a boolean")
    clean_note = _normalize_note(note) if note is not None else None
    if clean_title is not None:
        link.title = clean_title
    if download_enabled is not None:
        link.download_enabled = download_enabled
    _set_audit(link, actor, note=clean_note, touch_note=note is not None)
    db.flush()
    return link


def disable_link(
    db: Session,
    actor: User,
    link_id: uuid.UUID,
    *,
    note: str | None = None,
) -> AudienceLink:
    require_capability("manage_links", actor)
    link = _load_link_or_404(db, _coerce_link_id(link_id))
    clean_note = _normalize_note(note)
    if link.status == AudienceLinkStatus.disabled.value:
        return link
    link.status = AudienceLinkStatus.disabled.value
    _set_audit(link, actor, note=clean_note, touch_note=note is not None)
    db.flush()
    return link


def enable_link(
    db: Session,
    actor: User,
    link_id: uuid.UUID,
    *,
    note: str | None = None,
) -> AudienceLink:
    require_capability("manage_links", actor)
    link = _load_link_or_404(db, _coerce_link_id(link_id))
    clean_note = _normalize_note(note)
    if link.status == AudienceLinkStatus.active.value:
        return link
    link.status = AudienceLinkStatus.active.value
    _set_audit(link, actor, note=clean_note, touch_note=note is not None)
    db.flush()
    return link


# ---------------------------------------------------------------------------
# Public token resolution and scoped snapshot helpers
# ---------------------------------------------------------------------------


def resolve_public_link(db: Session, token: str | None) -> AudienceLink:
    if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
        raise LinkUnavailableError("Link unavailable")
    link = db.scalar(
        select(AudienceLink).where(AudienceLink.public_token == token)
    )
    if link is None or link.status != AudienceLinkStatus.active.value:
        raise LinkUnavailableError("Link unavailable")
    return link


def get_public_snapshot_item_ids(db: Session, link_id: uuid.UUID) -> set[uuid.UUID]:
    """Return ready item ids in the link snapshot (never the wider library)."""
    return set(
        db.scalars(
            select(AudienceLinkItem.item_id)
            .join(DriveItem, DriveItem.id == AudienceLinkItem.item_id)
            .where(
                AudienceLinkItem.link_id == link_id,
                DriveItem.status == DriveItemStatus.ready.value,
            )
        ).all()
    )


def get_public_item(
    db: Session, link_id: uuid.UUID, item_id: uuid.UUID | str
) -> DriveItem | None:
    """Return one ready snapshot item, or None for anything else."""
    try:
        parsed = item_id if isinstance(item_id, uuid.UUID) else uuid.UUID(str(item_id))
    except (ValueError, AttributeError, TypeError):
        return None
    return db.scalar(
        select(DriveItem)
        .join(AudienceLinkItem, AudienceLinkItem.item_id == DriveItem.id)
        .where(
            AudienceLinkItem.link_id == link_id,
            AudienceLinkItem.item_id == parsed,
            DriveItem.status == DriveItemStatus.ready.value,
        )
    )


class AudienceLinkService:
    """Namespace wrapper exposing the audience link operations as methods."""

    create_link = staticmethod(create_link)
    list_links = staticmethod(list_links)
    get_link = staticmethod(get_link)
    replace_selection = staticmethod(replace_selection)
    update_settings = staticmethod(update_settings)
    disable_link = staticmethod(disable_link)
    enable_link = staticmethod(enable_link)
    resolve_public_link = staticmethod(resolve_public_link)
    get_public_snapshot_item_ids = staticmethod(get_public_snapshot_item_ids)
    get_public_item = staticmethod(get_public_item)


__all__ = [
    "AudienceLinkService",
    "LinkDetail",
    "LinkError",
    "LinkItemNotFoundError",
    "LinkItemNotReadyError",
    "LinkNotFoundError",
    "LinkSnapshotItem",
    "LinkSummary",
    "LinkUnavailableError",
    "LinkValidationError",
    "create_link",
    "disable_link",
    "enable_link",
    "get_link",
    "get_public_item",
    "get_public_snapshot_item_ids",
    "list_links",
    "replace_selection",
    "resolve_public_link",
    "update_settings",
]
