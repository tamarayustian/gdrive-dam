"""Admin allowlist management: approved users, roles and statuses."""

from __future__ import annotations

import re
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import Role, User, UserStatus, utcnow
from app.permissions import require_allowlist_manager

router = APIRouter(prefix="/api/admin", tags=["admin"])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _enum_value(value: Role | UserStatus | str) -> str:
    return value.value if hasattr(value, "value") else value


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _serialize_user(user: User) -> dict[str, object]:
    return {
        "id": str(user.id),
        "email": user.email,
        "display_name": user.display_name,
        "role": _enum_value(user.role),
        "status": _enum_value(user.status),
        "approved_by_id": str(user.approved_by_id) if user.approved_by_id else None,
        "approved_at": _iso(user.approved_at),
        "last_login_at": _iso(user.last_login_at),
        "created_at": _iso(user.created_at),
        "updated_at": _iso(user.updated_at),
    }


def _http_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


class UserCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    role: Role = Role.regular_member
    display_name: str | None = None

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str) -> str:
        normalized = value.strip().lower()
        if len(normalized) > 320 or not EMAIL_RE.fullmatch(normalized):
            raise ValueError("invalid email address")
        return normalized

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if len(cleaned) > 255:
            raise ValueError("display_name must be at most 255 characters")
        return cleaned


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role | None = None
    status: UserStatus | None = None

    @model_validator(mode="after")
    def _require_change(self) -> UserUpdateRequest:
        if self.role is None and self.status is None:
            raise ValueError("at least one of role or status is required")
        return self


@router.get("/users")
def list_users(
    include_disabled: bool = False,
    actor: User = Depends(require_allowlist_manager),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    _ = actor
    query = select(User).order_by(func.lower(User.email))
    if not include_disabled:
        query = query.where(User.status == UserStatus.active.value)
    return [_serialize_user(user) for user in db.scalars(query).all()]


@router.post("/users", status_code=201)
def create_user(
    payload: UserCreateRequest,
    actor: User = Depends(require_allowlist_manager),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    actor_role = _enum_value(actor.role)
    requested_role = _enum_value(payload.role)
    if (
        requested_role == Role.maintainer.value
        and actor_role != Role.maintainer.value
    ):
        raise _http_error(
            403,
            "forbidden",
            "Only a maintainer can grant the maintainer role",
        )

    existing = db.scalar(
        select(User).where(func.lower(User.email) == payload.email)
    )
    if existing is not None:
        raise _http_error(409, "email_exists", "A user with this email already exists")

    user = User(
        email=payload.email,
        display_name=payload.display_name,
        role=requested_role,
        status=UserStatus.active.value,
        approved_by_id=actor.id,
        approved_at=utcnow(),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise _http_error(
            409, "email_exists", "A user with this email already exists"
        ) from None
    db.refresh(user)
    return _serialize_user(user)


@router.patch("/users/{user_id}")
def update_user(
    user_id: uuid.UUID,
    payload: UserUpdateRequest,
    actor: User = Depends(require_allowlist_manager),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    user = db.get(User, user_id)
    if user is None:
        raise _http_error(404, "user_not_found", "User not found")

    actor_role = _enum_value(actor.role)
    target_role = _enum_value(user.role)
    target_status = _enum_value(user.status)
    new_role = _enum_value(payload.role) if payload.role is not None else target_role
    new_status = (
        _enum_value(payload.status) if payload.status is not None else target_status
    )

    if actor_role != Role.maintainer.value and (
        target_role == Role.maintainer.value or new_role == Role.maintainer.value
    ):
        raise _http_error(
            403,
            "forbidden",
            "Only a maintainer can modify maintainer accounts or grant that role",
        )

    leaving_maintainer = (
        target_role == Role.maintainer.value
        and target_status == UserStatus.active.value
        and (new_role != Role.maintainer.value or new_status != UserStatus.active.value)
    )
    if leaving_maintainer:
        active_maintainers = db.scalars(
            select(User)
            .where(
                User.role == Role.maintainer.value,
                User.status == UserStatus.active.value,
            )
            .with_for_update()
        ).all()
        if not any(maintainer.id != user.id for maintainer in active_maintainers):
            raise _http_error(
                409,
                "last_maintainer",
                "At least one active maintainer must remain",
            )

    user.role = new_role
    user.status = new_status
    db.commit()
    db.refresh(user)
    return _serialize_user(user)
