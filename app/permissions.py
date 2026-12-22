"""Role capability matrix and FastAPI authorization dependencies."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, HTTPException

from app.auth import get_current_user
from app.models import Role, User, UserStatus

RoleLike = Role | str


def _role_value(role: RoleLike) -> str:
    return role.value if isinstance(role, Role) else role


def _status_value(status: UserStatus | str) -> str:
    return status.value if isinstance(status, UserStatus) else status


def can_manage_allowlist(role: RoleLike) -> bool:
    return _role_value(role) in {Role.maintainer.value, Role.leader.value}


def can_manage_system(role: RoleLike) -> bool:
    return _role_value(role) == Role.maintainer.value


def can_use_library(role: RoleLike) -> bool:
    return _role_value(role) in {
        Role.maintainer.value,
        Role.leader.value,
        Role.team_member.value,
        Role.regular_member.value,
    }


def can_edit_library(role: RoleLike) -> bool:
    return _role_value(role) in {
        Role.maintainer.value,
        Role.leader.value,
        Role.team_member.value,
        Role.regular_member.value,
    }


def can_manage_links(role: RoleLike) -> bool:
    return _role_value(role) in {
        Role.maintainer.value,
        Role.leader.value,
        Role.team_member.value,
    }


def can_undo(role: RoleLike) -> bool:
    return _role_value(role) in {
        Role.maintainer.value,
        Role.leader.value,
        Role.team_member.value,
    }


CAPABILITY_CHECKS: dict[str, Callable[[RoleLike], bool]] = {
    "manage_allowlist": can_manage_allowlist,
    "manage_system": can_manage_system,
    "use_library": can_use_library,
    "edit_library": can_edit_library,
    "manage_links": can_manage_links,
    "undo": can_undo,
}


def capabilities_for(role: RoleLike) -> dict[str, bool]:
    return {name: check(role) for name, check in CAPABILITY_CHECKS.items()}


def require_capability(capability: str, user: User) -> User:
    """Assert that an already-authenticated user has ``capability``."""
    check = CAPABILITY_CHECKS.get(capability)
    if check is None:
        raise ValueError(f"unknown capability: {capability}")
    if _status_value(user.status) != UserStatus.active.value or not check(user.role):
        raise HTTPException(
            status_code=403,
            detail={
                "code": "forbidden",
                "message": f"Missing required capability: {capability}",
            },
        )
    return user


def _capability_dependency(capability: str):
    def dependency(user: User = Depends(get_current_user)) -> User:
        return require_capability(capability, user)

    dependency.__name__ = f"require_{capability}"
    return dependency


require_allowlist_manager = _capability_dependency("manage_allowlist")
require_system_manager = _capability_dependency("manage_system")
require_library_user = _capability_dependency("use_library")
require_library_editor = _capability_dependency("edit_library")
require_link_manager = _capability_dependency("manage_links")
require_undoer = _capability_dependency("undo")
