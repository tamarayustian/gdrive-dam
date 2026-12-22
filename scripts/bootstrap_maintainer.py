#!/usr/bin/env python3
"""Safely bootstrap or update the first allowlist maintainer.

This script is the offline/database bootstrap path for a fresh deployment:
Google sign-in only creates sessions for rows already present in ``users``.
It is idempotent by case-insensitive email and never accepts passwords or
other shared secrets (accounts are Google-only).

Usage:
    DATABASE_URL=postgresql+psycopg://... python scripts/bootstrap_maintainer.py \\
        --email maintainer@example.org --name "Library Maintainer"

    # Update an existing allowlist user and grant a different role:
    ... bootstrap_maintainer.py --email member@example.org --role leader

The printed JSON summary contains only safe public account fields (never
passwords, tokens or credentials).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from app.models import Role, User

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_EMAIL_LENGTH = 320
MAX_NAME_LENGTH = 255
ROLE_NAMES = ("maintainer", "leader", "team_member", "regular_member")


def _validate_email(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("email must be a string")
    normalized = value.strip().lower()
    if (
        not normalized
        or len(normalized) > MAX_EMAIL_LENGTH
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or not EMAIL_RE.fullmatch(normalized)
    ):
        raise ValueError("invalid email address")
    return normalized


def _validate_name(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("display name must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("display name must not be empty")
    if "\x00" in cleaned:
        raise ValueError("display name must not contain NUL bytes")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise ValueError(f"display name must be at most {MAX_NAME_LENGTH} characters")
    return cleaned


def _validate_role(value: Any) -> str:
    from app.models import Role

    candidate = value.value if isinstance(value, Role) else value
    try:
        return Role(candidate).value
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(role.value for role in Role)
        raise ValueError(f"role must be one of: {allowed}") from exc


def provision_user(
    db: "Session",
    *,
    email: str,
    name: str | None = None,
    role: "Role | str" = "maintainer",
) -> tuple["User", bool]:
    """Idempotently create/update an active, approved allowlist user.

    Returns ``(user, created)``. No commit is performed here; the caller owns
    the transaction. Passwords/secrets are not part of this model.
    """

    from sqlalchemy import func, select

    from app.models import Role, User, UserStatus, utcnow

    clean_email = _validate_email(email)
    clean_name = _validate_name(name)
    role_value = _validate_role(role)
    existing = db.scalar(select(User).where(func.lower(User.email) == clean_email))
    now = utcnow()
    if existing is None:
        user = User(
            email=clean_email,
            display_name=clean_name,
            role=role_value,
            status=UserStatus.active.value,
            approved_by_id=None,
            approved_at=now,
        )
        db.add(user)
        db.flush()
        return user, True

    user = existing
    user.email = clean_email
    user.role = role_value
    user.status = UserStatus.active.value
    if clean_name is not None:
        user.display_name = clean_name
    if user.approved_at is None:
        user.approved_at = now
    if user.approved_by_id == user.id:
        user.approved_by_id = None
    db.flush()
    return user, False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bootstrap_maintainer.py",
        description=(
            "Create or update an active, approved allowlist user in the Google "
            "Drive DAM database. Idempotent by email; Google-only accounts, no "
            "passwords or secrets are accepted."
        ),
        epilog=(
            "Example: DATABASE_URL=... python scripts/bootstrap_maintainer.py "
            "--email maintainer@example.org --name 'Maintainer' --role maintainer"
        ),
    )
    parser.add_argument("--email", required=True, help="Google account email")
    parser.add_argument(
        "--name",
        default=None,
        help="Display name (optional; omitted preserves an existing name)",
    )
    parser.add_argument(
        "--role",
        default="maintainer",
        choices=list(ROLE_NAMES),
        help="Allowlist role (default: maintainer)",
    )
    parser.add_argument(
        "--password",
        nargs="?",
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.password is not None:
        print(
            "error: this script does not accept passwords; access is Google-only",
            file=sys.stderr,
        )
        return 2
    try:
        _validate_email(args.email)
        _validate_name(args.name)
        _validate_role(args.role)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        from app.db import session_scope

        with session_scope() as db:
            user, created = provision_user(
                db,
                email=args.email,
                name=args.name,
                role=args.role,
            )
            summary = {
                "created": created,
                "id": str(user.id),
                "email": user.email,
                "display_name": user.display_name,
                "role": user.role,
                "status": user.status,
                "approved_at": user.approved_at.isoformat()
                if user.approved_at is not None
                else None,
                "approved_by_id": str(user.approved_by_id)
                if user.approved_by_id is not None
                else None,
            }
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception:
        print("error: unable to provision user in the database", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
