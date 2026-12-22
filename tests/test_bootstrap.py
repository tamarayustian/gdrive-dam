"""First-maintainer bootstrap CLI and provisioning function tests."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import ModuleType

import pytest
from sqlalchemy.orm import Session

from app.models import Role, User, UserStatus

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap_maintainer.py"


def load_bootstrap_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bootstrap_maintainer_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bootstrap_provision_user_creates_and_updates_active_approved_user(
    db_session: Session,
) -> None:
    module = load_bootstrap_module()

    user, created = module.provision_user(
        db_session,
        email="  Root@Example.ORG ",
        name="  Root Admin  ",
        role="maintainer",
    )
    assert created is True
    assert user.email == "root@example.org"
    assert user.display_name == "Root Admin"
    assert user.role == Role.maintainer.value
    assert user.status == UserStatus.active.value
    assert user.approved_at is not None
    assert user.approved_by_id is None

    first_approved_at = user.approved_at
    assert isinstance(first_approved_at, datetime)

    # Idempotent update by case-insensitive email; no duplicate row, preserves
    # existing display name/approval timestamp when --name is omitted.
    same, created_again = module.provision_user(
        db_session,
        email="ROOT@example.org",
        role="leader",
    )
    assert created_again is False
    assert same.id == user.id
    assert same.role == Role.leader.value
    assert same.status == UserStatus.active.value
    assert same.display_name == "Root Admin"
    assert same.approved_at == first_approved_at
    assert same.approved_by_id is None

    # Existing disabled user is reactivated and approved by bootstrap.
    other = User(
        email="existing@example.org",
        role="regular_member",
        status="disabled",
        approved_at=None,
    )
    db_session.add(other)
    db_session.flush()
    reactivated, created_third = module.provision_user(
        db_session, email="existing@example.org", name="Existing", role="team_member"
    )
    assert created_third is False
    assert reactivated.status == UserStatus.active.value
    assert reactivated.role == Role.team_member.value
    assert reactivated.display_name == "Existing"
    assert reactivated.approved_at is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"email": "not-an-email"},
        {"email": "a@example.org\n"},
        {"email": "a@example.org", "role": "superuser"},
        {"email": "a@example.org", "name": "x" * 256},
        {"email": "a@example.org", "name": "   "},
        {"email": "a@example.org", "name": "bad\x00name"},
    ],
)
def test_bootstrap_provision_user_validates_inputs(
    db_session: Session, kwargs: dict[str, str]
) -> None:
    module = load_bootstrap_module()
    with pytest.raises(ValueError):
        module.provision_user(db_session, **kwargs)


def test_bootstrap_cli_help_and_refuses_password_without_echoing_or_writing() -> None:
    help_result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "--email" in help_result.stdout
    assert "--name" in help_result.stdout
    assert "--role" in help_result.stdout

    refused = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--email",
            "root@example.org",
            "--password",
            "super-secret-password",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0
    assert "super-secret-password" not in refused.stdout
    assert "super-secret-password" not in refused.stderr
    assert "password" not in refused.stdout.lower()
    assert "does not accept" in refused.stderr.lower()
