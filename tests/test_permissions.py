"""Role capability matrix and admin allowlist API tests."""

from __future__ import annotations

import uuid

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Role, User, UserStatus, utcnow
from app.permissions import (
    can_edit_library,
    can_manage_allowlist,
    can_manage_links,
    can_manage_system,
    can_undo,
    can_use_library,
    capabilities_for,
    require_capability,
)

EXPECTED_CAPABILITIES = {
    "maintainer": {
        "manage_allowlist": True,
        "manage_system": True,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    },
    "leader": {
        "manage_allowlist": True,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    },
    "team_member": {
        "manage_allowlist": False,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": True,
        "undo": True,
    },
    "regular_member": {
        "manage_allowlist": False,
        "manage_system": False,
        "use_library": True,
        "edit_library": True,
        "manage_links": False,
        "undo": False,
    },
}

CHECKS = {
    "manage_allowlist": can_manage_allowlist,
    "manage_system": can_manage_system,
    "use_library": can_use_library,
    "edit_library": can_edit_library,
    "manage_links": can_manage_links,
    "undo": can_undo,
}


def test_role_and_status_enums() -> None:
    assert {role.value for role in Role} == {
        "maintainer",
        "leader",
        "team_member",
        "regular_member",
    }
    assert {status.value for status in UserStatus} == {"active", "disabled"}


def test_capability_matrix_exhaustive_for_all_roles() -> None:
    for role_name, expected in EXPECTED_CAPABILITIES.items():
        role = Role(role_name)
        for capability, check in CHECKS.items():
            assert check(role) is expected[capability], (role_name, capability)
            assert check(role_name) is expected[capability], (role_name, capability)
        assert capabilities_for(role) == expected
        assert capabilities_for(role_name) == expected


def test_require_capability_allows_and_denies() -> None:
    maintainer = User(email="m@example.org", role="maintainer", status="active")
    regular = User(email="r@example.org", role="regular_member", status="active")
    disabled = User(email="d@example.org", role="maintainer", status="disabled")

    assert require_capability("manage_system", maintainer) is maintainer
    with pytest.raises(HTTPException) as exc:
        require_capability("manage_system", regular)
    assert exc.value.status_code == 403
    with pytest.raises(HTTPException) as exc:
        require_capability("manage_links", regular)
    assert exc.value.status_code == 403
    with pytest.raises(HTTPException) as exc:
        require_capability("manage_system", disabled)
    assert exc.value.status_code == 403


def test_allowlist_admin_roles(client: TestClient, login_as, db_session: Session) -> None:
    regular = login_as("regular_member")
    denied = client.post(
        "/api/admin/users",
        json={"email": "new@example.org", "role": "team_member"},
        headers=regular.csrf_headers,
    )
    assert denied.status_code == 403
    assert (
        db_session.scalar(select(User).where(User.email == "new@example.org"))
        is None
    )

    leader = login_as("leader")
    created = client.post(
        "/api/admin/users",
        json={"email": "NEW@example.org", "role": "team_member"},
        headers=leader.csrf_headers,
    )
    assert created.status_code == 201
    body = created.json()
    assert body["email"] == "new@example.org"
    assert body["role"] == "team_member"
    assert body["status"] == "active"
    assert body["approved_by_id"] == str(leader.user.id)
    assert body["approved_at"] is not None
    assert "google_sub" not in body
    assert "password" not in body
    user = db_session.scalar(select(User).where(User.email == "new@example.org"))
    assert user is not None
    assert user.google_sub is None
    assert user.approved_at is not None


@pytest.mark.parametrize("role", ["regular_member", "team_member"])
def test_non_allowlist_roles_cannot_use_admin_endpoints(
    client: TestClient,
    login_as,
    db_session: Session,
    role: str,
) -> None:
    target = User(email="target@example.org", role="regular_member", status="active")
    db_session.add(target)
    db_session.flush()
    session = login_as(role)

    assert client.get("/api/admin/users").status_code == 403
    assert (
        client.post(
            "/api/admin/users",
            json={"email": "new@example.org", "role": "regular_member"},
            headers=session.csrf_headers,
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/admin/users/{target.id}",
            json={"role": "leader"},
            headers=session.csrf_headers,
        ).status_code
        == 403
    )
    db_session.refresh(target)
    assert target.role == "regular_member"


@pytest.mark.parametrize("role", ["leader", "team_member", "regular_member"])
def test_leader_can_create_non_maintainer_roles(client: TestClient, login_as, role: str) -> None:
    _ = login_as("leader")
    session = client.get("/api/auth/me").json()
    response = client.post(
        "/api/admin/users",
        json={"email": f"{role}-new@example.org", "role": role},
        headers={"X-CSRF-Token": session["csrf_token"]},
    )
    assert response.status_code == 201
    assert response.json()["role"] == role


def test_leader_cannot_create_or_promote_maintainer(
    client: TestClient,
    login_as,
    db_session: Session,
) -> None:
    _leader_session = login_as("leader")
    csrf = client.get("/api/auth/me").json()["csrf_token"]

    denied = client.post(
        "/api/admin/users",
        json={"email": "new-maintainer@example.org", "role": "maintainer"},
        headers={"X-CSRF-Token": csrf},
    )
    assert denied.status_code == 403
    assert (
        db_session.scalar(
            select(User).where(User.email == "new-maintainer@example.org")
        )
        is None
    )

    maintainer = User(
        email="existing-maintainer@example.org",
        role="maintainer",
        status="active",
        approved_at=utcnow(),
    )
    db_session.add(maintainer)
    db_session.flush()

    # Leader cannot modify or disable a maintainer account.
    for payload in ({"role": "team_member"}, {"status": "disabled"}):
        resp = client.patch(
            f"/api/admin/users/{maintainer.id}",
            json=payload,
            headers={"X-CSRF-Token": csrf},
        )
        assert resp.status_code == 403
    db_session.refresh(maintainer)
    assert maintainer.role == "maintainer"
    assert maintainer.status == "active"

    regular = User(
        email="existing-regular@example.org",
        role="regular_member",
        status="active",
        approved_at=utcnow(),
    )
    db_session.add(regular)
    db_session.flush()
    promote = client.patch(
        f"/api/admin/users/{regular.id}",
        json={"role": "maintainer"},
        headers={"X-CSRF-Token": csrf},
    )
    assert promote.status_code == 403
    db_session.refresh(regular)
    assert regular.role == "regular_member"


def test_leader_can_update_non_maintainer_roles_and_status(
    client: TestClient,
    login_as,
    db_session: Session,
) -> None:
    _ = login_as("leader")
    csrf = client.get("/api/auth/me").json()["csrf_token"]
    regular = User(
        email="promote@example.org",
        role="regular_member",
        status="active",
        approved_at=utcnow(),
    )
    db_session.add(regular)
    db_session.flush()

    promote = client.patch(
        f"/api/admin/users/{regular.id}",
        json={"role": "leader"},
        headers={"X-CSRF-Token": csrf},
    )
    assert promote.status_code == 200
    assert promote.json()["role"] == "leader"

    disable = client.patch(
        f"/api/admin/users/{regular.id}",
        json={"status": "disabled"},
        headers={"X-CSRF-Token": csrf},
    )
    assert disable.status_code == 200
    assert disable.json()["status"] == "disabled"


def test_maintainer_can_create_and_manage_any_role(
    client: TestClient,
    login_as,
) -> None:
    _ = login_as("maintainer")
    csrf = client.get("/api/auth/me").json()["csrf_token"]
    created = client.post(
        "/api/admin/users",
        json={
            "email": "second-maintainer@example.org",
            "role": "maintainer",
            "display_name": "Second Maintainer",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert created.status_code == 201
    body = created.json()
    assert body["role"] == "maintainer"
    assert body["display_name"] == "Second Maintainer"

    patched = client.patch(
        f"/api/admin/users/{body['id']}",
        json={"role": "leader", "status": "disabled"},
        headers={"X-CSRF-Token": csrf},
    )
    assert patched.status_code == 200
    assert patched.json()["role"] == "leader"
    assert patched.json()["status"] == "disabled"


def test_cannot_remove_last_active_maintainer(
    client: TestClient,
    login_as,
) -> None:
    session = login_as("maintainer", email="only-maintainer@example.org")
    own_id = str(session.user.id)

    demote = client.patch(
        f"/api/admin/users/{own_id}",
        json={"role": "leader"},
        headers=session.csrf_headers,
    )
    assert demote.status_code == 409

    disable = client.patch(
        f"/api/admin/users/{own_id}",
        json={"status": "disabled"},
        headers=session.csrf_headers,
    )
    assert disable.status_code == 409

    second = client.post(
        "/api/admin/users",
        json={"email": "second@example.org", "role": "maintainer"},
        headers=session.csrf_headers,
    )
    assert second.status_code == 201

    demote_now = client.patch(
        f"/api/admin/users/{own_id}",
        json={"role": "leader"},
        headers=session.csrf_headers,
    )
    assert demote_now.status_code == 200
    assert demote_now.json()["role"] == "leader"


def test_get_users_permissions_filtering_and_safe_fields(
    client: TestClient,
    login_as,
    db_session: Session,
) -> None:
    active = User(
        email="active@example.org",
        display_name="Active",
        google_sub="secret-sub-id",
        role="team_member",
        status="active",
        approved_at=utcnow(),
    )
    disabled = User(
        email="disabled@example.org",
        display_name="Disabled",
        role="regular_member",
        status="disabled",
        approved_at=utcnow(),
    )
    db_session.add_all([active, disabled])
    db_session.flush()

    session = login_as("leader")
    default = client.get("/api/admin/users")
    assert default.status_code == 200
    users = default.json()
    assert isinstance(users, list)
    emails = {u["email"] for u in users}
    assert "active@example.org" in emails
    assert "disabled@example.org" not in emails
    for item in users:
        assert "google_sub" not in item
        assert "password" not in item
        assert set(item).issuperset(
            {
                "id",
                "email",
                "display_name",
                "role",
                "status",
                "approved_by_id",
                "approved_at",
                "last_login_at",
                "created_at",
                "updated_at",
            }
        )

    all_users = client.get("/api/admin/users", params={"include_disabled": "true"})
    assert all_users.status_code == 200
    assert {u["email"] for u in all_users.json()} >= {
        "active@example.org",
        "disabled@example.org",
    }
    _ = session


def test_admin_patch_validation_duplicates_and_not_found(
    client: TestClient,
    login_as,
    db_session: Session,
) -> None:
    session = login_as("maintainer")
    created = client.post(
        "/api/admin/users",
        json={"email": "dup@example.org", "role": "regular_member"},
        headers=session.csrf_headers,
    )
    assert created.status_code == 201
    duplicate = client.post(
        "/api/admin/users",
        json={"email": "DUP@example.org", "role": "leader"},
        headers=session.csrf_headers,
    )
    assert duplicate.status_code == 409
    count = db_session.scalar(
        select(func.count()).select_from(User).where(
            func.lower(User.email) == "dup@example.org"
        )
    )
    assert count == 1

    bad_email = client.post(
        "/api/admin/users",
        json={"email": "not-an-email", "role": "regular_member"},
        headers=session.csrf_headers,
    )
    assert bad_email.status_code == 422

    bad_role = client.post(
        "/api/admin/users",
        json={"email": "ok@example.org", "role": "superuser"},
        headers=session.csrf_headers,
    )
    assert bad_role.status_code == 422

    extra_field = client.post(
        "/api/admin/users",
        json={
            "email": "password@example.org",
            "role": "regular_member",
            "password": "plaintext-not-allowed",
        },
        headers=session.csrf_headers,
    )
    assert extra_field.status_code == 422

    missing = client.patch(
        f"/api/admin/users/{uuid.uuid4()}",
        json={"role": "leader"},
        headers=session.csrf_headers,
    )
    assert missing.status_code == 404

    empty = client.patch(
        f"/api/admin/users/{created.json()['id']}",
        json={},
        headers=session.csrf_headers,
    )
    assert empty.status_code == 422

    bad_patch_role = client.patch(
        f"/api/admin/users/{created.json()['id']}",
        json={"role": "superuser"},
        headers=session.csrf_headers,
    )
    assert bad_patch_role.status_code == 422


def test_admin_patch_requires_csrf(client: TestClient, login_as, db_session: Session) -> None:
    session = login_as("leader")
    target = User(
        email="target@example.org",
        role="regular_member",
        status="active",
        approved_at=utcnow(),
    )
    db_session.add(target)
    db_session.flush()
    payload = {"role": "team_member"}

    missing = client.patch(f"/api/admin/users/{target.id}", json=payload)
    assert missing.status_code == 403
    evil = client.patch(
        f"/api/admin/users/{target.id}",
        json=payload,
        headers={"X-CSRF-Token": "evil"},
    )
    assert evil.status_code == 403
    db_session.refresh(target)
    assert target.role == "regular_member"

    ok = client.patch(
        f"/api/admin/users/{target.id}",
        json=payload,
        headers=session.csrf_headers,
    )
    assert ok.status_code == 200


def test_disabled_session_is_denied_on_admin_routes(
    client: TestClient,
    login_as,
    db_session: Session,
) -> None:
    session = login_as("maintainer")
    session.user.status = "disabled"
    db_session.flush()
    assert client.get("/api/admin/users").status_code == 403
    assert (
        client.post(
            "/api/admin/users",
            json={"email": "blocked@example.org", "role": "regular_member"},
            headers=session.csrf_headers,
        ).status_code
        == 403
    )


def test_unauthenticated_routes_return_401(client: TestClient) -> None:
    target_id = uuid.uuid4()
    cases = [
        ("GET", "/api/auth/me", {}),
        ("POST", "/auth/logout", {}),
        ("GET", "/api/admin/users", {}),
        (
            "POST",
            "/api/admin/users",
            {"json": {"email": "new@example.org", "role": "regular_member"}},
        ),
        (
            "PATCH",
            f"/api/admin/users/{target_id}",
            {"json": {"role": "leader"}},
        ),
    ]
    for method, path, kwargs in cases:
        response = client.request(method, path, **kwargs)
        assert response.status_code == 401, (method, path, response.text)


def test_no_self_registration_endpoint(client: TestClient) -> None:
    assert client.post("/api/auth/register", json={}).status_code == 404
    assert client.post("/auth/register", json={}).status_code == 404
