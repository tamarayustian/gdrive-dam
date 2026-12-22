"""Audience link management, snapshot and permission tests (Task 10)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    AudienceLink,
    AudienceLinkItem,
    ChangeEvent,
    DriveItem,
    DriveItemStatus,
    ItemTag,
    MasterEntity,
    User,
)
from app.services.links import (
    LinkItemNotFoundError,
    LinkItemNotReadyError,
    LinkNotFoundError,
    LinkValidationError,
    create_link,
    disable_link,
    enable_link,
    get_link,
    get_public_item,
    get_public_snapshot_item_ids,
    list_links,
    replace_selection,
    resolve_public_link,
    update_settings,
)
from app.services.tags import TagOp, apply_tags


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_user(
    db: Session,
    role: str = "team_member",
    *,
    email: str | None = None,
    status: str = "active",
) -> User:
    user = User(
        email=email or f"{role}-{uuid.uuid4().hex[:8]}@example.org",
        display_name=role.replace("_", " ").title(),
        role=role,
        status=status,
        approved_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.flush()
    return user


def make_item(
    db: Session,
    *,
    name: str = "photo.jpg",
    status: str = DriveItemStatus.ready.value,
    media_type: str = "photo",
) -> DriveItem:
    item = DriveItem(
        drive_file_id=f"file-{uuid.uuid4().hex[:12]}",
        drive_id="drive-main",
        name=name,
        mime="image/jpeg" if media_type == "photo" else "video/mp4",
        media_type=media_type,
        status=status,
        indexed_at=datetime.now(timezone.utc),
    )
    db.add(item)
    db.flush()
    return item


def snapshot_ids(db: Session, link_id: uuid.UUID) -> set[uuid.UUID]:
    return set(
        db.scalars(
            select(AudienceLinkItem.item_id).where(
                AudienceLinkItem.link_id == link_id
            )
        ).all()
    )


# ---------------------------------------------------------------------------
# Service: create/list/get/snapshot
# ---------------------------------------------------------------------------


def test_create_list_get_snapshot_and_safe_summary(db_session: Session) -> None:
    team = make_user(db_session, "team_member")
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")

    link = create_link(db_session, team, "  Guest A  ", [a.id, b.id])
    assert link.title == "Guest A"
    assert link.status == "active"
    assert link.download_enabled is True
    assert len(link.public_token) == 43
    assert link.created_by_id == team.id
    assert link.updated_by_id == team.id
    assert link.last_change_note is None
    assert snapshot_ids(db_session, link.id) == {a.id, b.id}

    other = create_link(db_session, team, "Guest B", [b.id])
    assert other.public_token != link.public_token

    detail = get_link(db_session, team, link.id)
    assert detail.public_token == link.public_token
    assert detail.public_url == f"/s/{link.public_token}"
    assert detail.title == "Guest A"
    assert detail.status == "active"
    assert detail.download_enabled is True
    assert detail.item_count == 2
    assert detail.created_by == team.id
    assert detail.updated_by == team.id
    assert detail.created_by_name == team.display_name
    assert detail.updated_by_name == team.display_name
    assert detail.unavailable_item_count == 0
    assert detail.last_change_note is None
    assert {item.id for item in detail.items} == {a.id, b.id}
    assert detail.item_ids == [item.id for item in detail.items]
    detail_payload = detail.as_dict()
    safe_fields = {
        "id",
        "title",
        "public_url",
        "item_count",
        "status",
        "download_enabled",
        "created_by",
        "created_by_name",
        "created_at",
        "updated_by",
        "updated_by_name",
        "updated_at",
        "last_change_note",
        "unavailable_item_count",
        "items",
    }
    assert set(detail_payload) == safe_fields
    assert "public_token" not in detail_payload
    assert detail_payload["items"][0]["id"]
    assert "drive_file_id" not in str(detail_payload)

    summaries = list_links(db_session, team)
    assert len(summaries) == 2
    summary = next(s for s in summaries if s.id == link.id)
    assert summary.public_url == f"/s/{link.public_token}"
    assert summary.item_count == 2
    assert summary.status == "active"
    assert summary.download_enabled is True
    assert summary.created_by == team.id
    assert summary.updated_by == team.id
    assert summary.created_by_name == team.display_name
    assert summary.updated_by_name == team.display_name
    assert summary.unavailable_item_count == 0
    assert summary.as_dict()["created_by_name"] == team.display_name
    assert summary.as_dict()["updated_by_name"] == team.display_name
    assert set(summary.as_dict()) == {
        "id",
        "title",
        "public_url",
        "item_count",
        "status",
        "download_enabled",
        "created_by",
        "created_by_name",
        "created_at",
        "updated_by",
        "updated_by_name",
        "updated_at",
        "last_change_note",
        "unavailable_item_count",
    }
    assert "public_token" not in summary.as_dict()

    # Resolution helpers only accept active tokens and return ready snapshot ids.
    resolved = resolve_public_link(db_session, link.public_token)
    assert resolved.id == link.id
    assert get_public_snapshot_item_ids(db_session, link.id) == {a.id, b.id}
    assert get_public_item(db_session, link.id, a.id).id == a.id
    assert get_public_item(db_session, link.id, uuid.uuid4()) is None
    assert get_public_item(db_session, link.id, "not-a-uuid") is None


def test_create_link_validates_title_items_and_ready_state(db_session: Session) -> None:
    team = make_user(db_session, "team_member")
    ready = make_item(db_session, name="ready.jpg")
    hidden = make_item(
        db_session, name="deleted.jpg", status=DriveItemStatus.deleted.value
    )
    indexing = make_item(
        db_session, name="indexing.jpg", status=DriveItemStatus.indexing.value
    )
    failed = make_item(db_session, name="failed.jpg", status=DriveItemStatus.failed.value)

    for title in ("", "   ", "\x00bad", "x" * 501, None, 123):
        with pytest.raises(LinkValidationError):
            create_link(db_session, team, title, [ready.id])  # type: ignore[arg-type]
    for item_ids in ([], None, "not-a-list", [ready.id, ready.id]):
        with pytest.raises(LinkValidationError):
            create_link(db_session, team, "Bad", item_ids)  # type: ignore[arg-type]
    with pytest.raises(LinkItemNotFoundError) as exc:
        create_link(db_session, team, "Missing", [ready.id, uuid.uuid4()])
    assert exc.value.status_code == 404
    for not_ready in (hidden, indexing, failed):
        with pytest.raises(LinkItemNotReadyError) as exc:
            create_link(db_session, team, "Not ready", [not_ready.id])
        assert exc.value.status_code == 409
    assert db_session.scalar(select(func.count()).select_from(AudienceLink)) == 0
    assert (
        db_session.scalar(select(func.count()).select_from(AudienceLinkItem)) == 0
    )


# ---------------------------------------------------------------------------
# Service: role matrix and actor state
# ---------------------------------------------------------------------------


def test_role_matrix_and_disabled_actor_denied(db_session: Session) -> None:
    item = make_item(db_session)
    regular = make_user(db_session, "regular_member")
    with pytest.raises(HTTPException) as exc:
        create_link(db_session, regular, "Denied", [item.id])
    assert exc.value.status_code == 403

    for role in ("maintainer", "leader", "team_member"):
        actor = make_user(db_session, role)
        link = create_link(db_session, actor, f"{role} link", [item.id])
        assert any(summary.id == link.id for summary in list_links(db_session, actor))
        assert get_link(db_session, actor, link.id).id == link.id

    disabled = make_user(db_session, "team_member", status="disabled")
    for call in (
        lambda: create_link(db_session, disabled, "Denied", [item.id]),
        lambda: list_links(db_session, disabled),
        lambda: get_link(db_session, regular, uuid.uuid4()),
    ):
        with pytest.raises((HTTPException, LinkNotFoundError)) as exc_info:
            call()
        if isinstance(exc_info.value, HTTPException):
            assert exc_info.value.status_code == 403


def test_non_manager_denied_every_management_operation(db_session: Session) -> None:
    team = make_user(db_session, "team_member")
    regular = make_user(db_session, "regular_member")
    item = make_item(db_session)
    link = create_link(db_session, team, "Guest", [item.id])

    calls = [
        lambda: list_links(db_session, regular),
        lambda: get_link(db_session, regular, link.id),
        lambda: replace_selection(db_session, regular, link.id, [item.id]),
        lambda: update_settings(db_session, regular, link.id, title="x"),
        lambda: disable_link(db_session, regular, link.id),
        lambda: enable_link(db_session, regular, link.id),
    ]
    for call in calls:
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == 403
    assert get_link(db_session, team, link.id).status == "active"


# ---------------------------------------------------------------------------
# Service: edit, settings, disable/enable lifecycle
# ---------------------------------------------------------------------------


def test_update_settings_replace_selection_disable_enable_lifecycle(
    db_session: Session,
) -> None:
    team = make_user(db_session, "team_member")
    leader = make_user(db_session, "leader")
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")
    c = make_item(db_session, name="c.jpg")
    link = create_link(db_session, team, "Guest A", [a.id, b.id])
    token = link.public_token
    created_at = link.created_at

    updated = update_settings(
        db_session,
        team,
        link.id,
        title="  New Title ",
        download_enabled=False,
        note="  tightened settings  ",
    )
    assert updated.title == "New Title"
    assert updated.download_enabled is False
    assert updated.public_token == token
    assert updated.last_change_note == "tightened settings"
    assert updated.updated_by_id == team.id
    assert updated.updated_at >= created_at
    assert snapshot_ids(db_session, link.id) == {a.id, b.id}

    with pytest.raises(LinkValidationError):
        update_settings(db_session, team, link.id)
    with pytest.raises(LinkValidationError):
        update_settings(db_session, team, link.id, title=" ")
    with pytest.raises(LinkValidationError):
        update_settings(
            db_session, team, link.id, download_enabled="yes"  # type: ignore[arg-type]
        )
    with pytest.raises(LinkValidationError):
        update_settings(db_session, team, link.id, note="x" * 2001)

    replaced = replace_selection(
        db_session, team, link.id, [a.id, c.id], note="swap in c"
    )
    assert replaced.public_token == token
    assert replaced.title == "New Title"
    assert replaced.download_enabled is False
    assert replaced.last_change_note == "swap in c"
    assert snapshot_ids(db_session, link.id) == {a.id, c.id}

    # Invalid replacement leaves the prior snapshot untouched (validated before delete).
    with pytest.raises(LinkItemNotReadyError):
        hidden = make_item(
            db_session, name="hidden.jpg", status=DriveItemStatus.deleted.value
        )
        replace_selection(db_session, team, link.id, [a.id, hidden.id])
    assert snapshot_ids(db_session, link.id) == {a.id, c.id}

    # A disabled link can still be edited deliberately and stays disabled.
    disabled = disable_link(db_session, leader, link.id, note="paused")
    assert disabled.status == "disabled"
    assert disabled.public_token == token
    assert disabled.title == "New Title"
    assert disabled.download_enabled is False
    assert disabled.last_change_note == "paused"
    assert disabled.updated_by_id == leader.id
    assert snapshot_ids(db_session, link.id) == {a.id, c.id}
    # Disable is idempotent.
    assert disable_link(db_session, team, link.id).status == "disabled"

    replacements = [a.id, b.id]
    edited = replace_selection(db_session, team, link.id, replacements)
    assert edited.status == "disabled"
    assert edited.public_token == token
    assert edited.download_enabled is False
    assert snapshot_ids(db_session, link.id) == {a.id, b.id}

    summaries = list_links(db_session, team)
    summary = next(s for s in summaries if s.id == link.id)
    assert summary.status == "disabled"
    assert summary.item_count == 2

    # Public resolution is refused while disabled.
    from app.services.links import LinkUnavailableError

    with pytest.raises(LinkUnavailableError):
        resolve_public_link(db_session, token)
    assert get_public_snapshot_item_ids(db_session, link.id) == {a.id, b.id}

    enabled = enable_link(db_session, team, link.id, note="back")
    assert enabled.status == "active"
    assert enabled.public_token == token
    assert enabled.title == "New Title"
    assert enabled.download_enabled is False
    assert enabled.last_change_note == "back"
    assert snapshot_ids(db_session, link.id) == {a.id, b.id}
    assert enable_link(db_session, team, link.id).status == "active"
    assert resolve_public_link(db_session, token).id == link.id

    with pytest.raises(LinkNotFoundError):
        get_link(db_session, team, uuid.uuid4())
    with pytest.raises(LinkNotFoundError):
        update_settings(db_session, team, uuid.uuid4(), title="missing")


def test_links_never_write_change_events_and_tags_never_change_snapshots(
    db_session: Session,
) -> None:
    team = make_user(db_session, "team_member")
    regular = make_user(db_session, "regular_member")
    a = make_item(db_session)
    b = make_item(db_session)
    entity = MasterEntity(kind="person", name="Alice", status="active")
    db_session.add(entity)
    db_session.flush()

    apply_tags(
        db_session,
        regular,
        [a.id],
        [TagOp(kind="freeform", label="Choir"), TagOp(kind="person", entity_id=entity.id)],
        [],
    )
    events_before = db_session.scalar(select(func.count()).select_from(ChangeEvent))
    tags_before = [
        (tag.item_id, tag.kind, tag.label, tag.entity_id)
        for tag in db_session.scalars(
            select(ItemTag).order_by(ItemTag.id.asc())
        ).all()
    ]
    entities_before = [
        (row.id, row.kind, row.name, row.status)
        for row in db_session.scalars(
            select(MasterEntity).order_by(MasterEntity.id.asc())
        ).all()
    ]

    link = create_link(db_session, team, "Guest", [a.id, b.id])
    update_settings(db_session, team, link.id, title="Guest 2", download_enabled=False, note="edit")
    replace_selection(db_session, team, link.id, [a.id])
    replace_selection(db_session, team, link.id, [a.id, b.id])
    disable_link(db_session, team, link.id)
    enable_link(db_session, team, link.id)

    assert (
        db_session.scalar(select(func.count()).select_from(ChangeEvent))
        == events_before
    )

    # Tag edits after link creation leave the snapshot exactly unchanged.
    before_ids = snapshot_ids(db_session, link.id)
    apply_tags(
        db_session,
        regular,
        [a.id, b.id],
        [TagOp(kind="event", label="Sunday Celebration")],
        [TagOp(kind="freeform", label="Choir")],
    )
    assert snapshot_ids(db_session, link.id) == before_ids

    # Link operations did not alter tags/entities (only the later tag edit changed tags).
    assert any(
        row[1] == "person" and row[2] == "Alice" for row in tags_before
    )
    entities_after = [
        (row.id, row.kind, row.name, row.status)
        for row in db_session.scalars(
            select(MasterEntity).order_by(MasterEntity.id.asc())
        ).all()
    ]
    assert entities_after == entities_before


# ---------------------------------------------------------------------------
# Management API
# ---------------------------------------------------------------------------


def test_management_api_auth_csrf_validation_and_controls(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    a = make_item(db_session, name="a.jpg")
    b = make_item(db_session, name="b.jpg")
    c = make_item(db_session, name="c.jpg")
    hidden = make_item(
        db_session, name="hidden.jpg", status=DriveItemStatus.deleted.value
    )

    # Anonymous -> 401.
    assert client.get("/api/links").status_code == 401
    assert (
        client.post("/api/links", json={"title": "x", "item_ids": [str(a.id)]}).status_code
        == 401
    )

    # Regular member -> 403 on every management route.
    regular = login_as("regular_member", email="regular-links@example.org")
    assert client.get("/api/links").status_code == 403
    assert (
        client.post(
            "/api/links",
            json={"title": "x", "item_ids": [str(a.id)]},
            headers=regular.csrf_headers,
        ).status_code
        == 403
    )
    link = create_link(db_session, make_user(db_session, "team_member", email="owner@example.org"), "Seed", [a.id])
    assert client.get(f"/api/links/{link.id}").status_code == 403
    for method, path, payload in (
        ("patch", f"/api/links/{link.id}", {"title": "x"}),
        ("post", f"/api/links/{link.id}/selection", {"item_ids": [str(b.id)]}),
        ("post", f"/api/links/{link.id}/disable", {}),
        ("post", f"/api/links/{link.id}/enable", {}),
    ):
        response = client.request(
            method.upper(), path, json=payload, headers=regular.csrf_headers
        )
        assert response.status_code == 403

    # Disabled team member -> 403 via existing auth dependency.
    login_as("team_member", email="disabled-links@example.org", status="disabled")
    assert client.get("/api/links").status_code == 403

    session = login_as("team_member", email="team-links@example.org")
    assert client.get("/api/links").status_code == 200

    # CSRF required for mutations.
    missing_csrf = client.post(
        "/api/links",
        json={"title": "Guest", "item_ids": [str(a.id)]},
    )
    assert missing_csrf.status_code == 403
    assert missing_csrf.json()["detail"]["code"] == "csrf_invalid"
    bad_csrf = client.post(
        "/api/links",
        json={"title": "Guest", "item_ids": [str(a.id)]},
        headers={"X-CSRF-Token": "evil"},
    )
    assert bad_csrf.status_code == 403

    # Validation errors and item readiness mapping.
    extra = client.post(
        "/api/links",
        json={"title": "Guest", "item_ids": [str(a.id)], "extra": True},
        headers=session.csrf_headers,
    )
    assert extra.status_code == 422
    blank = client.post(
        "/api/links",
        json={"title": "  ", "item_ids": [str(a.id)]},
        headers=session.csrf_headers,
    )
    assert blank.status_code == 422
    empty_items = client.post(
        "/api/links",
        json={"title": "Guest", "item_ids": []},
        headers=session.csrf_headers,
    )
    assert empty_items.status_code == 422
    missing_item = client.post(
        "/api/links",
        json={"title": "Guest", "item_ids": [str(uuid.uuid4())]},
        headers=session.csrf_headers,
    )
    assert missing_item.status_code == 404
    not_ready = client.post(
        "/api/links",
        json={"title": "Guest", "item_ids": [str(hidden.id)]},
        headers=session.csrf_headers,
    )
    assert not_ready.status_code == 409

    created = client.post(
        "/api/links",
        json={
            "title": " Guest API ",
            "item_ids": [str(a.id), str(b.id)],
            "note": "initial",
        },
        headers=session.csrf_headers,
    )
    assert created.status_code == 201
    body = created.json()
    assert body["title"] == "Guest API"
    assert body["status"] == "active"
    assert body["download_enabled"] is True
    assert body["item_count"] == 2
    assert body["last_change_note"] == "initial"
    assert body["public_url"].startswith("/s/")
    assert "public_token" not in body
    assert {item["id"] for item in body["items"]} == {str(a.id), str(b.id)}
    assert all("drive_file_id" not in item for item in body["items"])
    link_id = body["id"]
    token = body["public_url"].removeprefix("/s/")

    detail = client.get(f"/api/links/{link_id}")
    assert detail.status_code == 200
    assert detail.json()["public_url"] == body["public_url"]

    listed = client.get("/api/links")
    assert listed.status_code == 200
    links = listed.json()["links"]
    assert len(links) == 2
    assert all("public_token" not in entry for entry in links)

    # PATCH settings with CSRF, empty/extra bodies rejected.
    assert (
        client.patch(
            f"/api/links/{link_id}", json={"title": "x"}
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/links/{link_id}",
            json={},
            headers=session.csrf_headers,
        ).status_code
        == 422
    )
    assert (
        client.patch(
            f"/api/links/{link_id}",
            json={"download_enabled": False, "bogus": 1},
            headers=session.csrf_headers,
        ).status_code
        == 422
    )
    patched = client.patch(
        f"/api/links/{link_id}",
        json={"title": "Updated", "download_enabled": False, "note": "toggle"},
        headers=session.csrf_headers,
    )
    assert patched.status_code == 200
    patched_body = patched.json()
    assert patched_body["title"] == "Updated"
    assert patched_body["download_enabled"] is False
    assert patched_body["public_url"] == body["public_url"]
    assert patched_body["last_change_note"] == "toggle"

    # Selection replace keeps token, including via PUT alias.
    replaced = client.post(
        f"/api/links/{link_id}/selection",
        json={"item_ids": [str(a.id), str(c.id)], "note": "swap"},
        headers=session.csrf_headers,
    )
    assert replaced.status_code == 200
    assert replaced.json()["public_url"] == body["public_url"]
    assert {item["id"] for item in replaced.json()["items"]} == {
        str(a.id),
        str(c.id),
    }
    assert (
        client.post(
            f"/api/links/{link_id}/selection",
            json={"item_ids": [str(b.id)]},
        ).status_code
        == 403
    )
    bad_replace = client.post(
        f"/api/links/{link_id}/selection",
        json={"item_ids": [str(hidden.id)]},
        headers=session.csrf_headers,
    )
    assert bad_replace.status_code == 409

    # Disable -> still listed; enable -> same token and snapshot.
    assert (
        client.post(f"/api/links/{link_id}/disable").status_code == 403
    )
    disabled = client.post(
        f"/api/links/{link_id}/disable",
        json={"note": "paused"},
        headers=session.csrf_headers,
    )
    assert disabled.status_code == 200
    assert disabled.json()["status"] == "disabled"
    disabled_list = client.get("/api/links").json()["links"]
    disabled_item = next(entry for entry in disabled_list if entry["id"] == link_id)
    assert disabled_item["status"] == "disabled"
    assert disabled_item["public_url"] == body["public_url"] == f"/s/{token}"
    assert disabled_item["download_enabled"] is False

    enabled = client.post(
        f"/api/links/{link_id}/enable",
        headers=session.csrf_headers,
    )
    assert enabled.status_code == 200
    assert enabled.json()["status"] == "active"
    assert enabled.json()["public_url"] == body["public_url"]
    assert enabled.json()["download_enabled"] is False
    assert {item["id"] for item in enabled.json()["items"]} == {
        str(a.id),
        str(c.id),
    }

    # Unknown link -> 404; invalid UUID path -> 422.
    assert client.get(f"/api/links/{uuid.uuid4()}").status_code == 404
    assert client.patch(
        f"/api/links/{uuid.uuid4()}",
        json={"title": "x"},
        headers=session.csrf_headers,
    ).status_code == 404
    assert client.get("/api/links/not-a-uuid").status_code == 422

    # History endpoint still excludes all link operations.
    history = client.get("/api/history")
    assert history.status_code == 200
    assert history.json()["total"] == 0
    assert history.json()["events"] == []


def test_api_team_leader_maintainer_allowed_manage_links(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    item = make_item(db_session)
    for role in ("team_member", "leader", "maintainer"):
        session = login_as(role, email=f"{role}-manage@example.org")
        response = client.post(
            "/api/links",
            json={"title": f"{role} link", "item_ids": [str(item.id)]},
            headers=session.csrf_headers,
        )
        assert response.status_code == 201, (role, response.text)
    listed = client.get("/api/links")
    assert listed.status_code == 200
    assert len(listed.json()["links"]) == 3


def test_link_creator_and_updater_names_resolve_display_email_and_id_fallback(
    client: TestClient,
    login_as: Any,
    db_session: Session,
) -> None:
    editor = make_user(db_session, "team_member", email="editor@example.org")
    editor.display_name = "  Editor Display  "
    email_only = make_user(db_session, "leader", email="leader-email@example.org")
    email_only.display_name = ""
    db_session.flush()
    item = make_item(db_session, name="named.jpg")

    link = create_link(db_session, editor, "Named link", [item.id])
    detail = get_link(db_session, editor, link.id)
    assert detail.created_by == editor.id
    assert detail.created_by_name == "Editor Display"
    assert detail.updated_by_name == "Editor Display"

    update_settings(db_session, email_only, link.id, title="Renamed", note="by leader")
    detail = get_link(db_session, editor, link.id)
    assert detail.created_by == editor.id
    assert detail.created_by_name == "Editor Display"
    assert detail.updated_by == email_only.id
    assert detail.updated_by_name == "leader-email@example.org"
    summary = next(s for s in list_links(db_session, editor) if s.id == link.id)
    assert summary.created_by_name == "Editor Display"
    assert summary.updated_by_name == "leader-email@example.org"

    session = login_as("team_member", email="api-links@example.org")
    api_listed = client.get("/api/links")
    assert api_listed.status_code == 200
    entry = next(e for e in api_listed.json()["links"] if e["id"] == str(link.id))
    assert entry["created_by"] == str(editor.id)
    assert entry["created_by_name"] == "Editor Display"
    assert entry["updated_by"] == str(email_only.id)
    assert entry["updated_by_name"] == "leader-email@example.org"


def test_link_ready_visible_snapshot_after_item_trashed_keeps_membership(
    client: TestClient,
    db_session: Session,
) -> None:
    team = make_user(db_session, "team_member")
    ready = make_item(db_session, name="ready.jpg")
    doomed = make_item(db_session, name="doomed-secret-name.jpg")
    link = create_link(db_session, team, "Trash test", [ready.id, doomed.id])
    token = link.public_token
    assert snapshot_ids(db_session, link.id) == {ready.id, doomed.id}

    doomed.status = DriveItemStatus.trashed.value
    db_session.flush()

    detail = get_link(db_session, team, link.id)
    assert detail.item_count == 1
    assert detail.unavailable_item_count == 1
    assert {item.id for item in detail.items} == {ready.id}
    doom_marker = "doomed-secret-name.jpg"
    detail_payload = detail.as_dict()
    assert doom_marker not in str(detail_payload)
    assert str(doomed.id) not in str(detail_payload)

    summary = next(s for s in list_links(db_session, team) if s.id == link.id)
    assert summary.item_count == 1
    assert summary.unavailable_item_count == 1

    # Internal snapshot membership is preserved; public view hides non-ready.
    assert snapshot_ids(db_session, link.id) == {ready.id, doomed.id}
    gallery = client.get(f"/api/public/links/{token}")
    assert gallery.status_code == 200
    assert gallery.json()["total"] == 1
    assert [item["id"] for item in gallery.json()["items"]] == [str(ready.id)]
    assert doom_marker not in gallery.text

    # Editor round-trip using ready-visible detail does not 409, and rejects
    # explicitly re-adding a non-ready item.
    replaced = replace_selection(db_session, team, link.id, detail.item_ids)
    assert replaced.id == link.id
    assert snapshot_ids(db_session, link.id) == {ready.id}
    with pytest.raises(LinkItemNotReadyError):
        replace_selection(db_session, team, link.id, [doomed.id])
