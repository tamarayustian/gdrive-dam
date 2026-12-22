"""Serving the built React SPA from FastAPI without shadowing API routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def _write_dist(dist: Path) -> None:
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><body><div id=\"root\"></div></body></html>",
        encoding="utf-8",
    )
    assets = dist / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "app-abc123.js").write_text("console.log('app');", encoding="utf-8")
    (assets / "app-abc123.css").write_text("body{color:#000}", encoding="utf-8")


def test_spa_routes_are_404_when_dist_is_absent(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("app.main.static_dist_dir", lambda: tmp_path / "missing")
    for path in (
        "/",
        "/login",
        "/admin/users",
        "/people",
        "/entities",
        "/history",
        "/links",
        "/links/new",
        "/links/some-id",
        "/s/some-token",
        "/assets/app.js",
    ):
        response = client.get(path)
        assert response.status_code == 404, path
    body = client.get("/").json()
    assert body["detail"]["code"] == "frontend_not_built"


def test_spa_serves_index_and_hashed_assets_when_built(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    dist = tmp_path / "dist"
    _write_dist(dist)
    monkeypatch.setattr("app.main.static_dist_dir", lambda: dist)

    for path in (
        "/",
        "/login",
        "/admin/users",
        "/people",
        "/entities",
        "/history",
        "/links",
        "/links/new",
        "/links/some-id",
        "/s/some-token",
    ):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/html")
        assert "<div id=\"root\"></div>" in response.text

    script = client.get("/assets/app-abc123.js")
    assert script.status_code == 200
    assert "console.log('app')" in script.text
    assert "javascript" in script.headers["content-type"]
    assert "immutable" in script.headers["cache-control"]

    css = client.get("/assets/app-abc123.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]


def test_spa_assets_reject_path_traversal(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    dist = tmp_path / "dist"
    _write_dist(dist)
    (tmp_path / "secret.txt").write_text("top secret", encoding="utf-8")
    monkeypatch.setattr("app.main.static_dist_dir", lambda: dist)

    for path in (
        "/assets/../secret.txt",
        "/assets/%2e%2e/secret.txt",
        "/assets/..%2fsecret.txt",
        "/assets/missing.js",
    ):
        response = client.get(path)
        assert response.status_code == 404, path
        assert "top secret" not in response.text


def test_spa_does_not_shadow_api_auth_health_or_docs(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    dist = tmp_path / "dist"
    _write_dist(dist)
    monkeypatch.setattr("app.main.static_dist_dir", lambda: dist)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "database": "ok"}

    me = client.get("/api/auth/me")
    assert me.status_code == 401
    assert me.json()["detail"]["code"] == "unauthenticated"

    links = client.get("/api/links")
    assert links.status_code == 401
    assert links.json()["detail"]["code"] == "unauthenticated"

    register = client.post("/api/auth/register", json={})
    assert register.status_code == 404

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()

    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "paths" in openapi.json()
    assert "/api/search" in openapi.json()["paths"]

    login_redirect = client.get("/auth/google/login", follow_redirects=False)
    assert login_redirect.status_code in {302, 503}
    assert "<div id=\"root\"></div>" not in login_redirect.text
