"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.admin import router as admin_router
from app.api.auth import router as auth_router
from app.api.burst import router as burst_router
from app.api.entities import router as entities_router
from app.api.history import router as history_router
from app.api.links import router as links_router
from app.api.public import router as public_router
from app.api.search import router as search_router
from app.api.tags import router as tags_router
from app.config import get_settings
from app.db import get_session
from app.drive.loop import DriveSyncLoop, drive_sync_should_autostart


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    drive_loop = DriveSyncLoop(settings)
    app.state.drive_loop = drive_loop
    if drive_sync_should_autostart(settings):
        drive_loop.start()
    try:
        yield
    finally:
        drive_loop.stop()


app = FastAPI(title="Google Drive DAM", lifespan=lifespan)
_startup_settings = get_settings()
if _startup_settings.allowed_hosts:
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=_startup_settings.allowed_hosts
    )
app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(search_router)
app.include_router(tags_router)
app.include_router(entities_router)
app.include_router(history_router)
app.include_router(links_router)
app.include_router(public_router)
app.include_router(burst_router)


@app.get("/healthz")
def healthz(db: Session = Depends(get_session)) -> dict[str, str]:
    get_settings()
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail="database unavailable"
        ) from exc
    return {"status": "ok", "database": "ok"}


# ---------------------------------------------------------------------------
# Built React SPA (frontend build output: app/static/dist)
# ---------------------------------------------------------------------------

STATIC_DIST_DIR = Path(__file__).resolve().parent / "static" / "dist"


def static_dist_dir() -> Path:
    """Return the frontend build directory (overridable in tests)."""
    return STATIC_DIST_DIR


def _frontend_index_response() -> Response:
    index_path = static_dist_dir() / "index.html"
    if not index_path.is_file():
        return JSONResponse(
            status_code=404,
            content={
                "detail": {
                    "code": "frontend_not_built",
                    "message": (
                        "Frontend build not found. Run `npm run build` in frontend/."
                    ),
                }
            },
        )
    return FileResponse(
        index_path,
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/assets/{asset_path:path}", include_in_schema=False)
def frontend_asset(asset_path: str) -> Response:
    dist_dir = static_dist_dir()
    assets_root = (dist_dir / "assets").resolve()
    candidate = (assets_root / asset_path).resolve()
    try:
        candidate.relative_to(assets_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Not found") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(
        candidate,
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@app.get("/", include_in_schema=False)
def spa_root() -> Response:
    return _frontend_index_response()


@app.get("/login", include_in_schema=False)
def spa_login() -> Response:
    return _frontend_index_response()


@app.get("/admin/users", include_in_schema=False)
def spa_admin_users() -> Response:
    return _frontend_index_response()


@app.get("/people", include_in_schema=False)
def spa_people() -> Response:
    return _frontend_index_response()


@app.get("/entities", include_in_schema=False)
def spa_entities() -> Response:
    return _frontend_index_response()


@app.get("/history", include_in_schema=False)
def spa_history() -> Response:
    return _frontend_index_response()


@app.get("/links", include_in_schema=False)
def spa_links() -> Response:
    return _frontend_index_response()


@app.get("/links/new", include_in_schema=False)
def spa_link_new() -> Response:
    return _frontend_index_response()


@app.get("/links/{link_id}", include_in_schema=False)
def spa_link_detail(link_id: str) -> Response:
    _ = link_id
    return _frontend_index_response()


@app.get("/s/{token:path}", include_in_schema=False)
def spa_public_link(token: str) -> Response:
    _ = token
    return _frontend_index_response()
