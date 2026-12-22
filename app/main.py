"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.admin import router as admin_router
from app.api.auth import router as auth_router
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
app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(search_router)
app.include_router(tags_router)
app.include_router(entities_router)
app.include_router(history_router)
app.include_router(links_router)
app.include_router(public_router)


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
