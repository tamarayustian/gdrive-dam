"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.api.admin import router as admin_router
from app.api.auth import router as auth_router
from app.config import get_settings
from app.db import get_session

app = FastAPI(title="Google Drive DAM")
app.include_router(auth_router)
app.include_router(admin_router)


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
