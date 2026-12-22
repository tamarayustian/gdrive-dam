"""Application settings loaded from environment / .env."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Secrets intentionally default to empty strings and must be supplied through
    the environment (or an untracked `.env` file) outside local tests.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    database_url: str = (
        "postgresql+psycopg://postgres:postgres@localhost:55432/google_drive_dam"
    )
    derived_root: Path = Path("derived")

    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = "http://localhost:8000/auth/google/callback"
    drive_ids: Annotated[list[str], NoDecode] = Field(default_factory=list)
    google_service_account_file: Path | None = None
    google_drive_access_token: str = ""
    drive_poll_seconds: int = 300
    drive_sync_enabled: bool = True

    burst_shared_token: str = ""
    session_secret: str = ""

    # Local-only model configuration/version identifiers.
    model_embedding_id: str = "local/clip-image-text"
    model_embedding_version: str = "1"
    model_caption_id: str = "local/vlm-caption"
    model_caption_prompt_version: str = "1"
    model_face_id: str = "local/face-embedding"
    model_face_version: str = "1"
    model_device: str = "cpu"

    embedding_dim: int = 512
    face_embedding_dim: int = 512
    thumbnail_max_px: int = 480
    proxy_max_height: int = 720
    video_frame_count: int = Field(
        default=6,
        validation_alias=AliasChoices(
            "HMCC_VIDEO_FRAME_COUNT", "VIDEO_FRAME_COUNT", "video_frame_count"
        ),
    )

    # Worker/queue and derived artifact limits.
    job_stale_seconds: int = 1800
    job_retry_backoff_seconds: Annotated[
        tuple[int, ...], NoDecode
    ] = (60, 300, 1800)
    artifact_max_bytes: int = 100 * 1024 * 1024

    # Public audience-link search rate limit (per link token + client IP).
    public_search_rate_limit: int = 120
    public_search_rate_window_seconds: int = 60

    @field_validator("drive_ids", mode="before")
    @classmethod
    def _parse_drive_ids(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("drive_ids must be a list or comma-separated string")
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [part.strip() for part in raw.split(",") if part.strip()]
        return value

    @field_validator("job_retry_backoff_seconds", mode="before")
    @classmethod
    def _parse_retry_backoff(cls, value: object) -> object:
        if value is None:
            return ()
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return ()
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError(
                        "job_retry_backoff_seconds must be a list or comma-separated string"
                    )
                items = parsed
            else:
                items = [part.strip() for part in raw.split(",") if part.strip()]
            return tuple(int(item) for item in items)
        if isinstance(value, (list, tuple)):
            return tuple(int(item) for item in value)
        raise ValueError(
            "job_retry_backoff_seconds must be a list or comma-separated string"
        )

    @field_validator("job_stale_seconds", "artifact_max_bytes", "video_frame_count")
    @classmethod
    def _positive_worker_limits(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("worker limits must be positive")
        return value

    @field_validator("job_retry_backoff_seconds")
    @classmethod
    def _nonnegative_retry_backoff(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(item < 0 for item in value):
            raise ValueError("job_retry_backoff_seconds must be non-negative")
        return value

    @field_validator("public_search_rate_limit", "public_search_rate_window_seconds")
    @classmethod
    def _nonnegative_public_limits(cls, value: int) -> int:
        if value < 0:
            raise ValueError("public search rate limits must be non-negative")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
