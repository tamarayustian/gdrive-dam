"""Application settings loaded from environment / .env."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BURST_TOKEN_HEADER = "X-Burst-Token"
BURST_WORKER_HEADER = "X-Burst-Worker-Id"
DEFAULT_GOOGLE_REDIRECT_URI = "http://localhost:8000/auth/google/callback"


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
    google_redirect_uri: str = DEFAULT_GOOGLE_REDIRECT_URI
    drive_ids: Annotated[list[str], NoDecode] = Field(default_factory=list)
    drive_folder_ids: Annotated[list[str], NoDecode] = Field(default_factory=list)
    google_service_account_file: Path | None = None
    google_drive_access_token: str = ""
    drive_poll_seconds: int = 300
    drive_sync_enabled: bool = True

    burst_shared_token: str = ""
    burst_scratch_root: Path | None = None
    burst_poll_seconds: float = 5.0
    burst_request_timeout_seconds: float = 60.0
    burst_api_url: str = ""
    session_secret: str = ""

    # Automatic candidate face clustering (local embeddings only). Faces are
    # grouped into unnamed candidate clusters during indexing; observations
    # below these quality gates stay inspectable but are not suggested.
    face_cluster_similarity_threshold: float = 0.6
    face_cluster_min_score: float = 0.6
    face_cluster_min_bbox_fraction: float = 0.02

    # Deployment/ops settings (used by scripts and production configuration).
    allowed_hosts: Annotated[list[str], NoDecode] = Field(default_factory=list)
    backup_dir: Path = Path("backups")
    indexing_budget_cap_hkd: float = 12000.0
    monthly_budget_threshold_hkd: float = 300.0

    # Local-only model configuration/version identifiers. External AI providers
    # are never allowed; only the local provider is accepted.
    model_provider: str = "local"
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

    @field_validator("drive_folder_ids", mode="before")
    @classmethod
    def _parse_drive_folder_ids(cls, value: object) -> object:
        if value is None:
            return []
        candidates: list[str]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError(
                        "drive_folder_ids must be a list or comma-separated string"
                    )
                candidates = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                candidates = [
                    part.strip() for part in raw.split(",") if part.strip()
                ]
        elif isinstance(value, (list, tuple)):
            candidates = [str(item).strip() for item in value if str(item).strip()]
        else:
            return value
        deduped: list[str] = []
        for candidate in candidates:
            if candidate not in deduped:
                deduped.append(candidate)
        return deduped

    @field_validator("google_service_account_file", "burst_scratch_root", mode="before")
    @classmethod
    def _empty_optional_path(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("google_redirect_uri", mode="before")
    @classmethod
    def _default_redirect_uri(cls, value: object) -> object:
        if value is None:
            return DEFAULT_GOOGLE_REDIRECT_URI
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or DEFAULT_GOOGLE_REDIRECT_URI
        return value

    @field_validator("allowed_hosts", mode="before")
    @classmethod
    def _parse_allowed_hosts(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError(
                        "allowed_hosts must be a list or comma-separated string"
                    )
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [part.strip() for part in raw.split(",") if part.strip()]
        return value

    @field_validator("model_provider")
    @classmethod
    def _local_provider_only(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized != "local":
            raise ValueError(
                "external AI providers are not allowed; model_provider must be 'local'"
            )
        return normalized

    @field_validator(
        "burst_poll_seconds",
        "burst_request_timeout_seconds",
        "indexing_budget_cap_hkd",
        "monthly_budget_threshold_hkd",
    )
    @classmethod
    def _nonnegative_ops_limits(cls, value: float) -> float:
        if isinstance(value, bool) or value < 0:
            raise ValueError("operational limits must be non-negative")
        return value

    @field_validator("face_cluster_similarity_threshold")
    @classmethod
    def _valid_face_cluster_similarity(cls, value: float) -> float:
        if (
            isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0.0
            or value > 1.0
        ):
            raise ValueError(
                "face_cluster_similarity_threshold must be finite and within (0, 1]"
            )
        return value

    @field_validator("face_cluster_min_score")
    @classmethod
    def _valid_face_cluster_min_score(cls, value: float) -> float:
        if (
            isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0.0
            or value > 1.0
        ):
            raise ValueError(
                "face_cluster_min_score must be finite and within [0, 1]"
            )
        return value

    @field_validator("face_cluster_min_bbox_fraction")
    @classmethod
    def _valid_face_cluster_min_bbox(cls, value: float) -> float:
        if (
            isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0.0
            or value > 1.0
        ):
            raise ValueError(
                "face_cluster_min_bbox_fraction must be finite and within [0, 1]"
            )
        return value

    @field_validator("burst_poll_seconds", "burst_request_timeout_seconds")
    @classmethod
    def _positive_burst_timings(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("burst timings must be positive")
        return value

    @field_validator("indexing_budget_cap_hkd")
    @classmethod
    def _bounded_indexing_budget(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0 or value > 12000:
            raise ValueError(
                "indexing_budget_cap_hkd must be positive and at most 12000 (hard HKD cap)"
            )
        return value

    @field_validator("monthly_budget_threshold_hkd")
    @classmethod
    def _positive_monthly_budget(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("monthly_budget_threshold_hkd must be positive and finite")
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
