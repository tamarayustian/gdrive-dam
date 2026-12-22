"""Internal token-authenticated API for the temporary GPU burst worker.

The routes under ``/internal/burst`` are enabled only when
``BURST_SHARED_TOKEN`` is configured. They never use user sessions, roles or
CSRF: the shared token (header ``X-Burst-Token``, compared in constant time)
is the sole authentication. A lease also returns a generated ``worker_id``
which must be sent in ``X-Burst-Worker-Id`` for uploads/completion/failure so
one burst worker cannot finalize another worker's running job.

The API only accepts queued ``index_media`` jobs, only derives a generation
scoped directory for derived artifacts, rejects originals/unknown kinds,
oversized bodies and path traversal, and transactionally imports the derived
payload returned by ``app.worker.pipeline.process_file``. It never creates
human-only ``ChangeEvent`` rows or touches audience links.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.config import (
    BURST_TOKEN_HEADER,
    BURST_WORKER_HEADER,
    Settings,
    get_settings,
)
from app.db import get_session
from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveItemStatus,
    FaceObservation,
    Job,
    JobStatus,
    MediaArtifact,
    utcnow,
)
from app.services.face_clustering import (
    acquire_candidate_cluster_lock,
    assign_candidate_clusters,
)
from app.worker.analyzer import validate_embedding
from app.worker.artifacts import (
    ALLOWED_KINDS,
    ALLOWED_SUFFIXES,
    ArtifactStore,
    ArtifactTooLargeError,
    ArtifactValidationError,
)
from app.worker.pipeline import (
    _acquire_generation_lock,
    _advisory_key,
    _clear_derived_item,
    _path_generation,
    _purge_derived_rows,
    _release_advisory_conn,
    _try_generation_lock,
)
from app.worker.queue import (
    InvalidJobStateError,
    JobNotFoundError,
    JobOwnershipError,
    JobQueue,
)

logger = logging.getLogger(__name__)

BURST_JOB_TYPE = "index_media"
BURST_GENERATION_PREFIX = "burst-"
MAX_ERROR_LENGTH = 2000
MAX_ARTIFACTS = 1000
MAX_ANNOTATIONS = 10000
MAX_FACES = 10000
MAX_COMPLETE_BODY_BYTES = 32 * 1024 * 1024
MAX_TEXT_LENGTH = 10000
MAX_MODEL_LENGTH = 160
MAX_PROMPT_LENGTH = 64
MAX_PATH_LENGTH = 1024
MAX_DIMENSION = 100000
MAX_FRAME_COUNT = 1_000_000

router = APIRouter(prefix="/internal/burst", tags=["internal-burst"])


# ---------------------------------------------------------------------------
# Auth / error helpers
# ---------------------------------------------------------------------------


def tokens_match(provided: str | None, expected: str | None) -> bool:
    """Constant-time shared-token comparison via fixed-length digests."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(
        hashlib.sha256(provided.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )


def require_burst_token(
    request: Request, settings: Settings = Depends(get_settings)
) -> Settings:
    configured = settings.burst_shared_token
    if not configured:
        # Disabled routes are indistinguishable from unknown routes.
        raise HTTPException(
            status_code=404,
            detail={"code": "not_found", "message": "Not found"},
        )
    provided = request.headers.get(BURST_TOKEN_HEADER)
    if not tokens_match(provided, configured):
        raise HTTPException(
            status_code=401,
            detail={
                "code": "burst_unauthorized",
                "message": "Invalid or missing burst token",
            },
        )
    return settings


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def _conflict(code: str = "job_conflict", message: str = "Job state conflict") -> HTTPException:
    return _error(409, code, message)


def _bad_payload(message: str) -> HTTPException:
    return _error(400, "invalid_burst_payload", message)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _artifact_store(request: Request, settings: Settings) -> ArtifactStore:
    for attribute in ("artifact_store", "artifacts"):
        candidate = getattr(request.app.state, attribute, None)
        if candidate is not None:
            return candidate
    return ArtifactStore(settings.derived_root, max_bytes=settings.artifact_max_bytes)


def _parse_job_id(job_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(job_id))
    except (TypeError, ValueError, AttributeError):
        raise _error(404, "job_not_found", "Job not found") from None


def _load_job(db: Session, job_id: str | uuid.UUID) -> Job:
    parsed = job_id if isinstance(job_id, uuid.UUID) else _parse_job_id(job_id)
    job = db.scalar(
        select(Job)
        .where(Job.id == parsed)
        .execution_options(populate_existing=True)
    )
    if job is None:
        raise _error(404, "job_not_found", "Job not found")
    return job


def _burst_generation(job: Job) -> str:
    generation = f"{BURST_GENERATION_PREFIX}{job.id.hex}-{job.attempts}"
    ArtifactStore._validate_generation(generation)
    return generation


def _serialize_job(job: Job) -> dict[str, Any]:
    return {
        "id": str(job.id),
        "type": job.type,
        "status": job.status,
        "payload": job.payload_json,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "last_error": job.last_error,
        "result": job.result_json,
        "locked_at": _iso(job.locked_at),
        "finished_at": _iso(job.finished_at),
    }


def _serialize_item(item: DriveItem) -> dict[str, Any]:
    return {
        "file_id": item.drive_file_id,
        "drive_id": item.drive_id,
        "name": item.name,
        "mime": item.mime,
        "size": item.size_bytes,
        "created_time": _iso(item.created_time),
        "modified_time": _iso(item.modified_time),
        "revision": item.revision,
        "md5": item.md5,
        "parent_path": item.parent_path,
        "trashed": item.status
        in {DriveItemStatus.trashed.value, DriveItemStatus.deleted.value},
        "status": item.status,
    }


def _require_worker_owner(request: Request, job: Job) -> str:
    worker_id = request.headers.get(BURST_WORKER_HEADER)
    if not worker_id or job.locked_by != worker_id:
        raise _error(403, "job_not_owned", "Job is not owned by this worker")
    return worker_id


def _item_by_job_payload(db: Session, job: Job) -> DriveItem | None:
    payload = dict(job.payload_json or {})
    file_id = payload.get("drive_file_id")
    if not isinstance(file_id, str) or not file_id:
        return None
    return db.scalar(
        select(DriveItem)
        .where(DriveItem.drive_file_id == file_id)
        .execution_options(populate_existing=True)
    )


def _revision_matches_job(job: Job, item: DriveItem) -> bool:
    job_revision = (job.payload_json or {}).get("revision")
    if job_revision is None:
        return True
    return item.revision is not None and str(item.revision) == str(job_revision)


def _referenced_generations(
    db: Session, item_id: uuid.UUID
) -> tuple[set[str], bool]:
    generations: set[str] = set()
    legacy = False
    paths = db.scalars(
        select(MediaArtifact.path).where(MediaArtifact.item_id == item_id)
    ).all()
    for path in paths:
        generation = _path_generation(path, item_id)
        if generation is None:
            legacy = True
        else:
            generations.add(generation)
    return generations, legacy


def _delete_own_generation(
    db: Session,
    artifacts: ArtifactStore,
    item_id: uuid.UUID | None,
    generation: str,
    *,
    job_id: uuid.UUID | None = None,
) -> bool:
    """Delete only an unreferenced attempt generation.

    Never deletes files when the job already succeeded or any committed
    ``media_artifacts`` row references this generation (e.g. a concurrent
    complete committed the same attempt, or a newer job owns the item).
    """
    if item_id is None:
        return False
    try:
        if job_id is not None:
            status = db.scalar(select(Job.status).where(Job.id == job_id))
            if status == JobStatus.succeeded.value:
                return False
        referenced, _ = _referenced_generations(db, item_id)
        if generation in referenced:
            return False
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
        logger.warning(
            "skipping burst artifact cleanup because reference check failed for %s",
            item_id,
        )
        return False
    try:
        artifacts.delete_item(item_id, generation=generation)
        return True
    except Exception:
        logger.warning(
            "failed to delete burst artifact generation %s for %s",
            generation,
            item_id,
        )
        return False


def _has_other_running_job(db: Session, file_id: str, exclude_job_id: uuid.UUID) -> bool:
    count = db.scalar(
        select(func.count())
        .select_from(Job)
        .where(
            Job.type == BURST_JOB_TYPE,
            Job.status == JobStatus.running.value,
            Job.id != exclude_job_id,
            Job.payload_json["drive_file_id"].astext == file_id,
        )
    )
    return bool(count)


def _cleanup_old_generations(
    db: Session,
    artifacts: ArtifactStore,
    item_id: uuid.UUID,
    file_id: str,
    *,
    exclude_job_id: uuid.UUID,
    keep_generation: str | None,
) -> None:
    """Delete unreferenced, unlocked generations only.

    Mirrors pipeline cleanup with per-generation advisory locks plus explicit
    ``media_artifacts`` reference checks so committed derived files can never
    be removed by a stale/failed attempt.
    """
    try:
        if _has_other_running_job(db, file_id, exclude_job_id):
            return
        referenced, legacy_referenced = _referenced_generations(db, item_id)
        for generation in artifacts.list_generations(item_id):
            if keep_generation is not None and generation == keep_generation:
                continue
            if generation in referenced:
                continue
            key = _advisory_key("artifact-generation", item_id, generation)
            lock_conn = _try_generation_lock(db, key)
            if lock_conn is None:
                continue
            try:
                current_referenced, _ = _referenced_generations(db, item_id)
                if generation in current_referenced:
                    continue
                artifacts.delete_item(item_id, generation=generation)
            finally:
                _release_advisory_conn(lock_conn, key)
        _, current_legacy = _referenced_generations(db, item_id)
        if not legacy_referenced and not current_legacy:
            artifacts.delete_legacy(item_id)
    except Exception:
        logger.warning("failed burst stale-generation cleanup for item %s", item_id)


# ---------------------------------------------------------------------------
# Lease
# ---------------------------------------------------------------------------


@router.post("/jobs/lease")
def lease_job(
    settings: Settings = Depends(require_burst_token),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    queue = JobQueue(db, settings=settings)
    worker_id = f"burst-{uuid.uuid4().hex}"
    for _ in range(50):
        job = queue.claim(worker_id, [BURST_JOB_TYPE])
        if job is None:
            return {"job": None, "item": None, "worker_id": None}
        payload = dict(job.payload_json or {})
        file_id = payload.get("drive_file_id")
        if not isinstance(file_id, str) or not file_id:
            queue.fail(
                job.id,
                "index_media job payload is missing drive_file_id",
                worker_id=worker_id,
                permanent=True,
            )
            continue
        item = db.scalar(
            select(DriveItem)
            .where(DriveItem.drive_file_id == file_id)
            .execution_options(populate_existing=True)
        )
        if item is None:
            queue.fail(
                job.id,
                "drive item not found for index_media job",
                worker_id=worker_id,
                permanent=True,
            )
            continue
        if item.status in {
            DriveItemStatus.deleted.value,
            DriveItemStatus.trashed.value,
        }:
            queue.complete(
                job.id,
                {"skipped": True, "reason": "item_deleted"},
                worker_id=worker_id,
            )
            continue
        if not _revision_matches_job(job, item):
            queue.complete(
                job.id,
                {"skipped": True, "reason": "revision_superseded"},
                worker_id=worker_id,
            )
            continue
        return {
            "job": {
                "id": str(job.id),
                "type": job.type,
                "payload": job.payload_json,
                "attempts": job.attempts,
                "max_attempts": job.max_attempts,
                "status": job.status,
            },
            "item": {
                **_serialize_item(item),
                "drive_file_id": item.drive_file_id,
            },
            "worker_id": worker_id,
        }
    return {"job": None, "item": None, "worker_id": None}


# ---------------------------------------------------------------------------
# Derived artifact upload
# ---------------------------------------------------------------------------


def _save_uploaded_artifact(
    artifacts: ArtifactStore,
    item_id: uuid.UUID,
    kind: str,
    tmp_path: Path,
    suffix: str,
    max_bytes: int,
    generation: str,
):
    with open(tmp_path, "rb") as handle:
        return artifacts.save_stream(
            item_id,
            kind,
            handle,
            suffix=suffix,
            max_bytes=max_bytes,
            generation=generation,
        )


@router.put("/jobs/{job_id}/artifacts/{kind}/{filename}")
async def upload_artifact(
    job_id: str,
    kind: str,
    filename: str,
    request: Request,
    settings: Settings = Depends(require_burst_token),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    job = _load_job(db, job_id)
    if job.type != BURST_JOB_TYPE:
        raise _error(409, "job_type_invalid", "Job is not an index_media job")
    if job.status != JobStatus.running.value:
        raise _conflict("job_not_running", "Job is not running")
    worker_id = _require_worker_owner(request, job)
    _ = worker_id
    item = _item_by_job_payload(db, job)
    if item is None:
        raise _conflict("item_missing", "Drive item not found")
    if item.status in {
        DriveItemStatus.deleted.value,
        DriveItemStatus.trashed.value,
    }:
        raise _conflict("item_deleted", "Drive item is deleted or trashed")
    if not _revision_matches_job(job, item):
        raise _conflict("revision_mismatch", "Drive item revision does not match job")

    if kind not in ALLOWED_KINDS:
        raise _error(400, "invalid_artifact_kind", "Unsupported derived artifact kind")
    if (
        not isinstance(filename, str)
        or not filename
        or len(filename) > 255
        or filename != Path(filename).name
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or ".." in filename
        or filename.startswith(".")
    ):
        raise _error(400, "invalid_artifact_filename", "Invalid artifact filename")
    suffix = Path(filename).suffix.lower()
    if not suffix or suffix not in ALLOWED_SUFFIXES[kind]:
        raise _error(400, "invalid_artifact_suffix", "Artifact suffix is not allowed")

    max_bytes = settings.artifact_max_bytes
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > max_bytes:
                raise _error(413, "artifact_too_large", "Artifact exceeds size limit")
        except ValueError:
            pass

    artifacts = _artifact_store(request, settings)
    generation = _burst_generation(job)

    fd, tmp_name = tempfile.mkstemp(prefix="dam-burst-upload-")
    tmp_path = Path(tmp_name)
    try:
        size = 0
        try:
            with os.fdopen(fd, "wb") as out:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    data = bytes(chunk)
                    size += len(data)
                    if size > max_bytes:
                        raise _error(
                            413, "artifact_too_large", "Artifact exceeds size limit"
                        )
                    out.write(data)
                out.flush()
                os.fsync(out.fileno())
        except HTTPException:
            raise
        except Exception:
            raise _error(400, "artifact_upload_failed", "Artifact upload failed") from None

        try:
            record = await run_in_threadpool(
                _save_uploaded_artifact,
                artifacts,
                item.id,
                kind,
                tmp_path,
                suffix,
                max_bytes,
                generation,
            )
        except ArtifactTooLargeError:
            raise _error(413, "artifact_too_large", "Artifact exceeds size limit") from None
        except ArtifactValidationError:
            raise _error(400, "invalid_artifact", "Invalid derived artifact") from None
        return {
            "path": record.relpath,
            "kind": record.kind,
            "size": record.size,
            "sha256": record.sha256,
            "generation": generation,
        }
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Complete payload validation
# ---------------------------------------------------------------------------


def _parse_capture_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 64:
        raise _bad_payload("capture_time must be an ISO-8601 string or null")
    text = value.strip()
    if not text:
        raise _bad_payload("capture_time must not be empty")
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise _bad_payload("capture_time is not a valid timestamp") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _number(
    value: Any,
    field: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _bad_payload(f"{field} must be a number or null")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise _bad_payload(f"{field} must be a finite number") from None
    if not math.isfinite(number) or number < minimum:
        raise _bad_payload(f"{field} must be finite and non-negative")
    if maximum is not None and number > maximum:
        raise _bad_payload(f"{field} is out of range")
    return number


def _dimension(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _bad_payload(f"{field} must be an integer or null")
    if value <= 0 or value > MAX_DIMENSION:
        raise _bad_payload(f"{field} is out of range")
    return value


def _string(
    value: Any,
    field: str,
    *,
    max_length: int,
    non_empty: bool = True,
) -> str:
    if not isinstance(value, str):
        raise _bad_payload(f"{field} must be a string")
    if non_empty and not value.strip():
        raise _bad_payload(f"{field} must not be empty")
    if len(value) > max_length:
        raise _bad_payload(f"{field} is too long")
    return value


def _embedding(
    value: Any, field: str, *, dim: int
) -> list[float]:
    if not isinstance(value, list):
        raise _bad_payload(f"{field} must be a list of numbers")
    try:
        return validate_embedding(value, dim=dim, field_name=field)
    except (ValueError, TypeError, OverflowError):
        raise _bad_payload(f"{field} must be a finite L2-normalized vector") from None


def _check_json_finite(value: Any, *, depth: int = 0) -> None:
    if depth > 6:
        raise _bad_payload("bbox_json is too deeply nested")
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        if isinstance(value, str) and len(value) > 512:
            raise _bad_payload("bbox_json string is too long")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _bad_payload("bbox_json contains non-finite numbers")
        return
    if isinstance(value, list):
        if len(value) > 64:
            raise _bad_payload("bbox_json list is too long")
        for entry in value:
            _check_json_finite(entry, depth=depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > 64:
            raise _bad_payload("bbox_json object is too large")
        for key, entry in value.items():
            if not isinstance(key, str) or len(key) > 64:
                raise _bad_payload("bbox_json contains an invalid key")
            _check_json_finite(entry, depth=depth + 1)
        return
    raise _bad_payload("bbox_json contains an unsupported value")


def _bbox_json(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _bad_payload("bbox_json must be an object")
    _check_json_finite(value)
    for key in ("x", "y", "w", "h"):
        if key not in value:
            raise _bad_payload(f"bbox_json is missing {key}")
        coordinate = _number(value[key], f"bbox_json.{key}", maximum=1.0)
        if coordinate is None:
            raise _bad_payload(f"bbox_json.{key} must not be null")
    if float(value["x"]) + float(value["w"]) > 1.0 + 1e-6:
        raise _bad_payload("bbox_json exceeds normalized image bounds")
    if float(value["y"]) + float(value["h"]) > 1.0 + 1e-6:
        raise _bad_payload("bbox_json exceeds normalized image bounds")
    if "bbox" in value:
        bbox = value["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise _bad_payload("bbox_json.bbox must contain four coordinates")
        for coordinate in bbox:
            if _number(coordinate, "bbox_json.bbox", maximum=1.0) is None:
                raise _bad_payload("bbox_json.bbox coordinates must be numbers")
    return value


def _validate_complete_payload(
    payload: Any,
    *,
    job: Job,
    item: DriveItem,
    settings: Settings,
    item_id: uuid.UUID,
    generation: str,
    uploaded: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise _bad_payload("complete payload must be a JSON object")
    allowed_keys = {
        "file_id",
        "revision",
        "media_type",
        "capture_time",
        "capture_time_source",
        "width",
        "height",
        "duration_s",
        "visual_embedding",
        "model_versions",
        "artifacts",
        "annotations",
        "faces",
        "frame_count",
    }
    unknown = set(payload) - allowed_keys
    if unknown:
        raise _bad_payload("complete payload contains unknown fields")
    missing = {
        "file_id",
        "media_type",
        "visual_embedding",
        "model_versions",
        "artifacts",
        "annotations",
        "faces",
    } - set(payload)
    if missing:
        raise _bad_payload("complete payload is missing required fields")

    job_file_id = (job.payload_json or {}).get("drive_file_id")
    file_id = payload.get("file_id")
    if not isinstance(file_id, str) or file_id != job_file_id or file_id != item.drive_file_id:
        raise _conflict("file_mismatch", "Payload does not match leased job item")

    revision = payload.get("revision")
    if revision is not None:
        if not isinstance(revision, str) or len(revision) > 255:
            raise _bad_payload("revision must be a string or null")
        if item.revision is None or str(revision) != str(item.revision):
            raise _conflict("revision_mismatch", "Payload revision does not match item")
        job_revision = (job.payload_json or {}).get("revision")
        if job_revision is not None and str(revision) != str(job_revision):
            raise _conflict("revision_mismatch", "Payload revision does not match job")
    if not _revision_matches_job(job, item):
        raise _conflict("revision_mismatch", "Item revision does not match job")

    media_type = payload.get("media_type")
    if media_type not in {"photo", "video"}:
        raise _bad_payload("media_type must be 'photo' or 'video'")

    capture_time = _parse_capture_time(payload.get("capture_time"))
    capture_time_source = _string(
        payload.get("capture_time_source", "none"),
        "capture_time_source",
        max_length=64,
    )
    width = _dimension(payload.get("width"), "width")
    height = _dimension(payload.get("height"), "height")
    duration_s = _number(payload.get("duration_s"), "duration_s", maximum=1e9)
    visual_embedding = _embedding(
        payload.get("visual_embedding"),
        "visual_embedding",
        dim=settings.embedding_dim,
    )

    model_versions_raw = payload.get("model_versions")
    if (
        not isinstance(model_versions_raw, dict)
        or not model_versions_raw
        or len(model_versions_raw) > 64
    ):
        raise _bad_payload("model_versions must be a non-empty object")
    model_versions: dict[str, str] = {}
    for raw_key, raw_value in model_versions_raw.items():
        if (
            not isinstance(raw_key, str)
            or not raw_key.strip()
            or len(raw_key) > 64
            or not isinstance(raw_value, str)
            or not raw_value.strip()
            or len(raw_value) > MAX_MODEL_LENGTH
        ):
            raise _bad_payload("model_versions must map short strings to strings")
        model_versions[raw_key] = raw_value

    artifacts_raw = payload.get("artifacts")
    if not isinstance(artifacts_raw, list) or len(artifacts_raw) > MAX_ARTIFACTS:
        raise _bad_payload("artifacts must be a bounded list")
    artifacts: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    artifact_keys = {
        "kind",
        "path",
        "width",
        "height",
        "duration_s",
        "frame_time_s",
        "model_version",
    }
    for raw in artifacts_raw:
        if not isinstance(raw, dict) or not set(raw) <= artifact_keys:
            raise _bad_payload("artifact entry has an invalid shape")
        kind = raw.get("kind")
        path = raw.get("path")
        if kind not in ALLOWED_KINDS:
            raise _bad_payload("artifact kind is not a derived artifact kind")
        if not isinstance(path, str) or not path or len(path) > MAX_PATH_LENGTH:
            raise _bad_payload("artifact path is invalid")
        if "\\" in path or "\x00" in path or ".." in path.split("/"):
            raise _bad_payload("artifact path is unsafe")
        expected_prefix = f"{item_id}/{generation}/{kind}/"
        if not path.startswith(expected_prefix):
            raise _bad_payload("artifact path is outside this job generation")
        if path in seen_paths or path not in uploaded:
            raise _bad_payload("artifact path was not uploaded by this job")
        record = uploaded[path]
        if record.kind != kind:
            raise _bad_payload("artifact path kind mismatch")
        seen_paths.add(path)
        model_version = raw.get("model_version")
        if model_version is not None:
            model_version = _string(
                model_version, "artifact.model_version", max_length=128
            )
        artifacts.append(
            {
                "kind": kind,
                "path": path,
                "width": _dimension(raw.get("width"), "artifact.width"),
                "height": _dimension(raw.get("height"), "artifact.height"),
                "duration_s": _number(
                    raw.get("duration_s"), "artifact.duration_s", maximum=1e9
                ),
                "frame_time_s": _number(
                    raw.get("frame_time_s"), "artifact.frame_time_s", maximum=1e9
                ),
                "model_version": model_version,
            }
        )

    annotations_raw = payload.get("annotations")
    if not isinstance(annotations_raw, list) or len(annotations_raw) > MAX_ANNOTATIONS:
        raise _bad_payload("annotations must be a bounded list")
    annotations: list[dict[str, Any]] = []
    annotation_keys = {
        "segment_start_s",
        "segment_end_s",
        "description",
        "embedding",
        "model",
        "prompt_version",
    }
    for raw in annotations_raw:
        if not isinstance(raw, dict) or set(raw) != annotation_keys:
            raise _bad_payload("annotation entry has an invalid shape")
        segment_start = _number(
            raw.get("segment_start_s"), "annotation.segment_start_s", maximum=1e9
        )
        segment_end = _number(
            raw.get("segment_end_s"), "annotation.segment_end_s", maximum=1e9
        )
        if (
            segment_start is not None
            and segment_end is not None
            and segment_start > segment_end
        ):
            raise _bad_payload("annotation segment start must not exceed end")
        description = _string(
            raw.get("description"), "annotation.description", max_length=MAX_TEXT_LENGTH
        )
        embedding = _embedding(
            raw.get("embedding"),
            "annotation.embedding",
            dim=settings.embedding_dim,
        )
        model = _string(
            raw.get("model"), "annotation.model", max_length=MAX_MODEL_LENGTH
        )
        prompt_version = _string(
            raw.get("prompt_version"),
            "annotation.prompt_version",
            max_length=MAX_PROMPT_LENGTH,
        )
        annotations.append(
            {
                "segment_start_s": segment_start,
                "segment_end_s": segment_end,
                "description": description,
                "embedding": embedding,
                "model": model,
                "prompt_version": prompt_version,
            }
        )

    faces_raw = payload.get("faces")
    if not isinstance(faces_raw, list) or len(faces_raw) > MAX_FACES:
        raise _bad_payload("faces must be a bounded list")
    faces: list[dict[str, Any]] = []
    face_keys = {
        "frame_time_s",
        "bbox_json",
        "det_score",
        "embedding",
        "model",
    }
    for raw in faces_raw:
        if not isinstance(raw, dict) or set(raw) != face_keys:
            raise _bad_payload("face entry has an invalid shape")
        frame_time = _number(
            raw.get("frame_time_s"), "face.frame_time_s", maximum=1e9
        )
        bbox_json = _bbox_json(raw.get("bbox_json"))
        det_score = _number(
            raw.get("det_score"), "face.det_score", maximum=1.0
        )
        if det_score is None:
            raise _bad_payload("face.det_score is required")
        embedding = _embedding(
            raw.get("embedding"), "face.embedding", dim=settings.face_embedding_dim
        )
        model = _string(raw.get("model"), "face.model", max_length=MAX_MODEL_LENGTH)
        faces.append(
            {
                "frame_time_s": frame_time,
                "bbox_json": bbox_json,
                "det_score": det_score,
                "embedding": embedding,
                "model": model,
            }
        )

    frame_count_raw = payload.get("frame_count")
    if frame_count_raw is not None:
        if (
            isinstance(frame_count_raw, bool)
            or not isinstance(frame_count_raw, int)
            or frame_count_raw < 0
            or frame_count_raw > MAX_FRAME_COUNT
        ):
            raise _bad_payload("frame_count must be a bounded non-negative integer")

    return {
        "file_id": file_id,
        "revision": item.revision,
        "media_type": media_type,
        "capture_time": capture_time,
        "capture_time_source": capture_time_source,
        "width": width,
        "height": height,
        "duration_s": duration_s,
        "visual_embedding": visual_embedding,
        "model_versions": model_versions,
        "artifacts": artifacts,
        "annotations": annotations,
        "faces": faces,
        "frame_count": frame_count_raw,
        "referenced_paths": seen_paths,
    }


# ---------------------------------------------------------------------------
# Complete / fail
# ---------------------------------------------------------------------------


def _limit_complete_body(request: Request) -> None:
    declared = request.headers.get("content-length")
    if declared is None:
        return
    try:
        if int(declared) > MAX_COMPLETE_BODY_BYTES:
            raise _error(413, "payload_too_large", "Complete payload exceeds size limit")
    except ValueError:
        return


def _complete_response_if_succeeded(
    job: Job, payload: Any
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise _bad_payload("complete payload must be a JSON object")
    job_file_id = (job.payload_json or {}).get("drive_file_id")
    if payload.get("file_id") != job_file_id:
        raise _conflict("file_mismatch", "Payload does not match completed job")
    payload_revision = payload.get("revision")
    job_revision = (job.payload_json or {}).get("revision")
    if (
        payload_revision is not None
        and job_revision is not None
        and str(payload_revision) != str(job_revision)
    ):
        raise _conflict("revision_mismatch", "Payload revision does not match job")
    return {"job": _serialize_job(job), "idempotent": True}


@router.post("/jobs/{job_id}/complete")
def complete_job(
    job_id: str,
    request: Request,
    payload: dict[str, Any] = Body(...),
    settings: Settings = Depends(require_burst_token),
    _body_limit: None = Depends(_limit_complete_body),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    _ = _body_limit
    job = _load_job(db, job_id)
    if job.type != BURST_JOB_TYPE:
        raise _error(409, "job_type_invalid", "Job is not an index_media job")
    if job.status == JobStatus.succeeded.value:
        return _complete_response_if_succeeded(job, payload)
    if job.status != JobStatus.running.value:
        raise _conflict("job_not_running", "Job is not running")
    worker_id = _require_worker_owner(request, job)

    item = _item_by_job_payload(db, job)
    if item is None:
        raise _conflict("item_missing", "Drive item not found")
    item_id = item.id
    file_id = item.drive_file_id

    artifacts_store = _artifact_store(request, settings)
    generation = _burst_generation(job)
    generation_key = _advisory_key("artifact-generation", item_id, generation)
    # Serialize complete/fail (and their cleanup) for the same attempt
    # generation before reading uploads, validating, or committing.
    lock_conn = _acquire_generation_lock(db, generation_key)
    try:
        try:
            current_job = _load_job(db, job.id)
            if current_job.type != BURST_JOB_TYPE:
                raise _error(409, "job_type_invalid", "Job is not an index_media job")
            if current_job.status == JobStatus.succeeded.value:
                return _complete_response_if_succeeded(current_job, payload)
            if current_job.status != JobStatus.running.value:
                raise _conflict("job_not_running", "Job is not running")
            if current_job.locked_by != worker_id:
                raise _error(403, "job_not_owned", "Job is not owned by this worker")

            item = _item_by_job_payload(db, current_job)
            if item is None:
                raise _conflict("item_missing", "Drive item not found")
            if item.id != item_id:
                raise _conflict("item_missing", "Drive item changed during completion")
            if item.status in {
                DriveItemStatus.deleted.value,
                DriveItemStatus.trashed.value,
            }:
                raise _conflict("item_deleted", "Drive item is deleted or trashed")
            if not _revision_matches_job(current_job, item):
                raise _conflict(
                    "revision_mismatch", "Drive item revision does not match job"
                )

            try:
                records = artifacts_store.list_item(item.id, generation=generation)
            except (ArtifactValidationError, OSError):
                raise _conflict(
                    "artifact_store_error", "Unable to read uploaded artifacts"
                ) from None
            uploaded = {record.relpath: record for record in records}

            parsed = _validate_complete_payload(
                payload,
                job=current_job,
                item=item,
                settings=settings,
                item_id=item.id,
                generation=generation,
                uploaded=uploaded,
            )

            # Remove any uploaded files not referenced by the payload so each
            # generation contains exactly the derived files that are committed.
            referenced = parsed["referenced_paths"]
            for relpath, record in uploaded.items():
                if relpath not in referenced:
                    try:
                        record.path.unlink(missing_ok=True)
                    except OSError:
                        pass

            # Global lock order: generation advisory lock (acquired above) ->
            # candidate-cluster lock -> DriveItem row lock.
            acquire_candidate_cluster_lock(db)
            locked_item = db.scalar(
                select(DriveItem)
                .where(DriveItem.id == item.id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if locked_item is None:
                raise _conflict("item_missing", "Drive item not found")
            if locked_item.status in {
                DriveItemStatus.deleted.value,
                DriveItemStatus.trashed.value,
            }:
                raise _conflict("item_deleted", "Drive item is deleted or trashed")
            if not _revision_matches_job(current_job, locked_item):
                raise _conflict("revision_mismatch", "Item revision does not match job")
            if parsed["revision"] != locked_item.revision:
                raise _conflict(
                    "revision_mismatch", "Item revision changed during import"
                )

            _purge_derived_rows(db, locked_item.id)
            for artifact in parsed["artifacts"]:
                db.add(
                    MediaArtifact(
                        item_id=locked_item.id,
                        kind=artifact["kind"],
                        path=artifact["path"],
                        width=artifact["width"],
                        height=artifact["height"],
                        duration_s=artifact["duration_s"],
                        frame_time_s=artifact["frame_time_s"],
                        model_version=artifact["model_version"],
                    )
                )
            for annotation in parsed["annotations"]:
                db.add(
                    AutoAnnotation(
                        item_id=locked_item.id,
                        segment_start_s=annotation["segment_start_s"],
                        segment_end_s=annotation["segment_end_s"],
                        description=annotation["description"],
                        embedding=annotation["embedding"],
                        model=annotation["model"],
                        prompt_version=annotation["prompt_version"],
                    )
                )
            face_rows: list[FaceObservation] = []
            for face in parsed["faces"]:
                face_row = FaceObservation(
                    item_id=locked_item.id,
                    frame_time_s=face["frame_time_s"],
                    bbox_json=face["bbox_json"],
                    det_score=face["det_score"],
                    embedding=face["embedding"],
                    model=face["model"],
                )
                db.add(face_row)
                face_rows.append(face_row)
            db.flush()
            if face_rows:
                assign_candidate_clusters(db, face_rows, settings=settings)
            locked_item.capture_time = parsed["capture_time"]
            locked_item.capture_time_source = parsed["capture_time_source"]
            locked_item.media_type = parsed["media_type"]
            locked_item.visual_embedding = parsed["visual_embedding"]
            locked_item.model_versions_json = dict(parsed["model_versions"])
            locked_item.status = DriveItemStatus.ready.value
            locked_item.indexed_at = utcnow()
            locked_item.last_error = None
            db.flush()

            result = {
                "item_id": str(locked_item.id),
                "file_id": parsed["file_id"],
                "revision": parsed["revision"],
                "media_type": parsed["media_type"],
                "annotation_count": len(parsed["annotations"]),
                "face_count": len(parsed["faces"]),
                "artifact_count": len(parsed["artifacts"]),
                "model_versions": dict(parsed["model_versions"]),
                "artifacts": [
                    {"kind": artifact["kind"], "path": artifact["path"]}
                    for artifact in parsed["artifacts"]
                ],
            }
            queue = JobQueue(db, settings=settings)
            completed = queue.complete(job.id, result, worker_id=worker_id)
            response = {"job": _serialize_job(completed), "idempotent": False}
        except HTTPException:
            db.rollback()
            _delete_own_generation(
                db, artifacts_store, item_id, generation, job_id=job.id
            )
            raise
        except (JobOwnershipError, JobNotFoundError, InvalidJobStateError):
            db.rollback()
            _delete_own_generation(
                db, artifacts_store, item_id, generation, job_id=job.id
            )
            raise _conflict("job_conflict", "Job changed state during completion") from None
        except Exception:
            db.rollback()
            _delete_own_generation(
                db, artifacts_store, item_id, generation, job_id=job.id
            )
            logger.exception("burst complete failed for job %s", job.id)
            raise _error(
                500, "burst_complete_failed", "Failed to import burst results"
            ) from None
        _cleanup_old_generations(
            db,
            artifacts_store,
            item_id,
            file_id,
            exclude_job_id=job.id,
            keep_generation=generation,
        )
        return response
    finally:
        _release_advisory_conn(lock_conn, generation_key)


class BurstFailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: str
    permanent: bool = False

    @field_validator("error")
    @classmethod
    def _bounded_error(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("error must be a string")
        if len(value) > 4000:
            return value[:4000]
        return value


def _sanitize_error(error: str, settings: Settings) -> str:
    text = str(error)
    if settings.burst_shared_token:
        text = text.replace(settings.burst_shared_token, "[redacted]")
    text = "".join(
        character
        for character in text
        if character.isprintable() or character in {"\n", "\t"}
    )
    text = text.strip()[:MAX_ERROR_LENGTH]
    return text or "burst worker failure"


@router.post("/jobs/{job_id}/fail")
def fail_job(
    job_id: str,
    request: Request,
    payload: BurstFailRequest,
    settings: Settings = Depends(require_burst_token),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    job = _load_job(db, job_id)
    if job.type != BURST_JOB_TYPE:
        raise _error(409, "job_type_invalid", "Job is not an index_media job")
    if job.status == JobStatus.failed.value:
        return {"job": _serialize_job(job), "idempotent": True}
    if job.status != JobStatus.running.value:
        raise _conflict("job_not_running", "Job is not running")
    worker_id = _require_worker_owner(request, job)

    error = _sanitize_error(payload.error, settings)
    item = _item_by_job_payload(db, job)
    artifacts_store = _artifact_store(request, settings)
    generation = _burst_generation(job)

    if item is None:
        try:
            queue = JobQueue(db, settings=settings)
            try:
                failed = queue.fail(
                    job.id,
                    error,
                    worker_id=worker_id,
                    permanent=payload.permanent,
                )
            except (JobOwnershipError, JobNotFoundError, InvalidJobStateError):
                raise _conflict(
                    "job_conflict", "Job changed state during failure"
                ) from None
            return {"job": _serialize_job(failed)}
        except HTTPException:
            db.rollback()
            raise
        except Exception:
            db.rollback()
            logger.exception("burst fail handling failed for job %s", job.id)
            raise _error(
                500, "burst_fail_failed", "Failed to record burst failure"
            ) from None

    item_id = item.id
    generation_key = _advisory_key("artifact-generation", item_id, generation)
    # Serialize with complete for this attempt generation so a late/timeout
    # fail can never delete a generation another request just committed.
    lock_conn = _acquire_generation_lock(db, generation_key)
    try:
        state_changed = False
        other_generation_rows = False
        try:
            current_job = _load_job(db, job.id)
            if current_job.status == JobStatus.failed.value:
                return {"job": _serialize_job(current_job), "idempotent": True}
            if current_job.status != JobStatus.running.value:
                raise _conflict("job_not_running", "Job is not running")
            if current_job.locked_by != worker_id:
                raise _error(403, "job_not_owned", "Job is not owned by this worker")

            # Global lock order: generation advisory lock (acquired above) ->
            # candidate-cluster lock -> DriveItem row lock.
            acquire_candidate_cluster_lock(db)
            locked_item = db.scalar(
                select(DriveItem)
                .where(DriveItem.id == item_id)
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            current_paths = db.scalars(
                select(MediaArtifact.path).where(MediaArtifact.item_id == item_id)
            ).all()
            other_generation_rows = any(
                _path_generation(path, item_id) != generation
                for path in current_paths
            )
            state_changed = (
                locked_item is None
                or locked_item.status
                in {
                    DriveItemStatus.deleted.value,
                    DriveItemStatus.trashed.value,
                }
                or not _revision_matches_job(current_job, locked_item)
            )
            if (
                locked_item is not None
                and not state_changed
                and not other_generation_rows
            ):
                _purge_derived_rows(db, locked_item.id)
                _clear_derived_item(locked_item)
                locked_item.status = (
                    DriveItemStatus.failed.value
                    if payload.permanent
                    else DriveItemStatus.indexing.value
                )
                locked_item.last_error = error
                db.flush()
            # When the item revision changed, it was deleted/trashed, or
            # another concurrent job committed derived rows, preserve that
            # newer committed state and only clean our own attempt below.
            queue = JobQueue(db, settings=settings)
            try:
                failed = queue.fail(
                    job.id,
                    error,
                    worker_id=worker_id,
                    permanent=payload.permanent,
                )
            except (JobOwnershipError, JobNotFoundError, InvalidJobStateError):
                raise _conflict(
                    "job_conflict", "Job changed state during failure"
                ) from None
            response = {"job": _serialize_job(failed)}
        except HTTPException:
            db.rollback()
            _delete_own_generation(
                db, artifacts_store, item_id, generation, job_id=job.id
            )
            raise
        except Exception:
            db.rollback()
            _delete_own_generation(
                db, artifacts_store, item_id, generation, job_id=job.id
            )
            logger.exception("burst fail handling failed for job %s", job.id)
            raise _error(
                500, "burst_fail_failed", "Failed to record burst failure"
            ) from None

        _delete_own_generation(
            db, artifacts_store, item_id, generation, job_id=job.id
        )
        if not state_changed and not other_generation_rows:
            _cleanup_old_generations(
                db,
                artifacts_store,
                item_id,
                item.drive_file_id,
                exclude_job_id=job.id,
                keep_generation=None,
            )
        return response
    finally:
        _release_advisory_conn(lock_conn, generation_key)


__all__ = [
    "BURST_TOKEN_HEADER",
    "BURST_WORKER_HEADER",
    "BurstFailRequest",
    "router",
    "tokens_match",
]
