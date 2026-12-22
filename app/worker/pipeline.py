"""Photo/video processing pipeline shared by the local and burst workers.

``process_file`` is the pure processing contract: given a Drive item's
metadata, a read-only original stream, a local ``MediaAnalyzer`` and an
``ArtifactSink``, it streams the original to a per-job temp directory, derives
metadata/thumbnails/proxies/embeddings/captions/faces, pushes derived-only
artifacts to the sink, and always removes the temp directory. It never writes
original bytes to the artifact sink and never touches the database.

``process_media`` is the local persistence wrapper: it loads the ``drive_items``
row, checks revision/deleted state, purges old derived rows/artifacts, calls
``process_file`` with a Drive download stream and the :class:`ArtifactStore`,
then atomically stores derived rows and updates the item status. Failures roll
back partial DB work, delete partial derived artifacts and temp files, and
either mark the item failed (invalid/unsupported media) or leave it indexing
with the queue job retryable.
"""

from __future__ import annotations

import io
import logging
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Protocol, runtime_checkable

from PIL import Image
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.drive.base import DriveItemInfo, DriveSource
from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveItemStatus,
    FaceObservation,
    Job,
    MediaArtifact,
    utcnow,
)
from app.worker.analyzer import (
    MediaAnalyzer,
    l2_normalize,
    validate_embedding,
    validate_face_detections,
)
from app.worker.artifacts import ArtifactStore
from app.worker.media import (
    InvalidMediaError,
    MediaProcessingError,
    MediaProbe,
    UnsupportedMediaError,
    _to_rgb_display,
    extract_video_frames,
    make_thumbnail,
    make_video_proxy,
    media_type_for_media,
    safe_media_suffix,
)

logger = logging.getLogger(__name__)

# Re-export the media exceptions/helpers used by callers/tests.
__all__ = [
    "ArtifactSink",
    "ArtifactStoreSink",
    "AutoAnnotationPayload",
    "DriveSource",
    "FaceObservationPayload",
    "InvalidMediaError",
    "MediaProcessingError",
    "ProcessedArtifact",
    "ProcessedPayload",
    "ProcessedResult",
    "ProcessingContext",
    "UnsupportedMediaError",
    "format_processing_error",
    "process_file",
    "process_media",
]


@runtime_checkable
class ArtifactSink(Protocol):
    """Destination for derived-only artifacts.

    Burst workers adapt this to their upload transport; the local pipeline uses
    :class:`ArtifactStoreSink`. ``filename`` is a safe basename with extension;
    the return value is an opaque stored path/URL recorded on media artifacts.
    """

    def save_artifact(
        self,
        kind: str,
        filename: str,
        content: bytes,
        *,
        frame_time_s: float | None = None,
    ) -> str: ...


class ArtifactStoreSink:
    """Adapt :class:`ArtifactStore` to the derived artifact sink protocol."""

    def __init__(self, store: ArtifactStore, item_id: uuid.UUID | str) -> None:
        self.store = store
        self.item_id = item_id

    def save_artifact(
        self,
        kind: str,
        filename: str,
        content: bytes,
        *,
        frame_time_s: float | None = None,
    ) -> str:
        suffix = Path(str(filename)).suffix
        if not suffix:
            raise ValueError(f"artifact filename is missing an extension: {filename!r}")
        record = self.store.save_bytes(
            self.item_id,
            kind,
            content,
            suffix=suffix,
            frame_time_s=frame_time_s,
        )
        return record.relpath


@dataclass(frozen=True)
class ProcessedArtifact:
    kind: str
    path: str
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    frame_time_s: float | None = None
    model_version: str | None = None


@dataclass(frozen=True)
class AutoAnnotationPayload:
    segment_start_s: float | None
    segment_end_s: float | None
    description: str
    embedding: list[float]
    model: str
    prompt_version: str


@dataclass(frozen=True)
class FaceObservationPayload:
    frame_time_s: float | None
    bbox_json: dict[str, Any]
    det_score: float
    embedding: list[float]
    model: str


@dataclass(frozen=True)
class ProcessedPayload:
    file_id: str
    media_type: str
    capture_time: datetime | None
    capture_time_source: str
    width: int | None
    height: int | None
    duration_s: float | None
    visual_embedding: list[float]
    model_versions: dict[str, str]
    artifacts: list[ProcessedArtifact]
    annotations: list[AutoAnnotationPayload]
    faces: list[FaceObservationPayload]
    frame_count: int | None = None


@dataclass(frozen=True)
class ProcessedResult:
    item_id: uuid.UUID
    artifacts: list[ProcessedArtifact]
    annotation_count: int
    face_count: int
    model_versions: dict[str, str]


@dataclass
class ProcessingContext:
    db: Session
    source: DriveSource
    analyzer: MediaAnalyzer
    artifacts: ArtifactStore
    settings: Settings | None = None
    worker_id: str | None = None
    temp_root: Path | None = None

    @property
    def artifact_store(self) -> ArtifactStore:
        return self.artifacts


@dataclass(frozen=True)
class _PendingArtifact:
    kind: str
    filename: str
    content: bytes
    width: int | None
    height: int | None
    duration_s: float | None = None
    frame_time_s: float | None = None


def format_processing_error(exc: BaseException) -> str:
    message = str(exc).strip()
    return message or exc.__class__.__name__


def _resolve_settings(settings: Settings | None) -> Settings:
    return settings if settings is not None else get_settings()


def _model_versions(analyzer: MediaAnalyzer, settings: Settings) -> dict[str, str]:
    raw = getattr(analyzer, "model_versions", None)
    if isinstance(raw, Mapping):
        versions = {
            str(key): str(value)
            for key, value in raw.items()
            if value is not None
        }
        if versions:
            return versions
    return {
        "embedding_model": settings.model_embedding_id,
        "embedding_version": settings.model_embedding_version,
        "caption_model": settings.model_caption_id,
        "caption_prompt_version": settings.model_caption_prompt_version,
        "face_model": settings.model_face_id,
        "face_version": settings.model_face_version,
        "device": settings.model_device,
    }


def _validate_temp_location(temp_root: Path | None, derived_root: Path) -> None:
    if temp_root is None:
        return
    temp_resolved = Path(temp_root).resolve()
    root_resolved = Path(derived_root).resolve()
    if (
        temp_resolved == root_resolved
        or temp_resolved.is_relative_to(root_resolved)
        or root_resolved.is_relative_to(temp_resolved)
    ):
        raise ValueError("temp_root must not overlap the derived artifact root")


@contextmanager
def _temp_workspace(temp_root: Path | None) -> Iterator[Path]:
    if temp_root is None:
        with tempfile.TemporaryDirectory(prefix="dam-media-") as tmp:
            yield Path(tmp)
        return
    path = Path(temp_root)
    if path.exists():
        raise ValueError(f"temp_root must not already exist: {path}")
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _caption_description(caption: Any, fallback_name: str) -> str:
    text = "" if caption is None else str(caption).strip()
    return text or f"media item {fallback_name}"


def _face_bbox_json(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    x, y, w, h = (float(value) for value in bbox)
    return {"x": x, "y": y, "w": w, "h": h, "bbox": [x, y, w, h]}


def _face_payloads(
    analyzer: MediaAnalyzer,
    img: Image.Image,
    *,
    frame_time_s: float | None,
    settings: Settings,
    versions: Mapping[str, str],
) -> list[FaceObservationPayload]:
    detections = validate_face_detections(
        list(analyzer.detect_faces(img)),
        dim=settings.face_embedding_dim,
    )
    face_model = versions.get("face_model", settings.model_face_id)
    payloads: list[FaceObservationPayload] = []
    for detection in detections:
        payloads.append(
            FaceObservationPayload(
                frame_time_s=frame_time_s,
                bbox_json=_face_bbox_json(detection.bbox),
                det_score=float(detection.score),
                embedding=validate_embedding(
                    detection.embedding,
                    dim=settings.face_embedding_dim,
                    field_name="face embedding",
                ),
                model=face_model,
            )
        )
    return payloads


def _annotation_payload(
    analyzer: MediaAnalyzer,
    description: str,
    *,
    segment_start_s: float | None,
    segment_end_s: float | None,
    settings: Settings,
    versions: Mapping[str, str],
) -> AutoAnnotationPayload:
    embedding = validate_embedding(
        analyzer.embed_text(description),
        dim=settings.embedding_dim,
        field_name="annotation embedding",
    )
    return AutoAnnotationPayload(
        segment_start_s=segment_start_s,
        segment_end_s=segment_end_s,
        description=description,
        embedding=embedding,
        model=versions.get("caption_model", settings.model_caption_id),
        prompt_version=versions.get(
            "caption_prompt_version", settings.model_caption_prompt_version
        ),
    )


def _push_artifacts(
    sink: ArtifactSink,
    pending: list[_PendingArtifact],
    *,
    model_version: str | None,
    settings: Settings,
) -> list[ProcessedArtifact]:
    saved: list[ProcessedArtifact] = []
    for item in pending:
        path = sink.save_artifact(
            item.kind,
            item.filename,
            item.content,
            frame_time_s=item.frame_time_s,
        )
        if not isinstance(path, (str, Path)):
            raise TypeError("artifact sink must return a path or URL string")
        saved.append(
            ProcessedArtifact(
                kind=item.kind,
                path=str(path),
                width=item.width,
                height=item.height,
                duration_s=item.duration_s,
                frame_time_s=item.frame_time_s,
                model_version=model_version,
            )
        )
    return saved


def _process_photo_file(
    item: DriveItemInfo,
    original_path: Path,
    analyzer: MediaAnalyzer,
    sink: ArtifactSink,
    settings: Settings,
    versions: dict[str, str],
) -> ProcessedPayload:
    with open(original_path, "rb") as handle:
        metadata = MediaProbe.extract_metadata(handle, item.name, item.mime)
    try:
        with Image.open(original_path) as opened:
            opened.load()
            image = _to_rgb_display(opened)
    except InvalidMediaError:
        raise
    except Exception as exc:
        raise InvalidMediaError(f"invalid image media: {exc}") from exc

    image_embedding = validate_embedding(
        analyzer.embed_image(image),
        dim=settings.embedding_dim,
        field_name="image embedding",
    )
    caption = analyzer.caption(image)
    description = _caption_description(caption, item.name)
    annotation = _annotation_payload(
        analyzer,
        description,
        segment_start_s=None,
        segment_end_s=None,
        settings=settings,
        versions=versions,
    )
    faces = _face_payloads(
        analyzer,
        image,
        frame_time_s=None,
        settings=settings,
        versions=versions,
    )

    thumbnail_bytes = make_thumbnail(image, settings.thumbnail_max_px)
    with Image.open(io.BytesIO(thumbnail_bytes)) as thumbnail_img:
        thumb_width, thumb_height = thumbnail_img.size
    pending = [
        _PendingArtifact(
            kind="thumbnail",
            filename="thumbnail.jpg",
            content=thumbnail_bytes,
            width=thumb_width,
            height=thumb_height,
        )
    ]
    model_version = versions.get("embedding_version")
    artifacts = _push_artifacts(
        sink, pending, model_version=model_version, settings=settings
    )
    return ProcessedPayload(
        file_id=item.file_id,
        media_type="photo",
        capture_time=metadata.capture_time,
        capture_time_source=metadata.timezone_source,
        width=metadata.width,
        height=metadata.height,
        duration_s=metadata.duration_s,
        visual_embedding=image_embedding,
        model_versions=versions,
        artifacts=artifacts,
        annotations=[annotation],
        faces=faces,
        frame_count=None,
    )


def _process_video_file(
    item: DriveItemInfo,
    original_path: Path,
    analyzer: MediaAnalyzer,
    sink: ArtifactSink,
    settings: Settings,
    versions: dict[str, str],
    *,
    frame_count: int | None,
) -> ProcessedPayload:
    with open(original_path, "rb") as handle:
        metadata = MediaProbe.extract_metadata(handle, item.name, item.mime)
    proxy_path = original_path.parent / "proxy.mp4"
    proxy = make_video_proxy(
        original_path, proxy_path, max_height=settings.proxy_max_height
    )
    count = settings.video_frame_count if frame_count is None else frame_count
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("video frame count must be a positive integer")
    frames = extract_video_frames(proxy_path, count=count)
    if not frames:
        raise InvalidMediaError("invalid video media: no frames could be sampled")

    total_duration = metadata.duration_s
    if total_duration is None or total_duration <= 0:
        total_duration = proxy.duration_s
    if total_duration is None or total_duration <= 0:
        total_duration = frames[-1][0] + 1.0
    segment_span = total_duration / float(len(frames))

    frame_embeddings: list[list[float]] = []
    annotations: list[AutoAnnotationPayload] = []
    faces: list[FaceObservationPayload] = []
    for index, (frame_time_s, frame_image) in enumerate(frames):
        embedding = validate_embedding(
            analyzer.embed_image(frame_image),
            dim=settings.embedding_dim,
            field_name="frame embedding",
        )
        frame_embeddings.append(embedding)
        caption = analyzer.caption(frame_image)
        description = _caption_description(caption, item.name)
        annotations.append(
            _annotation_payload(
                analyzer,
                description,
                segment_start_s=index * segment_span,
                segment_end_s=(index + 1) * segment_span,
                settings=settings,
                versions=versions,
            )
        )
        faces.extend(
            _face_payloads(
                analyzer,
                frame_image,
                frame_time_s=float(frame_time_s),
                settings=settings,
                versions=versions,
            )
        )

    dimension = len(frame_embeddings[0])
    mean_embedding = [
        sum(vector[index] for vector in frame_embeddings) / len(frame_embeddings)
        for index in range(dimension)
    ]
    try:
        visual_embedding = validate_embedding(
            l2_normalize(mean_embedding),
            dim=settings.embedding_dim,
            field_name="video visual embedding",
        )
    except ValueError:
        # Deterministically fall back to the first frame if mean cancels out.
        visual_embedding = frame_embeddings[0]

    poster_bytes = make_thumbnail(frames[0][1], settings.thumbnail_max_px)
    with Image.open(io.BytesIO(poster_bytes)) as poster_img:
        poster_width, poster_height = poster_img.size
    proxy_bytes = proxy_path.read_bytes()
    pending = [
        _PendingArtifact(
            kind="video_proxy",
            filename="proxy.mp4",
            content=proxy_bytes,
            width=proxy.width,
            height=proxy.height,
            duration_s=proxy.duration_s,
        ),
        _PendingArtifact(
            kind="poster",
            filename="poster.jpg",
            content=poster_bytes,
            width=poster_width,
            height=poster_height,
            duration_s=proxy.duration_s,
        ),
    ]
    model_version = versions.get("embedding_version")
    artifacts = _push_artifacts(
        sink, pending, model_version=model_version, settings=settings
    )
    return ProcessedPayload(
        file_id=item.file_id,
        media_type="video",
        capture_time=metadata.capture_time,
        capture_time_source=metadata.timezone_source,
        width=metadata.width,
        height=metadata.height,
        duration_s=metadata.duration_s or proxy.duration_s,
        visual_embedding=visual_embedding,
        model_versions=versions,
        artifacts=artifacts,
        annotations=annotations,
        faces=faces,
        frame_count=len(frames),
    )


def process_file(
    item: DriveItemInfo,
    stream: BinaryIO | Any,
    analyzer: MediaAnalyzer,
    artifact_sink: ArtifactSink,
    *,
    settings: Settings | None = None,
    temp_root: Path | None = None,
    frame_count: int | None = None,
) -> ProcessedPayload:
    """Pure media processing from an original stream to derived payload.

    The original stream is copied to a per-job temp directory that is always
    removed in ``finally``; only derived artifacts are handed to the sink.
    """
    config = _resolve_settings(settings)
    if not hasattr(artifact_sink, "save_artifact"):
        raise TypeError("artifact_sink must implement save_artifact(...)")
    media_type = media_type_for_media(item.mime, item.name)
    if media_type not in {"photo", "video"}:
        raise UnsupportedMediaError(
            f"unsupported media type: mime={item.mime!r} filename={item.name!r}"
        )
    versions = _model_versions(analyzer, config)
    suffix = safe_media_suffix(item.name, item.mime, media_type)
    with _temp_workspace(temp_root) as work_dir:
        original_path = work_dir / f"original{suffix}"
        total_bytes = 0
        with open(original_path, "wb") as out:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise TypeError("media stream must return bytes")
                data = bytes(chunk)
                out.write(data)
                total_bytes += len(data)
        if total_bytes == 0:
            raise InvalidMediaError("invalid media: empty media file")
        if media_type == "photo":
            return _process_photo_file(
                item,
                original_path,
                analyzer,
                artifact_sink,
                config,
                versions,
            )
        return _process_video_file(
            item,
            original_path,
            analyzer,
            artifact_sink,
            config,
            versions,
            frame_count=frame_count,
        )


def _resolve_job_payload(job: Any, db: Session) -> tuple[Any, dict[str, Any]]:
    if isinstance(job, Job):
        return job.id, dict(job.payload_json or {})
    payload = getattr(job, "payload_json", None)
    if isinstance(payload, dict):
        job_id = getattr(job, "id", None)
        if job_id is not None:
            return job_id, dict(payload)
    try:
        job_id = job if isinstance(job, uuid.UUID) else uuid.UUID(str(job))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid job reference: {job!r}") from exc
    row = db.get(Job, job_id)
    if row is None:
        raise ValueError(f"job not found: {job_id}")
    return row.id, dict(row.payload_json or {})


def _purge_derived_rows(db: Session, item_id: uuid.UUID) -> None:
    for model in (AutoAnnotation, FaceObservation, MediaArtifact):
        db.execute(delete(model).where(model.item_id == item_id))


def _clear_derived_item(item: DriveItem) -> None:
    item.visual_embedding = None
    item.model_versions_json = None
    item.indexed_at = None
    item.capture_time = None
    item.capture_time_source = None
    item.last_error = None


def _cleanup_failure(
    db: Session,
    artifacts: ArtifactStore,
    item_id: uuid.UUID,
    exc: BaseException,
    *,
    permanent: bool,
) -> None:
    message = format_processing_error(exc)
    try:
        db.rollback()
    except Exception:
        logger.exception("failed to roll back session after processing error")
    try:
        artifacts.delete_item(item_id)
    except Exception:
        logger.exception("failed to delete derived artifacts for %s", item_id)
    try:
        _purge_derived_rows(db, item_id)
        item = db.get(DriveItem, item_id)
        if item is not None:
            _clear_derived_item(item)
            item.status = (
                DriveItemStatus.failed.value
                if permanent
                else DriveItemStatus.indexing.value
            )
            item.last_error = message
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("failed to persist cleanup state for %s", item_id)


def process_media(
    job: Any, ctx: ProcessingContext
) -> ProcessedResult | None:
    """Load an item, process its Drive stream and persist derived data.

    Returns ``None`` when the item was deleted/trashed or the job revision was
    superseded. Invalid/unsupported media marks the item ``failed`` with
    ``last_error`` and re-raises :class:`InvalidMediaError`; transient failures
    clean up and re-raise while leaving the item ``indexing`` for retry.
    """
    db = getattr(ctx, "db", None)
    if db is None:
        raise TypeError("processing context is missing db")
    source = getattr(ctx, "source", None)
    if source is None:
        source = getattr(ctx, "drive", None)
    if source is None:
        raise TypeError("processing context is missing source")
    analyzer = getattr(ctx, "analyzer", None)
    if analyzer is None:
        raise TypeError("processing context is missing analyzer")
    artifacts = getattr(ctx, "artifacts", None)
    if artifacts is None:
        artifacts = getattr(ctx, "artifact_store", None)
    if artifacts is None:
        raise TypeError("processing context is missing artifacts")
    settings = _resolve_settings(getattr(ctx, "settings", None))
    temp_root = getattr(ctx, "temp_root", None)
    if temp_root is not None:
        _validate_temp_location(temp_root, artifacts.root)
    _, payload = _resolve_job_payload(job, db)
    file_id = payload.get("drive_file_id")
    if not isinstance(file_id, str) or not file_id:
        raise ValueError("index_media job payload is missing drive_file_id")
    job_revision = payload.get("revision")
    job_drive_id = payload.get("drive_id")

    item = db.scalar(select(DriveItem).where(DriveItem.drive_file_id == file_id))
    if item is None:
        return None
    item_id = item.id
    if item.status in {
        DriveItemStatus.deleted.value,
        DriveItemStatus.trashed.value,
    }:
        # Deleted/trashed items are skipped (no Drive download), but any
        # leftover derived rows/files are cleaned up idempotently.
        try:
            artifacts.delete_item(item_id)
            _purge_derived_rows(db, item_id)
            item = db.get(DriveItem, item_id)
            if item is not None:
                _clear_derived_item(item)
            db.commit()
        except Exception:
            db.rollback()
            raise
        return None
    expected_revision = item.revision
    if (
        job_revision is not None
        and expected_revision is not None
        and str(job_revision) != str(expected_revision)
    ):
        return None
    info = DriveItemInfo(
        file_id=item.drive_file_id,
        drive_id=item.drive_id,
        name=item.name,
        mime=item.mime,
        size=item.size_bytes,
        created_time=item.created_time,
        modified_time=item.modified_time,
        revision=item.revision,
        md5=item.md5,
        parent_path=item.parent_path,
        trashed=False,
    )

    try:
        artifacts.delete_item(item_id)
        _purge_derived_rows(db, item_id)
        item = db.get(DriveItem, item_id)
        if item is None:
            db.rollback()
            return None
        _clear_derived_item(item)
        item.status = DriveItemStatus.indexing.value
        db.commit()

        stream = source.download(file_id)
        try:
            sink = ArtifactStoreSink(artifacts, item_id)
            processed = process_file(
                info,
                stream,
                analyzer,
                sink,
                settings=settings,
                temp_root=temp_root,
            )
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.warning("failed to close Drive stream for %s", file_id)

        fresh = db.scalar(
            select(DriveItem)
            .where(DriveItem.id == item_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if fresh is None or fresh.status in {
            DriveItemStatus.deleted.value,
            DriveItemStatus.trashed.value,
        }:
            db.rollback()
            artifacts.delete_item(item_id)
            return None
        if (
            expected_revision is not None
            and fresh.revision is not None
            and fresh.revision != expected_revision
        ):
            db.rollback()
            artifacts.delete_item(item_id)
            return None

        for artifact in processed.artifacts:
            db.add(
                MediaArtifact(
                    item_id=item_id,
                    kind=artifact.kind,
                    path=artifact.path,
                    width=artifact.width,
                    height=artifact.height,
                    duration_s=artifact.duration_s,
                    frame_time_s=artifact.frame_time_s,
                    model_version=artifact.model_version,
                )
            )
        for annotation in processed.annotations:
            db.add(
                AutoAnnotation(
                    item_id=item_id,
                    segment_start_s=annotation.segment_start_s,
                    segment_end_s=annotation.segment_end_s,
                    description=annotation.description,
                    embedding=annotation.embedding,
                    model=annotation.model,
                    prompt_version=annotation.prompt_version,
                )
            )
        for face in processed.faces:
            db.add(
                FaceObservation(
                    item_id=item_id,
                    frame_time_s=face.frame_time_s,
                    bbox_json=face.bbox_json,
                    det_score=face.det_score,
                    embedding=face.embedding,
                    model=face.model,
                )
            )
        fresh.capture_time = processed.capture_time
        fresh.capture_time_source = processed.capture_time_source
        fresh.media_type = processed.media_type
        fresh.visual_embedding = processed.visual_embedding
        fresh.model_versions_json = dict(processed.model_versions)
        fresh.status = DriveItemStatus.ready.value
        fresh.indexed_at = utcnow()
        fresh.last_error = None
        db.commit()
        return ProcessedResult(
            item_id=item_id,
            artifacts=list(processed.artifacts),
            annotation_count=len(processed.annotations),
            face_count=len(processed.faces),
            model_versions=dict(processed.model_versions),
        )
    except InvalidMediaError as exc:
        _cleanup_failure(
            db, artifacts, item_id, exc, permanent=True
        )
        raise
    except Exception as exc:
        _cleanup_failure(
            db, artifacts, item_id, exc, permanent=False
        )
        raise
