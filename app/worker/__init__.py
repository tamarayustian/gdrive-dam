"""Worker package: PostgreSQL job queue, derived artifacts and local analyzers."""

from __future__ import annotations

from app.worker.analyzer import (
    EMBEDDING_DIM,
    FACE_EMBEDDING_DIM,
    ArtifactUpload,
    BurstTransport,
    FaceDetection,
    FakeAnalyzer,
    LocalModelAnalyzer,
    MediaAnalyzer,
    ModelConfigurationError,
    l2_normalize,
    validate_embedding,
    validate_face_detections,
)
from app.worker.artifacts import (
    ALLOWED_KINDS,
    ALLOWED_SUFFIXES,
    ArtifactRecord,
    ArtifactStore,
    ArtifactTooLargeError,
    ArtifactValidationError,
)
from app.worker.queue import (
    DEFAULT_RETRY_BACKOFF_SECONDS,
    DEFAULT_STALE_SECONDS,
    STALE_LEASE_ERROR,
    InvalidJobStateError,
    JobNotFoundError,
    JobOwnershipError,
    JobQueue,
    JobQueueError,
)

__all__ = [
    "ALLOWED_KINDS",
    "ALLOWED_SUFFIXES",
    "ArtifactRecord",
    "ArtifactStore",
    "ArtifactTooLargeError",
    "ArtifactUpload",
    "ArtifactValidationError",
    "BurstTransport",
    "DEFAULT_RETRY_BACKOFF_SECONDS",
    "DEFAULT_STALE_SECONDS",
    "EMBEDDING_DIM",
    "FACE_EMBEDDING_DIM",
    "FaceDetection",
    "FakeAnalyzer",
    "InvalidJobStateError",
    "JobNotFoundError",
    "JobOwnershipError",
    "JobQueue",
    "JobQueueError",
    "LocalModelAnalyzer",
    "MediaAnalyzer",
    "ModelConfigurationError",
    "STALE_LEASE_ERROR",
    "l2_normalize",
    "validate_embedding",
    "validate_face_detections",
]
