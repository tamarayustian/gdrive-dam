"""Deterministic automatic candidate face clustering.

Detected face embeddings are grouped into unnamed ``candidate`` face clusters
during indexing (local pipeline and burst completion). This module is
deliberately internal-only: it never creates ``ChangeEvent`` rows, never names
or links clusters to master entities, and never touches tags or audience links.
Humans review and confirm/assign/ignore/split candidates later through
:mod:`app.services.entities`.

Only observations that pass the configured quality gates (minimum detection
score and minimum normalized bbox side fraction) become cluster members.
Faces below a gate remain normal ``face_observations`` rows and stay
inspectable in item detail, but are not suggested in People review.

New observations are compared by cosine similarity to the normalized centroid
of existing ``candidate`` clusters (confirmed/ignored clusters are never
extended automatically). Above ``face_cluster_similarity_threshold`` the
observation joins the best matching candidate; otherwise a new candidate
cluster is created. Processing order is deterministic: observations are
ordered by frame time and input order, and candidate clusters by
creation/id order.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import (
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
)


@dataclass(frozen=True)
class CandidateClusterSummary:
    clusters_created: int
    memberships_created: int
    observations_considered: int
    observations_skipped_quality: int
    observations_already_member: int


def _vector_values(values: Any) -> list[float] | None:
    if values is None:
        return None
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError):
        return None
    if not vector or any(not math.isfinite(value) for value in vector):
        return None
    return vector


def _normalize(vector: Sequence[float]) -> list[float] | None:
    if not vector or any(not math.isfinite(value) for value in vector):
        return None
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    return [value / norm for value in vector]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True))


def _bbox_width_height(bbox_json: Any) -> tuple[float, float] | None:
    if not isinstance(bbox_json, dict):
        return None
    width = bbox_json.get("w")
    height = bbox_json.get("h")
    if width is None or height is None:
        raw_bbox = bbox_json.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            width = raw_bbox[2]
            height = raw_bbox[3]
    if width is None or height is None or isinstance(width, bool) or isinstance(height, bool):
        return None
    try:
        width_f = float(width)
        height_f = float(height)
    except (TypeError, ValueError):
        return None
    if (
        not math.isfinite(width_f)
        or not math.isfinite(height_f)
        or width_f < 0.0
        or height_f < 0.0
    ):
        return None
    return width_f, height_f


def observation_passes_quality_gate(
    observation: FaceObservation,
    *,
    min_score: float,
    min_bbox_fraction: float,
) -> bool:
    try:
        score = float(observation.det_score)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(score) or score < min_score:
        return False
    dimensions = _bbox_width_height(observation.bbox_json)
    if dimensions is None:
        return False
    width, height = dimensions
    if min(width, height) < min_bbox_fraction:
        return False
    return True


def _ordered_observations(
    observations: Iterable[FaceObservation],
) -> list[FaceObservation]:
    indexed = list(enumerate(observations))
    indexed.sort(
        key=lambda pair: (
            0 if pair[1].frame_time_s is None else 1,
            float(pair[1].frame_time_s)
            if pair[1].frame_time_s is not None
            else 0.0,
            pair[0],
        )
    )
    return [observation for _, observation in indexed]


def assign_candidate_clusters(
    db: Session,
    observations: Sequence[FaceObservation],
    *,
    settings: Settings | None = None,
) -> CandidateClusterSummary:
    """Assign persisted face observations to unnamed candidate clusters.

    The caller owns the surrounding transaction and item row lock. Flushes new
    memberships/clusters but does not commit.
    """
    config = settings if settings is not None else get_settings()
    min_score = float(config.face_cluster_min_score)
    min_bbox_fraction = float(config.face_cluster_min_bbox_fraction)
    threshold = float(config.face_cluster_similarity_threshold)

    ordered = _ordered_observations(observations)
    if not ordered:
        return CandidateClusterSummary(0, 0, 0, 0, 0)
    db.flush()

    observation_ids = [observation.id for observation in ordered if observation.id is not None]
    existing_memberships = set(
        db.scalars(
            select(FaceClusterMember.observation_id).where(
                FaceClusterMember.observation_id.in_(observation_ids)
            )
        ).all()
    ) if observation_ids else set()

    candidate_clusters = list(
        db.scalars(
            select(FaceCluster)
            .where(FaceCluster.status == FaceClusterStatus.candidate.value)
            .order_by(FaceCluster.created_at.asc(), FaceCluster.id.asc())
        ).all()
    )
    cluster_ids = [cluster.id for cluster in candidate_clusters]
    centroid_sums: dict[uuid.UUID, list[float]] = {}
    centroid_counts: dict[uuid.UUID, int] = {}
    if cluster_ids:
        rows = db.execute(
            select(FaceClusterMember.cluster_id, FaceObservation.embedding)
            .join(
                FaceObservation,
                FaceObservation.id == FaceClusterMember.observation_id,
            )
            .where(FaceClusterMember.cluster_id.in_(cluster_ids))
            .order_by(
                FaceClusterMember.cluster_id.asc(),
                FaceObservation.id.asc(),
            )
        ).all()
        for cluster_id, raw_embedding in rows:
            vector = _normalize(_vector_values(raw_embedding) or [])
            if vector is None:
                continue
            current = centroid_sums.get(cluster_id)
            if current is None:
                centroid_sums[cluster_id] = vector
            else:
                if len(current) != len(vector):
                    continue
                for index, value in enumerate(vector):
                    current[index] += value
            centroid_counts[cluster_id] = centroid_counts.get(cluster_id, 0) + 1

    centroid_units: dict[uuid.UUID, list[float]] = {}
    for cluster_id, count in centroid_counts.items():
        if count <= 0:
            continue
        unit = _normalize(centroid_sums[cluster_id])
        if unit is not None:
            centroid_units[cluster_id] = unit

    clusters_created = 0
    memberships_created = 0
    skipped_quality = 0
    already_member = 0
    considered = 0

    for observation in ordered:
        if observation.id is None:
            db.flush()
        if observation.id in existing_memberships:
            already_member += 1
            continue
        considered += 1
        if not observation_passes_quality_gate(
            observation,
            min_score=min_score,
            min_bbox_fraction=min_bbox_fraction,
        ):
            skipped_quality += 1
            continue
        vector = _normalize(_vector_values(observation.embedding) or [])
        if vector is None:
            skipped_quality += 1
            continue

        best_cluster: FaceCluster | None = None
        best_similarity = -math.inf
        for cluster in candidate_clusters:
            centroid = centroid_units.get(cluster.id)
            if centroid is None:
                continue
            similarity = _dot(vector, centroid)
            if similarity > best_similarity:
                best_similarity = similarity
                best_cluster = cluster

        if best_cluster is not None and best_similarity >= threshold:
            cluster = best_cluster
        else:
            cluster = FaceCluster(
                status=FaceClusterStatus.candidate.value,
                suggested_entity_id=None,
                entity_id=None,
                created_by_id=None,
            )
            db.add(cluster)
            db.flush()
            candidate_clusters.append(cluster)
            clusters_created += 1

        db.add(
            FaceClusterMember(
                cluster_id=cluster.id,
                observation_id=observation.id,
            )
        )
        memberships_created += 1
        existing_memberships.add(observation.id)

        current = centroid_sums.get(cluster.id)
        if current is None or len(current) != len(vector):
            centroid_sums[cluster.id] = list(vector)
            centroid_counts[cluster.id] = 1
        else:
            for index, value in enumerate(vector):
                current[index] += value
            centroid_counts[cluster.id] = centroid_counts.get(cluster.id, 0) + 1
        unit = _normalize(centroid_sums[cluster.id])
        if unit is not None:
            centroid_units[cluster.id] = unit
        else:
            centroid_units.pop(cluster.id, None)

    db.flush()
    return CandidateClusterSummary(
        clusters_created=clusters_created,
        memberships_created=memberships_created,
        observations_considered=considered,
        observations_skipped_quality=skipped_quality,
        observations_already_member=already_member,
    )


def purge_face_cluster_memberships_for_item(
    db: Session, item_id: uuid.UUID
) -> int:
    """Remove cluster memberships for an item's observations before purge."""
    observation_ids = select(FaceObservation.id).where(
        FaceObservation.item_id == item_id
    )
    result = db.execute(
        delete(FaceClusterMember)
        .where(FaceClusterMember.observation_id.in_(observation_ids))
        .execution_options(synchronize_session=False)
    )
    return int(result.rowcount or 0)


def reap_empty_candidate_clusters(db: Session) -> int:
    """Delete candidate clusters that no longer have any observations.

    Confirmed and ignored clusters are human decisions and are never reaped.
    """
    db.flush()
    member_exists = (
        select(FaceClusterMember.cluster_id)
        .where(FaceClusterMember.cluster_id == FaceCluster.id)
        .exists()
    )
    empty = list(
        db.scalars(
            select(FaceCluster).where(
                FaceCluster.status == FaceClusterStatus.candidate.value,
                ~member_exists,
            )
        ).all()
    )
    for cluster in empty:
        db.delete(cluster)
    if empty:
        db.flush()
    return len(empty)


__all__ = [
    "CandidateClusterSummary",
    "assign_candidate_clusters",
    "observation_passes_quality_gate",
    "purge_face_cluster_memberships_for_item",
    "reap_empty_candidate_clusters",
]
