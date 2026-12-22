"""Hybrid natural-language and structured search over indexed Drive media.

Search is local-only: the caller injects a ``MediaAnalyzer`` for query text
embeddings (no network AI calls), and ranking fuses PostgreSQL full-text /
substring lexical matching over automatic descriptions and manual tag labels
with pgvector cosine similarity over annotation and visual embeddings.

The service is deliberately reusable by the token-scoped public viewer later:
``SearchQuery.scope_item_ids`` is an internal hard scope applied to the base
set before filtering, counting, ranking or paging.
"""

from __future__ import annotations

import math
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import quote

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import case, exists, func, literal_column, nulls_last, or_, select
from sqlalchemy.orm import Session

from app.models import (
    AutoAnnotation,
    DriveItem,
    DriveItemStatus,
    EntityAlias,
    EntityKind,
    EntityStatus,
    FaceCluster,
    FaceClusterMember,
    FaceClusterStatus,
    FaceObservation,
    ItemTag,
    ItemTagKind,
    MasterEntity,
    MediaArtifact,
    User,
)
from app.permissions import require_capability
from app.services.bbox import serialize_bbox
from app.worker.analyzer import EMBEDDING_DIM

# Hybrid rank-fusion weights. Lexical matches are always candidate matches (so
# unlabelled auto descriptions work out of the box) and semantic similarity
# contributes the rest of the score.
SEMANTIC_WEIGHT = 0.6
LEXICAL_WEIGHT = 0.4
SEMANTIC_MIN_SIMILARITY = 0.15
DEFAULT_PER_PAGE = 48
MAX_PER_PAGE = 100
MAX_PAGE = 10000
MAX_QUERY_LENGTH = 500
MAX_EVENT_TAGS = 32
MAX_ENTITY_FILTER_IDS = 100

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class SearchQueryFields(BaseModel):
    """Public search fields shared by the service query and HTTP API body."""

    model_config = ConfigDict(extra="forbid")

    q: str | None = Field(default=None, max_length=MAX_QUERY_LENGTH)
    person_ids: list[uuid.UUID] = Field(
        default_factory=list, max_length=MAX_ENTITY_FILTER_IDS
    )
    speaker_ids: list[uuid.UUID] = Field(
        default_factory=list, max_length=MAX_ENTITY_FILTER_IDS
    )
    ministry_group_ids: list[uuid.UUID] = Field(
        default_factory=list, max_length=MAX_ENTITY_FILTER_IDS
    )
    event_tags: list[str] = Field(
        default_factory=list, max_length=MAX_EVENT_TAGS
    )
    media_type: Literal["photo", "video"] | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None
    page: int = Field(default=1, ge=1, le=MAX_PAGE)
    per_page: int = Field(default=DEFAULT_PER_PAGE, ge=1, le=MAX_PER_PAGE)

    @field_validator("q")
    @classmethod
    def _normalize_q(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("event_tags")
    @classmethod
    def _normalize_event_tags(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in value:
            cleaned = raw.strip().lower() if isinstance(raw, str) else ""
            if cleaned and cleaned not in seen:
                normalized.append(cleaned)
                seen.add(cleaned)
        return normalized

    @field_validator("date_from", "date_to")
    @classmethod
    def _to_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _validate_date_range(self) -> "SearchQueryFields":
        if (
            self.date_from is not None
            and self.date_to is not None
            and self.date_from > self.date_to
        ):
            raise ValueError("date_from must not be after date_to")
        return self


class SearchQuery(SearchQueryFields):
    """Internal search query; ``scope_item_ids`` is never accepted from clients."""

    scope_item_ids: set[uuid.UUID] | None = Field(default=None, exclude=True)


@dataclass
class SearchHit:
    item: DriveItem
    score: float
    matched_description: str | None = None
    matched_frame_time_s: float | None = None
    matched_tags: list[str] = field(default_factory=list)


@dataclass
class SearchPage:
    items: list[SearchHit]
    total: int
    page: int
    per_page: int

    @property
    def has_more(self) -> bool:
        return self.page * self.per_page < self.total


# ---------------------------------------------------------------------------
# Entity resolution
# ---------------------------------------------------------------------------


def _load_entity_maps(
    db: Session,
) -> tuple[dict[uuid.UUID, MasterEntity], dict[uuid.UUID, MasterEntity | None]]:
    entities = list(db.scalars(select(MasterEntity)).all())
    by_id = {entity.id: entity for entity in entities}

    def resolve_one(entity_id: uuid.UUID) -> MasterEntity | None:
        seen: set[uuid.UUID] = set()
        current = by_id.get(entity_id)
        while current is not None:
            if current.id in seen:
                return None
            seen.add(current.id)
            if current.status == EntityStatus.merged.value:
                if current.merged_into_id is None:
                    return None
                current = by_id.get(current.merged_into_id)
                continue
            if current.status != EntityStatus.active.value:
                return None
            return current
        return None

    resolved = {entity.id: resolve_one(entity.id) for entity in entities}
    return by_id, resolved


def _resolve_requested_entities(
    resolved: dict[uuid.UUID, MasterEntity | None],
    requested_ids: list[uuid.UUID],
    kind: EntityKind,
) -> set[uuid.UUID] | None:
    """Resolve requested ids to canonical active entities of ``kind``.

    Returns all entity ids (canonical plus merged sources) that resolve to a
    requested canonical entity. Returns an empty set when no requested id
    resolves, which must yield an empty result set rather than widening.
    """
    targets: set[uuid.UUID] = set()
    for entity_id in requested_ids:
        canonical = resolved.get(entity_id)
        if canonical is not None and canonical.kind == kind.value:
            targets.add(canonical.id)
    if not targets:
        return set()
    return {
        entity_id
        for entity_id, canonical in resolved.items()
        if canonical is not None
        and canonical.kind == kind.value
        and canonical.id in targets
    }


def _entity_text_match_ids(
    db: Session, q_lower: str, query_tokens: set[str]
) -> set[uuid.UUID]:
    """Return all entity ids (canonical and merged sources) whose active
    canonical name or accumulated alias matches free-text query terms.

    Only active canonical entities and their aliases are considered; merged
    source names are treated as aliases so old names remain searchable. Face
    clusters only contribute when confirmed via the SQL condition below.
    """
    by_id, resolved = _load_entity_maps(db)
    if not by_id:
        return set()
    aliases_by_canonical: dict[uuid.UUID, set[str]] = defaultdict(set)
    for row in db.scalars(select(EntityAlias)).all():
        canonical = resolved.get(row.entity_id)
        if canonical is not None:
            aliases_by_canonical[canonical.id].add(row.alias)
    terms_by_canonical: dict[uuid.UUID, set[str]] = defaultdict(set)
    for entity_id, canonical in resolved.items():
        if canonical is None:
            continue
        entity = by_id.get(entity_id)
        if entity is not None and entity.name.strip():
            terms_by_canonical[canonical.id].add(entity.name)
        terms_by_canonical[canonical.id].update(
            aliases_by_canonical.get(canonical.id, set())
        )
    matching_canonical_ids = {
        canonical_id
        for canonical_id, terms in terms_by_canonical.items()
        if any(
            _tag_matches_query(term, q_lower, query_tokens) for term in terms
        )
    }
    if not matching_canonical_ids:
        return set()
    return {
        entity_id
        for entity_id, canonical in resolved.items()
        if canonical is not None and canonical.id in matching_canonical_ids
    }


def _entity_text_match_condition(matching_entity_ids: set[uuid.UUID]):
    ids = list(matching_entity_ids)
    tag_match = exists(
        select(ItemTag.id)
        .where(
            ItemTag.item_id == DriveItem.id,
            ItemTag.kind.in_(
                [
                    ItemTagKind.person.value,
                    ItemTagKind.speaker.value,
                    ItemTagKind.ministry_group.value,
                ]
            ),
            ItemTag.entity_id.in_(ids),
        )
        .correlate(DriveItem)
    )
    cluster_match = exists(
        select(FaceClusterMember.observation_id)
        .select_from(FaceClusterMember)
        .join(
            FaceObservation,
            FaceObservation.id == FaceClusterMember.observation_id,
        )
        .join(FaceCluster, FaceCluster.id == FaceClusterMember.cluster_id)
        .where(
            FaceObservation.item_id == DriveItem.id,
            FaceCluster.status == FaceClusterStatus.confirmed.value,
            FaceCluster.entity_id.in_(ids),
        )
        .correlate(DriveItem)
    )
    return or_(tag_match, cluster_match)


def _entity_filter_condition(
    kind: EntityKind, matching_entity_ids: set[uuid.UUID]
):
    tag_match = (
        exists(
            select(ItemTag.id)
            .where(
                ItemTag.item_id == DriveItem.id,
                ItemTag.kind == kind.value,
                ItemTag.entity_id.in_(matching_entity_ids),
            )
            .correlate(DriveItem)
        )
    )
    if kind == EntityKind.person:
        cluster_match = exists(
            select(FaceClusterMember.observation_id)
            .select_from(FaceClusterMember)
            .join(
                FaceObservation,
                FaceObservation.id == FaceClusterMember.observation_id,
            )
            .join(
                FaceCluster,
                FaceCluster.id == FaceClusterMember.cluster_id,
            )
            .where(
                FaceObservation.item_id == DriveItem.id,
                FaceCluster.status == FaceClusterStatus.confirmed.value,
                FaceCluster.entity_id.in_(matching_entity_ids),
            )
            .correlate(DriveItem)
        )
        return or_(tag_match, cluster_match)
    return tag_match


# ---------------------------------------------------------------------------
# Lexical / semantic scoring helpers
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(text.lower()) if token]


def _text_lexical_score(text: str, query_lower: str, query_tokens: set[str]) -> float:
    if not text:
        return 0.0
    lower = text.lower()
    if lower == query_lower or query_lower in lower:
        return 1.0
    if not query_tokens:
        return 0.0
    text_tokens = set(_tokenize(lower))
    overlap = len(query_tokens & text_tokens)
    if overlap == 0:
        return 0.0
    if overlap == len(query_tokens):
        return 0.8
    return 0.4 * (overlap / len(query_tokens))


def _tag_matches_query(label: str, query_lower: str, query_tokens: set[str]) -> bool:
    lower = label.lower().strip()
    if not lower:
        return False
    if lower == query_lower or query_lower in lower:
        return True
    label_tokens = set(_tokenize(lower))
    return bool(query_tokens & label_tokens)


def _cosine_similarity(left: Any, right: Any) -> float:
    if left is None or right is None:
        return 0.0
    try:
        left_values = [float(value) for value in left]
        right_values = [float(value) for value in right]
    except (TypeError, ValueError):
        return 0.0
    if not left_values or len(left_values) != len(right_values):
        return 0.0
    dot = sum(a * b for a, b in zip(left_values, right_values, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left_values))
    right_norm = math.sqrt(sum(b * b for b in right_values))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _query_embedding(analyzer: Any, q: str) -> list[float]:
    vector = analyzer.embed_text(q)
    values = [float(value) for value in vector]
    if len(values) != EMBEDDING_DIM:
        raise ValueError(
            f"query embedding must have dimension {EMBEDDING_DIM}, got {len(values)}"
        )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("query embedding must be finite")
    return values


# ---------------------------------------------------------------------------
# Search service
# ---------------------------------------------------------------------------


class SearchService:
    def __init__(self, db: Session, analyzer: Any) -> None:
        self.db = db
        self.analyzer = analyzer

    def search(self, query: SearchQuery, actor: User | None = None) -> SearchPage:
        if actor is None:
            # The token-scoped public viewer has no user session. Unscoped
            # anonymous searches are never allowed; a hard scope (including an
            # empty set) must be supplied by the trusted caller.
            if query.scope_item_ids is None:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "code": "forbidden",
                        "message": "Missing required capability: use_library",
                    },
                )
        else:
            require_capability("use_library", actor)

        if query.scope_item_ids is not None and not query.scope_item_ids:
            return SearchPage(
                items=[], total=0, page=query.page, per_page=query.per_page
            )

        conditions: list[Any] = [DriveItem.status == DriveItemStatus.ready.value]
        if query.scope_item_ids is not None:
            conditions.append(DriveItem.id.in_(list(query.scope_item_ids)))

        if query.person_ids or query.speaker_ids or query.ministry_group_ids:
            _, resolved_entities = _load_entity_maps(self.db)
            entity_filters: list[tuple[EntityKind, list[uuid.UUID]]] = [
                (EntityKind.person, query.person_ids),
                (EntityKind.speaker, query.speaker_ids),
                (EntityKind.ministry_group, query.ministry_group_ids),
            ]
            for kind, requested_ids in entity_filters:
                if not requested_ids:
                    continue
                matching_ids = _resolve_requested_entities(
                    resolved_entities, requested_ids, kind
                )
                if not matching_ids:
                    return SearchPage(
                        items=[], total=0, page=query.page, per_page=query.per_page
                    )
                conditions.append(_entity_filter_condition(kind, matching_ids))

        if query.event_tags:
            conditions.append(
                exists(
                    select(ItemTag.id)
                    .where(
                        ItemTag.item_id == DriveItem.id,
                        ItemTag.kind == ItemTagKind.event.value,
                        func.lower(func.trim(ItemTag.label)).in_(query.event_tags),
                    )
                    .correlate(DriveItem)
                )
            )
        if query.media_type is not None:
            conditions.append(DriveItem.media_type == query.media_type)
        if query.date_from is not None:
            conditions.append(DriveItem.capture_time.is_not(None))
            conditions.append(DriveItem.capture_time >= query.date_from)
        if query.date_to is not None:
            conditions.append(DriveItem.capture_time.is_not(None))
            conditions.append(DriveItem.capture_time <= query.date_to)

        if query.q is None:
            return self._search_without_text(query, conditions)
        return self._search_with_text(query, conditions)

    def _empty_page(self, query: SearchQuery) -> SearchPage:
        return SearchPage(
            items=[], total=0, page=query.page, per_page=query.per_page
        )

    def _search_without_text(
        self, query: SearchQuery, conditions: list[Any]
    ) -> SearchPage:
        total = (
            self.db.scalar(
                select(func.count()).select_from(DriveItem).where(*conditions)
            )
            or 0
        )
        offset = (query.page - 1) * query.per_page
        item_ids = list(
            self.db.scalars(
                select(DriveItem.id)
                .where(*conditions)
                .order_by(
                    nulls_last(DriveItem.capture_time.desc()),
                    nulls_last(DriveItem.indexed_at.desc()),
                    DriveItem.id.asc(),
                )
                .offset(offset)
                .limit(query.per_page)
            ).all()
        )
        if not item_ids:
            return SearchPage(
                items=[], total=int(total), page=query.page, per_page=query.per_page
            )
        items_by_id = {
            item.id: item
            for item in self.db.scalars(
                select(DriveItem)
                .where(DriveItem.id.in_(item_ids))
                .execution_options(populate_existing=True)
            ).all()
        }
        hits = [
            SearchHit(item=items_by_id[item_id], score=0.0)
            for item_id in item_ids
            if item_id in items_by_id
        ]
        return SearchPage(
            items=hits, total=int(total), page=query.page, per_page=query.per_page
        )

    def _search_with_text(
        self, query: SearchQuery, conditions: list[Any]
    ) -> SearchPage:
        assert query.q is not None
        q_text = query.q
        q_lower = q_text.lower()
        query_vector = _query_embedding(self.analyzer, q_text)
        query_tokens = set(_tokenize(q_lower))
        entity_match_ids = _entity_text_match_ids(self.db, q_lower, query_tokens)
        entity_match_condition = (
            _entity_text_match_condition(entity_match_ids)
            if entity_match_ids
            else None
        )

        regconfig = literal_column("'simple'")
        ann_tsv = func.to_tsvector(regconfig, AutoAnnotation.description)
        ann_tsq = func.plainto_tsquery(regconfig, q_text)
        ann_match = ann_tsv.bool_op("@@")(ann_tsq)
        ann_rank = func.ts_rank_cd(ann_tsv, ann_tsq)
        ann_lex_expr = case(
            (
                func.lower(AutoAnnotation.description) == q_lower,
                1.0,
            ),
            (
                func.strpos(func.lower(AutoAnnotation.description), q_lower) > 0,
                1.0,
            ),
            (
                ann_match,
                func.least(1.0, func.greatest(0.5, ann_rank)),
            ),
            else_=0.0,
        )

        tag_tsv = func.to_tsvector(regconfig, ItemTag.label)
        tag_tsq = func.plainto_tsquery(regconfig, q_text)
        tag_match = tag_tsv.bool_op("@@")(tag_tsq)
        tag_rank = func.ts_rank_cd(tag_tsv, tag_tsq)
        tag_lex_expr = case(
            (
                func.lower(func.trim(ItemTag.label)) == q_lower,
                1.0,
            ),
            (
                func.strpos(func.lower(ItemTag.label), q_lower) > 0,
                0.9,
            ),
            (
                tag_match,
                func.least(1.0, func.greatest(0.5, tag_rank)),
            ),
            else_=0.0,
        )

        ann_lex_sq = (
            select(func.max(ann_lex_expr))
            .where(AutoAnnotation.item_id == DriveItem.id)
            .correlate(DriveItem)
            .scalar_subquery()
        )
        ann_sim_sq = (
            select(
                func.max(
                    1.0 - AutoAnnotation.embedding.cosine_distance(query_vector)
                )
            )
            .where(AutoAnnotation.item_id == DriveItem.id)
            .correlate(DriveItem)
            .scalar_subquery()
        )
        tag_lex_sq = (
            select(func.max(tag_lex_expr))
            .where(ItemTag.item_id == DriveItem.id)
            .correlate(DriveItem)
            .scalar_subquery()
        )
        visual_sim_expr = case(
            (
                DriveItem.visual_embedding.is_not(None),
                1.0 - DriveItem.visual_embedding.cosine_distance(query_vector),
            ),
            else_=0.0,
        )

        ann_lex = func.coalesce(ann_lex_sq, 0.0)
        tag_lex = func.coalesce(tag_lex_sq, 0.0)
        ann_sim = func.greatest(func.coalesce(ann_sim_sq, 0.0), 0.0)
        visual_sim = func.greatest(func.coalesce(visual_sim_expr, 0.0), 0.0)
        match_conditions = [
            ann_lex > 0.0,
            tag_lex > 0.0,
            ann_sim >= SEMANTIC_MIN_SIMILARITY,
            visual_sim >= SEMANTIC_MIN_SIMILARITY,
        ]
        if entity_match_condition is not None:
            entity_lex = case((entity_match_condition, 0.9), else_=0.0)
            lexical_score = func.greatest(ann_lex, tag_lex, entity_lex)
            match_conditions.append(entity_lex > 0.0)
        else:
            lexical_score = func.greatest(ann_lex, tag_lex)
        semantic_score = func.greatest(ann_sim, visual_sim)
        score_expr = (
            SEMANTIC_WEIGHT * semantic_score + LEXICAL_WEIGHT * lexical_score
        )
        match_condition = or_(*match_conditions)

        ranked = (
            select(
                DriveItem.id.label("item_id"),
                score_expr.label("score"),
                DriveItem.indexed_at.label("indexed_at"),
            )
            .where(*conditions, match_condition)
            .subquery()
        )
        total = (
            self.db.scalar(select(func.count()).select_from(ranked)) or 0
        )
        offset = (query.page - 1) * query.per_page
        rows = self.db.execute(
            select(ranked.c.item_id, ranked.c.score)
            .order_by(
                ranked.c.score.desc(),
                nulls_last(ranked.c.indexed_at.desc()),
                ranked.c.item_id.asc(),
            )
            .offset(offset)
            .limit(query.per_page)
        ).all()
        item_ids = [row.item_id for row in rows]
        if not item_ids:
            return SearchPage(
                items=[], total=int(total), page=query.page, per_page=query.per_page
            )

        score_by_id = {row.item_id: float(row.score or 0.0) for row in rows}
        items_by_id = {
            item.id: item
            for item in self.db.scalars(
                select(DriveItem)
                .where(DriveItem.id.in_(item_ids))
                .execution_options(populate_existing=True)
            ).all()
        }
        annotations_by_item: dict[uuid.UUID, list[AutoAnnotation]] = defaultdict(list)
        for annotation in self.db.scalars(
            select(AutoAnnotation)
            .where(AutoAnnotation.item_id.in_(item_ids))
            .order_by(
                nulls_last(AutoAnnotation.segment_start_s.asc()),
                AutoAnnotation.id.asc(),
            )
        ).all():
            annotations_by_item[annotation.item_id].append(annotation)
        tags_by_item: dict[uuid.UUID, list[ItemTag]] = defaultdict(list)
        for tag in self.db.scalars(
            select(ItemTag)
            .where(ItemTag.item_id.in_(item_ids))
            .order_by(ItemTag.kind.asc(), ItemTag.label.asc(), ItemTag.id.asc())
        ).all():
            tags_by_item[tag.item_id].append(tag)

        hits: list[SearchHit] = []
        for item_id in item_ids:
            item = items_by_id.get(item_id)
            if item is None:
                continue
            annotations = annotations_by_item.get(item_id, [])
            best_annotation: AutoAnnotation | None = None
            best_annotation_score = -1.0
            best_annotation_lexical = 0.0
            for annotation in annotations:
                lexical = _text_lexical_score(
                    annotation.description, q_lower, query_tokens
                )
                similarity = _cosine_similarity(annotation.embedding, query_vector)
                combined = 2.0 * lexical + max(0.0, similarity)
                if combined > best_annotation_score:
                    best_annotation_score = combined
                    best_annotation = annotation
                    best_annotation_lexical = lexical
            matched_description: str | None = None
            matched_frame_time_s: float | None = None
            if best_annotation is not None:
                annotation_similarity = _cosine_similarity(
                    best_annotation.embedding, query_vector
                )
                if (
                    best_annotation_lexical > 0.0
                    or annotation_similarity >= SEMANTIC_MIN_SIMILARITY
                ):
                    matched_description = best_annotation.description
                    matched_frame_time_s = best_annotation.segment_start_s
            matched_tags = [
                tag.label.strip()
                for tag in tags_by_item.get(item_id, [])
                if _tag_matches_query(tag.label, q_lower, query_tokens)
            ]
            hits.append(
                SearchHit(
                    item=item,
                    score=score_by_id.get(item_id, 0.0),
                    matched_description=matched_description,
                    matched_frame_time_s=matched_frame_time_s,
                    matched_tags=matched_tags,
                )
            )
        return SearchPage(
            items=hits, total=int(total), page=query.page, per_page=query.per_page
        )


# ---------------------------------------------------------------------------
# Public-safe response builder
# ---------------------------------------------------------------------------


@dataclass
class ItemViewContext:
    tags: dict[uuid.UUID, list[ItemTag]]
    artifacts: dict[uuid.UUID, list[MediaArtifact]]
    faces: dict[uuid.UUID, list[tuple[FaceObservation, FaceCluster | None]]]
    entities_by_id: dict[uuid.UUID, MasterEntity]
    resolved_entities: dict[uuid.UUID, MasterEntity | None]


def _drive_url(drive_file_id: str) -> str:
    return f"https://drive.google.com/file/d/{quote(drive_file_id, safe='')}/view"


def _item_urls(item: DriveItem) -> dict[str, str]:
    base = f"/api/items/{item.id}"
    return {
        "drive_url": _drive_url(item.drive_file_id),
        "thumbnail_url": f"{base}/thumbnail",
        "stream_url": f"{base}/stream",
        "download_url": f"{base}/download",
    }


def build_item_context(
    db: Session, items: list[DriveItem] | list[uuid.UUID], *, with_faces: bool = False
) -> ItemViewContext:
    item_ids = [item.id if isinstance(item, DriveItem) else item for item in items]
    unique_ids = list(dict.fromkeys(item_ids))
    entities_by_id, resolved_entities = _load_entity_maps(db)
    context = ItemViewContext(
        tags=defaultdict(list),
        artifacts=defaultdict(list),
        faces=defaultdict(list),
        entities_by_id=entities_by_id,
        resolved_entities=resolved_entities,
    )
    if not unique_ids:
        return context
    for tag in db.scalars(
        select(ItemTag)
        .where(ItemTag.item_id.in_(unique_ids))
        .order_by(ItemTag.kind.asc(), ItemTag.label.asc(), ItemTag.id.asc())
    ).all():
        context.tags[tag.item_id].append(tag)
    for artifact in db.scalars(
        select(MediaArtifact)
        .where(MediaArtifact.item_id.in_(unique_ids))
        .order_by(MediaArtifact.kind.asc(), MediaArtifact.path.asc())
    ).all():
        context.artifacts[artifact.item_id].append(artifact)
    if with_faces:
        rows = db.execute(
            select(FaceObservation, FaceCluster)
            .outerjoin(
                FaceClusterMember,
                FaceClusterMember.observation_id == FaceObservation.id,
            )
            .outerjoin(FaceCluster, FaceCluster.id == FaceClusterMember.cluster_id)
            .where(FaceObservation.item_id.in_(unique_ids))
            .order_by(
                nulls_last(FaceObservation.frame_time_s.asc()),
                FaceObservation.id.asc(),
            )
        ).all()
        for observation, cluster in rows:
            context.faces[observation.item_id].append((observation, cluster))
    return context


def _resolved_tag_entries(
    context: ItemViewContext, item_id: uuid.UUID
) -> tuple[list[dict[str, str]], set[str], set[str], set[str], set[str]]:
    tags: list[dict[str, str]] = []
    seen_tags: set[tuple[str, str]] = set()
    people: set[str] = set()
    speakers: set[str] = set()
    groups: set[str] = set()
    events: set[str] = set()
    entity_kinds = {
        ItemTagKind.person.value,
        ItemTagKind.speaker.value,
        ItemTagKind.ministry_group.value,
    }
    for tag in context.tags.get(item_id, []):
        label = tag.label.strip()
        if not label and tag.kind not in entity_kinds:
            continue
        if tag.kind in entity_kinds:
            canonical = (
                context.resolved_entities.get(tag.entity_id)
                if tag.entity_id is not None
                else None
            )
            if (
                canonical is None
                or canonical.status != EntityStatus.active.value
                or canonical.kind != tag.kind
            ):
                # Unresolved/merged-without-target entity mappings are never
                # exposed as confirmed names.
                continue
            label = canonical.name
        key = (tag.kind, label)
        if key not in seen_tags:
            tags.append({"kind": tag.kind, "label": label})
            seen_tags.add(key)
        if tag.kind == ItemTagKind.person.value:
            people.add(label)
        elif tag.kind == ItemTagKind.speaker.value:
            speakers.add(label)
        elif tag.kind == ItemTagKind.ministry_group.value:
            groups.add(label)
        elif tag.kind == ItemTagKind.event.value:
            events.add(label)

    # Only confirmed face clusters with an active canonical person contribute
    # a person name; candidates/ignored clusters remain unnamed.
    for _, cluster in context.faces.get(item_id, []):
        if cluster is None or cluster.status != FaceClusterStatus.confirmed.value:
            continue
        if cluster.entity_id is None:
            continue
        canonical = context.resolved_entities.get(cluster.entity_id)
        if (
            canonical is not None
            and canonical.status == EntityStatus.active.value
            and canonical.kind == EntityKind.person.value
        ):
            people.add(canonical.name)
    return tags, people, speakers, groups, events


def _item_duration(context: ItemViewContext, item_id: uuid.UUID) -> float | None:
    artifacts = context.artifacts.get(item_id, [])
    for kind in ("video_proxy", "poster"):
        for artifact in artifacts:
            if artifact.kind == kind and artifact.duration_s is not None:
                return float(artifact.duration_s)
    for artifact in artifacts:
        if artifact.duration_s is not None:
            return float(artifact.duration_s)
    return None


def serialize_item(item: DriveItem, context: ItemViewContext) -> dict[str, Any]:
    tags, people, speakers, groups, events = _resolved_tag_entries(context, item.id)
    payload: dict[str, Any] = {
        "id": str(item.id),
        "drive_file_id": item.drive_file_id,
        "name": item.name,
        "mime": item.mime,
        "media_type": item.media_type,
        "capture_time": item.capture_time.isoformat() if item.capture_time else None,
        "duration_s": _item_duration(context, item.id),
        **_item_urls(item),
        "tags": tags,
        "people": sorted(people),
        "speakers": sorted(speakers),
        "groups": sorted(groups),
        "events": sorted(events),
    }
    return payload


def _artifact_url(item: DriveItem, artifact: MediaArtifact) -> str | None:
    if artifact.kind in {"thumbnail", "poster"}:
        return f"/api/items/{item.id}/thumbnail"
    if artifact.kind == "video_proxy":
        return f"/api/items/{item.id}/stream"
    return None


def serialize_item_detail(db: Session, item: DriveItem) -> dict[str, Any]:
    context = build_item_context(db, [item], with_faces=True)
    payload = serialize_item(item, context)
    annotations = db.scalars(
        select(AutoAnnotation)
        .where(AutoAnnotation.item_id == item.id)
        .order_by(
            nulls_last(AutoAnnotation.segment_start_s.asc()),
            AutoAnnotation.id.asc(),
        )
    ).all()
    payload.update(
        {
            "size_bytes": item.size_bytes,
            "capture_time_source": item.capture_time_source,
            "created_time": item.created_time.isoformat()
            if item.created_time
            else None,
            "modified_time": item.modified_time.isoformat()
            if item.modified_time
            else None,
            "indexed_at": item.indexed_at.isoformat() if item.indexed_at else None,
            "annotations": [
                {
                    "id": str(annotation.id),
                    "description": annotation.description,
                    "segment_start_s": annotation.segment_start_s,
                    "segment_end_s": annotation.segment_end_s,
                    "model": annotation.model,
                    "prompt_version": annotation.prompt_version,
                    "advisory": True,
                }
                for annotation in annotations
            ],
            "faces": [
                {
                    "id": str(observation.id),
                    "frame_time_s": observation.frame_time_s,
                    "bbox": serialize_bbox(observation.bbox_json),
                    "det_score": observation.det_score,
                    "model": observation.model,
                    "cluster_status": cluster.status if cluster is not None else None,
                    "confirmed_person": _confirmed_face_name(context, cluster),
                }
                for observation, cluster in context.faces.get(item.id, [])
            ],
            "artifacts": [
                {
                    "kind": artifact.kind,
                    "width": artifact.width,
                    "height": artifact.height,
                    "duration_s": artifact.duration_s,
                    "frame_time_s": artifact.frame_time_s,
                    "model_version": artifact.model_version,
                    "url": _artifact_url(item, artifact),
                }
                for artifact in context.artifacts.get(item.id, [])
            ],
        }
    )
    return payload


def _confirmed_face_name(
    context: ItemViewContext, cluster: FaceCluster | None
) -> str | None:
    if cluster is None or cluster.status != FaceClusterStatus.confirmed.value:
        return None
    if cluster.entity_id is None:
        return None
    canonical = context.resolved_entities.get(cluster.entity_id)
    if (
        canonical is None
        or canonical.status != EntityStatus.active.value
        or canonical.kind != EntityKind.person.value
    ):
        return None
    return canonical.name


def serialize_search_page(db: Session, page: SearchPage) -> dict[str, Any]:
    items = [hit.item for hit in page.items]
    context = build_item_context(db, items, with_faces=True)
    serialized_items: list[dict[str, Any]] = []
    for hit in page.items:
        payload = serialize_item(hit.item, context)
        payload.update(
            {
                "score": hit.score,
                "matched_description": hit.matched_description,
                "matched_frame_time_s": hit.matched_frame_time_s,
                "matched_tags": list(hit.matched_tags),
            }
        )
        serialized_items.append(payload)
    return {
        "items": serialized_items,
        "total": page.total,
        "page": page.page,
        "per_page": page.per_page,
    }


def _public_item_urls(
    item: DriveItem, public_base: str, download_enabled: bool
) -> dict[str, str | None]:
    base = f"{public_base}/items/{item.id}"
    return {
        "thumbnail_url": f"{base}/thumbnail",
        "stream_url": f"{base}/stream",
        "download_url": f"{base}/download" if download_enabled else None,
    }


def _public_item_payload(
    item: DriveItem,
    context: ItemViewContext,
    *,
    public_base: str,
    download_enabled: bool,
) -> dict[str, Any]:
    tags, people, speakers, groups, events = _resolved_tag_entries(context, item.id)
    return {
        "id": str(item.id),
        "name": item.name,
        "mime": item.mime,
        "media_type": item.media_type,
        "capture_time": item.capture_time.isoformat() if item.capture_time else None,
        "duration_s": _item_duration(context, item.id),
        **_public_item_urls(item, public_base, download_enabled),
        "tags": tags,
        "people": sorted(people),
        "speakers": sorted(speakers),
        "groups": sorted(groups),
        "events": sorted(events),
    }


def serialize_public_items(
    db: Session,
    items: list[DriveItem],
    *,
    public_base: str,
    download_enabled: bool,
) -> list[dict[str, Any]]:
    context = build_item_context(db, items, with_faces=True)
    return [
        _public_item_payload(
            item,
            context,
            public_base=public_base,
            download_enabled=download_enabled,
        )
        for item in items
    ]


def serialize_public_search_page(
    db: Session,
    page: SearchPage,
    *,
    public_base: str,
    download_enabled: bool,
) -> dict[str, Any]:
    items = [hit.item for hit in page.items]
    context = build_item_context(db, items, with_faces=True)
    serialized_items: list[dict[str, Any]] = []
    for hit in page.items:
        payload = _public_item_payload(
            hit.item,
            context,
            public_base=public_base,
            download_enabled=download_enabled,
        )
        safe_tag_labels = {tag["label"] for tag in payload["tags"]}
        payload.update(
            {
                "score": hit.score,
                "matched_description": hit.matched_description,
                "matched_frame_time_s": hit.matched_frame_time_s,
                "matched_tags": [
                    label for label in hit.matched_tags if label in safe_tag_labels
                ],
            }
        )
        serialized_items.append(payload)
    return {
        "items": serialized_items,
        "total": page.total,
        "page": page.page,
        "per_page": page.per_page,
        "has_more": page.has_more,
    }


def serialize_public_item_detail(
    db: Session,
    item: DriveItem,
    *,
    public_base: str,
    download_enabled: bool,
) -> dict[str, Any]:
    context = build_item_context(db, [item], with_faces=True)
    payload = _public_item_payload(
        item,
        context,
        public_base=public_base,
        download_enabled=download_enabled,
    )
    annotations = db.scalars(
        select(AutoAnnotation)
        .where(AutoAnnotation.item_id == item.id)
        .order_by(
            nulls_last(AutoAnnotation.segment_start_s.asc()),
            AutoAnnotation.id.asc(),
        )
    ).all()
    base = f"{public_base}/items/{item.id}"
    payload.update(
        {
            "size_bytes": item.size_bytes,
            "capture_time_source": item.capture_time_source,
            "created_time": item.created_time.isoformat()
            if item.created_time
            else None,
            "modified_time": item.modified_time.isoformat()
            if item.modified_time
            else None,
            "indexed_at": item.indexed_at.isoformat() if item.indexed_at else None,
            "annotations": [
                {
                    "id": str(annotation.id),
                    "description": annotation.description,
                    "segment_start_s": annotation.segment_start_s,
                    "segment_end_s": annotation.segment_end_s,
                    "advisory": True,
                }
                for annotation in annotations
            ],
            "faces": [
                {
                    "id": str(observation.id),
                    "frame_time_s": observation.frame_time_s,
                    "bbox": serialize_bbox(observation.bbox_json),
                    "det_score": observation.det_score,
                    "cluster_status": cluster.status if cluster is not None else None,
                    "confirmed_person": _confirmed_face_name(context, cluster),
                }
                for observation, cluster in context.faces.get(item.id, [])
            ],
            "artifacts": [
                {
                    "kind": artifact.kind,
                    "width": artifact.width,
                    "height": artifact.height,
                    "duration_s": artifact.duration_s,
                    "frame_time_s": artifact.frame_time_s,
                    "url": (
                        f"{base}/thumbnail"
                        if artifact.kind in {"thumbnail", "poster"}
                        else f"{base}/stream"
                        if artifact.kind == "video_proxy"
                        else None
                    ),
                }
                for artifact in context.artifacts.get(item.id, [])
            ],
        }
    )
    return payload


def serialize_public_facets(
    db: Session, item_ids: set[uuid.UUID] | list[uuid.UUID]
) -> dict[str, Any]:
    """Return safe snapshot-scoped filter facets for the public gallery.

    Only active canonical entities actually referenced by ready snapshot items
    (mapped tags or confirmed face clusters) appear; candidates, merged
    sources, aliases, outside items and library-wide counts are never exposed.
    """

    empty: dict[str, Any] = {
        "people": [],
        "speakers": [],
        "ministry_groups": [],
        "event_tags": [],
    }
    ids = list(dict.fromkeys(item_ids))
    if not ids:
        return empty

    _, resolved = _load_entity_maps(db)
    entity_buckets: dict[str, dict[uuid.UUID, MasterEntity]] = {
        EntityKind.person.value: {},
        EntityKind.speaker.value: {},
        EntityKind.ministry_group.value: {},
    }
    event_labels: dict[str, str] = {}
    tags = db.scalars(
        select(ItemTag).where(
            ItemTag.item_id.in_(ids),
            ItemTag.kind.in_(
                [
                    ItemTagKind.person.value,
                    ItemTagKind.speaker.value,
                    ItemTagKind.ministry_group.value,
                    ItemTagKind.event.value,
                ]
            ),
        )
    ).all()
    for tag in tags:
        if tag.kind == ItemTagKind.event.value:
            label = tag.label.strip()
            if label:
                event_labels.setdefault(label.casefold(), label)
            continue
        if tag.entity_id is None:
            continue
        canonical = resolved.get(tag.entity_id)
        if (
            canonical is None
            or canonical.status != EntityStatus.active.value
            or canonical.kind != tag.kind
        ):
            continue
        entity_buckets[tag.kind][canonical.id] = canonical

    cluster_entity_ids = db.scalars(
        select(FaceCluster.entity_id)
        .join(FaceClusterMember, FaceClusterMember.cluster_id == FaceCluster.id)
        .join(
            FaceObservation,
            FaceObservation.id == FaceClusterMember.observation_id,
        )
        .where(
            FaceObservation.item_id.in_(ids),
            FaceCluster.status == FaceClusterStatus.confirmed.value,
            FaceCluster.entity_id.is_not(None),
        )
    ).all()
    for entity_id in cluster_entity_ids:
        if entity_id is None:
            continue
        canonical = resolved.get(entity_id)
        if (
            canonical is not None
            and canonical.status == EntityStatus.active.value
            and canonical.kind == EntityKind.person.value
        ):
            entity_buckets[EntityKind.person.value][canonical.id] = canonical

    def entries(kind: str) -> list[dict[str, str]]:
        rows = [
            {"id": str(entity.id), "name": entity.name, "label": entity.name}
            for entity in entity_buckets[kind].values()
        ]
        rows.sort(key=lambda entry: (entry["name"].casefold(), entry["id"]))
        return rows

    event_tags = sorted(
        event_labels.values(), key=lambda label: (label.casefold(), label)
    )
    return {
        "people": entries(EntityKind.person.value),
        "speakers": entries(EntityKind.speaker.value),
        "ministry_groups": entries(EntityKind.ministry_group.value),
        "event_tags": event_tags,
    }


__all__ = [
    "ItemViewContext",
    "MAX_ENTITY_FILTER_IDS",
    "MAX_EVENT_TAGS",
    "MAX_PAGE",
    "MAX_PER_PAGE",
    "MAX_QUERY_LENGTH",
    "SearchHit",
    "SearchPage",
    "SearchQuery",
    "SearchQueryFields",
    "SearchService",
    "build_item_context",
    "serialize_item",
    "serialize_item_detail",
    "serialize_public_facets",
    "serialize_public_item_detail",
    "serialize_public_items",
    "serialize_public_search_page",
    "serialize_search_page",
]
