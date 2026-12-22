"""Master entity and face cluster review API."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import EntityKind, User
from app.permissions import require_library_editor
from app.services.entities import (
    EntityError,
    assign_cluster,
    cluster_payload,
    confirm_cluster,
    create_entity,
    entity_payload,
    ignore_cluster,
    list_entities,
    list_face_clusters,
    merge_entities,
    rename_entity,
    split_cluster,
)

router = APIRouter(prefix="/api", tags=["master-mapping"])


class EntityCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: EntityKind
    name: str


class EntityRenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str


class EntityMergeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: uuid.UUID
    target_id: uuid.UUID


class ClusterConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    new_name: str | None = None
    existing_entity_id: uuid.UUID | None = None


class ClusterAssignRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    existing_entity_id: uuid.UUID


class ClusterIgnoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClusterSplitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation_ids: list[uuid.UUID] = Field(min_length=1)


def _http_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code, detail={"code": code, "message": message}
    )


def _entity_error(exc: EntityError) -> HTTPException:
    detail: dict[str, Any] = {
        "code": exc.code,
        "message": exc.message,
        **exc.extra,
    }
    if exc.existing_id is not None:
        detail.setdefault("existing_id", str(exc.existing_id))
    return HTTPException(status_code=exc.status_code, detail=detail)


def _commit_or_rollback(db: Session) -> None:
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise


@router.get("/entities")
def get_entities(
    kind: str | None = None,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        entities = list_entities(db, actor, kind=kind)
    except EntityError as exc:
        raise _entity_error(exc) from exc
    return {"entities": entities}


@router.post("/entities", status_code=201)
def post_entity(
    payload: EntityCreateRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = create_entity(db, actor, payload.kind, payload.name)
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    return {
        "entity": entity_payload(db, result.entity),
        "change_event_id": str(result.event.id),
    }


@router.post("/entities/merge")
def post_entity_merge(
    payload: EntityMergeRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = merge_entities(
            db, actor, payload.source_id, payload.target_id
        )
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    return {
        "entity": entity_payload(db, result.entity),
        "source_id": str(result.source.id) if result.source is not None else None,
        "source": entity_payload(db, result.source)
        if result.source is not None
        else None,
        "change_event_id": str(result.event.id),
    }


@router.post("/entities/{entity_id}/rename")
def post_entity_rename(
    entity_id: uuid.UUID,
    payload: EntityRenameRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = rename_entity(db, actor, entity_id, payload.name)
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    return {
        "entity": entity_payload(db, result.entity),
        "change_event_id": str(result.event.id),
    }


@router.get("/people/clusters")
def get_people_clusters(
    status: str = "candidate",
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        clusters = list_face_clusters(db, actor, status=status)
    except EntityError as exc:
        raise _entity_error(exc) from exc
    return {"clusters": clusters}


@router.post("/people/clusters/{cluster_id}/confirm")
def post_cluster_confirm(
    cluster_id: uuid.UUID,
    payload: ClusterConfirmRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = confirm_cluster(
            db,
            actor,
            cluster_id,
            new_name=payload.new_name,
            existing_entity_id=payload.existing_entity_id,
        )
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    return {
        "cluster": cluster_payload(db, result.cluster),
        "entity": entity_payload(db, result.entity)
        if result.entity is not None
        else None,
        "change_event_id": str(result.event.id),
    }


@router.post("/people/clusters/{cluster_id}/assign")
def post_cluster_assign(
    cluster_id: uuid.UUID,
    payload: ClusterAssignRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = assign_cluster(
            db, actor, cluster_id, payload.existing_entity_id
        )
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    return {
        "cluster": cluster_payload(db, result.cluster),
        "entity": entity_payload(db, result.entity)
        if result.entity is not None
        else None,
        "change_event_id": str(result.event.id),
    }


@router.post("/people/clusters/{cluster_id}/ignore")
def post_cluster_ignore(
    cluster_id: uuid.UUID,
    payload: ClusterIgnoreRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    _ = payload
    try:
        result = ignore_cluster(db, actor, cluster_id)
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    return {
        "cluster": cluster_payload(db, result.cluster),
        "change_event_id": str(result.event.id),
    }


@router.post("/people/clusters/{cluster_id}/split")
def post_cluster_split(
    cluster_id: uuid.UUID,
    payload: ClusterSplitRequest,
    actor: User = Depends(require_library_editor),
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    try:
        result = split_cluster(db, actor, cluster_id, payload.observation_ids)
    except EntityError as exc:
        raise _entity_error(exc) from exc
    except Exception:
        db.rollback()
        raise
    _commit_or_rollback(db)
    entity = None
    if result.cluster.entity_id is not None:
        from app.models import MasterEntity

        entity = db.get(MasterEntity, result.cluster.entity_id)
    return {
        "cluster": cluster_payload(db, result.cluster),
        "new_cluster": cluster_payload(db, result.new_cluster),
        "entity": entity_payload(db, entity) if entity is not None else None,
        "moved_observation_ids": [
            str(obs_id) for obs_id in result.moved_observation_ids
        ],
        "change_event_id": str(result.event.id),
    }


__all__ = [
    "ClusterAssignRequest",
    "ClusterConfirmRequest",
    "ClusterIgnoreRequest",
    "ClusterSplitRequest",
    "EntityCreateRequest",
    "EntityMergeRequest",
    "EntityRenameRequest",
    "router",
]
