"""Local indexing worker: claims ``index_media`` jobs and runs the pipeline."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_engine
from app.drive.base import DriveSource
from app.worker.analyzer import LocalModelAnalyzer, MediaAnalyzer
from app.worker.artifacts import ArtifactStore
from app.worker.pipeline import (
    InvalidMediaError,
    ProcessingContext,
    ProcessedResult,
    format_processing_error,
    process_media,
)
from app.worker.queue import JobQueue

logger = logging.getLogger(__name__)

INDEX_MEDIA_JOB_TYPE = "index_media"


class LocalWorker:
    """Run indexing jobs against a Drive source and local analyzer.

    Dependencies may be injected (tests/fakes) or lazily constructed from
    ``Settings``: ``GoogleDriveSource``, ``LocalModelAnalyzer`` and a derived-only
    ``ArtifactStore`` rooted at ``settings.derived_root``. Originals are only
    streamed into per-job temp directories owned by the pipeline and deleted in
    ``finally``.
    """

    def __init__(
        self,
        db: Session,
        source: DriveSource | None = None,
        analyzer: MediaAnalyzer | None = None,
        artifacts: ArtifactStore | None = None,
        *,
        artifact_store: ArtifactStore | None = None,
        settings: Settings | None = None,
        queue: JobQueue | None = None,
        temp_root: Path | None = None,
    ) -> None:
        if artifacts is not None and artifact_store is not None:
            raise ValueError("pass either artifacts or artifact_store, not both")
        self.db = db
        self.settings = settings if settings is not None else get_settings()
        self.source = source
        self.analyzer = analyzer
        self.artifacts = artifacts if artifacts is not None else artifact_store
        self.queue = queue if queue is not None else JobQueue(db, settings=self.settings)
        self.temp_root = Path(temp_root) if temp_root is not None else None
        self._stop_event = threading.Event()
        self._active_stop_event: threading.Event | None = None

    # Lazy dependency access ------------------------------------------------

    def _get_source(self) -> DriveSource:
        if self.source is None:
            from app.drive.google import GoogleDriveSource

            self.source = GoogleDriveSource(self.settings)
        return self.source

    def _get_analyzer(self) -> MediaAnalyzer:
        if self.analyzer is None:
            self.analyzer = LocalModelAnalyzer(self.settings)
        return self.analyzer

    def _get_artifacts(self) -> ArtifactStore:
        if self.artifacts is None:
            self.artifacts = ArtifactStore(
                self.settings.derived_root,
                max_bytes=self.settings.artifact_max_bytes,
            )
        return self.artifacts

    # Job execution ---------------------------------------------------------

    def run_once(
        self,
        worker_id: str,
        types: Iterable[str] | str = (INDEX_MEDIA_JOB_TYPE,),
    ) -> ProcessedResult | None:
        # Resolve dependencies before claiming so a misconfigured model/source
        # or artifact store cannot orphan a running job until the stale lease.
        context = ProcessingContext(
            db=self.db,
            source=self._get_source(),
            analyzer=self._get_analyzer(),
            artifacts=self._get_artifacts(),
            settings=self.settings,
            worker_id=worker_id,
            temp_root=self.temp_root,
        )
        job = self.queue.claim(worker_id, types)
        if job is None:
            return None
        job_id = job.id
        try:
            result = process_media(job, context)
        except InvalidMediaError as exc:
            logger.warning("job %s failed permanently: %s", job_id, exc)
            self.queue.fail(
                job_id,
                format_processing_error(exc),
                permanent=True,
                worker_id=worker_id,
            )
            return None
        except Exception as exc:
            logger.exception("job %s failed; leaving retryable", job_id)
            self.queue.fail(
                job_id,
                format_processing_error(exc),
                worker_id=worker_id,
            )
            return None

        if result is None:
            self.queue.complete(
                job_id,
                {"skipped": True},
                worker_id=worker_id,
            )
            return None
        result_payload: dict[str, Any] = {
            "item_id": str(result.item_id),
            "annotation_count": result.annotation_count,
            "face_count": result.face_count,
            "model_versions": dict(result.model_versions),
            "artifacts": [
                {
                    "kind": artifact.kind,
                    "path": artifact.path,
                    "width": artifact.width,
                    "height": artifact.height,
                    "duration_s": artifact.duration_s,
                    "frame_time_s": artifact.frame_time_s,
                    "model_version": artifact.model_version,
                }
                for artifact in result.artifacts
            ],
        }
        self.queue.complete(job_id, result_payload, worker_id=worker_id)
        return result

    # Loop / lifecycle ------------------------------------------------------

    def stop(self) -> None:
        self._stop_event.set()
        if self._active_stop_event is not None:
            self._active_stop_event.set()

    def request_stop(self) -> None:
        self.stop()

    def run_forever(
        self,
        worker_id: str,
        *,
        types: Iterable[str] | str = (INDEX_MEDIA_JOB_TYPE,),
        poll_seconds: float = 1.0,
        stop_event: threading.Event | None = None,
        install_signal_handlers: bool = True,
    ) -> None:
        """Poll for jobs until stopped or SIGTERM/SIGINT is received."""
        stop = stop_event if stop_event is not None else self._stop_event
        self._active_stop_event = stop
        poll = max(float(poll_seconds), 0.001)
        type_list = [types] if isinstance(types, str) else list(types)
        previous_handlers: dict[int, Any] = {}
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            def _handle_signal(signum: int, frame: Any) -> None:
                logger.info("local worker received signal %s; stopping", signum)
                stop.set()

            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    previous_handlers[sig] = signal.signal(sig, _handle_signal)
                except (ValueError, OSError):
                    continue
        try:
            while not stop.is_set():
                result: ProcessedResult | None = None
                try:
                    result = self.run_once(worker_id, type_list)
                except Exception:
                    logger.exception("local worker iteration failed")
                    result = None
                if stop.is_set():
                    break
                if result is None:
                    if stop.wait(poll):
                        break
        finally:
            if self._active_stop_event is stop:
                self._active_stop_event = None
            for sig, handler in previous_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    logger.warning("failed to restore signal handler for %s", sig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local/VPS indexing worker (claims index_media jobs)"
    )
    parser.add_argument(
        "--worker-id",
        default=f"{socket.gethostname()}-{os.getpid()}",
        help="Stable worker identifier for job leases",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=10.0,
        help="Idle polling interval in seconds",
    )
    parser.add_argument(
        "--types",
        default=INDEX_MEDIA_JOB_TYPE,
        help="Comma-separated job types to claim (default: index_media)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()
    types = [part.strip() for part in args.types.split(",") if part.strip()]
    db = Session(get_engine(settings.database_url), expire_on_commit=False)
    try:
        worker = LocalWorker(db, settings=settings)
        worker.run_forever(
            args.worker_id,
            types=types or [INDEX_MEDIA_JOB_TYPE],
            poll_seconds=args.poll_seconds,
        )
    finally:
        db.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
