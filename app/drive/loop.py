"""Background polling loop that automatically discovers new Drive uploads."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db import get_engine
from app.drive.base import DriveSource
from app.drive.google import GoogleDriveSource
from app.drive.sync import DatabaseJobQueue, SyncService, SyncStats
from app.worker.artifacts import ArtifactStore
from app.worker.cleanup import cleanup_orphan_artifacts

logger = logging.getLogger(__name__)


def drive_sync_should_autostart(settings: Settings) -> bool:
    """Start polling only when enabled, watched drives exist and creds are set."""
    if not settings.drive_sync_enabled or not settings.drive_ids:
        return False
    return (
        settings.google_service_account_file is not None
        or bool(settings.google_drive_access_token)
    )


class DriveSyncLoop:
    """Daemon-thread polling loop with explicit ``start()``/``stop()``."""

    def __init__(
        self,
        settings: Settings,
        source: DriveSource | None = None,
        *,
        queue_factory: Callable[[Session], Any] | None = None,
        session_factory: Callable[[], Session] | None = None,
        poll_seconds: float | None = None,
    ) -> None:
        self.settings = settings
        self._source = source
        self._queue_factory = queue_factory or (
            lambda db: DatabaseJobQueue(db)
        )
        self._session_factory: Callable[[], Session] = session_factory or (
            sessionmaker(
                bind=get_engine(settings.database_url),
                class_=Session,
                expire_on_commit=False,
                autoflush=False,
            )
        )
        seconds = settings.drive_poll_seconds if poll_seconds is None else poll_seconds
        self.poll_seconds = max(float(seconds), 0.01)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _get_source(self) -> DriveSource:
        if self._source is None:
            self._source = GoogleDriveSource(self.settings)
        return self._source

    def run_once(self) -> dict[str, SyncStats]:
        with self._session_factory() as db:
            try:
                service = SyncService(
                    db,
                    self._get_source(),
                    self._queue_factory(db),
                    settings=self.settings,
                )
                summary = service.run_poll_step()
                try:
                    cleanup_orphan_artifacts(
                        db,
                        ArtifactStore(
                            self.settings.derived_root,
                            max_bytes=self.settings.artifact_max_bytes,
                        ),
                        settings=self.settings,
                    )
                except Exception:
                    logger.exception("orphan derived artifact sweep failed")
                    try:
                        db.rollback()
                    except Exception:
                        pass
                return summary
            except Exception:
                db.rollback()
                raise

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception:
                logger.exception("Drive sync loop iteration failed")
            if self._stop_event.wait(self.poll_seconds):
                break

    def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="drive-sync-loop",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is None or not thread.is_alive():
            self._thread = None


def run_forever(
    stop_event: threading.Event,
    *,
    settings: Settings | None = None,
    source: DriveSource | None = None,
    queue_factory: Callable[[Session], Any] | None = None,
    session_factory: Callable[[], Session] | None = None,
    poll_seconds: float | None = None,
) -> None:
    """Blocking poll loop; exits promptly when ``stop_event`` is set."""
    loop = DriveSyncLoop(
        settings or get_settings(),
        source=source,
        queue_factory=queue_factory,
        session_factory=session_factory,
        poll_seconds=poll_seconds,
    )
    while not stop_event.is_set():
        try:
            loop.run_once()
        except Exception:
            logger.exception("Drive sync loop iteration failed")
        if stop_event.wait(loop.poll_seconds):
            break
