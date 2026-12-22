"""HTTP transport and worker for the temporary local-GPU burst indexing run.

The burst worker runs on temporary rented compute, leases ``index_media``
jobs from the internal token-authenticated API, downloads originals directly
from the read-only Google Drive source, runs the same pure
``app.worker.pipeline.process_file`` contract as the local worker, streams only
derived artifacts back to the API, and completes/fails the job. Originals and
derived temp frames live only in a unique scratch directory that is removed in
``finally`` on success, error, interrupt and shutdown.

The analyzer is local-only: when not injected (tests inject fakes), it is the
``LocalModelAnalyzer`` that refuses external endpoints and loads models
offline. Tests inject an in-process transport and never touch the network.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import logging
import os
import shutil
import signal
import tempfile
import threading
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from app.config import (
    BURST_TOKEN_HEADER,
    BURST_WORKER_HEADER,
    Settings,
    get_settings,
)
from app.drive.base import DriveItemInfo, DriveSource
from app.worker.analyzer import LocalModelAnalyzer, MediaAnalyzer
from app.worker.artifacts import ALLOWED_KINDS, ALLOWED_SUFFIXES
from app.worker.pipeline import (
    InvalidMediaError,
    ProcessedPayload,
    format_processing_error,
    process_file,
)

logger = logging.getLogger(__name__)


class BurstHttpError(RuntimeError):
    """Non-success HTTP response from the burst API (never includes tokens)."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(f"burst API returned HTTP {status_code}: {message}")


def _safe_detail(raw: bytes) -> str:
    if not raw:
        return "no response body"
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return "invalid error response"
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, dict):
            message = detail.get("message") or detail.get("code")
            if isinstance(message, str) and message:
                return message[:300]
        elif isinstance(detail, str) and detail:
            return detail[:300]
    return "request failed"


def _default_connection_factory(
    scheme: str, host: str, port: int | None, timeout: float
) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


class BurstHttpTransport:
    """Streaming stdlib HTTP client for the internal burst API."""

    def __init__(
        self,
        api_url: str,
        token: str,
        *,
        timeout: float = 60.0,
        connection_factory: Any | None = None,
    ) -> None:
        if not isinstance(api_url, str) or not api_url.strip():
            raise ValueError("burst API URL is required")
        parsed = urllib.parse.urlsplit(api_url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("burst API URL must be an http(s) URL")
        if not isinstance(token, str) or not token:
            raise ValueError("burst shared token is required")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port
        self._base_path = parsed.path.rstrip("/")
        self._token = token
        self._timeout = float(timeout)
        self._connection_factory = connection_factory or _default_connection_factory
        self.worker_id: str | None = None

    # Request helpers -----------------------------------------------------

    def _open(self, method: str, path: str) -> str:
        return f"{self._base_path}{path}"

    def _send(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        body: Any = None,
    ) -> tuple[int, bytes]:
        connection = self._connection_factory(
            self._scheme, self._host, self._port, self._timeout
        )
        try:
            connection.request(
                method, self._open(method, path), body=body, headers=headers
            )
            response = connection.getresponse()
            status = int(response.status)
            raw = response.read()
            return status, raw
        finally:
            try:
                connection.close()
            except Exception:  # pragma: no cover - defensive close
                pass

    def _auth_headers(self, *, include_worker: bool) -> dict[str, str]:
        headers = {BURST_TOKEN_HEADER: self._token, "Accept": "application/json"}
        if include_worker:
            if not self.worker_id:
                raise RuntimeError("burst worker has no active lease")
            headers[BURST_WORKER_HEADER] = self.worker_id
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        include_worker: bool = True,
    ) -> dict[str, Any]:
        headers = self._auth_headers(include_worker=include_worker)
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        elif method != "GET":
            body = b""
            headers["Content-Length"] = "0"
        status, raw = self._send(method, path, headers=headers, body=body)
        if status < 200 or status >= 300:
            raise BurstHttpError(status, _safe_detail(raw))
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise BurstHttpError(status, "invalid JSON response") from None
        if not isinstance(data, dict):
            raise BurstHttpError(status, "invalid JSON response")
        return data

    @staticmethod
    def _stream_length(stream: BinaryIO) -> int | None:
        try:
            if hasattr(stream, "fileno"):
                stat = os.fstat(stream.fileno())
                position = stream.tell() if hasattr(stream, "tell") else 0
                return max(int(stat.st_size) - int(position), 0)
        except (OSError, ValueError, AttributeError):
            pass
        try:
            buffer = stream.getbuffer()  # type: ignore[attr-defined]
            position = stream.tell() if hasattr(stream, "tell") else 0
            return max(len(buffer) - int(position), 0)
        except Exception:
            return None

    # BurstTransport / ArtifactUpload protocol -----------------------------

    def lease(self) -> dict[str, Any]:
        data = self._request_json(
            "POST", "/internal/burst/jobs/lease", {}, include_worker=False
        )
        job = data.get("job")
        if job is None:
            self.worker_id = None
            return data
        worker_id = data.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id:
            raise BurstHttpError(500, "lease response missing worker_id")
        self.worker_id = worker_id
        return data

    def push_artifact(
        self,
        job_id: uuid.UUID | str,
        kind: str,
        filename: str,
        content: BinaryIO,
    ) -> str:
        headers = self._auth_headers(include_worker=True)
        headers["Content-Type"] = "application/octet-stream"
        length = self._stream_length(content)
        if length is not None:
            headers["Content-Length"] = str(length)
        quoted_kind = urllib.parse.quote(str(kind), safe="")
        quoted_filename = urllib.parse.quote(str(filename), safe="")
        path = (
            f"/internal/burst/jobs/{urllib.parse.quote(str(job_id), safe='')}"
            f"/artifacts/{quoted_kind}/{quoted_filename}"
        )
        status, raw = self._send("PUT", path, headers=headers, body=content)
        if status < 200 or status >= 300:
            raise BurstHttpError(status, _safe_detail(raw))
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise BurstHttpError(status, "invalid JSON response") from None
        result_path = data.get("path") if isinstance(data, dict) else None
        if not isinstance(result_path, str) or not result_path:
            raise BurstHttpError(status, "upload response missing artifact path")
        return result_path

    def complete_job(
        self, job_id: uuid.UUID | str, payload: dict[str, Any]
    ) -> None:
        self._request_json(
            "POST",
            f"/internal/burst/jobs/{urllib.parse.quote(str(job_id), safe='')}/complete",
            payload,
            include_worker=True,
        )

    def fail_job(
        self,
        job_id: uuid.UUID | str,
        error: str,
        *,
        permanent: bool = False,
    ) -> None:
        self._request_json(
            "POST",
            f"/internal/burst/jobs/{urllib.parse.quote(str(job_id), safe='')}/fail",
            {"error": str(error), "permanent": bool(permanent)},
            include_worker=True,
        )


class _BurstArtifactSink:
    """Derived-only pipeline sink that streams artifacts over the transport."""

    def __init__(self, transport: Any, job_id: str) -> None:
        self.transport = transport
        self.job_id = job_id
        self.uploaded: list[tuple[str, str, str]] = []

    @staticmethod
    def _validate_filename(kind: str, filename: str) -> str:
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"unsupported derived artifact kind: {kind!r}")
        if (
            not isinstance(filename, str)
            or not filename
            or filename != Path(filename).name
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or filename.startswith(".")
        ):
            raise ValueError(f"invalid artifact filename: {filename!r}")
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES[kind]:
            raise ValueError(f"suffix {suffix!r} is not allowed for kind {kind!r}")
        return filename

    def _push(self, kind: str, filename: str, stream: BinaryIO) -> str:
        safe_name = self._validate_filename(kind, filename)
        path = self.transport.push_artifact(self.job_id, kind, safe_name, stream)
        if not isinstance(path, str) or not path:
            raise RuntimeError("burst transport returned an invalid artifact path")
        self.uploaded.append((kind, safe_name, path))
        return path

    def save_artifact(
        self,
        kind: str,
        filename: str,
        content: bytes,
        *,
        frame_time_s: float | None = None,
    ) -> str:
        _ = frame_time_s
        return self._push(kind, filename, io.BytesIO(content))

    def save_artifact_path(
        self,
        kind: str,
        filename: str,
        source_path: Path,
        *,
        frame_time_s: float | None = None,
    ) -> str:
        _ = frame_time_s
        with open(source_path, "rb") as handle:
            return self._push(kind, filename, handle)


def _item_info_from_lease(raw: dict[str, Any]) -> DriveItemInfo:
    if not isinstance(raw, dict):
        raise ValueError("lease item metadata is missing")
    file_id = raw.get("file_id")
    if not isinstance(file_id, str) or not file_id:
        raise ValueError("lease item metadata is missing file_id")

    def _time(key: str) -> datetime | None:
        value = raw.get(key)
        if value is None:
            return None
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
        else:
            raise ValueError(f"invalid lease item {key}")
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    size = raw.get("size")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int)):
        raise ValueError("invalid lease item size")
    return DriveItemInfo(
        file_id=file_id,
        drive_id=str(raw.get("drive_id") or ""),
        name=str(raw.get("name") or file_id),
        mime=str(raw.get("mime") or ""),
        size=size,
        created_time=_time("created_time"),
        modified_time=_time("modified_time"),
        revision=str(raw["revision"]) if raw.get("revision") is not None else None,
        md5=str(raw["md5"]) if raw.get("md5") is not None else None,
        parent_path=(
            str(raw["parent_path"]) if raw.get("parent_path") is not None else None
        ),
        trashed=bool(raw.get("trashed", False)),
    )


def processed_payload_to_json(
    processed: ProcessedPayload, *, revision: str | None
) -> dict[str, Any]:
    """Convert the pure pipeline payload to the burst complete contract."""
    capture_time = (
        processed.capture_time.astimezone(timezone.utc).isoformat()
        if processed.capture_time is not None
        else None
    )
    return {
        "file_id": processed.file_id,
        "revision": revision,
        "media_type": processed.media_type,
        "capture_time": capture_time,
        "capture_time_source": processed.capture_time_source,
        "width": processed.width,
        "height": processed.height,
        "duration_s": processed.duration_s,
        "visual_embedding": list(processed.visual_embedding),
        "model_versions": dict(processed.model_versions),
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
            for artifact in processed.artifacts
        ],
        "annotations": [
            {
                "segment_start_s": annotation.segment_start_s,
                "segment_end_s": annotation.segment_end_s,
                "description": annotation.description,
                "embedding": list(annotation.embedding),
                "model": annotation.model,
                "prompt_version": annotation.prompt_version,
            }
            for annotation in processed.annotations
        ],
        "faces": [
            {
                "frame_time_s": face.frame_time_s,
                "bbox_json": dict(face.bbox_json),
                "det_score": face.det_score,
                "embedding": list(face.embedding),
                "model": face.model,
            }
            for face in processed.faces
        ],
        "frame_count": processed.frame_count,
    }


class BurstWorker:
    """Lease -> direct Drive download -> pure pipeline -> upload -> complete."""

    def __init__(
        self,
        api_url: str,
        token: str,
        drive_source: DriveSource | None,
        analyzer: MediaAnalyzer | None,
        *,
        transport: Any | None = None,
        settings: Settings | None = None,
        scratch_root: Path | None = None,
        poll_seconds: float | None = None,
        complete_retries: int = 2,
        frame_count: int | None = None,
    ) -> None:
        if not isinstance(token, str) or not token:
            raise ValueError("burst shared token is required")
        self.api_url = api_url
        self._token = token
        self.settings = settings if settings is not None else get_settings()
        self.drive_source = drive_source
        self.analyzer = analyzer
        self.transport = (
            transport
            if transport is not None
            else BurstHttpTransport(
                api_url,
                token,
                timeout=self.settings.burst_request_timeout_seconds,
            )
        )
        resolved_scratch = (
            Path(scratch_root)
            if scratch_root is not None
            else self.settings.burst_scratch_root
        )
        if resolved_scratch is not None:
            resolved_scratch = Path(resolved_scratch)
            self._validate_scratch_location(
                resolved_scratch, self.settings.derived_root
            )
        self.scratch_root = resolved_scratch
        resolved_poll = (
            poll_seconds
            if poll_seconds is not None
            else self.settings.burst_poll_seconds
        )
        if isinstance(resolved_poll, bool) or float(resolved_poll) <= 0:
            raise ValueError("poll_seconds must be positive")
        self.poll_seconds = float(resolved_poll)
        if (
            isinstance(complete_retries, bool)
            or not isinstance(complete_retries, int)
            or complete_retries < 1
        ):
            raise ValueError("complete_retries must be a positive integer")
        self.complete_retries = complete_retries
        self.frame_count = frame_count
        self._stop_event = threading.Event()
        self._active_stop_event: threading.Event | None = None

    @staticmethod
    def _validate_scratch_location(scratch_root: Path, derived_root: Path) -> None:
        scratch_resolved = scratch_root.resolve()
        derived_resolved = derived_root.resolve()
        if (
            scratch_resolved == derived_resolved
            or scratch_resolved.is_relative_to(derived_resolved)
            or derived_resolved.is_relative_to(scratch_resolved)
        ):
            raise ValueError("scratch_root must not overlap the derived artifact root")

    def _get_analyzer(self) -> MediaAnalyzer:
        if self.analyzer is None:
            # Construct before leasing so a misconfigured local model setup
            # cannot orphan a running job until the stale lease timeout.
            self.analyzer = LocalModelAnalyzer(self.settings)
        return self.analyzer

    def _get_source(self) -> DriveSource:
        if self.drive_source is None:
            from app.drive.google import GoogleDriveSource

            self.drive_source = GoogleDriveSource(self.settings)
        return self.drive_source

    def _sanitize_error(self, exc: BaseException) -> str:
        text = format_processing_error(exc)
        if self._token:
            text = text.replace(self._token, "[redacted]")
        text = text.strip()[:2000]
        return text or exc.__class__.__name__

    def _create_temp_path(self) -> tuple[Path, Path | None]:
        """Return (per-job temp path, scratch root created by us or None)."""
        if self.scratch_root is None:
            return (
                Path(tempfile.gettempdir())
                / f"dam-burst-{uuid.uuid4().hex}",
                None,
            )
        created_root: Path | None = None
        try:
            if not self.scratch_root.exists():
                self.scratch_root.mkdir(parents=True, mode=0o700)
                created_root = self.scratch_root
            elif not self.scratch_root.is_dir():
                raise ValueError(
                    f"scratch_root is not a directory: {self.scratch_root}"
                )
            return (
                self.scratch_root / f"job-{uuid.uuid4().hex}",
                created_root,
            )
        except BaseException:
            if created_root is not None:
                try:
                    created_root.rmdir()
                except OSError:
                    pass
            raise

    @staticmethod
    def _cleanup_temp(temp_path: Path, created_root: Path | None) -> None:
        shutil.rmtree(temp_path, ignore_errors=True)
        if created_root is not None:
            try:
                created_root.rmdir()
            except OSError:
                pass

    def _fail_job(
        self, job_id: str, error: str, *, permanent: bool
    ) -> None:
        try:
            self.transport.fail_job(job_id, error, permanent=permanent)
        except Exception:
            logger.exception("failed to report burst job %s failure", job_id)

    def run_once(self) -> ProcessedPayload | None:
        analyzer = self._get_analyzer()
        source = self._get_source()
        lease = self.transport.lease()
        if not isinstance(lease, dict) or lease.get("job") is None:
            return None
        job = lease.get("job")
        item_raw = lease.get("item")
        job_id = job.get("id") if isinstance(job, dict) else None
        try:
            if not isinstance(job, dict) or not isinstance(item_raw, dict):
                raise ValueError("invalid burst lease response")
            if not isinstance(job_id, str) or not job_id:
                raise ValueError("invalid burst lease job id")
            if job.get("type") != "index_media":
                raise ValueError("burst lease returned a non-index_media job")
            item_info = _item_info_from_lease(item_raw)
        except Exception as exc:
            if isinstance(job_id, str) and job_id:
                self._fail_job(
                    job_id, self._sanitize_error(exc), permanent=True
                )
            raise
        if item_info.trashed:
            self._fail_job(
                job_id,
                "drive item is deleted or trashed",
                permanent=True,
            )
            return None

        temp_path, created_root = self._create_temp_path()
        stream: Any = None
        try:
            try:
                stream = source.download(item_info.file_id)
                sink = _BurstArtifactSink(self.transport, job_id)
                processed = process_file(
                    item_info,
                    stream,
                    analyzer,
                    sink,
                    settings=self.settings,
                    temp_root=temp_path,
                    frame_count=self.frame_count,
                )
            finally:
                if stream is not None:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            logger.warning(
                                "failed to close Drive stream for %s",
                                item_info.file_id,
                            )
        except Exception as exc:
            error = self._sanitize_error(exc)
            permanent = isinstance(exc, InvalidMediaError)
            if isinstance(exc, InvalidMediaError):
                logger.warning("burst job %s failed permanently: %s", job_id, error)
            else:
                logger.error("burst job %s failed retryably: %s", job_id, error)
            self._fail_job(job_id, error, permanent=permanent)
            self._cleanup_temp(temp_path, created_root)
            return None
        except BaseException:
            self._cleanup_temp(temp_path, created_root)
            raise

        try:
            complete_payload = processed_payload_to_json(
                processed, revision=item_info.revision
            )
            last_error: BaseException | None = None
            for attempt in range(self.complete_retries):
                try:
                    self.transport.complete_job(job_id, complete_payload)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt + 1 < self.complete_retries:
                        logger.warning(
                            "burst job %s complete failed; retrying: %s",
                            job_id,
                            self._sanitize_error(exc),
                        )
            if last_error is not None:
                raise last_error
            return processed
        except Exception as exc:
            error = self._sanitize_error(exc)
            logger.error("burst job %s completion failed: %s", job_id, error)
            self._fail_job(job_id, error, permanent=False)
            return None
        except BaseException:
            raise
        finally:
            self._cleanup_temp(temp_path, created_root)

    def process_one(self) -> ProcessedPayload | None:
        return self.run_once()

    # Loop / lifecycle ------------------------------------------------------

    def stop(self) -> None:
        self._stop_event.set()
        if self._active_stop_event is not None:
            self._active_stop_event.set()

    def request_stop(self) -> None:
        self.stop()

    def run_forever(
        self,
        *,
        poll_seconds: float | None = None,
        stop_event: threading.Event | None = None,
        install_signal_handlers: bool = True,
    ) -> None:
        stop = stop_event if stop_event is not None else self._stop_event
        self._active_stop_event = stop
        poll = max(
            float(poll_seconds if poll_seconds is not None else self.poll_seconds),
            0.001,
        )
        previous_handlers: dict[int, Any] = {}
        if (
            install_signal_handlers
            and threading.current_thread() is threading.main_thread()
        ):
            def _handle_signal(signum: int, frame: Any) -> None:
                logger.info("burst worker received signal %s; stopping", signum)
                stop.set()

            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    previous_handlers[sig] = signal.signal(sig, _handle_signal)
                except (ValueError, OSError):
                    continue
        try:
            while not stop.is_set():
                result: ProcessedPayload | None = None
                try:
                    result = self.run_once()
                except Exception:
                    logger.exception("burst worker iteration failed")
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
                    logger.warning(
                        "failed to restore signal handler for %s", sig
                    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GPU burst indexing worker (local-only models, internal API)"
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="Internal burst API base URL (default: BURST_API_URL / settings)",
    )
    parser.add_argument(
        "--scratch-root",
        default=None,
        help="Unique per-job scratch parent directory (default: BURST_SCRATCH_ROOT)",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=None,
        help="Idle polling interval in seconds (default: BURST_POLL_SECONDS)",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    api_url = args.api_url or settings.burst_api_url
    if not api_url:
        parser.error("--api-url or BURST_API_URL is required")
    token = settings.burst_shared_token
    if not token:
        parser.error("BURST_SHARED_TOKEN must be configured for the burst worker")
    worker = BurstWorker(
        api_url,
        token,
        None,
        None,
        settings=settings,
        scratch_root=(
            Path(args.scratch_root) if args.scratch_root is not None else None
        ),
        poll_seconds=args.poll_seconds,
    )
    worker.run_forever()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())


__all__ = [
    "BURST_TOKEN_HEADER",
    "BURST_WORKER_HEADER",
    "BurstHttpError",
    "BurstHttpTransport",
    "BurstWorker",
    "processed_payload_to_json",
]
