"""Derived-only artifact store.

The store writes only derived media artifacts (thumbnails, posters, sampled
frames and compact video proxies) beneath ``root`` using a UUID-keyed layout
``<item_id>/<kind>/<unique><suffix>``. There is intentionally no API to store
original/full-resolution Drive media; unknown kinds and suffixes are rejected.
Writes are atomic (temp file in the target directory + ``os.replace``) and
reads are confined to the resolved derived root.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from app.config import get_settings
from app.models import MediaArtifactKind

ALLOWED_KINDS = frozenset(kind.value for kind in MediaArtifactKind)
ALLOWED_SUFFIXES: dict[str, frozenset[str]] = {
    "thumbnail": frozenset({".jpg", ".jpeg", ".png", ".webp"}),
    "poster": frozenset({".jpg", ".jpeg", ".png", ".webp"}),
    "sampled_frame": frozenset({".jpg", ".jpeg", ".png", ".webp"}),
    "video_proxy": frozenset({".mp4", ".webm"}),
}
_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_FRAME_FILE_RE = re.compile(
    r"^t((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)_[0-9a-f]{32}(\.[a-z0-9]{1,8})$"
)
_PLAIN_FILE_RE = re.compile(r"^[0-9a-f]{32}(\.[a-z0-9]{1,8})$")


class ArtifactValidationError(ValueError):
    pass


class ArtifactTooLargeError(ArtifactValidationError):
    pass


@dataclass(frozen=True)
class ArtifactRecord:
    path: Path
    relpath: str
    kind: str
    size: int
    sha256: str
    frame_time_s: float | None = None

    @property
    def frame_time(self) -> float | None:
        """Alias kept for callers using the shorter field name."""
        return self.frame_time_s


class ArtifactStore:
    def __init__(self, root: Path, *, max_bytes: int | None = None) -> None:
        self.root = Path(root)
        if max_bytes is None:
            max_bytes = get_settings().artifact_max_bytes
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ArtifactValidationError("max_bytes must be a positive integer")
        self.max_bytes = max_bytes

    # Validation helpers --------------------------------------------------

    @staticmethod
    def _canonical_item_id(item_id: uuid.UUID | str) -> str:
        if isinstance(item_id, uuid.UUID):
            return str(item_id)
        if not isinstance(item_id, str):
            raise TypeError("item_id must be a UUID or UUID string")
        try:
            parsed = uuid.UUID(item_id)
        except (ValueError, AttributeError) as exc:
            raise ArtifactValidationError(f"invalid item_id: {item_id!r}") from exc
        return str(parsed)

    @staticmethod
    def _validate_kind(kind: str) -> str:
        if not isinstance(kind, str) or kind not in ALLOWED_KINDS:
            raise ArtifactValidationError(
                f"unsupported derived artifact kind: {kind!r}"
            )
        return kind

    @staticmethod
    def _validate_suffix(kind: str, suffix: str) -> str:
        if not isinstance(suffix, str):
            raise ArtifactValidationError("suffix must be a string")
        normalized = suffix.lower()
        if not _SUFFIX_RE.match(normalized):
            raise ArtifactValidationError(f"invalid artifact suffix: {suffix!r}")
        if normalized not in ALLOWED_SUFFIXES[kind]:
            raise ArtifactValidationError(
                f"suffix {suffix!r} is not allowed for kind {kind!r}"
            )
        return normalized

    def _safe_path(self, relpath: str | Path) -> tuple[str, Path]:
        if isinstance(relpath, Path):
            raw = str(relpath)
        elif isinstance(relpath, str):
            raw = relpath
        else:
            raise ArtifactValidationError("relpath must be a string or Path")
        if not raw or "\x00" in raw or "\\" in raw:
            raise ArtifactValidationError(f"unsafe artifact path: {raw!r}")
        pure = PurePosixPath(raw)
        if pure.is_absolute():
            raise ArtifactValidationError(f"absolute artifact path rejected: {raw!r}")
        parts = raw.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise ArtifactValidationError(f"unsafe artifact path: {raw!r}")
        candidate = self.root.joinpath(*parts)
        root_resolved = self.root.resolve()
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ArtifactValidationError(
                f"artifact path escapes derived root: {raw!r}"
            )
        return pure.as_posix(), resolved

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    # Public API ----------------------------------------------------------

    def save_bytes(
        self,
        item_id: uuid.UUID | str,
        kind: str,
        data: bytes,
        *,
        suffix: str,
        frame_time_s: float | None = None,
        max_bytes: int | None = None,
        frame_time: float | None = None,
    ) -> ArtifactRecord:
        item_key = self._canonical_item_id(item_id)
        validated_kind = self._validate_kind(kind)
        normalized_suffix = self._validate_suffix(validated_kind, suffix)

        if frame_time is not None:
            if frame_time_s is not None and frame_time_s != frame_time:
                raise ArtifactValidationError(
                    "frame_time and frame_time_s disagree"
                )
            frame_time_s = frame_time
        if frame_time_s is not None:
            if isinstance(frame_time_s, bool) or not isinstance(
                frame_time_s, (int, float)
            ):
                raise ArtifactValidationError("frame_time_s must be a number or None")
            frame_time_s = float(frame_time_s)
            if not math.isfinite(frame_time_s) or frame_time_s < 0:
                raise ArtifactValidationError(
                    "frame_time_s must be a finite non-negative number"
                )
            if frame_time_s == 0.0:
                frame_time_s = 0.0

        if isinstance(data, bytes):
            payload = data
        elif isinstance(data, (bytearray, memoryview)):
            payload = bytes(data)
        else:
            raise TypeError("data must be bytes-like")

        effective_max = self.max_bytes
        if max_bytes is not None:
            if (
                isinstance(max_bytes, bool)
                or not isinstance(max_bytes, int)
                or max_bytes <= 0
            ):
                raise ArtifactValidationError("max_bytes must be a positive integer")
            effective_max = min(effective_max, max_bytes)
        if len(payload) > effective_max:
            raise ArtifactTooLargeError(
                f"artifact size {len(payload)} exceeds max_bytes {effective_max}"
            )

        filename_token = uuid.uuid4().hex
        if frame_time_s is not None:
            filename = f"t{frame_time_s!r}_{filename_token}{normalized_suffix}"
        else:
            filename = f"{filename_token}{normalized_suffix}"

        self.root.mkdir(parents=True, exist_ok=True)
        root_resolved = self.root.resolve()
        item_dir = self.root / item_key
        kind_dir = item_dir / validated_kind
        for directory in (item_dir, kind_dir):
            if directory.exists() or directory.is_symlink():
                resolved = directory.resolve()
                if not resolved.is_relative_to(root_resolved):
                    raise ArtifactValidationError(
                        "artifact directory escapes derived root"
                    )
        kind_dir.mkdir(parents=True, exist_ok=True)
        resolved_dir = kind_dir.resolve()
        if not resolved_dir.is_relative_to(root_resolved):
            raise ArtifactValidationError("artifact directory escapes derived root")

        relpath = f"{item_key}/{validated_kind}/{filename}"
        final_path = kind_dir / filename
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=kind_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, final_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        return ArtifactRecord(
            path=final_path,
            relpath=relpath,
            kind=validated_kind,
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            frame_time_s=frame_time_s,
        )

    def open(self, relpath: str | Path) -> BinaryIO:
        _, resolved = self._safe_path(relpath)
        return open(resolved, "rb")

    def read_bytes(self, relpath: str | Path) -> bytes:
        with self.open(relpath) as handle:
            return handle.read()

    def exists(self, relpath: str | Path) -> bool:
        _, resolved = self._safe_path(relpath)
        return resolved.is_file()

    def delete_item(self, item_id: uuid.UUID | str) -> None:
        item_key = self._canonical_item_id(item_id)
        item_dir = self.root / item_key
        if not item_dir.exists() and not item_dir.is_symlink():
            return
        if item_dir.is_symlink():
            item_dir.unlink()
            return
        root_resolved = self.root.resolve()
        resolved = item_dir.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ArtifactValidationError("item directory escapes derived root")
        shutil.rmtree(item_dir)

    def list_item(self, item_id: uuid.UUID | str) -> list[ArtifactRecord]:
        item_key = self._canonical_item_id(item_id)
        item_dir = self.root / item_key
        if not item_dir.exists():
            return []
        root_resolved = self.root.resolve()
        if item_dir.is_symlink():
            raise ArtifactValidationError("item directory escapes derived root")
        resolved_item_dir = item_dir.resolve()
        if not resolved_item_dir.is_relative_to(root_resolved):
            raise ArtifactValidationError("item directory escapes derived root")

        records: list[ArtifactRecord] = []
        for kind_dir in sorted(item_dir.iterdir(), key=lambda path: path.name):
            if not kind_dir.is_dir() or kind_dir.is_symlink():
                continue
            if kind_dir.name not in ALLOWED_KINDS:
                continue
            resolved_kind_dir = kind_dir.resolve()
            if not resolved_kind_dir.is_relative_to(root_resolved):
                continue
            for artifact_path in sorted(kind_dir.iterdir(), key=lambda path: path.name):
                if not artifact_path.is_file() or artifact_path.is_symlink():
                    continue
                name = artifact_path.name
                if name.startswith(".tmp-"):
                    continue
                frame_match = _FRAME_FILE_RE.match(name)
                plain_match = _PLAIN_FILE_RE.match(name)
                if frame_match:
                    frame_time_s = float(frame_match.group(1))
                    suffix = frame_match.group(2)
                elif plain_match:
                    frame_time_s = None
                    suffix = plain_match.group(1)
                else:
                    continue
                if suffix not in ALLOWED_SUFFIXES[kind_dir.name]:
                    continue
                relpath = f"{item_key}/{kind_dir.name}/{name}"
                records.append(
                    ArtifactRecord(
                        path=artifact_path,
                        relpath=relpath,
                        kind=kind_dir.name,
                        size=artifact_path.stat().st_size,
                        sha256=self._sha256_file(artifact_path),
                        frame_time_s=frame_time_s,
                    )
                )
        return sorted(records, key=lambda record: record.relpath)

    def kinds(self, item_id: uuid.UUID | str) -> list[str]:
        return sorted({record.kind for record in self.list_item(item_id)})
