"""Local-only media analyzer contract and burst transport protocols.

``MediaAnalyzer`` is the interface used by the indexing pipeline. Two
implementations are provided:

- ``FakeAnalyzer``: deterministic, offline, hash-based vectors/captions for
  tests. It never performs network or model access.
- ``LocalModelAnalyzer``: lazy adapter for locally provisioned open-source
  models configured through ``Settings`` (model IDs/paths, device, versions).
  Construction performs no heavy imports and no network access; it forces
  Hugging Face offline flags and refuses URL/external-endpoint model IDs.
  Model packages (``torch``/``transformers``, optional ``insightface``) are
  imported only on first use, and missing local model files fail closed with
  ``ModelConfigurationError``.

``ArtifactUpload`` and ``BurstTransport`` define the upload/completion contract
shared with the future remote burst worker and internal burst API.
"""

from __future__ import annotations

import hashlib
import math
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol, runtime_checkable

from app.config import Settings

EMBEDDING_DIM = 512
FACE_EMBEDDING_DIM = 512
NORM_TOLERANCE = 1e-4


class ModelConfigurationError(RuntimeError):
    """Raised when local model configuration/provisioning cannot be satisfied."""


def _finite_floats(
    values: Sequence[float], *, field_name: str = "embedding"
) -> list[float]:
    result: list[float] = []
    for value in values:
        if isinstance(value, bool):
            raise ValueError(f"{field_name} values must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} values must be numeric") from exc
        if not math.isfinite(number):
            raise ValueError(f"{field_name} values must be finite")
        result.append(number)
    return result


def l2_normalize(values: Sequence[float]) -> list[float]:
    vector = _finite_floats(values)
    if not vector:
        raise ValueError("embedding must not be empty")
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("cannot normalize an embedding with zero norm")
    return [value / norm for value in vector]


def validate_embedding(
    values: Sequence[float],
    *,
    dim: int = EMBEDDING_DIM,
    field_name: str = "embedding",
) -> list[float]:
    vector = _finite_floats(values, field_name=field_name)
    if len(vector) != dim:
        raise ValueError(
            f"{field_name} must have dimension {dim}, got {len(vector)}"
        )
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isfinite(norm) or abs(norm - 1.0) > NORM_TOLERANCE:
        raise ValueError(f"{field_name} must be L2-normalized")
    return vector


@dataclass(frozen=True)
class FaceDetection:
    """One normalized face detection.

    ``bbox`` is ``(x, y, w, h)`` in normalized image coordinates ``[0, 1]``;
    ``score`` is in ``[0, 1]``; ``embedding`` is a 512-d L2-normalized vector
    (or the configured face dimension where explicitly supported).
    """

    bbox: tuple[float, float, float, float]
    score: float
    embedding: list[float]


def validate_face_detections(
    detections: Sequence[FaceDetection],
    *,
    dim: int = FACE_EMBEDDING_DIM,
) -> list[FaceDetection]:
    validated: list[FaceDetection] = []
    for detection in detections:
        if not isinstance(detection, FaceDetection):
            raise ValueError("face detection entries must be FaceDetection")
        try:
            bbox_len = len(detection.bbox)
        except TypeError as exc:
            raise ValueError("face bbox must be a 4-tuple") from exc
        if bbox_len != 4:
            raise ValueError("face bbox must contain four coordinates")
        bbox = _finite_floats(detection.bbox, field_name="face bbox")
        if any(coordinate < 0.0 or coordinate > 1.0 for coordinate in bbox):
            raise ValueError("face bbox coordinates must be normalized to [0, 1]")
        if isinstance(detection.score, bool):
            raise ValueError("face score must be numeric")
        try:
            score = float(detection.score)
        except (TypeError, ValueError) as exc:
            raise ValueError("face score must be numeric") from exc
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError("face score must be finite and within [0, 1]")
        embedding = validate_embedding(
            detection.embedding, dim=dim, field_name="face embedding"
        )
        validated.append(
            FaceDetection(
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                score=score,
                embedding=embedding,
            )
        )
    return validated


@runtime_checkable
class MediaAnalyzer(Protocol):
    def embed_image(self, img: Any) -> list[float]: ...

    def embed_text(self, text: str) -> list[float]: ...

    def caption(self, img: Any) -> str: ...

    def detect_faces(self, img: Any) -> list[FaceDetection]: ...


# ---------------------------------------------------------------------------
# Deterministic offline fake
# ---------------------------------------------------------------------------


def deterministic_vector(seed: bytes, dim: int = EMBEDDING_DIM) -> list[float]:
    if dim <= 0:
        raise ValueError("dim must be positive")
    raw = hashlib.shake_256(seed).digest(dim * 4)
    values: list[float] = []
    for index in range(dim):
        chunk = raw[index * 4 : (index + 1) * 4]
        number = int.from_bytes(chunk, "big", signed=False)
        values.append((number / 0xFFFFFFFF) * 2.0 - 1.0)
    if all(value == 0.0 for value in values):
        values[0] = 1.0
    return l2_normalize(values)


def _image_bytes(img: Any) -> bytes:
    if isinstance(img, bytes):
        return img
    if isinstance(img, (bytearray, memoryview)):
        return bytes(img)
    tobytes = getattr(img, "tobytes", None)
    if callable(tobytes):
        result = tobytes()
        if isinstance(result, (bytes, bytearray, memoryview)):
            return bytes(result)
    getvalue = getattr(img, "getvalue", None)
    if callable(getvalue):
        result = getvalue()
        if isinstance(result, (bytes, bytearray, memoryview)):
            return bytes(result)
    if isinstance(img, Path):
        return img.read_bytes()
    if isinstance(img, str):
        path = Path(img)
        if path.is_file():
            return path.read_bytes()
        return img.encode("utf-8")
    return repr(img).encode("utf-8")


def _image_digest(img: Any) -> str:
    return hashlib.sha256(_image_bytes(img)).hexdigest()


class FakeAnalyzer:
    """Deterministic offline analyzer for tests."""

    def __init__(
        self,
        *,
        dim: int = EMBEDDING_DIM,
        face_dim: int = FACE_EMBEDDING_DIM,
        caption: str | Callable[[Any], str] | Mapping[Any, str] | None = None,
        detections: Sequence[FaceDetection]
        | Callable[[Any], Sequence[FaceDetection]]
        | None = None,
    ) -> None:
        if dim <= 0 or face_dim <= 0:
            raise ValueError("embedding dimensions must be positive")
        self.dim = dim
        self.face_dim = face_dim
        self._caption = caption
        self._detections = detections

    def _default_caption(self, img: Any) -> str:
        return f"fake caption {_image_digest(img)[:12]}"

    def embed_image(self, img: Any) -> list[float]:
        vector = deterministic_vector(
            b"fake-image:" + _image_digest(img).encode("ascii"), self.dim
        )
        return validate_embedding(vector, dim=self.dim, field_name="image embedding")

    def embed_text(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        vector = deterministic_vector(b"fake-text:" + text.encode("utf-8"), self.dim)
        return validate_embedding(vector, dim=self.dim, field_name="text embedding")

    def caption(self, img: Any) -> str:
        spec = self._caption
        if spec is None:
            return self._default_caption(img)
        if isinstance(spec, str):
            return spec
        if callable(spec):
            return str(spec(img))
        if isinstance(spec, Mapping):
            digest = _image_digest(img)
            if digest in spec:
                return str(spec[digest])
            raw = _image_bytes(img)
            if raw in spec:
                return str(spec[raw])
            if isinstance(img, str) and img in spec:
                return str(spec[img])
            return self._default_caption(img)
        raise TypeError("caption must be a string, callable, mapping or None")

    def detect_faces(self, img: Any) -> list[FaceDetection]:
        spec = self._detections
        if spec is None:
            raw: Sequence[FaceDetection] = []
        elif callable(spec):
            raw = spec(img)
        else:
            raw = spec
        return validate_face_detections(list(raw), dim=self.face_dim)


# ---------------------------------------------------------------------------
# Local open-source model adapter (lazy/fail-closed)
# ---------------------------------------------------------------------------


def _configure_offline_environment() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _assert_local_model_id(model_id: str, *, field_name: str) -> str:
    if not isinstance(model_id, str):
        raise ModelConfigurationError(f"{field_name} must be a string")
    value = model_id.strip()
    if not value:
        raise ModelConfigurationError(f"{field_name} must not be empty")
    lower = value.lower()
    if "://" in value or lower.startswith("//"):
        raise ModelConfigurationError(
            f"{field_name} must reference a local model, external endpoint refused: "
            f"{value!r}"
        )
    if lower.startswith(("http:", "https:", "ftp:", "s3:", "gs:")):
        raise ModelConfigurationError(
            f"{field_name} must reference a local model, external endpoint refused: "
            f"{value!r}"
        )
    return value


def _local_path_if_pathlike(model_id: str) -> Path | None:
    if model_id.startswith(("/", "~", "./", "../")):
        return Path(model_id).expanduser()
    candidate = Path(model_id).expanduser()
    if candidate.exists():
        return candidate
    return None


def _coerce_image(img: Any) -> Any:
    if isinstance(img, (bytes, bytearray, memoryview)):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ModelConfigurationError(
                "local image analysis requires optional package 'Pillow'"
            ) from exc
        import io

        return Image.open(io.BytesIO(bytes(img)))
    if isinstance(img, (str, Path)):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ModelConfigurationError(
                "local image analysis requires optional package 'Pillow'"
            ) from exc
        return Image.open(img)
    return img


class LocalModelAnalyzer:
    """Lazy local-only adapter for open-source embedding/caption/face models.

    Production images provision model weights locally (Hugging Face cache or
    local directories). Runtime requests never download weights or call
    external AI endpoints; offline flags are forced and loaders pass
    ``local_files_only=True`` where supported.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embedding_processor: Any = None
        self._embedding_model: Any = None
        self._caption_processor: Any = None
        self._caption_model: Any = None
        self._face_app: Any = None
        self._torch: Any = None

        self._embedding_id = _assert_local_model_id(
            settings.model_embedding_id, field_name="model_embedding_id"
        )
        self._caption_id = _assert_local_model_id(
            settings.model_caption_id, field_name="model_caption_id"
        )
        self._face_id = _assert_local_model_id(
            settings.model_face_id, field_name="model_face_id"
        )
        if not isinstance(settings.model_device, str) or not settings.model_device.strip():
            raise ModelConfigurationError("model_device must not be empty")
        if settings.embedding_dim != EMBEDDING_DIM:
            raise ModelConfigurationError(
                f"embedding_dim must be {EMBEDDING_DIM} to match the vector schema"
            )
        if settings.face_embedding_dim != FACE_EMBEDDING_DIM:
            raise ModelConfigurationError(
                "face_embedding_dim must be "
                f"{FACE_EMBEDDING_DIM} to match the vector schema"
            )
        _configure_offline_environment()

    @property
    def model_versions(self) -> dict[str, str]:
        return {
            "embedding_model": self._embedding_id,
            "embedding_version": self.settings.model_embedding_version,
            "caption_model": self._caption_id,
            "caption_prompt_version": self.settings.model_caption_prompt_version,
            "face_model": self._face_id,
            "face_version": self.settings.model_face_version,
            "device": self.settings.model_device,
        }

    # Lazy loaders --------------------------------------------------------

    def _model_path_or_fail(self, model_id: str, kind: str) -> Path | None:
        path = _local_path_if_pathlike(model_id)
        if path is not None and not path.exists():
            raise ModelConfigurationError(
                f"local {kind} model path not found: {path}; "
                "provision local model files before running analysis"
            )
        return path

    @staticmethod
    def _import_torch() -> Any:
        try:
            import torch
        except ImportError as exc:
            raise ModelConfigurationError(
                "local model analysis requires optional packages 'torch' and "
                "'transformers'; install the local model runtime in the deployment image"
            ) from exc
        return torch

    def _ensure_embedding_loaded(self) -> None:
        if self._embedding_model is not None:
            return
        _configure_offline_environment()
        path = self._model_path_or_fail(self._embedding_id, "embedding")
        torch = self._import_torch()
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise ModelConfigurationError(
                "local embedding model requires optional package 'transformers'"
            ) from exc
        source = str(path) if path is not None else self._embedding_id
        try:
            processor = CLIPProcessor.from_pretrained(source, local_files_only=True)
            model = CLIPModel.from_pretrained(source, local_files_only=True)
            model.to(self.settings.model_device)
            model.eval()
        except Exception as exc:
            raise ModelConfigurationError(
                f"failed to load local embedding model "
                f"{self._embedding_id!r} offline; provision local "
                f"model files (HF_HUB_OFFLINE=1, local_files_only=True): {exc}"
            ) from exc
        self._embedding_processor = processor
        self._embedding_model = model
        self._torch = torch

    def _ensure_caption_loaded(self) -> None:
        if self._caption_model is not None:
            return
        _configure_offline_environment()
        path = self._model_path_or_fail(self._caption_id, "caption")
        torch = self._import_torch()
        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:
            raise ModelConfigurationError(
                "local caption model requires optional package 'transformers'"
            ) from exc
        source = str(path) if path is not None else self._caption_id
        try:
            processor = AutoProcessor.from_pretrained(source, local_files_only=True)
            model = AutoModelForVision2Seq.from_pretrained(
                source, local_files_only=True
            )
            model.to(self.settings.model_device)
            model.eval()
        except Exception as exc:
            raise ModelConfigurationError(
                f"failed to load local caption model "
                f"{self._caption_id!r} offline; provision local "
                f"model files (HF_HUB_OFFLINE=1, local_files_only=True): {exc}"
            ) from exc
        self._caption_processor = processor
        self._caption_model = model
        self._torch = torch

    def _resolve_face_model(self) -> tuple[Path, str, str]:
        path = self._model_path_or_fail(self._face_id, "face")
        if path is None:
            raise ModelConfigurationError(
                f"local face model {self._face_id!r} must be a "
                "provisioned local model directory path"
            )
        if not path.is_dir():
            raise ModelConfigurationError(
                f"local face model path is not a directory: {path}"
            )
        resolved_path = path.resolve()
        onnx_files = sorted(resolved_path.glob("*.onnx"))
        if not onnx_files:
            raise ModelConfigurationError(
                f"local face model directory contains no .onnx model files: "
                f"{resolved_path}; provision the InsightFace model pack locally "
                "before running analysis"
            )
        if resolved_path.parent.name == "models":
            root = resolved_path.parent.parent
            name = resolved_path.name
        else:
            # InsightFace resolves packs as os.path.join(root, "models", name).
            # Passing the validated absolute pack directory as name makes that
            # join resolve to the exact existing directory, so ensure_available()
            # never attempts a download.
            root = resolved_path.parent
            name = str(resolved_path)
        expected_dir = Path(os.path.join(str(root), "models", name)).resolve()
        if expected_dir != resolved_path:
            raise ModelConfigurationError(
                f"local face model path {resolved_path} cannot be mapped to a "
                "local InsightFace model directory"
            )
        return resolved_path, str(root), name

    def _ensure_face_loaded(self) -> None:
        if self._face_app is not None:
            return
        _configure_offline_environment()
        _, root, name = self._resolve_face_model()
        try:
            import insightface
        except ImportError as exc:
            raise ModelConfigurationError(
                "local face model requires optional package 'insightface'"
            ) from exc
        try:
            providers = (
                ["CPUExecutionProvider"]
                if self.settings.model_device.strip().lower() == "cpu"
                else ["CUDAExecutionProvider"]
            )
            ctx_id = -1 if self.settings.model_device.strip().lower() == "cpu" else 0
            app = insightface.app.FaceAnalysis(
                name=name,
                root=root,
                allowed_modules=["detection", "recognition"],
                providers=providers,
            )
            loaded_modules = set(getattr(app, "models", {}) or {})
            missing_modules = {"detection", "recognition"} - loaded_modules
            if missing_modules:
                raise ModelConfigurationError(
                    f"local face model {self._face_id!r} is missing required "
                    f"modules {sorted(missing_modules)}; provision the local "
                    "InsightFace pack with detection and recognition models"
                )
            app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        except ModelConfigurationError:
            raise
        except Exception as exc:
            raise ModelConfigurationError(
                f"failed to load local face model "
                f"{self._face_id!r} offline; provision local "
                f"model files before running analysis: {exc}"
            ) from exc
        self._face_app = app

    # MediaAnalyzer protocol ---------------------------------------------

    def embed_image(self, img: Any) -> list[float]:
        self._ensure_embedding_loaded()
        torch = self._torch
        image = _coerce_image(img)
        with torch.no_grad():
            inputs = self._embedding_processor(images=image, return_tensors="pt")
            inputs = {
                key: value.to(self.settings.model_device)
                for key, value in inputs.items()
            }
            features = self._embedding_model.get_image_features(**inputs)
        vector = features[0].detach().cpu().tolist()
        normalized = l2_normalize(vector)
        return validate_embedding(
            normalized,
            dim=self.settings.embedding_dim,
            field_name="image embedding",
        )

    def embed_text(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        self._ensure_embedding_loaded()
        torch = self._torch
        with torch.no_grad():
            inputs = self._embedding_processor(
                text=[text], return_tensors="pt", padding=True, truncation=True
            )
            inputs = {
                key: value.to(self.settings.model_device)
                for key, value in inputs.items()
            }
            features = self._embedding_model.get_text_features(**inputs)
        vector = features[0].detach().cpu().tolist()
        normalized = l2_normalize(vector)
        return validate_embedding(
            normalized,
            dim=self.settings.embedding_dim,
            field_name="text embedding",
        )

    def caption(self, img: Any) -> str:
        self._ensure_caption_loaded()
        torch = self._torch
        image = _coerce_image(img)
        with torch.no_grad():
            inputs = self._caption_processor(images=image, return_tensors="pt")
            inputs = {
                key: value.to(self.settings.model_device)
                for key, value in inputs.items()
            }
            generated = self._caption_model.generate(**inputs, max_new_tokens=64)
            decoded = self._caption_processor.batch_decode(
                generated, skip_special_tokens=True
            )
        return str(decoded[0]).strip()

    def detect_faces(self, img: Any) -> list[FaceDetection]:
        self._ensure_face_loaded()
        image = _coerce_image(img)
        try:
            import numpy as np
        except ImportError as exc:
            raise ModelConfigurationError(
                "local face analysis requires optional package 'numpy'"
            ) from exc
        try:
            rgb = np.asarray(image.convert("RGB"))
        except AttributeError as exc:
            raise ModelConfigurationError(
                "local face analysis expects a PIL-compatible image"
            ) from exc
        height, width = rgb.shape[:2]
        faces = self._face_app.get(rgb[:, :, ::-1].copy())
        detections: list[FaceDetection] = []
        for face in faces or []:
            bbox = getattr(face, "bbox", None)
            if bbox is None or len(bbox) != 4 or width <= 0 or height <= 0:
                continue
            x1, y1, x2, y2 = (float(value) for value in bbox)
            x = max(0.0, min(1.0, x1 / width))
            y = max(0.0, min(1.0, y1 / height))
            x2n = max(0.0, min(1.0, x2 / width))
            y2n = max(0.0, min(1.0, y2 / height))
            w = max(0.0, min(1.0 - x, x2n - x))
            h = max(0.0, min(1.0 - y, y2n - y))
            score = max(0.0, min(1.0, float(getattr(face, "det_score", 0.0))))
            raw_embedding = getattr(face, "embedding", None)
            if raw_embedding is None:
                continue
            embedding = l2_normalize(np.asarray(raw_embedding, dtype=float).tolist())
            detections.append(
                FaceDetection(
                    bbox=(x, y, w, h), score=score, embedding=embedding
                )
            )
        return validate_face_detections(
            detections, dim=self.settings.face_embedding_dim
        )


# ---------------------------------------------------------------------------
# Burst transport contract (used by the remote burst worker/API later)
# ---------------------------------------------------------------------------


@runtime_checkable
class ArtifactUpload(Protocol):
    def push_artifact(
        self,
        job_id: uuid.UUID | str,
        kind: str,
        filename: str,
        content: BinaryIO,
    ) -> str: ...


@runtime_checkable
class BurstTransport(ArtifactUpload, Protocol):
    def complete_job(
        self, job_id: uuid.UUID | str, payload: dict[str, Any]
    ) -> None: ...

    def fail_job(self, job_id: uuid.UUID | str, error: str) -> None: ...
