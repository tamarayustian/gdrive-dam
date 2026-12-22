"""Offline tests for the photo/video processing pipeline and local worker."""

from __future__ import annotations

import hashlib
import io
import math
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.drive.base import DriveItemInfo
from app.models import (
    AutoAnnotation,
    ChangeEvent,
    DriveItem,
    FaceCluster,
    FaceClusterMember,
    FaceObservation,
    Job,
    MasterEntity,
    MediaArtifact,
    utcnow,
)
from app.worker.analyzer import (
    FaceDetection,
    FakeAnalyzer,
    ModelConfigurationError,
)
from app.worker.artifacts import ArtifactStore, ArtifactTooLargeError
from app.worker.local_worker import LocalWorker
from app.worker.media import (
    MediaMetadata,
    MediaProbe,
    MediaProcessingTimeoutError,
    extract_video_frames,
    make_thumbnail,
    make_video_proxy,
)
from app.worker.pipeline import (
    InvalidMediaError,
    ProcessingContext,
    ProcessedPayload,
    ProcessedResult,
    UnsupportedMediaError,
    process_file,
    process_media,
)
from app.worker.queue import JobQueue

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
EXIF_TIME = "2021:03:04 05:06:07"
VIDEO_CREATION_TIME = "2024-05-06T07:08:09Z"
EXPECTED_VIDEO_CREATED = datetime(2024, 5, 6, 7, 8, 9, tzinfo=timezone.utc)

pytestmark = pytest.mark.skipif(
    not FFMPEG or not FFPROBE, reason="ffmpeg/ffprobe are required for media tests"
)


# ---------------------------------------------------------------------------
# Media fixtures / fakes
# ---------------------------------------------------------------------------


def make_jpeg(
    width: int = 64,
    height: int = 48,
    *,
    exif_time: str | None = EXIF_TIME,
    offset: str | None = None,
    color: tuple[int, int, int] = (180, 40, 60),
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    exif = Image.Exif()
    if exif_time is not None:
        exif[36867] = exif_time
    if offset is not None:
        exif[36881] = offset
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


def _ffprobe_json(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    import json

    return json.loads(result.stdout)


def _make_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    duration: float = 2.0,
    creation_time: str = VIDEO_CREATION_TIME,
) -> Path:
    cmd = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={width}x{height}:rate=10:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        "-metadata",
        f"creation_time={creation_time}",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    return path


@pytest.fixture(scope="session")
def video_bytes(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = tmp_path_factory.mktemp("media") / "sample.mp4"
    _make_video(path, width=320, height=240, duration=2.0)
    return path.read_bytes()


@pytest.fixture(scope="session")
def tall_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("media-tall") / "tall.mp4"
    _make_video(path, width=540, height=960, duration=1.0)
    return path


class TrackingStream(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.was_closed = False

    def close(self) -> None:
        self.was_closed = True
        super().close()


class FakeDriveSource:
    """In-memory DriveSource fake tracking downloads and stream closure."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files: dict[str, bytes] = dict(files or {})
        self.download_calls: list[str] = []
        self.streams: list[TrackingStream] = []
        self.error: Exception | None = None

    def add(self, file_id: str, data: bytes) -> None:
        self.files[file_id] = data

    def list_media(self, drive_id: str, page_token: str | None = None):
        return [], None

    def get_changes(self, drive_id: str, start_page_token: str):
        return [], None

    def get_start_page_token(self, drive_id: str) -> str:
        return "token"

    def download(self, file_id: str):
        self.download_calls.append(file_id)
        if self.error is not None:
            raise self.error
        stream = TrackingStream(self.files[file_id])
        self.streams.append(stream)
        return stream


def _face_detection() -> FaceDetection:
    return FaceDetection(
        bbox=(0.1, 0.2, 0.3, 0.4),
        score=0.93,
        embedding=[1.0] + [0.0] * 511,
    )


@pytest.fixture
def fake_analyzer() -> FakeAnalyzer:
    return FakeAnalyzer(
        caption="people singing together on a stage",
        detections=[_face_detection()],
    )


@pytest.fixture
def artifact_store(settings: Settings) -> ArtifactStore:
    return ArtifactStore(settings.derived_root, max_bytes=50 * 1024 * 1024)


@pytest.fixture
def fake_drive() -> FakeDriveSource:
    return FakeDriveSource()


def _seed_drive_item(
    db_session: Session,
    data: bytes,
    file_id: str,
    *,
    mime: str = "image/jpeg",
    name: str | None = None,
    revision: str = "1",
    media_type: str | None = None,
    status: str = "indexing",
) -> tuple[DriveItem, Job]:
    if media_type is None:
        media_type = "video" if mime.startswith("video/") else "photo"
    if name is None:
        suffix = ".mp4" if media_type == "video" else ".jpg"
        name = f"{file_id}{suffix}"
    item = DriveItem(
        drive_file_id=file_id,
        drive_id="drive-main",
        name=name,
        mime=mime,
        size_bytes=len(data),
        revision=revision,
        md5=hashlib.md5(data).hexdigest(),
        parent_path="/Media",
        media_type=media_type,
        status=status,
    )
    db_session.add(item)
    db_session.flush()
    job = JobQueue(db_session).enqueue(
        "index_media",
        {
            "drive_file_id": file_id,
            "drive_id": "drive-main",
            "revision": revision,
        },
        dedupe_key=f"index_media:{file_id}:{revision}",
        max_attempts=3,
    )
    db_session.commit()
    return item, job


def _make_ctx(
    db_session: Session,
    fake_drive: FakeDriveSource,
    analyzer: Any,
    artifact_store: ArtifactStore,
    settings: Settings,
    *,
    temp_root: Path | None = None,
) -> ProcessingContext:
    return ProcessingContext(
        db=db_session,
        source=fake_drive,
        analyzer=analyzer,
        artifacts=artifact_store,
        settings=settings,
        temp_root=temp_root,
    )


def _norm(vector: Any) -> float:
    values = [float(value) for value in vector]
    return math.sqrt(sum(value * value for value in values))


def _derived_files(settings: Settings) -> list[Path]:
    root = settings.derived_root
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file())


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("external network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


# ---------------------------------------------------------------------------
# Media helpers
# ---------------------------------------------------------------------------


def test_media_probe_extracts_exif_and_video_creation_time_utc(
    video_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    photo = Image.open(io.BytesIO(make_jpeg()))
    metadata = MediaProbe.extract_metadata(
        io.BytesIO(make_jpeg()), "photo.jpg", "image/jpeg"
    )
    assert isinstance(metadata, MediaMetadata)
    assert metadata.capture_time == datetime(2021, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    assert metadata.capture_time.tzinfo is not None
    assert metadata.timezone_source == "exif_datetime_original"
    assert metadata.width == 64 and metadata.height == 48
    assert metadata.duration_s is None
    assert photo.size == (64, 48)

    offset_meta = MediaProbe.extract_metadata(
        io.BytesIO(make_jpeg(exif_time="2021:03:04 05:06:07", offset="+08:00")),
        "offset.jpg",
        "image/jpeg",
    )
    assert offset_meta.capture_time == datetime(
        2021, 3, 3, 21, 6, 7, tzinfo=timezone.utc
    )
    assert offset_meta.timezone_source == "exif_datetime_original_offset"

    no_exif = MediaProbe.extract_metadata(
        io.BytesIO(make_jpeg(exif_time=None)), "plain.jpg", "image/jpeg"
    )
    assert no_exif.capture_time is None
    assert no_exif.timezone_source == "none"

    video_path = None
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        video_path = Path(tmp) / "sample.mp4"
        video_path.write_bytes(video_bytes)
        with open(video_path, "rb") as video_handle:
            video_meta = MediaProbe.extract_metadata(
                video_handle, "sample.mp4", "video/mp4"
            )
    assert video_meta.capture_time == EXPECTED_VIDEO_CREATED
    assert video_meta.capture_time.tzinfo is not None
    assert video_meta.timezone_source == "ffprobe_creation_time_utc"
    assert video_meta.width == 320 and video_meta.height == 240
    assert video_meta.duration_s is not None
    assert 1.5 <= video_meta.duration_s <= 2.5
    assert video_meta.frames is not None and video_meta.frames > 0

    with pytest.raises(InvalidMediaError):
        MediaProbe.extract_metadata(
            io.BytesIO(b"not an image"), "broken.jpg", "image/jpeg"
        )
    with pytest.raises(InvalidMediaError):
        MediaProbe.extract_metadata(
            io.BytesIO(b"not a video"), "broken.mp4", "video/mp4"
        )
    with pytest.raises(UnsupportedMediaError):
        MediaProbe.extract_metadata(
            io.BytesIO(b"%PDF"), "doc.pdf", "application/pdf"
        )


def test_make_thumbnail_extract_frames_and_video_proxy(
    tmp_path: Path,
    video_bytes: bytes,
    tall_video_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    source = Image.new("RGB", (1000, 500), color=(10, 120, 200))
    thumb = make_thumbnail(source, max_px=480)
    thumb_img = Image.open(io.BytesIO(thumb))
    assert thumb_img.format == "JPEG"
    assert max(thumb_img.size) == 480
    assert thumb_img.size == (480, 240)

    source_path = tmp_path / "sample.mp4"
    source_path.write_bytes(video_bytes)
    frames_one = extract_video_frames(source_path, count=4)
    frames_two = extract_video_frames(source_path, count=4)
    assert len(frames_one) == 4
    times_one = [t for t, _ in frames_one]
    times_two = [t for t, _ in frames_two]
    assert times_one == times_two
    assert times_one == sorted(times_one)
    assert len(set(times_one)) == 4
    assert all(0.0 <= t <= 5.0 for t in times_one)
    assert all(isinstance(img, Image.Image) for _, img in frames_one)
    assert [img.tobytes() for _, img in frames_one] == [
        img.tobytes() for _, img in frames_two
    ]

    dst = tmp_path / "proxy.mp4"
    info = make_video_proxy(tall_video_path, dst, max_height=720)
    assert info.path == dst and dst.is_file() and info.size_bytes == dst.stat().st_size
    assert info.height <= 720 and info.width <= 720
    assert info.video_codec == "h264"
    assert info.audio_codec == "aac"
    probe = _ffprobe_json(dst)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert vstream["codec_name"] == "h264"
    assert astream["codec_name"] == "aac"
    assert int(vstream["height"]) <= 720


# ---------------------------------------------------------------------------
# Pure process_file contract (R5)
# ---------------------------------------------------------------------------


class RecordingSink:
    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []

    def save_artifact(
        self,
        kind: str,
        filename: str,
        content: bytes,
        *,
        frame_time_s: float | None = None,
    ) -> str:
        data = bytes(content)
        self.saved.append(
            {
                "kind": kind,
                "filename": filename,
                "content": data,
                "frame_time_s": frame_time_s,
            }
        )
        return f"fake://{kind}/{filename}"


def test_process_file_is_pure_and_returns_payload_for_burst_reuse(
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    jpg = make_jpeg()
    sink = RecordingSink()
    temp_root = tmp_path / "pure-temp"
    item = DriveItemInfo(
        file_id="pure-1",
        drive_id="drive-main",
        name="photo.jpg",
        mime="image/jpeg",
        size=len(jpg),
        revision="1",
    )
    payload = process_file(
        item,
        io.BytesIO(jpg),
        fake_analyzer,
        sink,
        settings=settings,
        temp_root=temp_root,
    )
    assert isinstance(payload, ProcessedPayload)
    assert payload.file_id == "pure-1"
    assert payload.media_type == "photo"
    assert payload.capture_time == datetime(2021, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    assert payload.capture_time_source == "exif_datetime_original"
    assert payload.visual_embedding is not None
    assert len(payload.visual_embedding) == 512
    assert len(payload.annotations) >= 1
    assert payload.annotations[0].description == "people singing together on a stage"
    assert len(payload.faces) == 1
    assert payload.faces[0].frame_time_s is None
    assert [a.kind for a in payload.artifacts] == ["thumbnail"]
    assert [entry["kind"] for entry in sink.saved] == ["thumbnail"]
    assert sink.saved[0]["content"] != jpg
    assert not temp_root.exists()
    assert not any(sink_path.get("content") == jpg for sink_path in sink.saved)

    with pytest.raises(UnsupportedMediaError):
        process_file(
            DriveItemInfo(
                file_id="doc",
                drive_id="drive-main",
                name="doc.pdf",
                mime="application/pdf",
            ),
            io.BytesIO(b"%PDF-1.4"),
            fake_analyzer,
            RecordingSink(),
            settings=settings,
        )
    with pytest.raises(InvalidMediaError):
        process_file(
            item,
            io.BytesIO(b"not a jpeg"),
            fake_analyzer,
            RecordingSink(),
            settings=settings,
        )


# ---------------------------------------------------------------------------
# Photo / video processing and persistence
# ---------------------------------------------------------------------------


def test_photo_pipeline_stores_only_derived_and_sets_searchable_fields(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "photo-1")
    fake_drive.add("photo-1", jpg)
    temp_root = tmp_path / "job-temp"

    result = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=temp_root,
        ),
    )

    assert isinstance(result, ProcessedResult)
    assert result.item_id == item.id
    assert result.annotation_count >= 1
    assert result.face_count == 1
    assert result.model_versions["embedding_model"] == settings.model_embedding_id
    assert result.model_versions["caption_prompt_version"] == (
        settings.model_caption_prompt_version
    )

    db_session.expire_all()
    db_item = db_session.get(DriveItem, item.id)
    assert db_item is not None
    assert db_item.status == "ready"
    assert db_item.last_error is None
    assert db_item.indexed_at is not None
    assert db_item.capture_time == datetime(2021, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    assert db_item.capture_time_source == "exif_datetime_original"
    assert db_item.visual_embedding is not None
    assert len(list(db_item.visual_embedding)) == 512
    assert abs(_norm(db_item.visual_embedding) - 1.0) < 1e-4
    assert db_item.model_versions_json is not None
    assert db_item.model_versions_json["embedding_model"] == settings.model_embedding_id
    assert db_item.model_versions_json["caption_prompt_version"] == (
        settings.model_caption_prompt_version
    )

    annotations = db_session.scalars(
        select(AutoAnnotation).where(AutoAnnotation.item_id == item.id)
    ).all()
    assert len(annotations) == result.annotation_count == 1
    annotation = annotations[0]
    assert annotation.description == "people singing together on a stage"
    assert annotation.segment_start_s is None and annotation.segment_end_s is None
    assert annotation.model == settings.model_caption_id
    assert annotation.prompt_version == settings.model_caption_prompt_version
    assert len(list(annotation.embedding)) == 512
    assert abs(_norm(annotation.embedding) - 1.0) < 1e-4

    faces = db_session.scalars(
        select(FaceObservation).where(FaceObservation.item_id == item.id)
    ).all()
    assert len(faces) == 1
    assert faces[0].frame_time_s is None
    assert faces[0].model == settings.model_face_id
    assert faces[0].det_score == pytest.approx(0.93)
    assert faces[0].bbox_json["x"] == pytest.approx(0.1)
    assert faces[0].bbox_json["y"] == pytest.approx(0.2)
    assert faces[0].bbox_json["w"] == pytest.approx(0.3)
    assert faces[0].bbox_json["h"] == pytest.approx(0.4)
    assert len(list(faces[0].embedding)) == 512
    assert abs(_norm(faces[0].embedding) - 1.0) < 1e-4

    records = artifact_store.list_item(item.id)
    assert [record.kind for record in records] == ["thumbnail"]
    assert artifact_store.kinds(item.id) == ["thumbnail"]
    assert len([a for a in result.artifacts if a.kind == "thumbnail"]) == 1
    thumb_path = records[0].path
    thumb_img = Image.open(thumb_path)
    assert thumb_img.format == "JPEG"
    assert max(thumb_img.size) <= settings.thumbnail_max_px

    artifacts = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item.id)
    ).all()
    assert len(artifacts) == 1
    assert artifacts[0].kind == "thumbnail"
    assert artifacts[0].path == records[0].relpath
    assert artifacts[0].width == thumb_img.width
    assert artifacts[0].height == thumb_img.height

    derived_files = _derived_files(settings)
    assert derived_files == [thumb_path]
    original_sha = hashlib.sha256(jpg).hexdigest()
    for path in derived_files:
        assert path.name != "original.jpg"
        assert hashlib.sha256(path.read_bytes()).hexdigest() != original_sha
    assert not temp_root.exists()
    assert fake_drive.download_calls == ["photo-1"]
    assert fake_drive.streams[0].was_closed is True


def test_video_pipeline_creates_proxy_and_frame_evidence(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    video_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    item, job = _seed_drive_item(
        db_session,
        video_bytes,
        "video-1",
        mime="video/mp4",
        name="service.mp4",
    )
    fake_drive.add("video-1", video_bytes)
    temp_root = tmp_path / "video-job-temp"

    result = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=temp_root,
        ),
    )

    assert isinstance(result, ProcessedResult)
    assert result.annotation_count == settings.video_frame_count
    assert result.face_count == settings.video_frame_count
    db_session.expire_all()
    db_item = db_session.get(DriveItem, item.id)
    assert db_item is not None and db_item.status == "ready"
    assert db_item.last_error is None and db_item.indexed_at is not None
    assert db_item.capture_time == EXPECTED_VIDEO_CREATED
    assert db_item.capture_time.tzinfo is not None
    assert db_item.capture_time_source == "ffprobe_creation_time_utc"
    assert db_item.visual_embedding is not None
    assert len(list(db_item.visual_embedding)) == 512
    assert abs(_norm(db_item.visual_embedding) - 1.0) < 1e-4
    assert db_item.model_versions_json is not None

    kinds = artifact_store.kinds(item.id)
    assert "video_proxy" in kinds and "poster" in kinds
    assert kinds == ["poster", "video_proxy"]
    records = artifact_store.list_item(item.id)
    proxy_record = next(r for r in records if r.kind == "video_proxy")
    poster_record = next(r for r in records if r.kind == "poster")
    assert proxy_record.path.suffix == ".mp4"
    assert poster_record.path.suffix == ".jpg"
    probe = _ffprobe_json(proxy_record.path)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert vstream["codec_name"] == "h264"
    assert astream["codec_name"] == "aac"
    assert int(vstream["height"]) <= settings.proxy_max_height
    assert Image.open(poster_record.path).format == "JPEG"

    annotations = db_session.scalars(
        select(AutoAnnotation)
        .where(AutoAnnotation.item_id == item.id)
        .order_by(AutoAnnotation.segment_start_s)
    ).all()
    assert len(annotations) == settings.video_frame_count
    assert all(a.description == "people singing together on a stage" for a in annotations)
    assert all(a.segment_start_s is not None for a in annotations)
    assert all(a.segment_end_s is not None for a in annotations)
    assert annotations[0].segment_start_s == pytest.approx(0.0)
    assert annotations[-1].segment_end_s == pytest.approx(2.0, abs=0.5)
    assert annotations[-1].segment_end_s > annotations[0].segment_start_s
    strictly_increasing = [
        annotations[i].segment_start_s < annotations[i].segment_end_s
        for i in range(len(annotations))
    ]
    assert all(strictly_increasing)
    annotation_embeddings = [list(a.embedding) for a in annotations]
    assert all(
        len(v) == 512 and abs(_norm(v) - 1.0) < 1e-4
        for v in annotation_embeddings
    )

    observations = db_session.scalars(
        select(FaceObservation)
        .where(FaceObservation.item_id == item.id)
        .order_by(FaceObservation.frame_time_s)
    ).all()
    assert len(observations) == settings.video_frame_count
    assert all(o.frame_time_s is not None for o in observations)
    assert any(o.frame_time_s is not None for o in observations)
    frame_times = sorted({o.frame_time_s for o in observations})
    assert len(frame_times) == settings.video_frame_count
    assert frame_times == sorted(frame_times)
    assert frame_times[0] >= 0.0 and frame_times[-1] <= 2.5
    assert all(o.model == settings.model_face_id for o in observations)

    db_artifacts = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item.id)
    ).all()
    by_kind = {a.kind: a for a in db_artifacts}
    assert set(by_kind) == {"poster", "video_proxy"}
    assert by_kind["video_proxy"].duration_s == pytest.approx(2.0, abs=0.5)
    assert by_kind["video_proxy"].height <= settings.proxy_max_height
    assert by_kind["poster"].width is not None and by_kind["poster"].height is not None
    assert by_kind["poster"].width > 0 and by_kind["poster"].height > 0

    derived_files = _derived_files(settings)
    assert sorted(derived_files) == sorted(r.path for r in records)
    original_sha = hashlib.sha256(video_bytes).hexdigest()
    for path in derived_files:
        assert hashlib.sha256(path.read_bytes()).hexdigest() != original_sha
        assert path.name not in {"original.mp4", "service.mp4"}
    assert not temp_root.exists()
    assert fake_drive.streams[0].was_closed is True


# ---------------------------------------------------------------------------
# Reprocess / skip semantics
# ---------------------------------------------------------------------------


def test_reprocess_removes_previous_derived_artifacts_and_rows(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "reprocess-1")
    fake_drive.add("reprocess-1", jpg)
    delete_calls: list[Any] = []
    original_delete = artifact_store.delete_item

    def tracked_delete(item_id: Any, **kwargs: Any) -> None:
        delete_calls.append(item_id)
        original_delete(item_id, **kwargs)

    artifact_store.delete_item = tracked_delete  # type: ignore[method-assign]
    temp_root = tmp_path / "reprocess-temp"

    first = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=temp_root,
        ),
    )
    assert first is not None
    first_records = artifact_store.list_item(item.id)
    assert len(first_records) == 1
    first_path = first_records[0].path
    assert first_path.exists()
    first_annotation_ids = set(
        db_session.scalars(
            select(AutoAnnotation.id).where(AutoAnnotation.item_id == item.id)
        ).all()
    )
    first_face_ids = set(
        db_session.scalars(
            select(FaceObservation.id).where(FaceObservation.item_id == item.id)
        ).all()
    )
    first_embedding = [float(v) for v in db_session.get(DriveItem, item.id).visual_embedding]

    second = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=temp_root,
        ),
    )
    assert second is not None
    assert delete_calls and delete_calls[0] == item.id
    assert not first_path.exists()
    second_records = artifact_store.list_item(item.id)
    assert len(second_records) == 1
    assert second_records[0].path != first_path
    assert second_records[0].path.exists()
    db_session.expire_all()
    assert (
        db_session.scalar(
            select(func.count())
            .select_from(AutoAnnotation)
            .where(AutoAnnotation.item_id == item.id)
        )
        == 1
    )
    assert (
        db_session.scalar(
            select(func.count())
            .select_from(FaceObservation)
            .where(FaceObservation.item_id == item.id)
        )
        == 1
    )
    second_annotation_ids = set(
        db_session.scalars(
            select(AutoAnnotation.id).where(AutoAnnotation.item_id == item.id)
        ).all()
    )
    second_face_ids = set(
        db_session.scalars(
            select(FaceObservation.id).where(FaceObservation.item_id == item.id)
        ).all()
    )
    assert second_annotation_ids.isdisjoint(first_annotation_ids)
    assert second_face_ids.isdisjoint(first_face_ids)
    second_embedding = [
        float(v) for v in db_session.get(DriveItem, item.id).visual_embedding
    ]
    assert second_embedding == pytest.approx(first_embedding, abs=1e-5)
    assert sorted(_derived_files(settings)) == [second_records[0].path]
    assert not temp_root.exists()


def test_process_media_skips_superseded_revision_and_deleted_item(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "stale-1", revision="2")
    fake_drive.add("stale-1", jpg)
    # Simulate a job queued for an older revision.
    stale_job = JobQueue(db_session).enqueue(
        "index_media",
        {
            "drive_file_id": "stale-1",
            "drive_id": "drive-main",
            "revision": "1",
        },
        dedupe_key="index_media:stale-1:1",
    )
    db_session.commit()
    result = process_media(
        stale_job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=tmp_path / "stale-temp",
        ),
    )
    assert result is None
    assert fake_drive.download_calls == []
    assert artifact_store.list_item(item.id) == []

    item.status = "deleted"
    # Deleted items skip Drive processing but clean up any leftover derived artifacts.
    artifact_store.save_bytes(item.id, "thumbnail", b"stale-derived", suffix=".jpg")
    db_session.commit()
    deleted_result = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=tmp_path / "deleted-temp",
        ),
    )
    assert deleted_result is None
    assert fake_drive.download_calls == []
    assert artifact_store.list_item(item.id) == []
    assert not (tmp_path / "stale-temp").exists()
    assert not (tmp_path / "deleted-temp").exists()


# ---------------------------------------------------------------------------
# Failure cleanup and retry classification
# ---------------------------------------------------------------------------


def test_invalid_media_marks_item_failed_and_cleans_up(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    broken = b"this is definitely not a jpeg"
    item, job = _seed_drive_item(db_session, broken, "broken-1")
    fake_drive.add("broken-1", broken)
    temp_root = tmp_path / "broken-temp"

    with pytest.raises(InvalidMediaError) as exc_info:
        process_media(
            job,
            _make_ctx(
                db_session,
                fake_drive,
                fake_analyzer,
                artifact_store,
                settings,
                temp_root=temp_root,
            ),
        )
    assert "invalid" in str(exc_info.value).lower() or "image" in str(
        exc_info.value
    ).lower()
    db_session.expire_all()
    db_item = db_session.get(DriveItem, item.id)
    assert db_item is not None
    assert db_item.status == "failed"
    assert db_item.last_error is not None
    assert "invalid" in db_item.last_error.lower() or "image" in db_item.last_error.lower()
    assert db_item.visual_embedding is None
    assert db_session.scalar(select(func.count()).select_from(AutoAnnotation)) == 0
    assert db_session.scalar(select(func.count()).select_from(FaceObservation)) == 0
    assert db_session.scalar(select(func.count()).select_from(MediaArtifact)) == 0
    assert artifact_store.list_item(item.id) == []
    assert _derived_files(settings) == []
    assert not temp_root.exists()


def test_local_worker_marks_invalid_media_terminal_and_transient_retryable(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    broken = b"not a video"
    bad_item, bad_job = _seed_drive_item(
        db_session,
        broken,
        "bad-video",
        mime="video/mp4",
        name="bad.mp4",
    )
    fake_drive.add("bad-video", broken)
    temp_root = tmp_path / "worker-invalid-temp"
    worker = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        artifact_store,
        settings=settings,
        temp_root=temp_root,
    )
    assert worker.run_once("worker-invalid") is None
    db_session.expire_all()
    stored_bad_job = db_session.get(Job, bad_job.id)
    assert stored_bad_job is not None
    assert stored_bad_job.status == "failed"
    assert stored_bad_job.last_error is not None
    assert stored_bad_job.locked_by is None
    stored_bad_item = db_session.get(DriveItem, bad_item.id)
    assert stored_bad_item is not None and stored_bad_item.status == "failed"
    assert stored_bad_item.last_error is not None
    assert artifact_store.list_item(bad_item.id) == []
    assert _derived_files(settings) == []
    assert not temp_root.exists()

    # A temporary Drive error fails the queue attempt retryably, not permanently.
    jpg = make_jpeg()
    good_item, good_job = _seed_drive_item(db_session, jpg, "temporary-1")
    fake_drive.add("temporary-1", jpg)
    fake_drive.error = ConnectionError("drive temporarily unavailable")
    worker2 = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        artifact_store,
        settings=settings,
        temp_root=temp_root,
    )
    assert worker2.run_once("worker-temp") is None
    db_session.expire_all()
    stored_good_job = db_session.get(Job, good_job.id)
    assert stored_good_job is not None
    assert stored_good_job.status == "queued"
    assert stored_good_job.attempts == 1
    assert stored_good_job.last_error is not None
    assert "drive temporarily unavailable" in stored_good_job.last_error
    stored_good_item = db_session.get(DriveItem, good_item.id)
    assert stored_good_item is not None
    assert stored_good_item.status == "indexing"
    assert stored_good_item.visual_embedding is None
    assert artifact_store.list_item(good_item.id) == []
    assert _derived_files(settings) == []
    assert not temp_root.exists()


class ExplodingAnalyzer(FakeAnalyzer):
    def __init__(self) -> None:
        super().__init__(
            caption="should not finish",
            detections=[_face_detection()],
        )

    def embed_text(self, text: str) -> list[float]:
        raise RuntimeError("local model failed mid-processing")


def test_transient_failure_cleans_partial_derived_and_removes_old_artifacts(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "transient-1")
    fake_drive.add("transient-1", jpg)
    temp_root = tmp_path / "transient-temp"
    first = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=temp_root,
        ),
    )
    assert first is not None
    old_paths = [record.path for record in artifact_store.list_item(item.id)]
    assert old_paths and all(path.exists() for path in old_paths)

    with pytest.raises(RuntimeError) as exc_info:
        process_media(
            job,
            _make_ctx(
                db_session,
                fake_drive,
                ExplodingAnalyzer(),
                artifact_store,
                settings,
                temp_root=temp_root,
            ),
        )
    assert "local model failed mid-processing" in str(exc_info.value)
    db_session.expire_all()
    db_item = db_session.get(DriveItem, item.id)
    assert db_item is not None
    assert db_item.status == "indexing"
    assert db_item.last_error is not None
    assert "local model failed mid-processing" in db_item.last_error
    assert db_item.visual_embedding is None
    assert db_session.scalar(select(func.count()).select_from(AutoAnnotation)) == 0
    assert db_session.scalar(select(func.count()).select_from(FaceObservation)) == 0
    assert db_session.scalar(select(func.count()).select_from(MediaArtifact)) == 0
    assert artifact_store.list_item(item.id) == []
    assert all(not path.exists() for path in old_paths)
    assert _derived_files(settings) == []
    assert not temp_root.exists()


# ---------------------------------------------------------------------------
# Local worker lifecycle
# ---------------------------------------------------------------------------


def test_local_worker_run_once_completes_queue_job_and_returns_none_when_empty(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "worker-photo")
    fake_drive.add("worker-photo", jpg)
    temp_root = tmp_path / "worker-temp"
    worker = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        artifact_store,
        settings=settings,
        temp_root=temp_root,
    )
    result = worker.run_once("worker-1")
    assert isinstance(result, ProcessedResult)
    assert result.item_id == item.id
    db_session.expire_all()
    stored_job = db_session.get(Job, job.id)
    assert stored_job is not None
    assert stored_job.status == "succeeded"
    assert stored_job.locked_by is None
    assert stored_job.result_json is not None
    assert stored_job.result_json["item_id"] == str(item.id)
    assert stored_job.result_json["annotation_count"] == result.annotation_count
    assert stored_job.result_json["face_count"] == result.face_count
    assert stored_job.result_json["model_versions"]["embedding_model"] == (
        settings.model_embedding_id
    )
    stored_item = db_session.get(DriveItem, item.id)
    assert stored_item is not None and stored_item.status == "ready"
    assert artifact_store.kinds(item.id) == ["thumbnail"]
    assert not temp_root.exists()
    # No more jobs for this worker.
    assert worker.run_once("worker-1") is None


def test_local_worker_run_forever_stops_via_stop_and_sigterm(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        artifact_store,
        settings=settings,
    )
    thread = threading.Thread(
        target=lambda: worker.run_forever(
            "worker-loop", poll_seconds=0.02, install_signal_handlers=False
        ),
        daemon=True,
    )
    thread.start()
    time.sleep(0.08)
    assert thread.is_alive()
    worker.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert worker._stop_event.is_set()

    # SIGTERM handler is installed, triggers stop, and previous handlers restore.
    real_getsignal = signal.getsignal
    signal_calls: list[tuple[int, Any, Any]] = []
    handlers: dict[int, Any] = {}

    def fake_signal(sig: int, handler: Any) -> Any:
        previous = real_getsignal(sig)
        signal_calls.append((sig, handler, previous))
        if callable(handler):
            handlers[sig] = handler
        return previous

    monkeypatch.setattr(signal, "signal", fake_signal)
    worker2 = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        artifact_store,
        settings=settings,
    )

    def send_sigterm() -> None:
        handler = handlers.get(signal.SIGTERM)
        if handler is not None:
            handler(signal.SIGTERM, None)

    timer = threading.Timer(0.06, send_sigterm)
    timer.start()
    started = time.monotonic()
    worker2.run_forever(
        "worker-sig", poll_seconds=0.02, install_signal_handlers=True
    )
    elapsed = time.monotonic() - started
    timer.cancel()
    timer.join(timeout=1.0)
    assert elapsed < 2.0
    assert worker2._stop_event.is_set()
    installed = [
        handler for sig, handler, _ in signal_calls if sig == signal.SIGTERM
    ]
    assert any(callable(handler) for handler in installed)
    assert len(installed) >= 2  # install + restore


def test_video_frame_count_env_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HMCC_VIDEO_FRAME_COUNT", "4")
    loaded = Settings(_env_file=None)
    assert loaded.video_frame_count == 4
    direct = Settings(_env_file=None, video_frame_count=3)
    assert direct.video_frame_count == 3


# ---------------------------------------------------------------------------
# Review round 1 regressions: setup failure, guarded cleanup, concurrency,
# streamed/oversized proxies and generation-scoped artifacts
# ---------------------------------------------------------------------------


class MutatingAnalyzer(FakeAnalyzer):
    def __init__(self, action: Any, error: BaseException) -> None:
        super().__init__(
            caption="mutating caption",
            detections=[_face_detection()],
        )
        self._action = action
        self._error = error

    def caption(self, img: Any) -> str:
        self._action()
        raise self._error


def test_local_worker_dependency_setup_failure_does_not_claim_job(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    artifact_store: ArtifactStore,
) -> None:
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "setup-fail-1")
    fake_drive.add("setup-fail-1", jpg)
    bad_settings = settings.model_copy(
        update={"model_embedding_id": "https://external.example/model"}
    )
    worker = LocalWorker(
        db_session,
        fake_drive,
        analyzer=None,
        artifacts=artifact_store,
        settings=bad_settings,
    )
    with pytest.raises(ModelConfigurationError):
        worker.run_once("worker-bad-config")
    db_session.expire_all()
    stored_job = db_session.get(Job, job.id)
    assert stored_job is not None
    assert stored_job.status == "queued"
    assert stored_job.attempts == 0
    assert stored_job.locked_by is None
    assert stored_job.locked_at is None
    assert stored_job.last_error is None
    stored_item = db_session.get(DriveItem, item.id)
    assert stored_item is not None and stored_item.status == "indexing"
    assert artifact_store.list_item(item.id) == []


def test_local_worker_stop_sets_injected_stop_event(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
) -> None:
    worker = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        artifact_store,
        settings=settings,
    )
    injected = threading.Event()
    thread = threading.Thread(
        target=lambda: worker.run_forever(
            "worker-injected",
            poll_seconds=0.02,
            stop_event=injected,
            install_signal_handlers=False,
        ),
        daemon=True,
    )
    thread.start()
    time.sleep(0.05)
    worker.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert injected.is_set()


@pytest.mark.parametrize(
    "status,error",
    [
        ("deleted", RuntimeError("transient failure after deletion")),
        (
            "trashed",
            InvalidMediaError("invalid image media: trashed while running"),
        ),
    ],
)
def test_failure_cleanup_preserves_deleted_or_trashed_item_state(
    db_session: Session,
    engine: Any,
    settings: Settings,
    fake_drive: FakeDriveSource,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    status: str,
    error: BaseException,
) -> None:
    jpg = make_jpeg()
    item, job = _seed_drive_item(
        db_session, jpg, f"state-{status}", revision="1"
    )
    fake_drive.add(f"state-{status}", jpg)
    temp_root = tmp_path / f"temp-{status}"

    def mark_state() -> None:
        with Session(engine, expire_on_commit=False) as other:
            row = other.get(DriveItem, item.id)
            assert row is not None
            row.status = status
            row.last_error = f"sync marked {status}"
            other.commit()

    analyzer = MutatingAnalyzer(mark_state, error)
    with pytest.raises(type(error)):
        process_media(
            job,
            _make_ctx(
                db_session,
                fake_drive,
                analyzer,
                artifact_store,
                settings,
                temp_root=temp_root,
            ),
        )
    db_session.expire_all()
    stored = db_session.get(DriveItem, item.id)
    assert stored is not None
    assert stored.status == status
    assert stored.last_error == f"sync marked {status}"
    assert stored.visual_embedding is None
    assert stored.indexed_at is None
    assert db_session.scalar(select(func.count()).select_from(AutoAnnotation)) == 0
    assert db_session.scalar(select(func.count()).select_from(FaceObservation)) == 0
    assert db_session.scalar(select(func.count()).select_from(MediaArtifact)) == 0
    assert artifact_store.list_item(item.id) == []
    assert _derived_files(settings) == []
    assert not temp_root.exists()


def test_failure_cleanup_preserves_newer_revision_rows_and_artifacts(
    db_session: Session,
    engine: Any,
    settings: Settings,
    fake_drive: FakeDriveSource,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "newer-rev-1", revision="2")
    fake_drive.add("newer-rev-1", jpg)
    newer_generation = "f" * 32
    temp_root = tmp_path / "newer-rev-temp"
    saved_newer: dict[str, Any] = {}

    def publish_newer_revision() -> None:
        record = artifact_store.save_bytes(
            item.id,
            "thumbnail",
            b"newer-revision-thumbnail",
            suffix=".jpg",
            generation=newer_generation,
        )
        saved_newer["record"] = record
        with Session(engine, expire_on_commit=False) as other:
            row = other.get(DriveItem, item.id)
            assert row is not None
            row.revision = "3"
            row.status = "ready"
            row.indexed_at = utcnow()
            row.visual_embedding = [1.0] + [0.0] * 511
            row.last_error = None
            other.add(
                MediaArtifact(
                    item_id=item.id,
                    kind="thumbnail",
                    path=record.relpath,
                )
            )
            other.add(
                AutoAnnotation(
                    item_id=item.id,
                    description="newer revision caption",
                    embedding=[1.0] + [0.0] * 511,
                    model="newer-model",
                    prompt_version="9",
                )
            )
            other.commit()

    analyzer = MutatingAnalyzer(
        publish_newer_revision,
        InvalidMediaError("invalid image media: simulated old revision failure"),
    )
    with pytest.raises(InvalidMediaError):
        process_media(
            job,
            _make_ctx(
                db_session,
                fake_drive,
                analyzer,
                artifact_store,
                settings,
                temp_root=temp_root,
            ),
        )
    db_session.expire_all()
    stored = db_session.get(DriveItem, item.id)
    assert stored is not None
    assert stored.revision == "3"
    assert stored.status == "ready"
    assert stored.last_error is None
    assert stored.visual_embedding is not None
    assert stored.indexed_at is not None
    newer_record = saved_newer["record"]
    assert newer_record.path.exists()
    assert artifact_store.list_generations(item.id) == [newer_generation]
    assert artifact_store.read_bytes(newer_record.relpath) == b"newer-revision-thumbnail"
    artifacts = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item.id)
    ).all()
    assert len(artifacts) == 1 and artifacts[0].path == newer_record.relpath
    annotations = db_session.scalars(
        select(AutoAnnotation).where(AutoAnnotation.item_id == item.id)
    ).all()
    assert len(annotations) == 1
    assert annotations[0].description == "newer revision caption"
    assert sorted(_derived_files(settings)) == [newer_record.path]
    assert not temp_root.exists()


def test_concurrent_same_revision_jobs_are_generation_scoped_without_duplicates(
    db_session: Session,
    engine: Any,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    jpg = make_jpeg()
    item, job_a = _seed_drive_item(db_session, jpg, "concurrent-same-1")
    job_a_id = job_a.id
    entered = threading.Event()
    release = threading.Event()

    class PausingAnalyzer(FakeAnalyzer):
        def __init__(self) -> None:
            super().__init__(
                caption="pausing caption",
                detections=[_face_detection()],
            )

        def caption(self, img: Any) -> str:
            entered.set()
            assert release.wait(timeout=10)
            return "pausing caption"

    outcomes: dict[str, Any] = {}
    errors: list[BaseException] = []

    def run_a() -> None:
        session = Session(engine, expire_on_commit=False)
        try:
            ctx = _make_ctx(
                session,
                FakeDriveSource({"concurrent-same-1": jpg}),
                PausingAnalyzer(),
                artifact_store,
                settings,
                temp_root=tmp_path / "concurrent-temp-a",
            )
            outcomes["a"] = process_media(job_a_id, ctx)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)
        finally:
            session.close()

    thread_a = threading.Thread(target=run_a)
    thread_a.start()
    assert entered.wait(timeout=10)

    job_b = JobQueue(db_session).enqueue(
        "index_media",
        {
            "drive_file_id": "concurrent-same-1",
            "drive_id": "drive-main",
            "revision": "1",
        },
        dedupe_key="index_media:concurrent-same-1:1:reprocess:1",
        max_attempts=3,
    )
    db_session.commit()
    session_b = Session(engine, expire_on_commit=False)
    try:
        ctx_b = _make_ctx(
            session_b,
            FakeDriveSource({"concurrent-same-1": jpg}),
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=tmp_path / "concurrent-temp-b",
        )
        result_b = process_media(job_b.id, ctx_b)
    finally:
        session_b.close()
    assert result_b is not None
    release.set()
    thread_a.join(timeout=20)
    assert not thread_a.is_alive()
    assert errors == []
    result_a = outcomes.get("a")
    assert result_a is not None

    db_session.expire_all()
    stored = db_session.get(DriveItem, item.id)
    assert stored is not None and stored.status == "ready"
    annotations = db_session.scalars(
        select(AutoAnnotation).where(AutoAnnotation.item_id == item.id)
    ).all()
    assert len(annotations) == 1
    faces = db_session.scalars(
        select(FaceObservation).where(FaceObservation.item_id == item.id)
    ).all()
    assert len(faces) == 1
    artifact_rows = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item.id)
    ).all()
    assert len(artifact_rows) == 1
    records = artifact_store.list_item(item.id)
    assert len(records) == 1
    assert {row.path for row in artifact_rows} == {record.relpath for record in records}
    assert artifact_store.exists(artifact_rows[0].path)
    assert len(artifact_store.list_generations(item.id)) == 1
    assert artifact_rows[0].path == result_a.artifacts[0].path
    assert not (tmp_path / "concurrent-temp-a").exists()
    assert not (tmp_path / "concurrent-temp-b").exists()


def test_concurrent_older_revision_does_not_delete_newer_revision_artifacts(
    db_session: Session,
    engine: Any,
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    artifact_store: ArtifactStore,
    tmp_path: Path,
) -> None:
    jpg = make_jpeg()
    item, job_a = _seed_drive_item(
        db_session, jpg, "concurrent-rev-1", revision="1"
    )
    job_a_id = job_a.id
    entered = threading.Event()
    release = threading.Event()

    class PausingAnalyzer(FakeAnalyzer):
        def __init__(self) -> None:
            super().__init__(caption="old revision", detections=[_face_detection()])

        def caption(self, img: Any) -> str:
            entered.set()
            assert release.wait(timeout=10)
            return "old revision"

    outcomes: dict[str, Any] = {}
    errors: list[BaseException] = []

    def run_old() -> None:
        session = Session(engine, expire_on_commit=False)
        try:
            ctx = _make_ctx(
                session,
                FakeDriveSource({"concurrent-rev-1": jpg}),
                PausingAnalyzer(),
                artifact_store,
                settings,
                temp_root=tmp_path / "rev-old-temp",
            )
            outcomes["old"] = process_media(job_a_id, ctx)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            session.close()

    thread_old = threading.Thread(target=run_old)
    thread_old.start()
    assert entered.wait(timeout=10)

    row = db_session.get(DriveItem, item.id)
    assert row is not None
    row.revision = "2"
    row.status = "indexing"
    db_session.commit()
    job_b = JobQueue(db_session).enqueue(
        "index_media",
        {
            "drive_file_id": "concurrent-rev-1",
            "drive_id": "drive-main",
            "revision": "2",
        },
        dedupe_key="index_media:concurrent-rev-1:2",
        max_attempts=3,
    )
    db_session.commit()
    session_b = Session(engine, expire_on_commit=False)
    try:
        ctx_b = _make_ctx(
            session_b,
            FakeDriveSource({"concurrent-rev-1": jpg}),
            fake_analyzer,
            artifact_store,
            settings,
            temp_root=tmp_path / "rev-new-temp",
        )
        result_new = process_media(job_b.id, ctx_b)
    finally:
        session_b.close()
    assert result_new is not None
    release.set()
    thread_old.join(timeout=20)
    assert not thread_old.is_alive()
    assert errors == []
    assert outcomes.get("old") is None

    db_session.expire_all()
    stored = db_session.get(DriveItem, item.id)
    assert stored is not None
    assert stored.revision == "2" and stored.status == "ready"
    artifact_rows = db_session.scalars(
        select(MediaArtifact).where(MediaArtifact.item_id == item.id)
    ).all()
    assert len(artifact_rows) == 1
    assert artifact_rows[0].path == result_new.artifacts[0].path
    assert artifact_store.exists(artifact_rows[0].path)
    records = artifact_store.list_item(item.id)
    assert len(records) == 1
    assert [record.relpath for record in records] == [result_new.artifacts[0].path]
    assert len(artifact_store.list_generations(item.id)) == 1
    assert not (tmp_path / "rev-old-temp").exists()
    assert not (tmp_path / "rev-new-temp").exists()


def test_artifact_store_generation_scoping_and_streaming_limits(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path / "derived", max_bytes=4096)
    item_id = uuid.uuid4()
    gen1 = "a" * 32
    gen2 = "b" * 32
    rec1 = store.save_bytes(
        item_id, "thumbnail", b"one", suffix=".jpg", generation=gen1
    )
    assert rec1.generation == gen1
    assert rec1.relpath.startswith(f"{item_id}/{gen1}/thumbnail/")
    rec2 = store.save_bytes(
        item_id, "thumbnail", b"two", suffix=".jpg", generation=gen2
    )
    assert rec2.generation == gen2
    assert store.list_generations(item_id) == [gen1, gen2]
    assert {record.relpath for record in store.list_item(item_id)} == {
        rec1.relpath,
        rec2.relpath,
    }
    assert [
        record.relpath for record in store.list_item(item_id, generation=gen1)
    ] == [rec1.relpath]
    assert store.read_bytes(rec1.relpath) == b"one"

    class ChunkStream:
        def __init__(self, data: bytes, chunk_size: int = 512) -> None:
            self._data = data
            self._chunk_size = chunk_size
            self._position = 0

        def read(self, size: int = -1) -> bytes:
            if self._position >= len(self._data):
                return b""
            limit = self._chunk_size
            if size is not None and size > 0:
                limit = min(limit, size)
            chunk = self._data[self._position : self._position + limit]
            self._position += len(chunk)
            return chunk

    proxy_data = b"proxy-bytes-" * 250
    stream_rec = store.save_stream(
        item_id,
        "video_proxy",
        ChunkStream(proxy_data),
        suffix=".mp4",
        generation=gen1,
    )
    assert stream_rec.size == len(proxy_data)
    assert stream_rec.sha256 == hashlib.sha256(proxy_data).hexdigest()
    assert store.read_bytes(stream_rec.relpath) == proxy_data

    files_before = sorted(
        path for path in (tmp_path / "derived").rglob("*") if path.is_file()
    )
    with pytest.raises(ArtifactTooLargeError):
        store.save_stream(
            item_id,
            "video_proxy",
            ChunkStream(b"x" * 4097),
            suffix=".mp4",
            generation=gen1,
        )
    files_after = sorted(
        path for path in (tmp_path / "derived").rglob("*") if path.is_file()
    )
    assert files_after == files_before
    assert not [
        path for path in (tmp_path / "derived").rglob("*") if path.name.startswith(".tmp-")
    ]
    with pytest.raises(ValueError):
        store.save_bytes(
            item_id, "thumbnail", b"x", suffix=".jpg", generation="../evil"
        )
    with pytest.raises(ValueError):
        store.list_item(item_id, generation="../evil")
    with pytest.raises(ValueError):
        store.delete_item(item_id, generation="../evil")

    store.delete_item(item_id, generation=gen1)
    assert store.list_item(item_id, generation=gen1) == []
    assert store.list_generations(item_id) == [gen2]
    assert store.read_bytes(rec2.relpath) == b"two"
    legacy = store.save_bytes(item_id, "poster", b"legacy", suffix=".jpg")
    store.delete_legacy(item_id)
    assert not legacy.path.exists()
    assert store.read_bytes(rec2.relpath) == b"two"
    store.delete_item(item_id)
    assert store.list_item(item_id) == []


def test_video_process_file_streams_proxy_without_in_memory_read(
    settings: Settings,
    fake_analyzer: FakeAnalyzer,
    video_bytes: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StreamingRecordingSink:
        def __init__(self) -> None:
            self.byte_saves: list[dict[str, Any]] = []
            self.path_saves: list[dict[str, Any]] = []

        def save_artifact(
            self,
            kind: str,
            filename: str,
            content: bytes,
            *,
            frame_time_s: float | None = None,
        ) -> str:
            self.byte_saves.append(
                {
                    "kind": kind,
                    "filename": filename,
                    "content": bytes(content),
                    "frame_time_s": frame_time_s,
                }
            )
            return f"fake://{kind}/{filename}"

        def save_artifact_path(
            self,
            kind: str,
            filename: str,
            source_path: Path,
            *,
            frame_time_s: float | None = None,
        ) -> str:
            digest = hashlib.sha256()
            size = 0
            with open(source_path, "rb") as handle:
                while True:
                    chunk = handle.read(65536)
                    if not chunk:
                        break
                    digest.update(chunk)
                    size += len(chunk)
            self.path_saves.append(
                {
                    "kind": kind,
                    "filename": filename,
                    "size": size,
                    "sha256": digest.hexdigest(),
                    "frame_time_s": frame_time_s,
                }
            )
            return f"fake://{kind}/{filename}"

    def forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("proxy was read into memory with Path.read_bytes")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)
    sink = StreamingRecordingSink()
    temp_root = tmp_path / "stream-temp"
    item = DriveItemInfo(
        file_id="stream-video-1",
        drive_id="drive-main",
        name="service.mp4",
        mime="video/mp4",
        size=len(video_bytes),
        revision="1",
    )
    payload = process_file(
        item,
        io.BytesIO(video_bytes),
        fake_analyzer,
        sink,
        settings=settings,
        temp_root=temp_root,
    )
    assert [artifact.kind for artifact in payload.artifacts] == [
        "video_proxy",
        "poster",
    ]
    assert [entry["kind"] for entry in sink.path_saves] == ["video_proxy"]
    assert sink.path_saves[0]["filename"] == "proxy.mp4"
    assert sink.path_saves[0]["size"] > 0
    assert [entry["kind"] for entry in sink.byte_saves] == ["poster"]
    assert not temp_root.exists()


def test_oversized_proxy_is_permanent_failure_and_cleans_up(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    fake_analyzer: FakeAnalyzer,
    tmp_path: Path,
    video_bytes: bytes,
) -> None:
    small_store = ArtifactStore(settings.derived_root, max_bytes=1024)
    item, job = _seed_drive_item(
        db_session,
        video_bytes,
        "oversize-video-1",
        mime="video/mp4",
        name="big.mp4",
    )
    fake_drive.add("oversize-video-1", video_bytes)
    temp_root = tmp_path / "oversize-temp"
    worker = LocalWorker(
        db_session,
        fake_drive,
        fake_analyzer,
        small_store,
        settings=settings,
        temp_root=temp_root,
    )
    assert worker.run_once("worker-oversize") is None
    db_session.expire_all()
    stored_job = db_session.get(Job, job.id)
    assert stored_job is not None
    assert stored_job.status == "failed"
    assert stored_job.attempts == 1
    assert stored_job.locked_by is None
    assert stored_job.last_error is not None
    assert "exceeds" in stored_job.last_error.lower()
    stored_item = db_session.get(DriveItem, item.id)
    assert stored_item is not None
    assert stored_item.status == "failed"
    assert stored_item.last_error is not None
    assert "exceeds" in stored_item.last_error.lower()
    assert stored_item.visual_embedding is None
    assert small_store.list_item(item.id) == []
    assert small_store.list_generations(item.id) == []
    assert _derived_files(settings) == []
    assert not temp_root.exists()
    assert fake_drive.streams[0].was_closed is True


def test_pipeline_clusters_candidate_faces_with_quality_gates(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    vec_a = [1.0] + [0.0] * 511
    vec_near = [0.9, math.sqrt(1.0 - 0.9 * 0.9)] + [0.0] * 510
    vec_b = [0.0, 1.0] + [0.0] * 510

    def detection(
        x: float,
        y: float,
        *,
        w: float = 0.2,
        h: float = 0.2,
        score: float = 0.93,
        embedding: list[float],
    ) -> FaceDetection:
        return FaceDetection(bbox=(x, y, w, h), score=score, embedding=embedding)

    analyzer = FakeAnalyzer(
        caption="group photo",
        detections=[
            detection(0.1, 0.1, embedding=vec_a),
            detection(0.4, 0.1, embedding=vec_near),
            detection(0.7, 0.1, embedding=vec_b),
            detection(0.1, 0.5, score=0.2, embedding=vec_a),
            detection(0.4, 0.5, w=0.01, h=0.01, embedding=vec_a),
        ],
    )
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "face-cluster-1")
    fake_drive.add("face-cluster-1", jpg)
    result = process_media(
        job,
        _make_ctx(
            db_session,
            fake_drive,
            analyzer,
            artifact_store,
            settings,
            temp_root=tmp_path / "cluster-temp",
        ),
    )
    assert result is not None and result.face_count == 5

    observations = list(
        db_session.scalars(
            select(FaceObservation).where(FaceObservation.item_id == item.id)
        ).all()
    )
    assert len(observations) == 5
    by_xy = {
        (round(float(obs.bbox_json["x"]), 3), round(float(obs.bbox_json["y"]), 3)): obs
        for obs in observations
    }
    clusters = list(db_session.scalars(select(FaceCluster)).all())
    assert len(clusters) == 2
    assert all(c.status == "candidate" for c in clusters)
    assert all(c.entity_id is None for c in clusters)
    assert all(c.suggested_entity_id is None for c in clusters)
    assert all(c.created_by_id is None for c in clusters)

    members = list(db_session.scalars(select(FaceClusterMember)).all())
    assert len(members) == 3
    cluster_by_observation = {
        member.observation_id: member.cluster_id for member in members
    }
    similar = by_xy[(0.1, 0.1)].id
    near = by_xy[(0.4, 0.1)].id
    dissimilar = by_xy[(0.7, 0.1)].id
    low_score = by_xy[(0.1, 0.5)].id
    tiny = by_xy[(0.4, 0.5)].id
    assert cluster_by_observation[similar] == cluster_by_observation[near]
    assert cluster_by_observation[dissimilar] != cluster_by_observation[similar]
    assert low_score not in cluster_by_observation
    assert tiny not in cluster_by_observation

    # Clustering is automatic/internal: no events, names, tags or entities.
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0
    assert db_session.scalar(select(func.count()).select_from(MasterEntity)) == 0

    # People review sees the unnamed candidate clusters.
    from app.models import User
    from app.services.entities import list_face_clusters

    actor = User(
        email="cluster-reviewer@example.org",
        role="regular_member",
        status="active",
        approved_at=utcnow(),
    )
    db_session.add(actor)
    db_session.flush()
    listed = list_face_clusters(db_session, actor)
    assert len(listed) == 2
    assert all(entry["status"] == "candidate" for entry in listed)
    assert all(entry["entity_id"] is None for entry in listed)
    assert all(entry["entity_name"] is None for entry in listed)


def test_pipeline_reprocess_reaps_stale_candidate_clusters(
    db_session: Session,
    settings: Settings,
    fake_drive: FakeDriveSource,
    artifact_store: ArtifactStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_network(monkeypatch)
    jpg = make_jpeg()
    item, job = _seed_drive_item(db_session, jpg, "face-reprocess-1")
    fake_drive.add("face-reprocess-1", jpg)
    ctx = _make_ctx(
        db_session,
        fake_drive,
        FakeAnalyzer(
            caption="reprocess",
            detections=[_face_detection()],
        ),
        artifact_store,
        settings,
        temp_root=tmp_path / "reprocess-cluster-temp",
    )
    first = process_media(job, ctx)
    assert first is not None
    first_obs_ids = set(
        db_session.scalars(
            select(FaceObservation.id).where(FaceObservation.item_id == item.id)
        ).all()
    )
    first_cluster_ids = set(db_session.scalars(select(FaceCluster.id)).all())
    assert first_obs_ids and len(first_cluster_ids) == 1

    second = process_media(job, ctx)
    assert second is not None
    db_session.expire_all()
    second_obs_ids = set(
        db_session.scalars(
            select(FaceObservation.id).where(FaceObservation.item_id == item.id)
        ).all()
    )
    assert second_obs_ids and second_obs_ids.isdisjoint(first_obs_ids)
    clusters = list(db_session.scalars(select(FaceCluster)).all())
    assert len(clusters) == 1
    assert clusters[0].status == "candidate"
    assert clusters[0].id not in first_cluster_ids
    assert clusters[0].entity_id is None
    members = list(db_session.scalars(select(FaceClusterMember)).all())
    assert len(members) == 1
    assert members[0].observation_id in second_obs_ids
    assert db_session.scalar(select(func.count()).select_from(ChangeEvent)) == 0


def test_video_proxy_timeout_is_classified_as_invalid_media(
    tall_video_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_run = subprocess.run
    calls = {"count": 0}

    def wrapped(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] >= 2:
            raise subprocess.TimeoutExpired(cmd, 1)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("app.worker.media.subprocess.run", wrapped)
    dst = tmp_path / "timeout-proxy.mp4"
    with pytest.raises(MediaProcessingTimeoutError):
        make_video_proxy(tall_video_path, dst, max_height=720)
    assert not dst.exists()
