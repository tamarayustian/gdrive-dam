"""Local media probing, thumbnail/poster, proxy and frame helpers.

All processing is local and offline: images are decoded with Pillow and videos
are inspected/transcoded with the locally installed ``ffprobe``/``ffmpeg``
binaries. No model or network access happens here, and callers are responsible
for keeping original bytes in temporary scratch storage only.
"""

from __future__ import annotations

import io
import json
import math
import re
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from PIL import Image, ImageOps, UnidentifiedImageError

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
SUBPROCESS_TIMEOUT_S = 120

EXIF_DATETIME_ORIGINAL = 36867
EXIF_OFFSET_TIME_ORIGINAL = 36881

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif"}
)
VIDEO_EXTENSIONS = frozenset(
    {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".3gp", ".mts", ".m2ts"}
)
_MIME_SUFFIX = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/tiff": ".tiff",
    "image/heic": ".heic",
    "image/heif": ".heif",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}
_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")


class MediaProcessingError(RuntimeError):
    """Base error for local media processing failures."""


class InvalidMediaError(MediaProcessingError):
    """The downloaded media is corrupt, invalid or not decodable."""


class UnsupportedMediaError(InvalidMediaError):
    """The media MIME type/filename is not a supported photo or video."""


class MediaTooLargeError(InvalidMediaError):
    """Derived media (e.g. a video proxy) exceeds the configured size limit."""


class MediaProcessingTimeoutError(InvalidMediaError):
    """Deterministic local transcode/frame extraction timeout."""


@dataclass(frozen=True)
class MediaMetadata:
    capture_time: datetime | None
    timezone_source: str
    width: int | None
    height: int | None
    duration_s: float | None = None
    frame_count: int | None = None
    fps: float | None = None
    video_codec: str | None = None
    audio_codec: str | None = None

    @property
    def frames(self) -> int | None:
        """Alias for the video frame count."""
        return self.frame_count


@dataclass(frozen=True)
class ProxyInfo:
    path: Path
    width: int
    height: int
    duration_s: float | None
    video_codec: str
    audio_codec: str | None
    size_bytes: int


def media_type_for_media(mime: str | None, filename: str | None = None) -> str | None:
    """Return ``photo`` or ``video`` for supported media, else ``None``.

    MIME type is authoritative when present; filename extension is only used
    when the MIME type is missing/generic.
    """
    mime_value = (mime or "").split(";", 1)[0].strip().lower()
    if mime_value.startswith("image/"):
        return "photo"
    if mime_value.startswith("video/"):
        return "video"
    if mime_value and mime_value not in {"application/octet-stream", "binary/octet-stream"}:
        return None
    suffix = Path(str(filename or "")).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "photo"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def safe_media_suffix(filename: str | None, mime: str | None, media_type: str) -> str:
    """Return a constrained, path-free extension for temporary/derived files."""
    suffix = Path(str(filename or "")).suffix.lower()
    if _SUFFIX_RE.match(suffix):
        return suffix
    mime_value = (mime or "").split(";", 1)[0].strip().lower()
    if mime_value in _MIME_SUFFIX:
        return _MIME_SUFFIX[mime_value]
    return ".jpg" if media_type == "photo" else ".mp4"


def _exif_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore")
    else:
        text = str(value)
    text = text.replace("\x00", "").strip()
    return text or None


def _exif_value(exif: Any, tag: int) -> Any:
    try:
        value = exif.get(tag)
    except Exception:
        value = None
    if _exif_text(value) is not None:
        return value
    for ifd_key in (0x8769,):
        try:
            ifd = exif.get_ifd(ifd_key)
        except Exception:
            continue
        if isinstance(ifd, dict):
            value = ifd.get(tag)
            if _exif_text(value) is not None:
                return value
    return None


def _parse_offset_timezone(value: Any) -> timezone | None:
    text = _exif_text(value)
    if not text:
        return None
    if text.upper() in {"Z", "UTC"}:
        return timezone.utc
    match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", text)
    if not match:
        return None
    sign = 1 if match.group(1) == "+" else -1
    hours = int(match.group(2))
    minutes = int(match.group(3))
    if hours > 23 or minutes > 59:
        return None
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def _parse_exif_capture_time(
    exif: Any,
) -> tuple[datetime | None, str]:
    raw_datetime = _exif_text(_exif_value(exif, EXIF_DATETIME_ORIGINAL))
    if not raw_datetime:
        return None, "none"
    parsed: datetime | None = None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            parsed = datetime.strptime(raw_datetime, fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        return None, "none"
    offset_text = _exif_text(_exif_value(exif, EXIF_OFFSET_TIME_ORIGINAL))
    tz = _parse_offset_timezone(offset_text)
    if tz is not None:
        aware = parsed.replace(tzinfo=tz).astimezone(timezone.utc)
        return aware, "exif_datetime_original_offset"
    # EXIF DateTimeOriginal is wall-clock without an offset in most cameras.
    # We store it as UTC-aware rather than guessing from file mtimes.
    return parsed.replace(tzinfo=timezone.utc), "exif_datetime_original"


def _parse_iso_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_fraction(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            den = float(denominator)
            if den == 0:
                return None
            result = float(numerator) / den
        else:
            result = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result) or result <= 0:
        return None
    return result


def _parse_positive_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result) or result <= 0:
        return None
    return result


def _parse_positive_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _tag_value(tags: Any, key: str) -> Any:
    if not isinstance(tags, dict):
        return None
    direct = tags.get(key)
    if direct not in (None, ""):
        return direct
    lower_key = key.lower()
    for tag_key, tag_value in tags.items():
        if str(tag_key).lower() == lower_key and tag_value not in (None, ""):
            return tag_value
    return None


def _run_ffprobe(path: Path) -> dict[str, Any]:
    cmd = [
        FFPROBE,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffprobe executable not found; install ffmpeg with ffprobe"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffprobe timed out while inspecting video") from exc
    except OSError as exc:
        raise RuntimeError(f"failed to execute ffprobe: {exc}") from exc
    if result.returncode != 0:
        detail = _last_error_line(result.stderr or result.stdout)
        raise InvalidMediaError(
            f"invalid or unsupported video media: {detail or 'ffprobe failed'}"
        )
    try:
        data = json.loads(result.stdout or "")
    except json.JSONDecodeError as exc:
        raise InvalidMediaError("invalid or unsupported video media: bad ffprobe output") from exc
    if not isinstance(data, dict):
        raise InvalidMediaError("invalid or unsupported video media: bad ffprobe output")
    return data


def _last_error_line(text: str | None) -> str:
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def _select_video_stream(data: dict[str, Any]) -> dict[str, Any] | None:
    streams = data.get("streams")
    if not isinstance(streams, list):
        return None
    video_streams = [
        stream
        for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "video"
    ]
    for stream in video_streams:
        disposition = stream.get("disposition")
        if not isinstance(disposition, dict) or not disposition.get("attached_pic"):
            return stream
    return video_streams[0] if video_streams else None


def _video_duration(data: dict[str, Any], video_stream: dict[str, Any]) -> float | None:
    fmt = data.get("format")
    if isinstance(fmt, dict):
        duration = _parse_positive_float(fmt.get("duration"))
        if duration is not None:
            return duration
    return _parse_positive_float(video_stream.get("duration"))


@contextmanager
def _path_for_stream(
    stream: Any, filename: str | None, mime: str | None
) -> Iterator[Path]:
    if isinstance(stream, Path):
        yield stream
        return
    if isinstance(stream, str):
        yield Path(stream)
        return
    if isinstance(stream, (bytes, bytearray, memoryview)):
        suffix = safe_media_suffix(filename, mime, "video")
        with tempfile.TemporaryDirectory(prefix="dam-probe-") as tmp:
            path = Path(tmp) / f"input{suffix}"
            path.write_bytes(bytes(stream))
            yield path
        return
    name = getattr(stream, "name", None)
    if isinstance(name, (str, Path)):
        candidate = Path(name)
        if candidate.is_file():
            yield candidate
            return
    suffix = safe_media_suffix(filename, mime, "video")
    with tempfile.TemporaryDirectory(prefix="dam-probe-") as tmp:
        path = Path(tmp) / f"input{suffix}"
        try:
            seek = getattr(stream, "seek", None)
            if callable(seek):
                try:
                    seek(0)
                except Exception:
                    pass
            with open(path, "wb") as out:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        except Exception as exc:
            raise InvalidMediaError(f"invalid video media: {exc}") from exc
        yield path


def _open_image(stream: Any) -> Image.Image:
    try:
        if isinstance(stream, Image.Image):
            img = stream
        elif isinstance(stream, (bytes, bytearray, memoryview)):
            img = Image.open(io.BytesIO(bytes(stream)))
        elif isinstance(stream, (str, Path)):
            img = Image.open(stream)
        else:
            seek = getattr(stream, "seek", None)
            if callable(seek):
                try:
                    seek(0)
                except Exception:
                    pass
            img = Image.open(stream)
        img.load()
        return img
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise InvalidMediaError(f"invalid image media: {exc}") from exc


def _coerce_image(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img
    try:
        if isinstance(img, (bytes, bytearray, memoryview)):
            return Image.open(io.BytesIO(bytes(img)))
        if isinstance(img, (str, Path)):
            return Image.open(img)
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as exc:
        raise InvalidMediaError(f"invalid image media: {exc}") from exc
    raise TypeError("img must be a PIL.Image, bytes or path")


def _to_rgb_display(img: Image.Image) -> Image.Image:
    try:
        transposed = ImageOps.exif_transpose(img)
    except Exception:
        transposed = img
    if transposed.mode == "RGB":
        return transposed.copy()
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return transposed.convert("RGB")


class MediaProbe:
    """Extract technical metadata and capture timestamps from media streams."""

    @classmethod
    def extract_metadata(
        cls, stream: BinaryIO | Any, filename: str | None, mime: str | None
    ) -> MediaMetadata:
        media_type = media_type_for_media(mime, filename)
        if media_type == "photo":
            return cls._extract_photo_metadata(stream)
        if media_type == "video":
            return cls._extract_video_metadata(stream, filename, mime)
        raise UnsupportedMediaError(
            f"unsupported media type: mime={mime!r} filename={filename!r}"
        )

    @staticmethod
    def _extract_photo_metadata(stream: Any) -> MediaMetadata:
        img = _open_image(stream)
        width, height = img.size
        try:
            exif = img.getexif()
        except Exception:
            exif = None
        if exif:
            capture_time, timezone_source = _parse_exif_capture_time(exif)
        else:
            capture_time, timezone_source = None, "none"
        return MediaMetadata(
            capture_time=capture_time,
            timezone_source=timezone_source,
            width=int(width) if width else None,
            height=int(height) if height else None,
        )

    @classmethod
    def _extract_video_metadata(
        cls, stream: Any, filename: str | None, mime: str | None
    ) -> MediaMetadata:
        with _path_for_stream(stream, filename, mime) as path:
            data = _run_ffprobe(path)
        video_stream = _select_video_stream(data)
        if video_stream is None:
            raise InvalidMediaError("invalid or unsupported video media: no video stream")
        audio_stream = next(
            (
                item
                for item in (data.get("streams") or [])
                if isinstance(item, dict) and item.get("codec_type") == "audio"
            ),
            None,
        )
        fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
        raw_creation = _tag_value(fmt.get("tags"), "creation_time") or _tag_value(
            video_stream.get("tags"), "creation_time"
        )
        capture_time = _parse_iso_utc(raw_creation)
        timezone_source = "ffprobe_creation_time_utc" if capture_time is not None else "none"
        width = _parse_positive_int(video_stream.get("width"))
        height = _parse_positive_int(video_stream.get("height"))
        frames = _parse_positive_int(video_stream.get("nb_frames"))
        fps = _parse_fraction(
            video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
        )
        return MediaMetadata(
            capture_time=capture_time,
            timezone_source=timezone_source,
            width=width,
            height=height,
            duration_s=_video_duration(data, video_stream),
            frame_count=frames,
            fps=fps,
            video_codec=video_stream.get("codec_name"),
            audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        )


def make_thumbnail(img: Any, max_px: int = 480) -> bytes:
    """Return a browser-compatible JPEG thumbnail no larger than ``max_px``."""
    if isinstance(max_px, bool) or not isinstance(max_px, int) or max_px <= 0:
        raise ValueError("max_px must be a positive integer")
    source = _coerce_image(img)
    try:
        source.load()
    except Exception as exc:
        raise InvalidMediaError(f"invalid image media: {exc}") from exc
    try:
        work = _to_rgb_display(source)
    except Exception as exc:
        raise InvalidMediaError(f"invalid image media: {exc}") from exc
    width, height = work.size
    max_dim = max(width, height)
    if max_dim > max_px:
        scale = max_px / float(max_dim)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        if max(new_width, new_height) > max_px:
            if new_width >= new_height:
                new_width = max_px
            else:
                new_height = max_px
        work = work.resize((new_width, new_height), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    work.save(buffer, format="JPEG", quality=85, optimize=True)
    return buffer.getvalue()


def _target_video_size(src_width: int, src_height: int, max_height: int) -> tuple[int, int]:
    if src_height > max_height:
        target_height = max_height
        target_width = max(2, int(round(src_width * target_height / float(src_height))))
    else:
        target_width, target_height = src_width, src_height
    if target_width % 2:
        target_width += 1
    if target_height % 2:
        target_height -= 1
    target_width = max(2, target_width - (target_width % 2))
    target_height = max(2, target_height - (target_height % 2))
    return target_width, target_height


def make_video_proxy(
    src_path: str | Path, dst_path: str | Path, max_height: int = 720
) -> ProxyInfo:
    """Transcode a video to a compact browser-compatible H.264/AAC MP4 proxy."""
    if isinstance(max_height, bool) or not isinstance(max_height, int) or max_height <= 0:
        raise ValueError("max_height must be a positive integer")
    source = Path(src_path)
    target = Path(dst_path)
    if not source.is_file():
        raise InvalidMediaError(f"video source not found: {source}")
    source_probe = _run_ffprobe(source)
    video_stream = _select_video_stream(source_probe)
    if video_stream is None:
        raise InvalidMediaError("invalid or unsupported video media: no video stream")
    src_width = _parse_positive_int(video_stream.get("width"))
    src_height = _parse_positive_int(video_stream.get("height"))
    if src_width is None or src_height is None:
        raise InvalidMediaError("invalid or unsupported video media: missing dimensions")
    target_width, target_height = _target_video_size(src_width, src_height, max_height)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    cmd = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        f"scale={target_width}:{target_height}:flags=lanczos",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-maxrate",
        "1500k",
        "-bufsize",
        "3000k",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(target),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S * 3,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg executable not found; install ffmpeg for video proxies"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise MediaProcessingTimeoutError(
            "video proxy generation timed out; classify media as failed"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"failed to execute ffmpeg: {exc}") from exc
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        detail = _last_error_line(result.stderr)
        raise InvalidMediaError(
            f"video proxy generation failed: {detail or 'ffmpeg failed'}"
        )
    dst_probe = _run_ffprobe(target)
    dst_video = _select_video_stream(dst_probe)
    if dst_video is None:
        target.unlink(missing_ok=True)
        raise InvalidMediaError("video proxy generation failed: missing video stream")
    dst_audio = next(
        (
            item
            for item in (dst_probe.get("streams") or [])
            if isinstance(item, dict) and item.get("codec_type") == "audio"
        ),
        None,
    )
    width = _parse_positive_int(dst_video.get("width")) or target_width
    height = _parse_positive_int(dst_video.get("height")) or target_height
    duration = _video_duration(dst_probe, dst_video)
    return ProxyInfo(
        path=target,
        width=width,
        height=height,
        duration_s=duration,
        video_codec=str(dst_video.get("codec_name") or "h264"),
        audio_codec=str(dst_audio.get("codec_name")) if dst_audio else None,
        size_bytes=target.stat().st_size,
    )


def _extract_frame_jpeg(path: Path, timestamp_s: float) -> bytes:
    candidates = [round(timestamp_s, 3)]
    for delta in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        earlier = round(max(0.0, timestamp_s - delta), 3)
        if earlier not in candidates:
            candidates.append(earlier)
        if earlier == 0.0:
            break
    last_error = ""
    for candidate in candidates:
        timestamp = f"{candidate:.3f}"
        commands = [
            [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                timestamp,
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-an",
                "-sn",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
            [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-ss",
                timestamp,
                "-frames:v",
                "1",
                "-an",
                "-sn",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
        ]
        for cmd in commands:
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=SUBPROCESS_TIMEOUT_S,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "ffmpeg executable not found; install ffmpeg for frame extraction"
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise MediaProcessingTimeoutError(
                    "ffmpeg timed out while extracting video frame"
                ) from exc
            except OSError as exc:
                raise RuntimeError(f"failed to execute ffmpeg: {exc}") from exc
            if result.returncode == 0 and result.stdout:
                return result.stdout
            last_error = _last_error_line(
                result.stderr.decode("utf-8", errors="ignore")
            )
    raise InvalidMediaError(
        f"failed to extract video frame at {timestamp_s:.3f}s: "
        f"{last_error or 'no frame returned'}"
    )


def extract_video_frames(
    source: str | Path | Any, count: int = 6
) -> list[tuple[float, Image.Image]]:
    """Deterministically sample ``count`` evenly spaced frames from a video."""
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("count must be a positive integer")
    if isinstance(source, (str, Path)):
        path = Path(source)
    else:
        name = getattr(source, "name", None)
        if not isinstance(name, (str, Path)):
            raise TypeError("source must be a filesystem path or open file with a name")
        path = Path(name)
    if not path.is_file():
        raise InvalidMediaError(f"video source not found: {path}")
    data = _run_ffprobe(path)
    video_stream = _select_video_stream(data)
    if video_stream is None:
        raise InvalidMediaError("invalid or unsupported video media: no video stream")
    duration = _video_duration(data, video_stream)
    if duration is None or duration <= 0:
        raise InvalidMediaError("invalid video media: cannot determine duration")
    frames: list[tuple[float, Image.Image]] = []
    for index in range(count):
        timestamp = round(duration * (index + 0.5) / float(count), 3)
        if timestamp >= duration:
            timestamp = max(0.0, round(duration - 0.001, 3))
        if timestamp < 0:
            timestamp = 0.0
        jpeg = _extract_frame_jpeg(path, timestamp)
        try:
            image = Image.open(io.BytesIO(jpeg))
            image.load()
            rgb = image.convert("RGB")
        except Exception as exc:
            raise InvalidMediaError(f"invalid video frame image: {exc}") from exc
        frames.append((float(timestamp), rgb))
    return frames
