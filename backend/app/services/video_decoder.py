"""Read an untrusted MP4 and yield a steady sample of its frames with their real timestamps."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np
from av.error import FFmpegError

from backend.app.config import Settings
from backend.app.errors import ApiError

CODECS = ("h264", "hevc")
MAX_SOURCE_FPS = 130  # bounds how many frames are decoded for each second of video
EPSILON = 1e-6  # timestamps such as 0.2 are not exact in binary


@dataclass(frozen=True)
class ClipInfo:
    codec: str
    width: int  # as displayed, after rotation
    height: int
    duration: float | None  # seconds, as declared by the file
    source_fps: float | None


@dataclass
class DecodeStats:
    damaged: int = 0
    last_time: float = 0.0


@dataclass(frozen=True)
class Sample:
    time: float  # seconds from the first frame
    pixels: np.ndarray[Any, Any] = field(repr=False)  # upright BGR


def _open(path: Path) -> Any:
    try:
        # Only the MP4 reader and local files are allowed, so a disguised playlist cannot make
        # FFmpeg open other files or network addresses.
        return av.open(str(path), format="mp4", options={"protocol_whitelist": "file"})
    except (FFmpegError, ValueError):
        raise ApiError(415, "unsupported_video", "Upload a valid MP4 video.") from None


def _check_size(width: int, height: int, settings: Settings) -> None:
    long, short = max(width, height), min(width, height)
    if long > settings.max_video_long_side or short > settings.max_video_short_side:
        limit = f"{settings.max_video_long_side} x {settings.max_video_short_side}"
        raise ApiError(413, "too_many_pixels", f"The video must be at most {limit} pixels.")
    if short < settings.min_side:
        raise ApiError(422, "too_small", f"Each side must be at least {settings.min_side} pixels.")


def _too_long(settings: Settings) -> ApiError:
    limit = f"{settings.max_video_seconds:g}"
    return ApiError(413, "too_long", f"The video must be at most {limit} seconds long.")


def _upright(frame: Any) -> np.ndarray[Any, Any]:
    pixels = frame.to_ndarray(format="bgr24")
    # FFmpeg reports the angle counterclockwise, which is also how rot90 turns.
    return np.ascontiguousarray(np.rot90(pixels, round(frame.rotation / 90) % 4))


def probe(path: Path, settings: Settings) -> ClipInfo:
    """Check the declared properties and decode one frame. Decoding checks the limits again."""
    with _open(path) as container:
        if not container.streams.video:
            raise ApiError(415, "unsupported_video", "The file contains no video.")
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        if codec not in CODECS:
            raise ApiError(
                415, "unsupported_codec", "Only H.264 and H.265 video in an MP4 file is supported."
            )
        _check_size(stream.codec_context.width, stream.codec_context.height, settings)
        duration = None
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
            if duration > settings.max_video_seconds + 0.5:  # rounding in the file header
                raise _too_long(settings)
        rate = stream.average_rate
        try:
            first = next(container.decode(stream), None)
        except (FFmpegError, ValueError):
            first = None
        if first is None:
            raise ApiError(422, "corrupt_video", "No frame of the video could be decoded.")
        height, width = _upright(first).shape[:2]
        return ClipInfo(codec, width, height, duration, float(rate) if rate else None)


def sample(path: Path, fps: float, settings: Settings, stats: DecodeStats) -> Iterator[Sample]:
    """Yield the first frame at or after each 1/fps step.

    Every frame must be decoded, because most frames store only changes from earlier ones. Nothing
    is assumed about the source frame rate: the times come from the file.
    """
    start: float | None = None
    previous = -1.0
    step = 0
    decoded = 0
    shape: tuple[int, ...] | None = None
    with _open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = 4
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except FFmpegError:
                stats.damaged += 1
                continue
            for frame in frames:
                decoded += 1
                if decoded > (settings.max_video_seconds + 1) * MAX_SOURCE_FPS:
                    raise ApiError(413, "too_many_frames", "The video has too many frames.")
                if frame.is_corrupt:
                    stats.damaged += 1
                    continue
                if frame.time is None:
                    raise ApiError(422, "bad_timestamps", "The video has no usable timestamps.")
                start = frame.time if start is None else start
                time = frame.time - start
                if time <= previous:
                    raise ApiError(422, "bad_timestamps", "The video's timestamps go backwards.")
                if time > settings.max_video_seconds + 0.5:
                    raise _too_long(settings)
                previous = stats.last_time = time
                if time + EPSILON < step / fps or time + EPSILON >= settings.max_video_seconds:
                    continue
                step = int((time + EPSILON) * fps) + 1
                _check_size(frame.width, frame.height, settings)
                pixels = _upright(frame)
                if shape is not None and pixels.shape != shape:
                    raise ApiError(422, "size_changes", "The picture size changes in the video.")
                shape = pixels.shape
                yield Sample(time, pixels)
