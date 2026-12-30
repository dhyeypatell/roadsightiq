import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.errors import ApiError
from backend.app.services.video_decoder import DecodeStats, Sample, probe, sample
from backend.tests.conftest import clip


def read(path: Path, settings: Settings, fps: float = 5) -> tuple[list[Sample], DecodeStats]:
    stats = DecodeStats()
    return list(sample(path, fps, settings, stats)), stats


def code_for(path: Path, settings: Settings) -> str:
    with pytest.raises(ApiError) as error:
        probe(path, settings)
        read(path, settings)
    return error.value.code


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_samples_the_right_frames_in_order(codec: str, tmp_path: Path, settings: Settings) -> None:
    path = clip(tmp_path / "a.mp4", seconds=2, fps=10, codec=codec)
    info = probe(path, settings)
    assert (info.width, info.height, info.source_fps) == (64, 48, 10)
    samples, stats = read(path, settings)
    assert [s.time for s in samples] == pytest.approx([i / 5 for i in range(10)])
    # Every second source frame, identified by its gray level.
    assert [s.pixels.mean() for s in samples] == pytest.approx([i * 10 for i in range(10)], abs=4)
    assert stats.damaged == 0


def test_uses_real_timestamps_when_the_rate_varies(tmp_path: Path, settings: Settings) -> None:
    times = [0, 0.05, 0.1, 0.75, 0.8, 1.3]
    samples, _ = read(clip(tmp_path / "a.mp4", times=times), settings)
    assert [s.time for s in samples] == pytest.approx([0, 0.75, 0.8, 1.3])


def test_never_invents_frames_for_a_slow_source(tmp_path: Path, settings: Settings) -> None:
    samples, _ = read(clip(tmp_path / "a.mp4", seconds=3, fps=2), settings)
    assert [s.time for s in samples] == pytest.approx([0, 0.5, 1, 1.5, 2, 2.5])


def test_frame_limit_for_the_longest_clip(tmp_path: Path, settings: Settings) -> None:
    samples, _ = read(clip(tmp_path / "a.mp4", times=[i / 10 for i in range(301)]), settings)
    assert len(samples) == 150


def test_limits(tmp_path: Path, settings: Settings) -> None:
    assert code_for(clip(tmp_path / "a.mp4", seconds=32, fps=5), settings) == "too_long"
    big = clip(tmp_path / "b.mp4", seconds=0.2, size=(1922, 64))
    assert code_for(big, settings) == "too_many_pixels"
    tall = clip(tmp_path / "c.mp4", seconds=0.2, size=(1082, 1100))
    assert code_for(tall, settings) == "too_many_pixels"
    # Portrait video is fine: the limit applies to the longer and shorter side.
    assert probe(clip(tmp_path / "d.mp4", seconds=0.2, size=(1080, 1920)), settings).height == 1920


def test_duration_is_enforced_while_decoding(tmp_path: Path, settings: Settings) -> None:
    """The length in the file header is only a claim."""
    path = clip(tmp_path / "a.mp4", seconds=4, fps=5)
    short = settings.model_copy(update={"max_video_seconds": 2})
    with pytest.raises(ApiError, match="2 seconds"):
        read(path, short)


def test_unsupported_files(tmp_path: Path, settings: Settings) -> None:
    path = clip(tmp_path / "a.mp4", codec="mpeg4")
    assert code_for(path, settings) == "unsupported_codec"
    for name, content in {
        "text": b"not a video",
        # A playlist could otherwise make FFmpeg open other files or addresses.
        "playlist": b"#EXTM3U\n#EXTINF:1,\nfile:///C:/Windows/win.ini\n",
        "header": b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2",
    }.items():
        path = tmp_path / name
        path.write_bytes(content)
        assert code_for(path, settings) == "unsupported_video"


def test_damaged_part_is_reported(tmp_path: Path, settings: Settings) -> None:
    path = clip(tmp_path / "a.mp4", seconds=6, fps=10, size=(320, 240))
    data = bytearray(path.read_bytes())
    start = data.index(b"mdat") + 1500
    data[start : start + 1200] = bytes(1200)
    path.write_bytes(data)
    try:
        samples, stats = read(path, settings)
    except ApiError as error:
        assert error.code in ("corrupt_video", "bad_timestamps")
    else:
        assert stats.damaged > 0 or len(samples) < 30


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs the ffmpeg command")
@pytest.mark.parametrize("angle", [90, 180, 270])
def test_phone_rotation_is_applied(angle: int, tmp_path: Path, settings: Settings) -> None:
    """Compare with ffmpeg's own rotation of the same file."""
    base, turned, expected = (tmp_path / n for n in ("a.mp4", "b.mp4", "c.png"))
    pattern = ["-f", "lavfi", "-i", "testsrc=size=160x96:rate=5:duration=1"]
    run = ["ffmpeg", "-v", "error", "-y"]
    subprocess.run([*run, *pattern, "-pix_fmt", "yuv420p", str(base)], check=True)
    subprocess.run(
        [*run, "-display_rotation", str(angle), "-i", str(base), "-c", "copy", str(turned)],
        check=True,
    )
    subprocess.run([*run, "-i", str(turned), "-frames:v", "1", str(expected)], check=True)
    from PIL import Image

    want = np.asarray(Image.open(expected).convert("RGB")).astype(int)
    samples, _ = read(turned, settings)
    got = samples[0].pixels[:, :, ::-1].astype(int)
    info = probe(turned, settings)
    assert (info.height, info.width) == want.shape[:2]
    assert got.shape == want.shape
    assert np.abs(got - want).mean() < 6
