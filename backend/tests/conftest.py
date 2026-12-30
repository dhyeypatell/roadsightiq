"""Fast API tests use a fake detector, so they need neither PyTorch nor a checkpoint."""

import io
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="api group not installed")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.detector import BASELINE, FINETUNED, ModelEntry, Registry
from ml.checkpoints import load_spec
from ml.inference import Detection


class FakeDetector:
    def __init__(self) -> None:
        self.spec = load_spec()
        self.result = [Detection(0, "car", 0.9, (0.1, 0.2, 0.5, 0.8))]
        self.seen: list[np.ndarray[Any, Any]] = []
        self.before: Callable[[], object] = lambda: None

    def detect(self, pixels: np.ndarray[Any, Any]) -> tuple[list[Detection], float]:
        self.before()
        self.seen.append(pixels)
        return self.result, 12.34


def isolated_settings(**values: Any) -> Settings:
    """Settings that ignore the developer's own .env file."""
    values["_env_file"] = None
    return Settings(**values)


class FakeTracker:
    """Gives every detection the ID of its position in the list."""

    def __init__(self, *_: object) -> None:
        pass

    def update(self, detections: list[Detection]) -> list[int | None]:
        return [index + 1 for index in range(len(detections))]


@pytest.fixture
def detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return isolated_settings(
        max_upload_bytes=200_000,
        max_pixels=1_000_000,
        max_side=2_000,
        max_pending=2,
        reports_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
    )


@pytest.fixture
def app(settings: Settings, detector: FakeDetector) -> FastAPI:
    registry = Registry(
        {
            BASELINE: ModelEntry("fake-1", detector),
            FINETUNED: ModelEntry("fake-2", None, "Not here."),
        },
        "cpu",
    )
    return create_app(settings, lambda _: registry, FakeTracker)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, base_url="http://localhost") as client:
        yield client


def picture(kind: str = "JPEG", size: tuple[int, int] = (64, 32), **options: Any) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 30, 10)).save(buffer, kind, **options)
    return buffer.getvalue()


def clip(
    path: Path,
    seconds: float = 2,
    fps: int = 10,
    size: tuple[int, int] = (64, 48),
    codec: str = "libx264",
    times: list[float] | None = None,
) -> Path:
    """Write a small MP4. The gray level of a frame is 5 times its number (up to 250)."""
    import av

    with av.open(str(path), "w", format="mp4") as container:
        stream: Any = container.add_stream(codec, rate=fps)
        stream.codec_context.width, stream.codec_context.height = size
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for index, time in enumerate(times or [i / fps for i in range(round(seconds * fps))]):
            pixels = np.full((size[1], size[0], 3), min(index * 5, 250), np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = round(time * 1000), Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return path
