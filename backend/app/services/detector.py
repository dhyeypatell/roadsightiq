"""Load the trusted models once, and run them one image at a time."""

import asyncio
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np

from backend.app.config import Settings
from backend.app.errors import ApiError
from ml.checkpoints import CheckpointSpec, load_run_spec, load_spec
from ml.inference import Detection, detect_pixels, load_model, resolve_device

logger = logging.getLogger(__name__)

BASELINE = "baseline"
FINETUNED = "finetuned"


class Detector(Protocol):
    @property
    def spec(self) -> CheckpointSpec: ...

    def detect(self, pixels: np.ndarray[Any, Any]) -> tuple[list[Detection], float]:
        """Return the detections and the network time in milliseconds."""


class YoloDetector:
    def __init__(self, spec: CheckpointSpec, device: str) -> None:
        self.spec = spec
        self.device = device
        self.model = load_model(spec)
        # The first call includes one-time setup, which should not slow down a user's request.
        self.detect(np.zeros((720, 1280, 3), np.uint8))

    def detect(self, pixels: np.ndarray[Any, Any]) -> tuple[list[Detection], float]:
        return detect_pixels(self.model, pixels, self.spec, self.device)


@dataclass(frozen=True)
class ModelEntry:
    """A configured model. detector is None when it could not be loaded, and reason says why."""

    version: str
    detector: Detector | None
    reason: str | None = None


@dataclass(frozen=True)
class Registry:
    models: dict[str, ModelEntry]
    device: str | None = None

    def get(self, model_id: str) -> Detector:
        entry = self.models.get(model_id)
        if entry is None:
            known = ", ".join(self.models)
            raise ApiError(404, "unknown_model", f"Unknown model. Choose one of: {known}.")
        if entry.detector is None:
            raise ApiError(503, "model_unavailable", entry.reason or "The model is unavailable.")
        return entry.detector


def load_registry(settings: Settings) -> Registry:
    """Load both models. A model that is missing or fails its hash check is reported, not hidden."""
    try:
        import torch

        requested = settings.device
        if requested == "auto":
            requested = "cuda:0" if torch.cuda.is_available() else "cpu"
        device, _ = resolve_device(requested)
    except ImportError:
        reason = "The machine-learning packages are not installed."
        return Registry(
            {
                BASELINE: ModelEntry(load_spec().model_version, None, reason),
                FINETUNED: ModelEntry(settings.finetuned_run, None, reason),
            }
        )

    def entry(version: str, make_spec: Callable[[], CheckpointSpec]) -> ModelEntry:
        try:
            return ModelEntry(version, YoloDetector(make_spec(), device))
        except Exception:
            logger.exception("could not load %s", version)
            reason = "The checkpoint is missing or could not be verified and loaded."
            return ModelEntry(version, None, reason)

    baseline = replace(load_spec(), image_size=settings.baseline_image_size)
    return Registry(
        {
            BASELINE: entry(baseline.model_version, lambda: baseline),
            FINETUNED: entry(settings.finetuned_run, lambda: load_run_spec(settings.finetuned_run)),
        },
        device,
    )


class InferenceWorker:
    """One background thread, with a limit on how many images may wait for it.

    Decoding and inference would block the event loop, so they run in a thread. A single thread
    bounds memory use, and one loaded model must not be called from two threads at once.
    """

    def __init__(self, max_pending: int) -> None:
        self._max_pending = max_pending
        self._pending = 0
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="inference")

    async def run[T](self, work: Callable[[], T]) -> T:
        with self._lock:
            if self._pending >= self._max_pending:
                raise ApiError(503, "busy", "The server is busy. Try again shortly.", retry_after=1)
            self._pending += 1
        future = self._executor.submit(work)
        # Tied to the work, not the request: a client that disconnects does not free a slot early.
        future.add_done_callback(self._release)
        return await asyncio.wrap_future(future)

    def run_from_thread[T](self, work: Callable[[], T]) -> T:
        """For the video job, which adds one frame at a time and so cannot fill the queue."""
        return self._executor.submit(work).result()

    def _release(self, _: Future[Any]) -> None:
        with self._lock:
            self._pending -= 1

    def close(self) -> None:
        self._executor.shutdown(cancel_futures=True)
