"""Load the pinned detector and return predictions in the project taxonomy."""

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml.checkpoints import REPO_ROOT, CheckpointSpec, verify
from ml.geometry import Box, box_area
from ml.taxonomy import PROJECT_CLASSES, coco_index_to_project_id

# Ultralytics reads these on import. Its defaults send usage analytics and may install packages.
ULTRALYTICS_ENV = {
    "YOLO_OFFLINE": "true",  # no analytics, update checks or downloads
    "YOLO_AUTOINSTALL": "false",  # never change the locked environment
    "ULTRALYTICS_SAFE_LOAD": "true",  # unpickle only known model classes
    "YOLO_CONFIG_DIR": str(REPO_ROOT / "artifacts" / "ultralytics"),
}


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box: Box  # normalized to [0, 1] in the original image


def prepare_ultralytics() -> None:
    """Set the safe settings. Must run before the first Ultralytics import."""
    os.environ.update(ULTRALYTICS_ENV)
    Path(ULTRALYTICS_ENV["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)


def load_model(spec: CheckpointSpec) -> Any:
    """Verify the checkpoint, then load it with Ultralytics' restricted loader."""
    path = verify(spec)
    prepare_ultralytics()

    from ultralytics import YOLO
    from ultralytics.utils import ONLINE, SAFE_LOAD

    if ONLINE or not SAFE_LOAD:
        raise RuntimeError("Ultralytics was imported before load_model() set its safe settings")
    return YOLO(path)


def resolve_device(requested: str) -> tuple[str, str]:
    """Return one explicit device string and its hardware name ("0" and "cuda" mean "cuda:0")."""
    import torch

    device = torch.device(f"cuda:{requested}" if requested.isdigit() else requested)
    if device.type == "cpu":
        return "cpu", platform.processor() or "unknown CPU"
    if device.type != "cuda":
        raise ValueError(f"Unsupported device: {requested}")
    index = device.index or 0
    return f"cuda:{index}", torch.cuda.get_device_name(index)


def detect(model: Any, image: Path, spec: CheckpointSpec, device: str) -> list[Detection]:
    """Run real inference. An empty list means no supported prediction, not an empty scene."""
    return detect_and_count_invalid(model, image, spec, device)[0]


def detect_and_count_invalid(
    model: Any, image: Path, spec: CheckpointSpec, device: str
) -> tuple[list[Detection], int]:
    """Like detect(), but also return how many zero-area or non-finite boxes were dropped."""
    return _convert(model, _predict(model, image, spec, device))


def detect_with_timing(model: Any, image: Path, spec: CheckpointSpec, device: str) -> float:
    """Run detection and return the network time in ms (Ultralytics waits for the GPU to finish)."""
    result = _predict(model, image, spec, device)
    _convert(model, result)
    return float(result.speed["inference"])


def detect_pixels(
    model: Any, pixels: np.ndarray[Any, Any], spec: CheckpointSpec, device: str
) -> tuple[list[Detection], float]:
    """Detect in decoded BGR pixels. Return the detections and the network time in ms."""
    result = _predict(model, pixels, spec, device)
    return _convert(model, result)[0], float(result.speed["inference"])


def _predict(
    model: Any, image: Path | np.ndarray[Any, Any], spec: CheckpointSpec, device: str
) -> Any:
    return model.predict(
        source=str(image) if isinstance(image, Path) else image,
        imgsz=spec.image_size,
        conf=spec.candidate_threshold,
        max_det=spec.max_detections,
        classes=sorted(coco_index_to_project_id(model.names)),
        device=device,
        verbose=False,
    )[0]


def _convert(model: Any, result: Any) -> tuple[list[Detection], int]:
    class_map = coco_index_to_project_id(model.names)
    detections = []
    invalid = 0
    for index, confidence, xyxyn in zip(
        result.boxes.cls.tolist(),
        result.boxes.conf.tolist(),
        result.boxes.xyxyn.tolist(),
        strict=True,
    ):
        x_min, y_min, x_max, y_max = (min(max(value, 0.0), 1.0) for value in xyxyn)
        box = (x_min, y_min, x_max, y_max)
        try:
            box_area(box)
        except ValueError:
            invalid += 1
            continue
        class_id = class_map[int(index)]
        detections.append(Detection(class_id, PROJECT_CLASSES[class_id], confidence, box))
    return detections, invalid
