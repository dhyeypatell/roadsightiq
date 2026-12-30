"""Run the pinned depth model. It says what is nearer or farther, but never how many meters.

The output is relative inverse depth: larger means nearer, and scale and offset are unknown and can
change from picture to picture. `ml/spatial.py` tries to find both from the road.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.checkpoints import REPO_ROOT, CheckpointError, PinnedFile, verify

DEPTH_CONFIG = REPO_ROOT / "ml" / "configs" / "depth.yaml"


@dataclass(frozen=True)
class DepthSpec(PinnedFile):
    short_side: int
    multiple_of: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    architecture: dict[str, Any]


def load_depth_spec(config: Path = DEPTH_CONFIG, root: Path = REPO_ROOT) -> DepthSpec:
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings = raw["input"]
    return DepthSpec(
        model_version=raw["model_version"],
        license=raw["license"],
        source_url=raw["source_url"],
        size_bytes=raw["size_bytes"],
        sha256=raw["sha256"],
        path=root / raw["local_path"],
        short_side=settings["short_side"],
        multiple_of=settings["multiple_of"],
        mean=tuple(settings["mean"]),
        std=tuple(settings["std"]),
        architecture=raw["architecture"],
    )


def input_size(width: int, height: int, spec: DepthSpec) -> tuple[int, int]:
    """Network input size: the short side fixed, the shape kept, both sides whole patches."""
    scale = spec.short_side / min(width, height)
    step = spec.multiple_of
    return round(width * scale / step) * step, round(height * scale / step) * step


def load_depth_model(spec: DepthSpec, device: str) -> Any:
    """Build the network from the pinned settings and load the verified weights.

    A .safetensors file holds only numbers, so unlike a .pt file it cannot run code.
    """
    from safetensors.torch import load_file
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

    path = verify(spec)
    # Transformers renames the layers of older files itself. Anything left over must stop the run,
    # because a layer without its weights would still produce a plausible picture.
    model, report = DepthAnythingForDepthEstimation.from_pretrained(
        None,
        config=DepthAnythingConfig(**spec.architecture),
        state_dict=load_file(path),
        output_loading_info=True,
    )
    problems = {name: sorted(keys) for name, keys in report.items() if keys}
    if problems:
        raise CheckpointError(f"{path.name} does not fit the network: {problems}")
    return model.eval().to(device)


def relative_depth(model: Any, pixels: Any, spec: DepthSpec, device: str) -> Any:
    """Relative inverse depth for BGR pixels, at the network's own resolution."""
    import cv2
    import torch

    size = input_size(pixels.shape[1], pixels.shape[0], spec)
    image = cv2.resize(pixels, size, interpolation=cv2.INTER_CUBIC)[:, :, ::-1] / 255.0
    image = (image - np.array(spec.mean)) / np.array(spec.std)
    batch = torch.from_numpy(image.transpose(2, 0, 1)[None].astype(np.float32)).to(device)
    with torch.inference_mode():
        result = model(pixel_values=batch).predicted_depth[0]
    return result.float().cpu().numpy()
