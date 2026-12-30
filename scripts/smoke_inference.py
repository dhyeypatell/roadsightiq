"""Run the pinned YOLO checkpoint on real pixels, on the CPU and (if available) the GPU.

This shows that loading, inference and class mapping work. It is not an accuracy result.
"""

import json
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from ml.checkpoints import load_spec
from ml.inference import detect, load_model
from scripts.make_fixture import FIXTURE


def sample_photo() -> Path:
    """Ultralytics' bundled street photo of a bus and pedestrians; read in place, not copied."""
    package = find_spec("ultralytics")
    if package is None or package.origin is None:
        raise RuntimeError("ultralytics is not installed. Run: uv sync --group ml")
    return Path(package.origin).parent / "assets" / "bus.jpg"


def main() -> None:
    spec = load_spec()
    model = load_model(spec)
    import torch

    checkpoint = model.ckpt
    embedded = {key: str(checkpoint.get(key)) for key in ("license", "version", "date")}
    print(f"{spec.model_version}: SHA-256 verified; embedded metadata {embedded}")

    runs = []
    for device in ["cpu", *(["cuda:0"] if torch.cuda.is_available() else [])]:
        for image in (sample_photo(), FIXTURE):
            found = detect(model, image, spec, device)
            confident = Counter(d.label for d in found if d.confidence >= 0.25)
            print(
                f"{device:7}{image.name}: {len(found)} candidates >= {spec.candidate_threshold}; "
                f"at >= 0.25: {dict(confident)}"
            )
            detections = [asdict(d) for d in found]
            runs.append({"device": device, "image": image.name, "detections": detections})

    report = spec.path.parent / "smoke_report.json"
    content = {
        "purpose": "smoke test; not an accuracy result",
        "model_version": spec.model_version,
        "sha256": spec.sha256,
        "embedded_metadata": embedded,
        "versions": {name: version(name) for name in ("torch", "ultralytics")},
        "runs": runs,
    }
    report.write_text(json.dumps(content, indent=2), encoding="utf-8")
    print(f"Saved artifacts/baseline/{report.name} (ignored by Git)")


if __name__ == "__main__":
    main()
