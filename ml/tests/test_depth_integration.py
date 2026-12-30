"""Runs the real depth model on the committed drawing. This is not an accuracy result."""

import numpy as np
import pytest

from ml.checkpoints import REPO_ROOT
from ml.depth import load_depth_model, load_depth_spec, relative_depth

SPEC = load_depth_spec()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not SPEC.path.exists(), reason="run scripts.fetch_model --depth first"),
]


def test_every_pinned_weight_is_loaded_and_the_road_gets_nearer_downwards() -> None:
    pytest.importorskip("transformers")
    cv2 = pytest.importorskip("cv2")
    picture = cv2.imread(str(REPO_ROOT / "frontend" / "public" / "synthetic_scene.png"))
    model = load_depth_model(SPEC, "cpu")
    relative = relative_depth(model, picture, SPEC, "cpu")
    assert min(relative.shape) == SPEC.short_side
    assert np.isfinite(relative).all()
    rows = relative.shape[0]
    assert np.median(relative[-rows // 10 :]) > np.median(relative[: rows // 10])
