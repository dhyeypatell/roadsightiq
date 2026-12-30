"""The hand-written TypeScript types must list the same fields as the API schemas."""

import inspect
import re

from pydantic import BaseModel

from backend.app import schemas
from ml.checkpoints import REPO_ROOT


def test_typescript_fields_match_the_schemas() -> None:
    source = (REPO_ROOT / "frontend" / "types" / "api.ts").read_text(encoding="utf-8")
    interfaces = {
        name: set(re.findall(r"^  (\w+):", body, re.MULTILINE))
        for name, body in re.findall(r"export interface (\w+)[^{]* \{(.*?)^\}", source, re.S | re.M)
    }
    interfaces["TrackedPrediction"] |= interfaces["Prediction"]  # it extends Prediction
    interfaces["CandidatePrediction"] |= interfaces["TrackedPrediction"]
    expected = {
        name: set(model.model_fields)
        for name, model in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(model, BaseModel) and model.__module__ == schemas.__name__
    }
    for unused in ("Health", "Readiness"):  # the interface does not call these routes
        del expected[unused]
    assert interfaces == expected
