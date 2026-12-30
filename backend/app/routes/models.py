from fastapi import APIRouter, Request

from backend.app.schemas import ClassInfo, ModelInfo, ModelList
from backend.app.services.detector import ModelEntry, Registry
from ml.taxonomy import PROJECT_CLASSES

router = APIRouter(tags=["models"])


def describe(model_id: str, entry: ModelEntry) -> ModelInfo:
    spec = entry.detector.spec if entry.detector else None
    return ModelInfo(
        model_id=model_id,
        model_version=entry.version,
        ready=spec is not None,
        unavailable_reason=entry.reason,
        checkpoint_sha256=spec.sha256 if spec else None,
        image_size=spec.image_size if spec else None,
        candidate_threshold=spec.candidate_threshold if spec else None,
        max_detections=spec.max_detections if spec else None,
    )


@router.get("/models")
async def models(request: Request) -> ModelList:
    registry: Registry = request.app.state.registry
    return ModelList(
        models=[describe(name, entry) for name, entry in registry.models.items()],
        classes=[ClassInfo(class_id=i, label=label) for i, label in enumerate(PROJECT_CLASSES)],
        device=registry.device,
    )
