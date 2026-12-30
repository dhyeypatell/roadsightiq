import time
from typing import Annotated, Any

from fastapi import APIRouter, Form, Request, UploadFile

from backend.app.config import Settings
from backend.app.schemas import (
    BoundingBox,
    DetectionResponse,
    ErrorResponse,
    ImageSize,
    Prediction,
    Timing,
)
from backend.app.services.detector import InferenceWorker, Registry
from backend.app.services.images import decode
from ml.inference import Detection

router = APIRouter(tags=["detections"])

ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (400, 404, 413, 415, 422, 503)
}


@router.post("/detections", responses=ERRORS)
async def detect(
    request: Request, image: UploadFile, model_id: Annotated[str, Form(max_length=64)]
) -> DetectionResponse:
    """Detect road objects in one JPEG or PNG. The image is not kept."""
    started = time.perf_counter()
    settings: Settings = request.app.state.settings
    registry: Registry = request.app.state.registry
    worker: InferenceWorker = request.app.state.worker
    detector = registry.get(model_id)
    data = await image.read(settings.max_upload_bytes + 1)

    def work() -> tuple[ImageSize, list[Detection], float]:
        pixels = decode(data, settings)
        detections, inference_ms = detector.detect(pixels)
        height, width = pixels.shape[:2]
        return ImageSize(width=width, height=height), detections, inference_ms

    size, detections, inference_ms = await worker.run(work)
    predictions = [
        Prediction(
            class_id=d.class_id,
            label=d.label,
            confidence=d.confidence,
            box=BoundingBox(x_min=d.box[0], y_min=d.box[1], x_max=d.box[2], y_max=d.box[3]),
        )
        for d in detections
    ]
    return DetectionResponse(
        request_id=request.state.request_id,
        model_id=model_id,
        model_version=detector.spec.model_version,
        image=size,
        candidate_threshold=detector.spec.candidate_threshold,
        predictions=predictions,
        timing_ms=Timing(
            inference=round(inference_ms, 1),
            server_total=round((time.perf_counter() - started) * 1000, 1),
        ),
    )
