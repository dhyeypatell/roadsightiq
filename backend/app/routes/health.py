from fastapi import APIRouter, Request, Response

from backend.app.schemas import Health, Readiness
from backend.app.services.detector import BASELINE, Registry

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> Health:
    """The process is running."""
    return Health()


@router.get("/ready", responses={503: {"model": Readiness}})
async def ready(request: Request, response: Response) -> Readiness:
    """The required baseline model is loaded. The private fine-tuned model is optional."""
    registry: Registry = request.app.state.registry
    models = {name: entry.detector is not None for name, entry in registry.models.items()}
    if not models[BASELINE]:
        response.status_code = 503
    return Readiness(ready=models[BASELINE], models=models)
