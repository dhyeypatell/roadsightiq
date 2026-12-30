"""Read-only replay of approved, recorded research scenarios. There is no upload route."""

from typing import Annotated

from fastapi import APIRouter, Path, Request, Response

from backend.app.schemas import ErrorResponse, ResearchCatalog, ResearchScenario
from backend.app.services import research

router = APIRouter(
    prefix="/research",
    tags=["research"],
    responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)


# Not "async", so that reading files happens in a worker thread.
@router.get("/scenarios")
def scenarios(request: Request) -> ResearchCatalog:
    """Approved scenarios, the event definition and the saved one-time test result."""
    return research.load_catalog(request.app.state.settings)


@router.get("/scenarios/{scenario_id}")
def scenario(request: Request, scenario_id: str) -> ResearchScenario:
    """One recording: camera estimates, event candidates and, separately, reference events."""
    return research.load_scenario(request.app.state.settings, scenario_id)


@router.get("/scenarios/{scenario_id}/frames/{index}/image", response_class=Response)
def frame(
    request: Request, scenario_id: str, index: Annotated[int, Path(ge=0, le=9999)]
) -> Response:
    data = research.frame_image(request.app.state.settings, scenario_id, index)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
