from fastapi import APIRouter, Request

from backend.app.schemas import ErrorResponse, EvaluationResponse
from backend.app.services.evaluation import load_evaluation

router = APIRouter(tags=["evaluation"])


@router.get("/evaluation", responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
def evaluation(request: Request) -> EvaluationResponse:
    """The saved held-out comparison. Not "async", so file reading happens in a worker thread."""
    return load_evaluation(request.app.state.settings)
