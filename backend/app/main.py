"""RoadSightIQ local API: offline analysis of already-recorded images and clips.

Usage: uv run uvicorn backend.app.main:app --port 8000
"""

import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app import errors
from backend.app.config import Settings
from backend.app.routes import detections, evaluation, health, models, research, videos
from backend.app.services.detector import InferenceWorker, Registry, load_registry
from backend.app.services.jobs import JobManager, MakeTracker, bytetrack

FORM_OVERHEAD_BYTES = 16_384  # multipart headers and the model_id field


class RequestId:
    """Give each request a random ID that appears in the response and in the error log."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        await self.app(scope, receive, send_with_id)


def create_app(
    settings: Settings | None = None,
    load: Callable[[Settings], Registry] = load_registry,
    make_tracker: MakeTracker = bytetrack,
) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.registry = load(settings)
        app.state.worker = InferenceWorker(settings.max_pending)
        app.state.jobs = JobManager(settings, app.state.worker, make_tracker)
        yield
        app.state.jobs.close()
        app.state.worker.close()

    app = FastAPI(
        title="RoadSightIQ API",
        description="Offline research prototype. Not a driving or safety system.",
        version="1",
        lifespan=lifespan,
    )
    app.state.settings = settings
    errors.install(app)
    # The last one added runs first.
    app.add_middleware(
        errors.BodyLimit,
        default=settings.max_upload_bytes + FORM_OVERHEAD_BYTES,
        larger={"/api/v1/videos": settings.max_video_bytes + FORM_OVERHEAD_BYTES},
    )
    app.add_middleware(errors.SafeErrors)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(RequestId)
    app.include_router(health.router)
    for module in (models, detections, videos, evaluation, research):
        app.include_router(module.router, prefix="/api/v1")
    return app


app = create_app()
