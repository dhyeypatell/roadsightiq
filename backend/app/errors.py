"""One error shape for every failure, without paths, stack traces or uploaded content."""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app.schemas import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)

CODES = {400: "bad_request", 404: "not_found", 405: "method_not_allowed", 409: "conflict"}


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, retry_after: int | None = None):
        headers = {"Retry-After": str(retry_after)} if retry_after else None
        super().__init__(status, message, headers)
        self.code = code


def _response(
    request_id: str, status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = ErrorResponse(request_id=request_id, error=ErrorDetail(code=code, message=message))
    return JSONResponse(body.model_dump(), status, headers)


async def _http_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, StarletteHTTPException)
    status = error.status_code
    code = error.code if isinstance(error, ApiError) else CODES.get(status, "http_error")
    headers = dict(error.headers) if error.headers else None
    return _response(request.state.request_id, status, code, str(error.detail), headers)


async def _validation_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)
    # Name the fields and problems, but never echo the submitted values.
    problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()]
    return _response(request.state.request_id, 422, "invalid_request", "; ".join(problems))


class SafeErrors:
    """Turn an unexpected exception into a generic 500. The details go only to the server log."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracked_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception:
            request_id = scope["state"]["request_id"]
            logger.exception("request %s failed", request_id)
            if started:
                raise
            response = _response(request_id, 500, "internal_error", "Unexpected server error.")
            await response(scope, receive, send)


class BodyLimit:
    """Refuse an oversized body as it arrives, before it can fill memory or the disk.

    FastAPI's own max_body_size option replies in plain text, without our error shape or the CORS
    header, so a web page could not show the reason.
    """

    def __init__(self, app: ASGIApp, default: int, larger: dict[str, int]) -> None:
        self.app = app
        self.default = default
        self.larger = larger  # exact path -> limit, for routes that accept more

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        message = "The request is too large."
        limit = self.larger.get(scope["path"], self.default)
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and int(declared) > limit:
            request_id = scope["state"]["request_id"]
            await _response(request_id, 413, "too_large", message)(scope, receive, send)
            return
        received = 0

        async def counted_receive() -> Message:  # the declared length may be absent
            nonlocal received
            event = await receive()
            received += len(event.get("body", b""))
            if received > limit:
                raise ApiError(413, "too_large", message)
            return event

        await self.app(scope, counted_receive, send)


def install(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
