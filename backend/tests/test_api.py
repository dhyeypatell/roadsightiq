import asyncio
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.detector import BASELINE, FINETUNED, ModelEntry, Registry
from backend.tests.conftest import FakeDetector, picture

URL = "/api/v1/detections"


def post(client: TestClient, data: bytes, model_id: str = BASELINE, name: str = "a.jpg") -> Any:
    return client.post(URL, files={"image": (name, data)}, data={"model_id": model_id})


def assert_error(response: Any, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    body = response.json()
    assert body.keys() == {"request_id", "error"}
    assert body["error"]["code"] == code
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_health_and_readiness(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"ready": True, "models": {"baseline": True, "finetuned": False}}


def test_not_ready_without_the_baseline(settings: Settings) -> None:
    empty = Registry({BASELINE: ModelEntry("a", None, "x"), FINETUNED: ModelEntry("b", None, "x")})
    with TestClient(create_app(settings, lambda _: empty), base_url="http://localhost") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503


def test_models_shows_which_are_available(client: TestClient) -> None:
    body = client.get("/api/v1/models").json()
    baseline, finetuned = body["models"]
    assert baseline["ready"] is True
    assert baseline["candidate_threshold"] == 0.05
    assert finetuned["ready"] is False
    assert finetuned["unavailable_reason"] == "Not here."
    assert finetuned["checkpoint_sha256"] is None
    assert [c["label"] for c in body["classes"]][:2] == ["car", "truck"]


def test_detection_follows_the_contract(client: TestClient) -> None:
    response = post(client, picture())
    assert response.status_code == 200
    body = response.json()
    assert body.pop("request_id") == response.headers["X-Request-ID"]
    timing = body.pop("timing_ms")
    assert timing["inference"] == 12.3
    assert timing["server_total"] >= 0
    assert body == {
        "model_id": "baseline",
        "model_version": "yolo26n-coco-v8.4.0",
        "image": {"width": 64, "height": 32},
        "candidate_threshold": 0.05,
        "predictions": [
            {
                "class_id": 0,
                "label": "car",
                "confidence": 0.9,
                "box": {"x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.8},
            }
        ],
        "limitations": "Educational offline detection; not a driving safety system.",
    }


def test_no_detections_is_a_normal_result(client: TestClient, detector: FakeDetector) -> None:
    detector.result = []
    response = post(client, picture("PNG"))
    assert response.status_code == 200
    assert response.json()["predictions"] == []


def test_model_errors(client: TestClient) -> None:
    assert_error(post(client, picture(), "../../secret"), 404, "unknown_model")
    assert_error(post(client, picture(), FINETUNED), 503, "model_unavailable")


def test_missing_fields_do_not_echo_input(client: TestClient) -> None:
    response = client.post(URL, data={"model_id": "private-text" * 10})
    assert_error(response, 422, "invalid_request")
    assert "private-text" not in response.text
    assert "image" in response.json()["error"]["message"]


def test_bad_images_and_malformed_names(client: TestClient) -> None:
    assert_error(post(client, b"not an image", name="..\\..\\a\x00.jpg"), 415, "unsupported_image")
    assert_error(post(client, b""), 400, "empty_file")


def test_file_slightly_over_the_limit(client: TestClient) -> None:
    assert_error(post(client, b"x" * 200_001), 413, "too_large")


def test_large_body_is_refused_with_and_without_a_declared_length(client: TestClient) -> None:
    assert_error(post(client, b"x" * 1_000_000), 413, "too_large")

    def chunks() -> Iterator[bytes]:
        yield b'--b\r\nContent-Disposition: form-data; name="image"; filename="a"\r\n\r\n'
        for _ in range(100):
            yield b"x" * 50_000

    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    assert_error(client.post(URL, content=chunks(), headers=headers), 413, "too_large")
    declared = client.post(
        URL, content=b"x" * 1_000_000, headers={**headers, "Origin": "http://localhost:3000"}
    )
    assert "Access-Control-Allow-Origin" in declared.headers


def test_unexpected_failure_is_not_leaked(client: TestClient, detector: FakeDetector) -> None:
    def fail() -> None:
        raise RuntimeError("C:/private/path")

    detector.before = fail
    response = client.post(
        URL,
        files={"image": picture()},
        data={"model_id": BASELINE},
        headers={"Origin": "http://localhost:3000"},
    )
    assert_error(response, 500, "internal_error")
    assert "private" not in response.text
    # Without this header the browser would hide the message from the web page.
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    detector.before = lambda: None
    assert post(client, picture()).status_code == 200


def test_unknown_routes_use_the_same_error_shape(client: TestClient) -> None:
    assert_error(client.get("/api/v1/nothing"), 404, "not_found")
    assert_error(client.get(URL), 405, "method_not_allowed")


def test_only_trusted_origins_and_hosts(client: TestClient) -> None:
    ours = client.get("/health", headers={"Origin": "http://localhost:3000"})
    other = client.get("/health", headers={"Origin": "https://example.com"})
    assert "Access-Control-Allow-Origin" in ours.headers
    assert "Access-Control-Allow-Origin" not in other.headers
    assert client.get("/health", headers={"Host": "example.com"}).status_code == 400


@pytest.mark.parametrize("abandon", [False, True])
def test_queue_is_bounded(app: FastAPI, detector: FakeDetector, abandon: bool) -> None:
    """Two requests fill the queue, the next is refused, and /health still answers."""
    release = threading.Event()
    running = 0
    most = 0
    lock = threading.Lock()

    def wait() -> None:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        assert release.wait(10)
        with lock:
            running -= 1

    detector.before = wait

    async def scenario() -> None:
        transport = httpx.ASGITransport(app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://localhost") as client,
        ):

            async def send() -> httpx.Response:
                return await client.post(
                    URL, files={"image": picture()}, data={"model_id": BASELINE}
                )

            try:
                waiting = [asyncio.create_task(send()) for _ in range(2)]
                deadline = time.monotonic() + 5
                while app.state.worker._pending < 2 or running == 0:
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.01)
                if abandon:  # the first is already running, so its slot must stay taken
                    for task in waiting:
                        task.cancel()
                    await asyncio.gather(*waiting, return_exceptions=True)
                    assert app.state.worker._pending == 1
                else:
                    refused = await send()
                    assert_error(refused, 503, "busy")
                    assert refused.headers["Retry-After"] == "1"
                assert (await client.get("/health")).status_code == 200
            finally:
                release.set()
            if not abandon:
                assert [r.status_code for r in await asyncio.gather(*waiting)] == [200, 200]
            assert (await send()).status_code == 200

    asyncio.run(scenario())
    assert most == 1
