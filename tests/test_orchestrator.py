from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from opentokens.app import app
from opentokens.cost_calculator import calculate_cost
from opentokens.models import ChatCompletionRequest, ChatMessage
from opentokens.prompt_analyzer import analyze_prompt
from opentokens.quota_tracker import QuotaTracker
from opentokens.router_engine import OrchestratorRouter


def test_prompt_analyzer_fast_vs_reasoning() -> None:
    fast_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Hi, what is 2+2?")],
    )
    assert analyze_prompt(fast_req).detected_complexity == "fast"

    reasoning_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Analyze the time complexity of this Python algorithm step-by-step.")],
    )
    res = analyze_prompt(reasoning_req)
    assert res.detected_complexity == "reasoning"
    assert "deep-reasoning" in res.matched_signals


def test_cost_calculator_free_and_paid() -> None:
    free_cost = calculate_cost("groq", "qwen/qwen3.8-27b", 1000, 500)
    assert free_cost.usd == 0.0
    assert free_cost.inr == 0.0
    assert free_cost.is_free_quota is True

    paid_cost = calculate_cost("vertex", "gemini-3.8-flash", 1_000_000, 1_000_000)
    assert paid_cost.is_free_quota is False
    assert paid_cost.usd == pytest.approx(0.375)
    assert paid_cost.inr == pytest.approx(0.375 * 85.0)


def test_quota_tracker_cooldown() -> None:
    tracker = QuotaTracker(cooldown_seconds=60.0)
    assert tracker.is_available("groq") is True
    tracker.record_failure("groq", "429 rate limit", is_rate_limit=True)
    assert tracker.is_available("groq") is False


@pytest.mark.asyncio
async def test_router_with_mocked_provider_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key")

    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if "groq.com" in str(request.url):
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hello from NVIDIA!"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        router = OrchestratorRouter(http_client=client)
        req = ChatCompletionRequest(
            model="auto",
            user_tier="free",
            messages=[ChatMessage(role="user", content="Hello!")],
        )
        resp = await router.route(req)

    assert call_count == 2
    assert resp.choices[0].message.content == "Hello from NVIDIA!"
    assert resp.opentokens.provider_used == "nvidia"
    assert resp.opentokens.model_used == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert resp.opentokens.cost.is_free_quota is True
    assert resp.opentokens.latency_ms >= 0.0
    assert resp.opentokens.routing_decision.fallback_attempts == 1


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 200
    model_ids = [m["id"] for m in models_resp.json()["data"]]
    assert "auto" in model_ids
    assert "gemini-3.8-flash" in model_ids
    assert "qwen/qwen3.8-27b" in model_ids
