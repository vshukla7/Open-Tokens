from __future__ import annotations

import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from opentokens import __version__
from opentokens.models import ChatCompletionRequest, ChatCompletionResponse
from opentokens.providers_config import list_all_models
from opentokens.router_engine import AllProvidersFailedError, OrchestratorRouter

load_dotenv()

app = FastAPI(
    title="Open-Tokens",
    description="OpenAI-compatible multi-provider LLM orchestrator with cost & latency tracking.",
    version=__version__,
)

router = OrchestratorRouter()


@app.get("/health")
async def health() -> dict[str, object]:
    configured = router.configured_map()
    providers = [h.model_dump() for h in router.quota_tracker.get_health(configured)]
    return {
        "status": "ok",
        "version": __version__,
        "providers": providers,
    }


@app.get("/v1/models")
async def get_models() -> dict[str, object]:
    models = [
        {"id": "auto", "object": "model", "owned_by": "opentokens", "role": "auto-router"},
        *list_all_models(),
    ]
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    if request.stream:
        raise HTTPException(status_code=400, detail="Streaming is not supported yet; set stream=false.")
    try:
        return await router.route(request)
    except AllProvidersFailedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
