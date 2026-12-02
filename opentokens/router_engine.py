from __future__ import annotations

import os
import time
import uuid
import httpx

from opentokens.cost_calculator import calculate_cost
from opentokens.models import (
    ChatCompletionChoice,
    ChatCompletionChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    OpenTokensMetadata,
    ProviderId,
    RoutingDecision,
)
from opentokens.prompt_analyzer import analyze_prompt
from opentokens.providers_config import (
    CandidateRouteEntry,
    DEFAULT_REQUEST_TIMEOUT_S,
    FREE_TIER_MAX_TOKENS,
    PRO_TIER_DEFAULT_MAX_TOKENS,
    TIER_PRIORITY_MATRIX,
    normalize_user_tier,
    resolve_provider_for_model,
)
from opentokens.quota_tracker import QuotaTracker


class AllProvidersFailedError(RuntimeError):
    """Raised when every candidate provider fails or is unconfigured."""


class OrchestratorRouter:
    def __init__(
        self,
        quota_tracker: QuotaTracker | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.quota_tracker = quota_tracker or QuotaTracker()
        self._http_client = http_client

    def _get_api_key(self, provider: ProviderId) -> str | None:
        if provider == "groq":
            return os.getenv("GROQ_API_KEY") or None
        if provider == "nvidia":
            return os.getenv("NVIDIA_API_KEY") or None
        if provider == "cloudflare":
            token = os.getenv("CF_API_TOKEN")
            account = os.getenv("CF_ACCOUNT_ID")
            return token if (token and (account or os.getenv("CF_AI_BASE_URL"))) else None
        if provider == "openrouter":
            return os.getenv("OPENROUTER_API_KEY") or None
        if provider == "vertex":
            return os.getenv("GEMINI_API_KEY") or None
        return None

    def configured_map(self) -> dict[ProviderId, bool]:
        return {pid: bool(self._get_api_key(pid)) for pid in ("vertex", "groq", "nvidia", "cloudflare", "openrouter")}

    def _get_base_url(self, provider: ProviderId) -> str:
        if provider == "groq":
            return os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        if provider == "nvidia":
            return os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
        if provider == "cloudflare":
            account_id = os.getenv("CF_ACCOUNT_ID", "")
            return os.getenv(
                "CF_AI_BASE_URL",
                f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
            ).rstrip("/")
        if provider == "openrouter":
            return os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        return "https://generativelanguage.googleapis.com/v1beta/openai"

    async def _invoke_provider(
        self,
        provider: ProviderId,
        model: str,
        request: ChatCompletionRequest,
        max_tokens: int,
    ) -> tuple[str, int, int, int]:
        api_key = self._get_api_key(provider)
        if not api_key:
            raise RuntimeError(f"Provider '{provider}' is not configured (missing API key).")

        base_url = self._get_base_url(provider)
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": max_tokens,
        }
        if request.response_format is not None:
            payload["response_format"] = request.response_format

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=DEFAULT_REQUEST_TIMEOUT_S)
        try:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 429:
                raise RuntimeError(f"Rate limited (429) by {provider}: {resp.text[:200]}")
            resp.raise_for_status()
            data = resp.json()
        finally:
            if owns_client:
                await client.aclose()

        choices = data.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        return content, prompt_tokens, completion_tokens, total_tokens

    async def route(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        user_tier = normalize_user_tier(request.user_tier)
        analysis = analyze_prompt(request)
        max_tokens = request.max_tokens or (
            FREE_TIER_MAX_TOKENS if user_tier == "free" else PRO_TIER_DEFAULT_MAX_TOKENS
        )

        # Build candidate chain
        explicit_provider = resolve_provider_for_model(request.model)
        if explicit_provider is not None and request.model not in ("auto", "fast", "reasoning", "long-context"):
            candidates = [CandidateRouteEntry(explicit_provider, request.model)]
            reason = f"Explicit model '{request.model}' routed to {explicit_provider}"
        else:
            candidates = TIER_PRIORITY_MATRIX[user_tier][analysis.detected_complexity]
            reason = (
                f"Auto-routed tier={user_tier}, complexity={analysis.detected_complexity}"
                + (f", signals={','.join(analysis.matched_signals)}" if analysis.matched_signals else "")
            )

        errors: list[str] = []
        fallback_attempts = 0

        for idx, candidate in enumerate(candidates):
            if not self._get_api_key(candidate.provider):
                errors.append(f"{candidate.provider}: not configured")
                continue
            if not self.quota_tracker.is_available(candidate.provider, analysis.estimated_tokens):
                errors.append(f"{candidate.provider}: quota/cooldown")
                continue

            start = time.perf_counter()
            try:
                content, p_tok, c_tok, t_tok = await self._invoke_provider(
                    candidate.provider,
                    candidate.model,
                    request,
                    max_tokens,
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                self.quota_tracker.record_success(candidate.provider, t_tok, latency_ms)
                cost = calculate_cost(candidate.provider, candidate.model, p_tok, c_tok)

                return ChatCompletionResponse(
                    id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
                    created=int(time.time()),
                    model=candidate.model,
                    choices=[
                        ChatCompletionChoice(
                            index=0,
                            message=ChatCompletionChoiceMessage(content=content),
                            finish_reason="stop",
                        )
                    ],
                    usage=ChatCompletionUsage(
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                    ),
                    opentokens=OpenTokensMetadata(
                        model_used=candidate.model,
                        provider_used=candidate.provider,
                        cost=cost,
                        latency_ms=latency_ms,
                        routing_decision=RoutingDecision(
                            user_tier=user_tier,
                            detected_complexity=analysis.detected_complexity,
                            provider_used=candidate.provider,
                            model_used=candidate.model,
                            fallback_attempts=fallback_attempts,
                            reason=reason,
                        ),
                    ),
                )
            except Exception as exc:
                is_rl = "429" in str(exc) or "rate limit" in str(exc).lower()
                self.quota_tracker.record_failure(candidate.provider, str(exc), is_rate_limit=is_rl)
                errors.append(f"{candidate.provider} ({candidate.model}): {exc}")
                fallback_attempts += 1

        raise AllProvidersFailedError(
            "All candidate providers failed or are unconfigured: " + " | ".join(errors)
        )
