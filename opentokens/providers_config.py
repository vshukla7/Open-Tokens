from __future__ import annotations

import os
from dataclasses import dataclass
from opentokens.models import (
    DetectedComplexity,
    ModelSpec,
    ProviderConfig,
    ProviderId,
    UserTier,
)

USD_TO_INR_RATE = 85.0
DEFAULT_REQUEST_TIMEOUT_S = 25.0
QUOTA_CAPACITY_SKIP_THRESHOLD = 0.9
SHORT_PROMPT_CHAR_LIMIT = 1_500
LONG_CONTEXT_TOKEN_THRESHOLD = 32_000
FREE_TIER_MAX_TOKENS = 2_048
PRO_TIER_DEFAULT_MAX_TOKENS = 4_096


def normalize_user_tier(tier: str | None) -> UserTier:
    normalized = (tier or "free").strip().lower()
    if normalized in ("studio", "enterprise"):
        return "studio"
    if normalized in ("creator", "pro"):
        return "creator"
    return "free"


def _openrouter_rpd() -> int:
    try:
        return int(os.getenv("OPENROUTER_FREE_RPD_LIMIT", "50"))
    except ValueError:
        return 50


PROVIDER_CONFIGS: dict[ProviderId, ProviderConfig] = {
    "vertex": ProviderConfig(
        id="vertex",
        display_name="Google Vertex AI",
        sdk="vertex-genai",
        is_free_quota=False,
        supports_multimodal=True,
        default_rpm_limit=1_000,
        default_rpd_limit=100_000,
        default_tpm_limit=4_000_000,
        models={
            "fast": ModelSpec(
                id="gemini-3.8-flash",
                role="fast",
                context_window_tokens=1_000_000,
                max_output_tokens=8_192,
                input_cost_per_1m_usd=0.075,
                output_cost_per_1m_usd=0.30,
            ),
            "reasoning": ModelSpec(
                id="gemini-4-hydrogen",
                role="reasoning",
                context_window_tokens=1_000_000,
                max_output_tokens=16_384,
                input_cost_per_1m_usd=1.25,
                output_cost_per_1m_usd=5.0,
            ),
            "longContext": ModelSpec(
                id="gemini-3.8-flash",
                role="long-context",
                context_window_tokens=1_000_000,
                max_output_tokens=8_192,
                input_cost_per_1m_usd=0.075,
                output_cost_per_1m_usd=0.30,
            ),
        },
    ),
    "groq": ProviderConfig(
        id="groq",
        display_name="Groq",
        sdk="openai-compatible",
        is_free_quota=True,
        supports_multimodal=False,
        default_rpm_limit=30,
        default_rpd_limit=14_400,
        default_tpm_limit=131_072,
        models={
            "fast": ModelSpec(
                id="qwen/qwen3.8-27b",
                role="fast",
                context_window_tokens=32_768,
                max_output_tokens=4_096,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=30,
                rpd_limit=14_400,
            ),
            "reasoning": ModelSpec(
                id="openai/gpt-oss-120b",
                role="reasoning",
                context_window_tokens=32_768,
                max_output_tokens=4_096,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=30,
                rpd_limit=1_000,
            ),
        },
    ),
    "nvidia": ProviderConfig(
        id="nvidia",
        display_name="NVIDIA NIM",
        sdk="openai-compatible",
        is_free_quota=True,
        supports_multimodal=False,
        default_rpm_limit=40,
        default_rpd_limit=10_000,
        default_tpm_limit=200_000,
        models={
            "fast": ModelSpec(
                id="nvidia/nemotron-3.5-lightning-30b-a3b",
                role="fast",
                context_window_tokens=32_768,
                max_output_tokens=4_096,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=40,
                rpd_limit=10_000,
            ),
            "reasoning": ModelSpec(
                id="nvidia/nemotron-3.5-super-vl-120b-a12b",
                role="reasoning",
                context_window_tokens=32_768,
                max_output_tokens=8_192,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=40,
                rpd_limit=10_000,
            ),
        },
    ),
    "cloudflare": ProviderConfig(
        id="cloudflare",
        display_name="Cloudflare Workers AI",
        sdk="openai-compatible",
        is_free_quota=True,
        supports_multimodal=False,
        default_rpm_limit=30,
        default_rpd_limit=400,
        default_tpm_limit=100_000,
        models={
            "fast": ModelSpec(
                id="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                role="fast",
                context_window_tokens=32_768,
                max_output_tokens=2_048,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=30,
                rpd_limit=400,
            ),
            "reasoning": ModelSpec(
                id="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                role="reasoning",
                context_window_tokens=32_768,
                max_output_tokens=2_048,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=30,
                rpd_limit=400,
            ),
        },
    ),
    "openrouter": ProviderConfig(
        id="openrouter",
        display_name="OpenRouter (Free)",
        sdk="openai-compatible",
        is_free_quota=True,
        supports_multimodal=False,
        default_rpm_limit=20,
        default_rpd_limit=_openrouter_rpd(),
        default_tpm_limit=200_000,
        models={
            "fast": ModelSpec(
                id="nvidia/nemotron-3.5-super-vl:free",
                role="fast",
                context_window_tokens=1_000_000,
                max_output_tokens=4_096,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=20,
                rpd_limit=_openrouter_rpd(),
            ),
            "reasoning": ModelSpec(
                id="baidu/ernie-5.5-flash-preview:free",
                role="reasoning",
                context_window_tokens=1_024_000,
                max_output_tokens=8_192,
                input_cost_per_1m_usd=0.0,
                output_cost_per_1m_usd=0.0,
                rpm_limit=20,
                rpd_limit=_openrouter_rpd(),
            ),
        },
    ),
}


@dataclass(frozen=True)
class CandidateRouteEntry:
    provider: ProviderId
    model: str


TIER_PRIORITY_MATRIX: dict[UserTier, dict[DetectedComplexity, list[CandidateRouteEntry]]] = {
    "free": {
        "fast": [
            CandidateRouteEntry("groq", PROVIDER_CONFIGS["groq"].models["fast"].id),
            CandidateRouteEntry("nvidia", PROVIDER_CONFIGS["nvidia"].models["fast"].id),
            CandidateRouteEntry("cloudflare", PROVIDER_CONFIGS["cloudflare"].models["fast"].id),
            CandidateRouteEntry("openrouter", PROVIDER_CONFIGS["openrouter"].models["fast"].id),
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["fast"].id),
        ],
        "reasoning": [
            CandidateRouteEntry("nvidia", PROVIDER_CONFIGS["nvidia"].models["fast"].id),
            CandidateRouteEntry("groq", PROVIDER_CONFIGS["groq"].models["reasoning"].id),
            CandidateRouteEntry("openrouter", PROVIDER_CONFIGS["openrouter"].models["reasoning"].id),
            CandidateRouteEntry("cloudflare", PROVIDER_CONFIGS["cloudflare"].models["reasoning"].id),
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["fast"].id),
        ],
        "long-context": [
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["fast"].id),
        ],
    },
    "creator": {
        "fast": [
            CandidateRouteEntry("groq", PROVIDER_CONFIGS["groq"].models["fast"].id),
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["fast"].id),
            CandidateRouteEntry("openrouter", PROVIDER_CONFIGS["openrouter"].models["fast"].id),
            CandidateRouteEntry("nvidia", PROVIDER_CONFIGS["nvidia"].models["fast"].id),
            CandidateRouteEntry("cloudflare", PROVIDER_CONFIGS["cloudflare"].models["fast"].id),
        ],
        "reasoning": [
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["reasoning"].id),
            CandidateRouteEntry("openrouter", PROVIDER_CONFIGS["openrouter"].models["reasoning"].id),
            CandidateRouteEntry("nvidia", PROVIDER_CONFIGS["nvidia"].models["reasoning"].id),
            CandidateRouteEntry("groq", PROVIDER_CONFIGS["groq"].models["reasoning"].id),
            CandidateRouteEntry("cloudflare", PROVIDER_CONFIGS["cloudflare"].models["reasoning"].id),
        ],
        "long-context": [
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["longContext"].id),
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["reasoning"].id),
        ],
    },
    "studio": {
        "fast": [
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["fast"].id),
            CandidateRouteEntry("groq", PROVIDER_CONFIGS["groq"].models["fast"].id),
            CandidateRouteEntry("openrouter", PROVIDER_CONFIGS["openrouter"].models["fast"].id),
            CandidateRouteEntry("nvidia", PROVIDER_CONFIGS["nvidia"].models["fast"].id),
            CandidateRouteEntry("cloudflare", PROVIDER_CONFIGS["cloudflare"].models["fast"].id),
        ],
        "reasoning": [
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["reasoning"].id),
            CandidateRouteEntry("openrouter", PROVIDER_CONFIGS["openrouter"].models["reasoning"].id),
            CandidateRouteEntry("nvidia", PROVIDER_CONFIGS["nvidia"].models["reasoning"].id),
            CandidateRouteEntry("groq", PROVIDER_CONFIGS["groq"].models["reasoning"].id),
            CandidateRouteEntry("cloudflare", PROVIDER_CONFIGS["cloudflare"].models["reasoning"].id),
        ],
        "long-context": [
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["longContext"].id),
            CandidateRouteEntry("vertex", PROVIDER_CONFIGS["vertex"].models["reasoning"].id),
        ],
    },
}


def find_model_spec(provider: ProviderId, model_id: str) -> ModelSpec:
    cfg = PROVIDER_CONFIGS[provider]
    for spec in cfg.models.values():
        if spec.id == model_id:
            return spec
    return cfg.models["fast"]


def resolve_provider_for_model(model_id: str) -> ProviderId | None:
    for provider_id, cfg in PROVIDER_CONFIGS.items():
        for spec in cfg.models.values():
            if spec.id == model_id:
                return provider_id
    return None


def list_all_models() -> list[dict[str, object]]:
    seen: set[tuple[str, str]] = set()
    items: list[dict[str, object]] = []
    for provider_id, cfg in PROVIDER_CONFIGS.items():
        for spec in cfg.models.values():
            key = (provider_id, spec.id)
            if key in seen:
                continue
            seen.add(key)
            items.append(
                {
                    "id": spec.id,
                    "object": "model",
                    "owned_by": provider_id,
                    "role": spec.role,
                    "context_window_tokens": spec.context_window_tokens,
                    "is_free_quota": cfg.is_free_quota,
                }
            )
    return items
