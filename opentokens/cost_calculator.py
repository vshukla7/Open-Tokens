from __future__ import annotations

from opentokens.models import CostInfo, ProviderId
from opentokens.providers_config import (
    PROVIDER_CONFIGS,
    USD_TO_INR_RATE,
    find_model_spec,
)


def calculate_cost(
    provider: ProviderId,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> CostInfo:
    provider_cfg = PROVIDER_CONFIGS[provider]
    model_spec = find_model_spec(provider, model)

    safe_prompt = max(0, int(prompt_tokens or 0))
    safe_completion = max(0, int(completion_tokens or 0))

    if provider_cfg.is_free_quota or (provider == "openrouter" and model.endswith(":free")):
        return CostInfo(usd=0.0, inr=0.0, is_free_quota=True)

    input_usd = (safe_prompt / 1_000_000) * model_spec.input_cost_per_1m_usd
    output_usd = (safe_completion / 1_000_000) * model_spec.output_cost_per_1m_usd
    usd = round(input_usd + output_usd, 8)
    inr = round(usd * USD_TO_INR_RATE, 6)

    return CostInfo(usd=usd, inr=inr, is_free_quota=False)
