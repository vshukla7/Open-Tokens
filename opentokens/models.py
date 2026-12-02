from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

UserTier = Literal["free", "creator", "studio"]
AcceptedUserTier = Literal["free", "creator", "studio", "pro", "enterprise"]
TaskType = Literal["fast", "reasoning", "long-context", "json-generation"]
DetectedComplexity = Literal["fast", "reasoning", "long-context"]
ProviderId = Literal["vertex", "groq", "nvidia", "cloudflare", "openrouter"]


class ModelSpec(BaseModel):
    id: str
    role: DetectedComplexity
    context_window_tokens: int
    max_output_tokens: int
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    rpm_limit: Optional[int] = None
    rpd_limit: Optional[int] = None
    tpm_limit: Optional[int] = None


class ProviderConfig(BaseModel):
    id: ProviderId
    display_name: str
    sdk: Literal["vertex-genai", "openai-compatible"]
    is_free_quota: bool
    supports_multimodal: bool
    default_rpm_limit: int
    default_rpd_limit: int
    default_tpm_limit: int
    models: dict[str, ModelSpec]


class PromptAnalysisResult(BaseModel):
    detected_complexity: DetectedComplexity
    requires_json: bool
    is_multimodal: bool
    estimated_tokens: int
    char_length: int
    matched_signals: list[str] = Field(default_factory=list)


class CostInfo(BaseModel):
    usd: float
    inr: float
    is_free_quota: bool


class RoutingDecision(BaseModel):
    user_tier: UserTier
    detected_complexity: DetectedComplexity
    provider_used: ProviderId
    model_used: str
    fallback_attempts: int
    reason: str


class ProviderHealth(BaseModel):
    provider: ProviderId
    display_name: str
    available: bool
    in_cooldown: bool
    cooldown_remaining_ms: int
    rpm_used: int
    rpm_limit: int
    rpd_used: int
    rpd_limit: int
    tpm_used: int
    tpm_limit: int
    utilization_pct: float
    consecutive_failures: int
    total_requests: int
    total_errors: int
    avg_latency_ms: float
    last_error: Optional[str] = None


# --- OpenAI-compatible Chat Completion Schemas ---

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    stream: bool = False
    response_format: Optional[dict[str, Any]] = None
    # Optional Open-Tokens routing extensions
    user_tier: AcceptedUserTier = "free"
    task_type: Optional[TaskType] = None


class ChatCompletionChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionChoiceMessage
    finish_reason: str = "stop"


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenTokensMetadata(BaseModel):
    model_used: str
    provider_used: ProviderId
    cost: CostInfo
    latency_ms: float
    routing_decision: RoutingDecision


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage
    opentokens: OpenTokensMetadata
