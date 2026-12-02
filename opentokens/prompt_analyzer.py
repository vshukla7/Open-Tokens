from __future__ import annotations

import math
import re
from opentokens.models import (
    ChatCompletionRequest,
    DetectedComplexity,
    PromptAnalysisResult,
)
from opentokens.providers_config import (
    LONG_CONTEXT_TOKEN_THRESHOLD,
    SHORT_PROMPT_CHAR_LIMIT,
)

REASONING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("code-fences", re.compile(r"```[\s\S]*```")),
    ("code-logic", re.compile(r"\b(typescript|javascript|jsx|tsx|python|rust|go|java|c\+\+|sql|refactor|algorithm|architecture|debug|async|await|interface|function|class)\b", re.I)),
    ("deep-reasoning", re.compile(r"\b(analyze|compare|contrast|evaluate|explain why|step[- ]by[- ]step|trade[- ]?off|design pattern|multi[- ]step|optimize|prove|derive)\b", re.I)),
    ("math-logic", re.compile(r"\b(equation|calculus|complexity|big[- ]?o|recursion|dynamic programming|probability|theorem|matrix)\b", re.I)),
    ("multi-part-query", re.compile(r"(?:\n\s*(?:\d+\.|[-*])\s+.+){2,}", re.M)),
]

JSON_PATTERN = re.compile(r"\b(json|schema|structured output|strict json|valid json|return an object)\b", re.I)


def estimate_token_count(text: str) -> int:
    if not text or not text.strip():
        return 0
    trimmed = text.strip()
    char_estimate = math.ceil(len(trimmed) / 4)
    word_estimate = math.ceil(len(trimmed.split()) * 1.35)
    return max(char_estimate, word_estimate)


def _extract_text(content: object) -> tuple[str, bool]:
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        parts: list[str] = []
        has_media = False
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    has_media = True
        return "\n".join(parts), has_media
    return str(content), False


def analyze_prompt(request: ChatCompletionRequest) -> PromptAnalysisResult:
    texts: list[str] = []
    is_multimodal = False
    for msg in request.messages:
        txt, media = _extract_text(msg.content)
        if txt:
            texts.append(txt)
        if media:
            is_multimodal = True

    combined = "\n".join(texts)
    char_length = len(combined)
    estimated_tokens = estimate_token_count(combined)
    requires_json = bool(
        request.response_format is not None
        or request.task_type == "json-generation"
        or JSON_PATTERN.search(combined)
    )

    matched_signals: list[str] = []
    for label, pattern in REASONING_PATTERNS:
        if pattern.search(combined):
            matched_signals.append(label)

    detected_complexity: DetectedComplexity
    if is_multimodal or estimated_tokens > LONG_CONTEXT_TOKEN_THRESHOLD or request.task_type == "long-context":
        detected_complexity = "long-context"
        if is_multimodal:
            matched_signals.append("multimodal")
        if estimated_tokens > LONG_CONTEXT_TOKEN_THRESHOLD:
            matched_signals.append("gt-32k-tokens")
    elif request.task_type == "reasoning" or request.model == "reasoning":
        detected_complexity = "reasoning"
        matched_signals.append("explicit-reasoning")
    elif request.task_type == "fast" or request.model == "fast":
        detected_complexity = "fast"
        matched_signals.append("explicit-fast")
    elif matched_signals or char_length >= SHORT_PROMPT_CHAR_LIMIT:
        detected_complexity = "reasoning"
        if char_length >= SHORT_PROMPT_CHAR_LIMIT:
            matched_signals.append("length>=1500-chars")
    else:
        detected_complexity = "fast"

    return PromptAnalysisResult(
        detected_complexity=detected_complexity,
        requires_json=requires_json,
        is_multimodal=is_multimodal,
        estimated_tokens=estimated_tokens,
        char_length=char_length,
        matched_signals=matched_signals,
    )
