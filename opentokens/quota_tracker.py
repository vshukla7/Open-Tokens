from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from opentokens.models import ProviderHealth, ProviderId
from opentokens.providers_config import (
    PROVIDER_CONFIGS,
    QUOTA_CAPACITY_SKIP_THRESHOLD,
)


@dataclass
class _ProviderState:
    minute_requests: deque[float] = field(default_factory=deque)
    day_requests: deque[float] = field(default_factory=deque)
    minute_tokens: deque[tuple[float, int]] = field(default_factory=deque)
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    total_requests: int = 0
    total_errors: int = 0
    total_latency_ms: float = 0.0
    last_error: str | None = None


class QuotaTracker:
    def __init__(self, cooldown_seconds: float = 60.0) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._states: dict[ProviderId, _ProviderState] = {
            pid: _ProviderState() for pid in PROVIDER_CONFIGS
        }

    def _prune(self, state: _ProviderState, now: float) -> None:
        minute_cutoff = now - 60.0
        day_cutoff = now - 86_400.0
        while state.minute_requests and state.minute_requests[0] < minute_cutoff:
            state.minute_requests.popleft()
        while state.day_requests and state.day_requests[0] < day_cutoff:
            state.day_requests.popleft()
        while state.minute_tokens and state.minute_tokens[0][0] < minute_cutoff:
            state.minute_tokens.popleft()

    def is_available(self, provider: ProviderId, estimated_tokens: int = 0) -> bool:
        now = time.time()
        state = self._states[provider]
        if state.cooldown_until > now:
            return False
        self._prune(state, now)
        cfg = PROVIDER_CONFIGS[provider]
        rpm_used = len(state.minute_requests)
        rpd_used = len(state.day_requests)
        tpm_used = sum(t for _, t in state.minute_tokens)

        if rpm_used >= cfg.default_rpm_limit * QUOTA_CAPACITY_SKIP_THRESHOLD:
            return False
        if rpd_used >= cfg.default_rpd_limit * QUOTA_CAPACITY_SKIP_THRESHOLD:
            return False
        if tpm_used + estimated_tokens >= cfg.default_tpm_limit * QUOTA_CAPACITY_SKIP_THRESHOLD:
            return False
        return True

    def record_success(self, provider: ProviderId, tokens: int, latency_ms: float) -> None:
        now = time.time()
        state = self._states[provider]
        self._prune(state, now)
        state.minute_requests.append(now)
        state.day_requests.append(now)
        state.minute_tokens.append((now, max(0, tokens)))
        state.consecutive_failures = 0
        state.cooldown_until = 0.0
        state.total_requests += 1
        state.total_latency_ms += latency_ms

    def record_failure(self, provider: ProviderId, error: str, is_rate_limit: bool = False) -> None:
        now = time.time()
        state = self._states[provider]
        state.consecutive_failures += 1
        state.total_requests += 1
        state.total_errors += 1
        state.last_error = error
        if is_rate_limit or state.consecutive_failures >= 3:
            state.cooldown_until = now + self._cooldown_seconds

    def get_health(self, configured_map: dict[ProviderId, bool] | None = None) -> list[ProviderHealth]:
        now = time.time()
        results: list[ProviderHealth] = []
        for pid, cfg in PROVIDER_CONFIGS.items():
            state = self._states[pid]
            self._prune(state, now)
            rpm_used = len(state.minute_requests)
            rpd_used = len(state.day_requests)
            tpm_used = sum(t for _, t in state.minute_tokens)
            in_cooldown = state.cooldown_until > now
            cooldown_ms = int(max(0.0, (state.cooldown_until - now) * 1000))
            is_cfg = True if configured_map is None else configured_map.get(pid, False)
            avg_lat = (
                round(state.total_latency_ms / max(1, state.total_requests - state.total_errors), 2)
                if state.total_requests > state.total_errors
                else 0.0
            )
            util_pct = round(
                max(
                    rpm_used / max(1, cfg.default_rpm_limit),
                    rpd_used / max(1, cfg.default_rpd_limit),
                ) * 100.0,
                2,
            )
            results.append(
                ProviderHealth(
                    provider=pid,
                    display_name=cfg.display_name,
                    available=is_cfg and self.is_available(pid),
                    in_cooldown=in_cooldown,
                    cooldown_remaining_ms=cooldown_ms,
                    rpm_used=rpm_used,
                    rpm_limit=cfg.default_rpm_limit,
                    rpd_used=rpd_used,
                    rpd_limit=cfg.default_rpd_limit,
                    tpm_used=tpm_used,
                    tpm_limit=cfg.default_tpm_limit,
                    utilization_pct=util_pct,
                    consecutive_failures=state.consecutive_failures,
                    total_requests=state.total_requests,
                    total_errors=state.total_errors,
                    avg_latency_ms=avg_lat,
                    last_error=state.last_error,
                )
            )
        return results
