from __future__ import annotations

import math
from dataclasses import dataclass


RESTORE_POLICIES = ("joint", "restore-budget")


@dataclass(frozen=True)
class RestorePolicyConfig:
    target_ms: float = 25.0
    max_wait_ms: float = 250.0
    headroom_fraction: float = 0.1

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_ms) or self.target_ms <= 0:
            raise ValueError(
                "--speculative-restore-target-ms must be positive and finite"
            )
        if not math.isfinite(self.max_wait_ms) or self.max_wait_ms <= 0:
            raise ValueError(
                "--speculative-restore-max-wait-ms must be positive and finite"
            )
        if not 0 <= self.headroom_fraction < 1:
            raise ValueError(
                "--speculative-restore-headroom-fraction must be in [0, 1)"
            )


@dataclass
class RestoreAdmission:
    """Soft token budget for one prefill pass. The allocator still gates every load."""

    remaining_tokens: int
    now: float
    max_wait_ms: float
    bypass_used: bool = False
    deferred_requests: int = 0
    restored_tokens: int = 0
    bypass_tokens: int = 0
    bypass_wait_ms: float | None = None

    def allows(self, num_tokens: int, queue_entry_time: float) -> bool:
        if num_tokens <= self.remaining_tokens:
            return True
        # Requests without an age must retain the existing admission path.
        allowed = not self.bypass_used and (
            queue_entry_time <= 0
            or (self.now - queue_entry_time) * 1000 >= self.max_wait_ms
        )
        self.deferred_requests += not allowed
        return allowed

    def record_restore(self, num_tokens: int, *, queue_entry_time: float = 0) -> None:
        self.restored_tokens += num_tokens
        if num_tokens > self.remaining_tokens:
            self.bypass_used = True
            self.bypass_tokens = num_tokens
            if queue_entry_time > 0:
                self.bypass_wait_ms = (self.now - queue_entry_time) * 1000
        self.remaining_tokens = max(0, self.remaining_tokens - num_tokens)
