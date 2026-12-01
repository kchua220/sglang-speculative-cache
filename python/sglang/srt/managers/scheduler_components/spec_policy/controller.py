from __future__ import annotations

import time
from collections import Counter
from typing import BinaryIO, Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats
from sglang.srt.managers.scheduler_components.spec_policy.actuator import (
    SpecPolicyActuator,
)
from sglang.srt.managers.scheduler_components.spec_policy.ledger import MemoryLedger
from sglang.srt.managers.scheduler_components.spec_policy.policy import (
    build_spec_policy,
    dflash_width_ladder,
)
from sglang.srt.managers.scheduler_components.spec_policy.restore_admission import (
    RESTORE_POLICIES,
    RestoreAdmission,
    RestorePolicyConfig,
)
from sglang.srt.managers.scheduler_components.spec_policy.sensor import (
    SpecPolicySensor,
)
from sglang.srt.managers.scheduler_components.spec_policy.types import (
    Observation,
    SpecPolicyPlan,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_parallel,
    get_spec,
)

# Arbitrary; roughly a 10-step memory at decode cadence.
_EMA_ALPHA = 0.1
# Arbitrary; cudaMemGetInfo is cheap but not free, and free memory moves slowly.
_FREE_MEMORY_SAMPLE_STEPS = 32
# Policies whose plans may pause drafting.
_PAUSING_POLICIES = ("regime", "conditional")


class _TraceRecord(msgspec.Struct, frozen=True):
    observation: Observation
    plan: SpecPolicyPlan


class _TraceHeader(msgspec.Struct, frozen=True):
    ledger: Optional[MemoryLedger]


class _RestoreAdmissionTrace(msgspec.Struct, frozen=True):
    restore_admission: RestoreAdmission
    budget_tokens: int


class SpecPolicyController:
    """Sense -> decide -> act, once per processed batch result.

    Decisions are local to this rank; a multi-rank deployment needs them agreed
    (e.g. rank_consensus) before the actuator runs.
    """

    def __init__(
        self,
        *,
        policy_name: str,
        sps_table_path: Optional[str],
        draft_worker,
        trace_path: Optional[str],
        is_trace_writer: bool,
        ledger: Optional[MemoryLedger] = None,
        grow_kv_pool: Optional[Callable[[int], int]] = None,
        tree_cache=None,
        enable_priority_preemption: bool = False,
    ) -> None:
        if policy_name in _PAUSING_POLICIES and not _supports_spec_pause(draft_worker):
            raise ValueError(
                f"--speculative-policy {policy_name} pauses drafting, which needs DSpark "
                "with compact ragged verify and a verify budget planner."
            )
        self._restore_cache = None
        restore_config = None
        if policy_name in RESTORE_POLICIES:
            restore_config = _restore_policy_config(
                policy_name, draft_worker, tree_cache, enable_priority_preemption
            )
            self._restore_cache = tree_cache
            tree_cache.observe_restore_timing = True
        self._restore_config = restore_config
        verify_widths = (
            _verify_widths(draft_worker)
            if policy_name == "width" or restore_config is not None
            else ()
        )
        self.sensor = SpecPolicySensor(ema_alpha=_EMA_ALPHA)
        self.policy = build_spec_policy(
            name=policy_name,
            sps_table_path=sps_table_path,
            ledger=ledger,
            verify_widths=verify_widths,
            restore_config=restore_config,
        )
        self.actuator = SpecPolicyActuator(
            draft_worker=draft_worker, grow_kv_pool=grow_kv_pool
        )
        self.plan = SpecPolicyPlan()
        self._trace: Optional[BinaryIO] = (
            open(trace_path, "ab") if trace_path and is_trace_writer else None
        )
        self._encoder = msgspec.json.Encoder()
        self.ledger = ledger
        self._steps = 0
        self._free_gpu_bytes: Optional[int] = None
        self.verify_width_step_ct: Counter[int] = Counter()
        self.restore_admission_ct: Counter[str] = Counter()
        self._write(_TraceHeader(ledger=ledger))

    def on_batch_result(
        self,
        *,
        forward_mode: ForwardMode,
        batch_size: int,
        num_correct_drafts: int,
        num_verify_tokens_per_req: Optional[int],
        num_running: int,
        num_queued: int,
        pool_stats: PoolStats,
        reqs: Sequence,
    ) -> None:
        self._steps += 1
        if forward_mode.is_decode() and num_verify_tokens_per_req:
            self.verify_width_step_ct[num_verify_tokens_per_req] += 1
        if self._steps % _FREE_MEMORY_SAMPLE_STEPS == 1:
            self._free_gpu_bytes = _free_gpu_bytes()
        observation = self.sensor.observe(
            free_gpu_bytes=self._free_gpu_bytes,
            forward_mode=forward_mode,
            batch_size=batch_size,
            num_correct_drafts=num_correct_drafts,
            num_verify_tokens_per_req=num_verify_tokens_per_req,
            num_running=num_running,
            num_queued=num_queued,
            pool_stats=pool_stats,
            now=time.monotonic(),
            hicache=(
                self._restore_cache.observe_restore_pressure()
                if self._restore_cache is not None
                else None
            ),
        )
        plan = self.policy.decide(observation=observation, current=self.plan)
        self.actuator.apply(plan=plan, current=self.plan, reqs=reqs)
        self.plan = plan
        self._write_trace(observation=observation, plan=plan)

    def new_restore_admission(self, *, num_running: int) -> Optional[RestoreAdmission]:
        budget = self.plan.restore_budget_tokens
        cache = self._restore_cache
        config = self._restore_config
        if (
            budget is None
            or not num_running
            or config is None
            or cache is None
            or not cache.supports_restore_policy()
        ):
            return None
        return RestoreAdmission(budget, time.perf_counter(), config.max_wait_ms)

    def trace_restore_admission(self, admission: Optional[RestoreAdmission]) -> None:
        if admission is None or not (
            admission.restored_tokens or admission.deferred_requests
        ):
            return
        counts = self.restore_admission_ct
        counts["deferred_request_ct"] += admission.deferred_requests
        counts["regular_token_ct"] += (
            admission.restored_tokens - admission.bypass_tokens
        )
        counts["bypass_token_ct"] += admission.bypass_tokens
        counts["bypass_pass_ct"] += bool(admission.bypass_tokens)
        counts["aged_bypass_pass_ct"] += admission.bypass_wait_ms is not None
        if self._trace is not None:
            self._write(
                _RestoreAdmissionTrace(admission, self.plan.restore_budget_tokens)
            )

    def close(self) -> None:
        if self._trace is not None:
            self._trace.close()
            self._trace = None

    def _write_trace(self, *, observation: Observation, plan: SpecPolicyPlan) -> None:
        self._write(_TraceRecord(observation=observation, plan=plan))

    def _write(self, record: msgspec.Struct) -> None:
        if self._trace is None:
            return
        self._trace.write(self._encoder.encode(record) + b"\n")
        self._trace.flush()


def _supports_spec_pause(draft_worker) -> bool:
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
        DSparkWorkerV2,
    )

    return isinstance(draft_worker, DSparkWorkerV2) and draft_worker.supports_spec_pause


def _restore_policy_config(
    policy_name, draft_worker, tree_cache, enable_priority_preemption
):
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    parallel = get_parallel()
    if (
        not isinstance(draft_worker, DFlashWorkerV2)
        or not draft_worker.supports_verify_width
        or get_device().device != "cuda"
        or torch.version.hip is not None
        or (parallel.tp_size, parallel.pp_size, parallel.dp_size) != (1, 1, 1)
        or parallel.attn_dcp_size != 1
        or get_disagg().disaggregation_mode != "null"
        or enable_priority_preemption
        or not isinstance(tree_cache, UnifiedRadixCache)
        or not tree_cache.supports_restore_policy()
    ):
        raise ValueError(
            f"--speculative-policy {policy_name} requires single-GPU greedy DFlash "
            "with runtime width support and write-through L2 HiCache on the "
            "full-attention UnifiedRadixCache, without priority preemption or PD disaggregation."
        )
    spec = get_spec()
    return RestorePolicyConfig(
        target_ms=spec.speculative_restore_target_ms,
        max_wait_ms=spec.speculative_restore_max_wait_ms,
        headroom_fraction=spec.speculative_restore_headroom_fraction,
    )


def _verify_widths(draft_worker) -> tuple[int, ...]:
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
    from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

    if isinstance(draft_worker, DFlashWorkerV2) and draft_worker.supports_verify_width:
        return dflash_width_ladder(int(draft_worker.block_size))
    if isinstance(draft_worker, EAGLEWorkerV2) and len(draft_worker.verify_widths) > 1:
        return draft_worker.verify_widths
    raise ValueError(
        "--speculative-policy width needs DFlash with the greedy draft head and no "
        "compact draft cache or Mamba verify state, or EAGLE with "
        "--speculative-adaptive and at least two candidate steps."
    )


def _free_gpu_bytes() -> Optional[int]:
    if not torch.cuda.is_available():
        return None
    free_bytes, _ = torch.cuda.mem_get_info()
    return int(free_bytes)
