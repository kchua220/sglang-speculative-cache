# Joint DFlash width and HiCache campaign

The primary comparison crosses DFlash block size 16 with the width policy off/on
and HiCache off/on. Every cell uses one GPU, BF16 weights and KV, the same target
and draft attention backend, page size, and explicit GPU KV capacity. GPU radix
caching is enabled in all cells. HiCache uses a 12 GB CPU budget with direct I/O,
layer-first layout, and write-through. The runner checks the resolved server
settings and effective token capacity before admitting measurements.

## Plan on CPU

From the repository root:

```bash
exp=experiments/joint-dflash-hicache
python3 "$exp/run.py" smoke --output "$exp/runs/smoke-plan"
python3 "$exp/run.py" pilot --output "$exp/runs/pilot-plan"
python3 "$exp/run.py" baseline --baseline-width 8 --output "$exp/runs/b8-plan"
python3 "$exp/run.py" full --output "$exp/runs/full-plan"
```

| Mode | Primary cells | Purpose |
|---|---:|---|
| `smoke` | 4 | c16, 16,384 KV tokens, short cache-pressure probe and width traces |
| `pilot` | 24 | All four variants × c4/c16/c64 × two KV caps, one repetition |
| `baseline` | 12 | Static width 16, 8, or 4, with both cache settings |
| `full` | 72 | The 24-cell matrix at three paired seeds, with variant order rotated |

Dry runs write commands and fixtures using only the standard library. Output
directories must be new. `--offset` and `--limit` select zero-based contiguous
slices. GPU execution requires `--execute`. Full execution additionally requires
an explicit limit of at most 12 cells. Pilot and full repetition 1 share a seed
and should be counted once if the pilot is reused under identical conditions.

The primary fixture is 16 interleaved groups of eight requests with 2,048 exact
prefix IDs, 128 suffix IDs, and 128 fixed output tokens. The smoke fixture uses 32
groups of two, with 768 prefix IDs, 48 suffix IDs, and 96 output tokens. Every cell
starts a fresh server, warms it with an unrelated request, flushes once, and submits
the same ordered fixture for timed population and replay without a flush in
between. Submission happens at a closed-loop client concurrency cap. Request
completion and scheduler order can vary. Exact replay can reuse suffixes and
previously committed output KV. Interpret it as whole-request replay in addition
to within-population shared-prefix reuse.

Use `--warmup-replay` for timed pilot and baseline cells. It runs a complete
untimed population and replay on the same workload before the final flush.
The warm-up results live under each cell's `warmup/` folder and are excluded
from the measured results. Dynamic policy state can carry over from warm-up.

The initial capacity caps are 49,152 and 24,576 tokens. Both are hypotheses until
the smoke and pilot observe effective capacity and pressure. A matched cap controls
logical KV capacity. It can still produce different admission behavior at c64
because width, staging, generation, and request lengths affect live demand.

Optional secondary cells run at the tight cap and c16/c64. Add
`--secondary multiturn generation` for 64 four-turn generated chat sessions or 128
random-ID requests with 256 inputs and 512 outputs. Add `sharegpt` to that list
with `--sharegpt PATH --sharegpt-revision REVISION` for 256 seeded requests with
natural EOS and a 256-token ceiling. The manifest hashes the local dataset.
Multi-turn uses the native chat benchmark with generated assistant history, so
later prompt tokens can diverge across variants. Use the secondary runs as
end-to-end workload checks. They have one timed phase per cell.

## Prepare a RunPod environment after approval

Use one RTX 5090 (32 GB VRAM, SM 12.0) on a Linux x86-64 host. Use a host driver
at least 580.126.20 for native CUDA 13.0 Update 3 support. Budget 64 GB host RAM
and 80 GB persistent disk as starting allocations, with space for the 12 GB
pinned CPU cache, draft sidecar, model snapshots, JIT caches, and logs. Provide at
least 2 GB of shared memory for this setup. Keep model and result storage on a
persistent volume. [NVIDIA CUDA 13.0 Update 3 release notes](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-toolkit-release-notes/index.html#cuda-driver)

On a Linux x86-64 Docker/BuildKit host, build the checkout's `framework_final`
stage with local source. It includes Ubuntu 24.04, Python 3.12, CUDA 13.0.3,
PyTorch 2.14.1 (cu130), FlashInfer 0.7.1, and the repository's kernel/Rust build
paths. Use the published image digest for repeat runs. The image build consumes
dependencies and can be performed outside the GPU rental window.

```bash
bash "$exp/setup_runpod.sh" build REGISTRY/IMAGE:TAG
docker push REGISTRY/IMAGE:TAG
```

Configure the pod with the resulting image digest. Make the same experiment
checkout, including its Git metadata, available in the pod and start from that
checkout's root. Use the image's `/opt/sglang/bin` Python. Record the actual image
digest and set persistent cache locations before staging weights. Use the model
commit SHAs below throughout the campaign. These are the revisions returned by
the Hugging Face metadata API during preparation.

```bash
export PATH=/opt/sglang/bin:$PATH
export HF_HOME=/workspace/joint-dflash-cache/huggingface
export XDG_CACHE_HOME=/workspace/joint-dflash-cache/xdg
export JOINT_EXPERIMENT_IMAGE_DIGEST=sha256:IMAGE_DIGEST
TARGET_SHA=b968826d9c46dd6066d109eabc6255188de91218
DRAFT_SHA=9b41424b7109f9c5413454f481b09a82b85333f4
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME"
exp=experiments/joint-dflash-hicache
bash "$exp/setup_runpod.sh" check
bash "$exp/setup_runpod.sh" models "$TARGET_SHA" "$DRAFT_SHA"
```

The model staging command is explicit. The experiment runner resolves snapshots
from the local cache using the supplied commit SHAs and runs with Hub offline mode.

## First GPU smoke test

```bash
python "$exp/run.py" smoke --execute \
  --target-revision "$TARGET_SHA" --draft-revision "$DRAFT_SHA" \
  --output /workspace/joint-dflash-results/smoke-01
```

Require all four variants to reach readiness, report the matched 16,384-token
cap, and complete 64 requests in each phase. Review `smoke-diagnostics.json` in
the dynamic + HiCache cell for multiple observed decode widths and positive CPU
restores or host hits. Review `server.log` for the resolved radix backend, graph
capture, and target/draft host pools. If widths stay fixed or host restores are
absent, treat the joint smoke as inconclusive. Check the traces and occupancy
before adjusting the diagnostic workload. If FlashInfer/page 1 fails, rerun all
four smoke variants with `--backend fa4 --page-size 64` and a fresh output path.

After the smoke gate, run `pilot --execute --limit 4` with the same revision
arguments to time a matched block. Select additional blocks using `--offset`.
Use measured wall time, including server startup and shutdown, to estimate the
campaign cost before authorizing the rest.

## Outputs

Each run has a manifest with the commands, seeds, model and dataset identities,
Git state, runner and fixture hashes, platform, package inventory, and GPU
provenance. Cells contain server and client logs, resolved server configuration,
native benchmark JSONL, compact phase summaries, raw Prometheus boundary
snapshots, periodic KV/GPU samples, and total cell wall time. Native
`accept_length` comes from the server state at the end of the phase. Periodic
`spec_accept_length` samples provide a time series. CPU restore counter deltas
and per-request host reuse count different events and should be reported
separately. An absent metric is left missing or null.

Use `--trace-width` for a diagnostic slice. The trace writer flushes each step,
so exclude traced runs from primary timed comparisons. Use one common backend,
page size, and matched effective capacity across each comparison.

## Phase 5A policy

Use the server flag `--speculative-policy joint` to coordinate DFlash width with
HiCache restore admission. Use `--speculative-policy restore-budget` for the
ablation. It uses the same restore budget calculation and retains the original
goodput-based width search, including its accumulated state. The existing
`width` and `none` modes remain the independent dynamic and static controls.
The campaign runner above still generates the Phase 4 control commands.

The two new modes require single-GPU CUDA, greedy DFlash with runtime width
support, and full-attention UnifiedRadixCache with local L2 write-through
HiCache. The initial scope excludes storage backends, external linkers, hybrid
state or SWA pools, disaggregation, and priority preemption. The controller
checks these requirements at scheduler initialization.

### Observations and decision

The scheduler samples GPU KV free, evictable, and used slots, running and
waiting requests, host used and total slots, and pending logical FULL tokens
across the load queue and unacknowledged transfers. Completed H2D ACKs provide
an EWMA of GPU-stream milliseconds per logical FULL token, with weight 0.1 on
each new sample. The timed span includes accompanying draft-sidecar I/O and
excludes waits before the GPU-stream timing events. It is a cost estimate for
the current transfer path, not an estimate of marginal end-to-end latency.

Let `C` be GPU KV capacity, `H = free + evictable`, `N` the running request
count, `W` the configured DFlash block size, `P` pending restore tokens,
`f` the headroom fraction, and `c` the measured milliseconds per logical
FULL token. The controller computes:

- Decode headroom `R = max(2 × W × N, ceil(f × C))`. This uses a conservative
  full-block estimate even when the worker verifies fewer positions.
- Transfer allowance `T = floor(min(2048, target_ms / c))`. With timing
  unavailable, use the cold-start allowance of 2,048 tokens.
- New restore budget `B = max(0, min(H - R, T - P))` per prefill scheduling
  pass. Pending restores already hold GPU slots, so they are subtracted only
  from the transfer allowance.

The budget is unrestricted in the absence of host residents, running decode,
or queued requests. With all three present, enforce the cap if reclaimable
headroom is at most `2R`, free slots are below `R` with host occupancy at least
half, the pending load reaches `T`, or observed transfer time reduces `T`
below the cold-start allowance. These thresholds are heuristics.

The joint mode normally uses the existing goodput search. When a restore cap
is active and a restore has been pending or completed in the last 16 policy
steps, it can switch to a fresh search on widths at most half the block.
It enters that mode only if the observed acceptance length is below half of
the executed width and the widest allowed narrow rung would verify at least
64 positions across the running batch. It leaves that mode when the cap lifts,
restore activity expires, or the running batch falls below that floor. Each
transition restarts the goodput window and keeps capped and uncapped samples
separate. Narrow widths can have different graph replay behavior, which must
be controlled and checked in runtime validation.

### Admission and progress

The prefill adder checks the budget before pinning or allocating a host
restore. An over-budget request remains queued and the scheduler considers
later candidates. Device-only hits and prefixes too short for the cache's
existing restore threshold follow the existing path. Charge only the logical
FULL tokens actually restored. One successful over-budget restore is allowed
per pass for a request over the age limit or with no queue timestamp. With
no running decode, the new gate is bypassed. A bypass still runs the original
allocator and prefix admission checks. A failed load can recompute using the
existing fallback, and a budget bypass cannot make a physically infeasible
request fit.

| Server option | Default |
|---|---:|
| `--speculative-restore-target-ms` | 25 |
| `--speculative-restore-max-wait-ms` | 250 |
| `--speculative-restore-headroom-fraction` | 0.10 |
| `--speculative-policy-trace-path` | unset |

The optional diagnostic trace records the HiCache observation, selected width,
and budget. The two time options must be positive and finite. The headroom
fraction accepts values from zero inclusive to one exclusive.

### Source changes and follow-up validation

The server fields are in `arg_groups/fields/spec.py`. The existing
`managers/scheduler_components/spec_policy/` controller, sensor, types, and
policy select the plan, and `restore_admission.py` owns the per-pass budget and
bypass. `managers/scheduler.py` wires the plan to `managers/schedule_policy.py`.
`mem_cache/unified_radix_cache.py` provides the cache and ACK observations.

DFlash's full-block double reservation and the scheduler's decode capacity
check are unchanged. A future width-aware reservation must carry the same
batch width through admission, allocation, and the worker. It must cover any
wider overlap step still in flight and any delayed committed-length update.
Before widening, it must verify physical page-aligned headroom and preserve
committed mappings and graph-safe buffer bounds. Validate narrow-to-wide
transitions near capacity, delayed ACKs, retraction, and cache-restore output
equivalence before enabling it.

CPU tests cover the decisions and the prefill gate. GPU validation still needs
to check live snapshot values, restore charging, progress under sustained
pressure, and width transitions and output equivalence at matched KV capacity.

## Phase 5B targeted validation

`policy-smoke` runs the c16 smoke fixture at the 16,384-token cap under
`width`, `restore-budget`, `joint`, and static b16, all with HiCache.
`policy-stress` uses the existing 128-request shared-prefix fixture at c64
and 24,576 KV tokens with `width`, `restore-budget`, and `joint`.
The modes preserve the server cap check, collect policy and admission traces,
and save actual token IDs for serial and concurrent greedy comparisons.
Stress also checks serial host replay before the cache flush. These diagnostic
runs enable synchronous trace output and are intended for correctness and
behavior validation.

```bash
python "$exp/run.py" policy-smoke --execute \
  --target-revision "$TARGET_SHA" --draft-revision "$DRAFT_SHA" \
  --output /workspace/joint-dflash-results/policy-smoke
python "$exp/validate_policy.py" /workspace/joint-dflash-results/policy-smoke
```

If exact token comparisons differ, `score_greedy.py RUN_DIRECTORY` starts a
serial target-only BF16 reference to score the first divergent token in each
sequence from its common prefix. The score records each candidate's gap from
the reference top token. Equal or small gaps can occur when batch and graph
shapes change. The scores cover the first divergence, and exact sequence
agreement and reference score findings should be reported separately.

## Phase 5C preflight

Repeat the c64 Phase 5B fixture with the unchanged dynamic + HiCache control
and the joint policy. Check the original divergent request and score any new
first divergences against the same serial BF16 reference.

```bash
out=/workspace/joint-dflash-results/phase5c-preflight
python "$exp/run.py" policy-stress --execute --variants dynamic-hicache joint-hicache \
  --target-revision "$TARGET_SHA" --draft-revision "$DRAFT_SHA" \
  --output "$out/outlier-repeat"
python "$exp/validate_policy.py" "$out/outlier-repeat"
python "$exp/score_greedy.py" "$out/outlier-repeat"
```

The short-restore fixture uses 128 groups of two with a 48-token prefix, a
16-token suffix, and 64 output tokens at c64 and a 4,096-token KV cap. This
allows a restore to fit the default budget under pressure. The audit requires
positive ordinary admissions and checks their charges separately from bypasses.

```bash
python "$exp/run.py" policy-short-restore --execute \
  --variants restore-budget-hicache joint-hicache \
  --target-revision "$TARGET_SHA" --draft-revision "$DRAFT_SHA" \
  --output "$out/ordinary-restore"
python "$exp/validate_policy.py" "$out/ordinary-restore"
```

Both probes use synchronous traces and are excluded from comparative timings.

## Phase 5C comparative campaign

`comparative` runs all six configurations with FlashInfer, page size 1, BF16,
and the Phase 4 limits of 24,576 and 45,056 effective GPU KV tokens. Use the same
model revisions. The policy defaults are fixed throughout.

| Workload | Matched points | Requests and length |
|---|---|---|
| Shared prefix | c4/c16/c64 × both capacities | Phase 4 population and replay, 128 requests × 128 output tokens each |
| Multi-turn | c64 tight and c16 roomy | 64 fixed histories × four turns, 128 output tokens per turn |
| Generation-heavy | c64 tight and c16 roomy | 128 independent requests, 256 input and 512 output tokens |

Repeat the six shared-prefix conditions at c64 tight with the same seed to
estimate run-to-run variability at that point. Variant order rotates between
adjacent planned points.
The secondary workloads pair capacity and concurrency, so they do not
estimate their independent effects. Multi-turn histories are synthetic and
frozen across variants, including the previous assistant turns. All requests
use greedy generation, fixed output length, and EOS suppression.

```bash
python "$exp/run.py" comparative --execute --roomy-cap 45056 --limit 4 \
  --target-revision "$TARGET_SHA" --draft-revision "$DRAFT_SHA" \
  --reuse-phase4 /workspace/joint-dflash-phase3/phase4 \
  --output /workspace/joint-dflash-phase3/phase5c/000-003
```

The plan has 66 cells. With 12 verified Phase 4 static cells reused, the
runner schedules 54 new cells. Offsets apply to the new cells. A fresh server
runs all workload phases before the timed phases and flushes the cache between
the two passes. Timed phases keep the cache across requests and turns. Policy
state carries over from warm-up. The runner checks request counts, output
lengths, and effective KV capacity. Width and restore admission counters are
read at phase boundaries. Synchronous policy traces stay disabled.

If the matched HiCache control shows cross-phase drift, run the six shared
static HiCache cells again. Generate the 66-cell plan without `--reuse-phase4`
to identify their offsets. The summary uses fresh measurements where a reused
cell has been rerun.

```bash
python "$exp/summarize_comparative.py" /workspace/joint-dflash-phase3/phase5c \
  --phase4 /workspace/joint-dflash-phase3/phase4 --check-compile
```

The summary exports phase performance, GPU and KV samples, GPU-stream load-back
timing, width counts, restore admissions and bypasses, and output text agreement
against dynamic + HiCache. It also gives median TTFT on the identical-text
subset of each pair. These comparisons hold token counts fixed while reporting
remaining content differences. Per-phase GPU utilization uses 1 Hz samples
within the approximate client timing window.
