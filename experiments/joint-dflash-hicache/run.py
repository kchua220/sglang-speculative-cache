#!/usr/bin/env python3
"""Plan or execute matched DFlash and HiCache benchmark cells."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE4_COMMIT = "1ab63486f4396984822cb24d34323d34c8dd72a5"
TARGET = "Qwen/Qwen3-8B"
DRAFT = "z-lab/Qwen3-8B-DFlash-b16"
VARIANTS = ("static", "dynamic", "static-hicache", "dynamic-hicache")
POLICY_VARIANTS = ("dynamic-hicache", "restore-budget-hicache", "joint-hicache")
POLICY_MODES = ("policy-smoke", "policy-stress", "policy-short-restore")
COMPARATIVE_VARIANTS = (*VARIANTS, *POLICY_VARIANTS[1:])
CAPACITY_METRIC = "sglang:max_total_num_tokens"
RESTORE_METRIC = "sglang:load_back_tokens_total"
METRIC_NAMES = {
    CAPACITY_METRIC,
    RESTORE_METRIC,
    "sglang:full_token_usage",
    "sglang:kv_available_tokens",
    "sglang:kv_evictable_tokens",
    "sglang:kv_used_tokens",
    "sglang:spec_accept_length",
    "sglang:spec_accept_rate",
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:hicache_backup_tokens_total",
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
    "sglang:num_retracted_requests_total",
    "sglang:load_back_bytes_total",
    "sglang:load_back_duration_seconds_sum",
    "sglang:load_back_duration_seconds_count",
    "sglang:spec_verify_calls_total",
}
GPU_FIELDS = "index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu,utilization.memory"


@dataclass(frozen=True)
class Cell:
    workload: str
    concurrency: int
    cap: int
    repetition: int
    variant: str
    width: int
    fixture_seed: Optional[int] = None

    @property
    def seed(self):
        return (
            self.fixture_seed
            if self.fixture_seed is not None
            else 42 + self.repetition - 1
        )

    @property
    def name(self):
        return (
            f"{self.workload}-c{self.concurrency}-kv{self.cap}-"
            f"r{self.repetition}-{self.variant}-b{self.width}"
        )

    @property
    def policy(self):
        return {
            "joint-hicache": "joint",
            "restore-budget-hicache": "restore-budget",
            "dynamic-hicache": "width",
            "dynamic": "width",
        }.get(self.variant, "none")


def plan(args):
    if args.mode == "comparative":
        points = [
            ("shared", c, cap, 1)
            for c, cap in itertools.product(
                (64, 16, 4), (args.tight_cap, args.roomy_cap)
            )
        ]
        points += [
            (workload, c, cap, 1)
            for workload in ("multiturn", "generation")
            for c, cap in ((64, args.tight_cap), (16, args.roomy_cap))
        ]
        points.append(("shared", 64, args.tight_cap, 2))
        cells = []
        for index, (workload, concurrency, cap, repetition) in enumerate(points):
            rotation = (3 * index) % len(COMPARATIVE_VARIANTS)
            order = COMPARATIVE_VARIANTS[rotation:] + COMPARATIVE_VARIANTS[:rotation]
            cells.extend(
                Cell(
                    workload, concurrency, cap, repetition, variant, 16, fixture_seed=42
                )
                for variant in order
            )
        return cells
    if args.mode in POLICY_MODES:
        smoke = args.mode == "policy-smoke"
        variants = (*POLICY_VARIANTS, "static-hicache") if smoke else POLICY_VARIANTS
        short = args.mode == "policy-short-restore"
        cap = (
            args.smoke_cap
            if smoke
            else args.short_restore_cap
            if short
            else args.tight_cap
        )
        return [
            Cell("shared", 16 if smoke else 64, cap, 1, variant, 16)
            for variant in (args.variants or variants)
        ]
    if args.mode == "smoke":
        configurations = [("shared", 16, args.smoke_cap, 1)]
    else:
        repeats = range(1, 4) if args.mode == "full" else (1,)
        configurations = list(
            itertools.product(
                ("shared",), (4, 16, 64), (args.roomy_cap, args.tight_cap), repeats
            )
        )
        configurations += [
            (workload, concurrency, args.tight_cap, repetition)
            for workload, concurrency, repetition in itertools.product(
                args.secondary, (16, 64), repeats
            )
        ]
    variants = VARIANTS if args.mode != "baseline" else ("static", "static-hicache")
    cells = []
    for workload, concurrency, cap, repetition in sorted(
        configurations, key=lambda x: x[3]
    ):
        rotation = (repetition - 1) % len(variants)
        cells.extend(
            Cell(workload, concurrency, cap, repetition, variant, args.baseline_width)
            for variant in variants[rotation:] + variants[:rotation]
        )
    return cells


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        sha = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
        return sha.hexdigest()


def shared_fixture(path, seed, smoke, short_restore=False):
    groups, requests, prefix_len, suffix_len, output_len = (
        (32, 2, 768, 48, 96) if smoke else (16, 8, 2048, 128, 128)
    )
    if short_restore:
        groups, requests, prefix_len, suffix_len, output_len = 128, 2, 48, 16, 64
    rng = random.Random(seed)
    # Use low, ordinary Qwen token IDs. The client checks the pinned vocabulary.
    prefixes = [rng.sample(range(256, 8192), prefix_len) for _ in range(groups)]
    with path.open("w", encoding="utf-8") as handle:
        for _ in range(requests):
            for group, prefix in enumerate(prefixes):
                suffix = rng.sample(range(8192, 16384), suffix_len)
                row = {
                    "group": group,
                    "input_ids": prefix + suffix,
                    "output_len": output_len,
                }
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return groups * requests


def write_token_fixture(path, inputs, output_len):
    with path.open("w", encoding="utf-8") as handle:
        for ids in inputs:
            handle.write(
                json.dumps(
                    {"input_ids": ids, "output_len": output_len}, separators=(",", ":")
                )
                + "\n"
            )


def comparative_fixtures(output, workload, seed):
    rng = random.Random(seed)
    if workload == "generation":
        path = output / f"generation-seed{seed}.jsonl"
        write_token_fixture(
            path, (rng.sample(range(256, 8192), 256) for _ in range(128)), 512
        )
        return [("measure", path, 128, 512)]

    histories = [rng.sample(range(256, 8192), 640) for _ in range(64)]
    phases = []
    for turn in range(1, 5):
        name = f"turn-{turn}"
        path = output / f"multiturn-{name}-seed{seed}.jsonl"
        write_token_fixture(path, histories, 128)
        phases.append((name, path, 64, 128))
        for history in histories:
            history.extend(rng.sample(range(8192, 16384), 256))
    return phases


def server_command(args, cell, directory, target, draft):
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        target,
        "--speculative-draft-model-path",
        draft,
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-dflash-block-size",
        str(cell.width),
        "--speculative-policy",
        cell.policy,
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--speculative-draft-kv-cache-dtype",
        "bfloat16",
        "--attention-backend",
        args.backend,
        "--speculative-draft-attention-backend",
        args.backend,
        "--page-size",
        str(args.page_size),
        "--tp-size",
        "1",
        "--max-running-requests",
        "64",
        "--cuda-graph-max-bs-decode",
        "64",
        "--max-total-tokens",
        str(cell.cap),
        "--random-seed",
        str(cell.seed),
        "--enable-metrics",
        "--enable-cache-report",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    if cell.variant.endswith("-hicache"):
        command += [
            "--enable-hierarchical-cache",
            "--hicache-size",
            "12",
            "--hicache-write-policy",
            "write_through",
            "--hicache-io-backend",
            "direct",
            "--hicache-mem-layout",
            "layer_first",
        ]
    if cell.policy != "none" and (
        args.mode in (*POLICY_MODES, "smoke") or args.trace_width
    ):
        command += ["--speculative-policy-trace-path", str(directory / "width.jsonl")]
    return command


def benchmark_command(args, cell, directory, phase, fixture, count, target):
    client = (
        [str(HERE / "fixture_client.py")]
        if fixture
        else ["-m", "sglang.benchmark.serving"]
    )
    command = [
        sys.executable,
        *client,
        "--backend",
        "sglang-oai-chat" if cell.workload == "multiturn" and not fixture else "sglang",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model",
        target,
        "--tokenizer",
        target,
        "--max-concurrency",
        str(cell.concurrency),
        "--request-rate",
        "inf",
        "--seed",
        str(cell.seed),
        "--warmup-requests",
        "0",
        "--cache-report",
        "--output-details",
        "--disable-tqdm",
        "--output-file",
        str(directory / f"{phase}.jsonl"),
    ]
    if fixture:
        command += [
            "--dataset-name",
            "custom",
            "--dataset-path",
            str(fixture),
            "--num-prompts",
            str(count),
        ]
    elif cell.workload == "multiturn":
        command += [
            "--dataset-name",
            "generated-shared-prefix",
            "--gsp-num-groups",
            "64",
            "--gsp-prompts-per-group",
            "1",
            "--gsp-num-turns",
            "4",
            "--gsp-system-prompt-len",
            "512",
            "--gsp-question-len",
            "128",
            "--gsp-output-len",
            "128",
        ]
    elif cell.workload == "sharegpt":
        command += [
            "--dataset-name",
            "sharegpt",
            "--dataset-path",
            str(args.sharegpt),
            "--num-prompts",
            "256",
            "--sharegpt-output-len",
            "256",
            "--sharegpt-context-len",
            "4096",
            "--disable-ignore-eos",
        ]
    else:
        command += [
            "--dataset-name",
            "random-ids",
            "--num-prompts",
            "128",
            "--random-input-len",
            "256",
            "--random-output-len",
            "512",
            "--random-range-ratio",
            "1",
        ]
    return command


def http(port, endpoint, *, data=None, timeout=10):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/{endpoint}",
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def wait_ready(port, process, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Server exited with code {process.returncode}; see server.log"
            )
        try:
            http(port, "health")
            return
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    raise TimeoutError("Server readiness timed out; see server.log")


def run_capture(command):
    completed = subprocess.run(command, capture_output=True, text=True, timeout=15)
    if completed.returncode:
        raise RuntimeError(f"{command[0]} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def gpu_sample():
    output = run_capture(
        ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"]
    )
    return [
        dict(zip(GPU_FIELDS.split(","), map(str.strip, line.split(",")), strict=True))
        for line in output.splitlines()
    ]


def metric_values(raw):
    values = {}
    for line in raw.splitlines():
        name = re.split(r"[{\s]", line, maxsplit=1)[0]
        if name in METRIC_NAMES:
            sample = (
                line.rsplit("}", 1)[-1].split() if "{" in line else line.split()[1:]
            )
            values.setdefault(name, []).append(float(sample[0]))
    return values


def poll_metrics(port, path, stop):
    with path.open("w", encoding="utf-8") as handle:
        while not stop.is_set():
            sample = {"time_unix": time.time()}
            try:
                sample["metrics"] = metric_values(http(port, "metrics"))
                sample["gpu"] = gpu_sample()
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                sample["error"] = str(exc)
            handle.write(json.dumps(sample) + "\n")
            handle.flush()
            stop.wait(1)


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    # The parent may exit before its GPU workers.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def execute_cell(args, cell, directory, launch, phases, env, fixture=None):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    with (directory / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            launch,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=env,
            start_new_session=True,
        )
        try:
            wait_ready(args.port, server, args.ready_timeout)
            info = json.loads(http(args.port, "server_info"))
            write_json(directory / "server-info.json", info)
            expected_settings = {
                "page_size": args.page_size,
                "attention_backend": args.backend,
                "speculative_draft_attention_backend": args.backend,
                "enable_hierarchical_cache": cell.variant.endswith("-hicache"),
                "speculative_policy": cell.policy,
            }
            for key, expected in expected_settings.items():
                if info.get(key) != expected:
                    raise RuntimeError(
                        f"Expected resolved {key}={expected}; got {info.get(key)}"
                    )
            startup_metrics = http(args.port, "metrics")
            (directory / "startup.prom").write_text(startup_metrics)
            actual = metric_values(startup_metrics).get(CAPACITY_METRIC)
            if not actual or set(actual) != {cell.cap}:
                raise RuntimeError(
                    f"Expected effective KV capacity {cell.cap}; observed {actual}"
                )
            http(
                args.port,
                "generate",
                data={
                    "input_ids": [1000, 1001, 1002, 1003],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 16,
                        "ignore_eos": True,
                    },
                },
            )
            http(args.port, "flush_cache?timeout=30", data={}, timeout=35)
            if args.warmup_replay:
                warmup = directory / "warmup"
                warmup.mkdir()
                for phase, command, expected, output_len in phases:
                    command = command.copy()
                    command[command.index("--output-file") + 1] = str(
                        warmup / f"{phase}.jsonl"
                    )
                    execute_phase(
                        args,
                        warmup,
                        phase,
                        command,
                        expected,
                        env,
                        output_len=output_len,
                        capacity=cell.cap,
                    )
                http(args.port, "flush_cache?timeout=30", data={}, timeout=35)
            trace = directory / "width.jsonl"
            trace_start = trace.stat().st_size if trace.exists() else 0
            summaries = {}
            for phase, command, expected, output_len in phases:
                summaries[phase] = execute_phase(
                    args,
                    directory,
                    phase,
                    command,
                    expected,
                    env,
                    output_len=output_len,
                    capacity=cell.cap,
                    collect_policy=args.mode == "comparative" and cell.policy != "none",
                )
            if args.mode in (*POLICY_MODES, "smoke"):
                write_json(
                    directory / "smoke-diagnostics.json",
                    smoke_diagnostics(directory, summaries, trace_start),
                )
            if args.mode in ("policy-smoke", "policy-stress"):
                rows = [json.loads(line) for line in fixture.read_text().splitlines()]
                greedy_probe(
                    args.port,
                    directory / "greedy-pressure.json",
                    rows,
                    cell.concurrency,
                )
                if args.mode == "policy-stress":
                    before = metric_values(http(args.port, "metrics"))
                    greedy_probe(
                        args.port, directory / "greedy-idle-replay.json", rows[:8], 1
                    )
                    after = metric_values(http(args.port, "metrics"))
                    write_json(
                        directory / "idle-restore.json",
                        {
                            "requests": 8,
                            "restored_tokens": sum(after.get(RESTORE_METRIC, []))
                            - sum(before.get(RESTORE_METRIC, [])),
                        },
                    )
                http(args.port, "flush_cache?timeout=30", data={}, timeout=35)
                greedy_probe(args.port, directory / "greedy-isolated.json", rows[:8], 1)
        finally:
            stop_group(server)


def policy_stats(port):
    state = json.loads(http(port, "server_info"))["internal_states"]
    return state[0]["spec_policy_stats"]


def execute_phase(
    args,
    directory,
    phase,
    command,
    expected,
    env,
    *,
    output_len=None,
    capacity=None,
    collect_policy=False,
):
    policy_before = policy_stats(args.port) if collect_policy else {}
    before = http(args.port, "metrics")
    (directory / f"{phase}-before.prom").write_text(before)
    stop = threading.Event()
    sampler = threading.Thread(
        target=poll_metrics,
        args=(args.port, directory / f"{phase}-samples.jsonl", stop),
    )
    sampler.start()
    try:
        with (directory / f"{phase}.log").open("w", encoding="utf-8") as log:
            client = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                status = client.wait(timeout=args.phase_timeout)
                if status:
                    raise RuntimeError(
                        f"{phase} client exited {status}; see {phase}.log"
                    )
            finally:
                if client.poll() is None:
                    stop_group(client)
    finally:
        stop.set()
        sampler.join()
    after = http(args.port, "metrics")
    (directory / f"{phase}-after.prom").write_text(after)
    if collect_policy:
        policy_after = policy_stats(args.port)
        changes = {
            key: {
                label: count - policy_before[key].get(label, 0)
                for label, count in values.items()
            }
            for key, values in policy_after.items()
        }
        if any(count < 0 for values in changes.values() for count in values.values()):
            raise RuntimeError(f"{phase} observed a policy counter reset")
        write_json(
            directory / f"{phase}-policy.json",
            {
                "before": policy_before,
                "after": policy_after,
                "delta": changes,
            },
        )
    result = json.loads((directory / f"{phase}.jsonl").read_text())
    start_values = metric_values(before).get(RESTORE_METRIC, [])
    end_values = metric_values(after).get(RESTORE_METRIC)
    result["cpu_restored_tokens_delta"] = (
        sum(end_values) - sum(start_values) if end_values is not None else None
    )
    summary = {
        key: value
        for key, value in result.items()
        if key
        in {
            "completed",
            "duration",
            "concurrency",
            "request_throughput",
            "output_throughput",
            "cache_report",
            "accept_length",
            "cpu_restored_tokens_delta",
        }
        or key.startswith(
            (
                "median_ttft",
                "p95_ttft",
                "median_tpot",
                "p95_tpot",
                "median_e2e",
                "p95_e2e",
            )
        )
    }
    write_json(directory / f"{phase}-summary.json", summary)
    if result.get("completed") != expected:
        raise RuntimeError(
            f"{phase} completed {result.get('completed')} of {expected} requests"
        )
    if output_len is not None:
        if any(result["errors"]) or result["output_lens"] != [output_len] * expected:
            raise RuntimeError(
                f"{phase} had failed requests or unexpected output lengths"
            )
        for raw in (before, after):
            if set(metric_values(raw).get(CAPACITY_METRIC, [])) != {capacity}:
                raise RuntimeError(f"{phase} observed a changed effective KV capacity")
    return summary


def greedy_probe(port, path, rows, concurrency):
    def generate(row):
        response = json.loads(
            http(
                port,
                "generate",
                data={
                    "input_ids": row["input_ids"],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": row["output_len"],
                        "ignore_eos": True,
                    },
                    "stream": False,
                },
                timeout=180,
            )
        )
        output_ids = response["output_ids"]
        if len(output_ids) != row["output_len"]:
            raise RuntimeError(
                f"Incomplete greedy probe response: {len(output_ids)} tokens"
            )
        return output_ids, response["meta_info"]

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        outputs, meta = zip(*pool.map(generate, rows), strict=True)
    write_json(path, outputs)
    write_json(path.with_name(f"{path.stem}-meta.json"), meta)


def smoke_diagnostics(directory, summaries, trace_start):
    trace = directory / "width.jsonl"
    widths = set()
    if trace.exists():
        with trace.open("rb") as handle:
            handle.seek(trace_start)
            for line in handle:
                observation = json.loads(line).get("observation") or {}
                width = observation.get("num_verify_tokens_per_req")
                if width and str(observation.get("forward_mode")).lower() == "decode":
                    widths.add(width)
    return {
        "observed_verify_widths": sorted(widths),
        "cpu_restore_delta_by_phase": {
            phase: data["cpu_restored_tokens_delta"]
            for phase, data in summaries.items()
        },
        "cache_report_by_phase": {
            phase: data.get("cache_report") for phase, data in summaries.items()
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("smoke", "pilot", "baseline", "full", "comparative", *POLICY_MODES),
    )
    parser.add_argument(
        "--execute", action="store_true", help="Default is CPU-only planning"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reuse-phase4", type=Path)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--backend", choices=("flashinfer", "fa4"), default="flashinfer"
    )
    parser.add_argument("--page-size", type=int, choices=(1, 64), default=1)
    parser.add_argument("--smoke-cap", type=int, default=16384)
    parser.add_argument("--short-restore-cap", type=int, default=4096)
    parser.add_argument("--tight-cap", type=int, default=24576)
    parser.add_argument("--roomy-cap", type=int, default=49152)
    parser.add_argument("--baseline-width", type=int, choices=(4, 8, 16), default=16)
    parser.add_argument("--target-revision")
    parser.add_argument("--draft-revision")
    parser.add_argument(
        "--secondary",
        nargs="+",
        choices=("multiturn", "sharegpt", "generation"),
        default=[],
    )
    parser.add_argument("--sharegpt", type=Path)
    parser.add_argument(
        "--sharegpt-revision", help="Immutable source revision or artifact identifier"
    )
    parser.add_argument("--trace-width", action="store_true")
    parser.add_argument(
        "--variants", nargs="+", choices=(*POLICY_VARIANTS, "static-hicache")
    )
    parser.add_argument(
        "--warmup-replay",
        action="store_true",
        help="Run all workload phases as unmeasured warm-up and flush before timing",
    )
    parser.add_argument("--ready-timeout", type=int, default=900)
    parser.add_argument("--phase-timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.offset < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--offset must be nonnegative and --limit must be positive")
    if (
        args.execute
        and args.mode in ("full", "comparative")
        and (args.limit is None or args.limit > 12)
    ):
        parser.error("full and comparative execution require --limit between 1 and 12")
    if args.mode == "comparative":
        args.warmup_replay = True
        if args.trace_width or args.secondary:
            parser.error("comparative uses fixed workloads without synchronous tracing")
    elif args.reuse_phase4:
        parser.error("--reuse-phase4 requires comparative mode")
    if args.baseline_width != 16 and args.mode != "baseline":
        parser.error("--baseline-width is only available in baseline mode")
    if not 1 <= args.port <= 65535 or min(args.ready_timeout, args.phase_timeout) < 1:
        parser.error("port and timeouts must be valid positive values")
    if args.secondary and args.mode in (*POLICY_MODES, "smoke"):
        parser.error("smoke mode only supports the shared-prefix fixture")
    if args.variants and (
        args.mode not in POLICY_MODES or len(set(args.variants)) != len(args.variants)
    ):
        parser.error("--variants requires a policy validation mode and unique variants")
    if len(set(args.secondary)) != len(args.secondary):
        parser.error("--secondary workloads must be unique")
    if not 0 < args.tight_cap < args.roomy_cap or any(
        cap <= 0 or cap % args.page_size
        for cap in (
            args.smoke_cap,
            args.short_restore_cap,
            args.tight_cap,
            args.roomy_cap,
        )
    ):
        parser.error("KV caps must be positive page multiples, with tight < roomy")
    for label, revision in (
        ("target", args.target_revision),
        ("draft", args.draft_revision),
    ):
        if (args.execute or revision) and not re.fullmatch(
            r"[0-9a-f]{40}", revision or ""
        ):
            parser.error(f"--{label}-revision must be a full Hugging Face commit SHA")
    if "sharegpt" in args.secondary:
        if (
            not args.sharegpt
            or not args.sharegpt.is_file()
            or not args.sharegpt_revision
        ):
            parser.error(
                "ShareGPT requires a local --sharegpt file and --sharegpt-revision"
            )
        args.sharegpt = args.sharegpt.resolve()
    return args


def git(*args):
    return run_capture(["git", "-C", str(ROOT), *args])


def phase4_cells(root, args):
    reused = {}
    head = git("rev-parse", "HEAD")
    for path in sorted(root.glob("*/manifest.json")):
        previous = json.loads(path.read_text())
        if not (
            previous["warmup_replay"]
            and previous["target"]["revision"] == args.target_revision
            and previous["draft"]["revision"] == args.draft_revision
            and previous["git_commit"] in (head, PHASE4_COMMIT)
        ):
            continue
        for entry in previous["cells"]:
            if (
                entry["variant"] not in ("static", "static-hicache")
                or entry["width"] != 16
            ):
                continue
            cell = path.parent / entry["name"]
            status = cell / "cell-status.json"
            if (
                not status.exists()
                or json.loads(status.read_text())["status"] != "completed"
            ):
                continue
            info = json.loads((cell / "server-info.json").read_text())
            if not (
                info["attention_backend"] == args.backend
                and info["speculative_draft_attention_backend"] == args.backend
                and info["page_size"] == args.page_size
                and info["speculative_policy"] == "none"
                and info["enable_hierarchical_cache"]
                == entry["variant"].endswith("-hicache")
                and "--speculative-policy-trace-path" not in entry["server"]
            ):
                continue
            for phase in ("population", "replay"):
                data = json.loads((cell / f"{phase}.jsonl").read_text())
                if (
                    data["completed"] != 128
                    or any(data["errors"])
                    or data["output_lens"] != [128] * 128
                ):
                    raise RuntimeError(
                        f"Phase 4 output validation failed in {cell.name}"
                    )
                for boundary in ("before", "after"):
                    raw = (cell / f"{phase}-{boundary}.prom").read_text()
                    if set(metric_values(raw).get(CAPACITY_METRIC, [])) != {
                        entry["cap"]
                    }:
                        raise RuntimeError(
                            f"Phase 4 capacity validation failed in {cell.name}"
                        )
            reused[entry["name"]] = {
                "path": str(cell.resolve()),
                "fixture_sha256": entry["fixture"]["sha256"],
            }
    return reused


def main():
    args = parse_args()
    all_cells = plan(args)
    reused = phase4_cells(args.reuse_phase4, args) if args.reuse_phase4 else {}
    reused = {cell.name: reused[cell.name] for cell in all_cells if cell.name in reused}
    if args.reuse_phase4 and len(reused) != 12:
        raise SystemExit(
            f"Expected 12 matched Phase 4 static cells, found {len(reused)}"
        )
    scheduled = [cell for cell in all_cells if cell.name not in reused]
    end = None if args.limit is None else args.offset + args.limit
    cells = scheduled[args.offset : end]
    if not cells:
        raise SystemExit("No cells selected")
    output = args.output.resolve()
    env = os.environ | {
        "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING": "1",
        "SGLANG_IS_IN_CI": "0",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(ROOT / "python"),
        "PYTHONNOUSERSITE": "1",
    }
    target, draft = TARGET, DRAFT
    environment = {
        "platform": platform.platform(),
        "python": sys.version,
        "image_digest": os.environ.get("JOINT_EXPERIMENT_IMAGE_DIGEST"),
    }
    if args.execute:
        from huggingface_hub import snapshot_download

        environment["gpu"] = gpu_sample()
        if (
            len(environment["gpu"]) != 1
            or "RTX 5090" not in environment["gpu"][0]["name"]
        ):
            raise SystemExit("Use a pod with exactly one NVIDIA RTX 5090")
        environment["packages"] = run_capture(
            [sys.executable, "-m", "pip", "freeze", "--all"]
        )
        target = snapshot_download(
            TARGET, revision=args.target_revision, local_files_only=True
        )
        draft = snapshot_download(
            DRAFT, revision=args.draft_revision, local_files_only=True
        )
    output.mkdir(parents=True)
    manifest = {
        "mode": args.mode,
        "execute": args.execute,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "environment": environment,
        "runner_sha256": digest(HERE / "run.py"),
        "fixture_client_sha256": digest(HERE / "fixture_client.py"),
        "target": {"repo": TARGET, "revision": args.target_revision, "path": target},
        "draft": {"repo": DRAFT, "revision": args.draft_revision, "path": draft},
        "dataset_generator_revision": 1,
        "planned_cells": len(all_cells),
        "reused_cells": reused,
        "scheduled_cells": len(scheduled),
        "warmup_replay": args.warmup_replay,
        "environment_overrides": {
            key: env[key]
            for key in (
                "SGLANG_ENABLE_POST_CAPTURE_KV_SIZING",
                "SGLANG_IS_IN_CI",
                "HF_HUB_OFFLINE",
                "PYTHONPATH",
                "PYTHONNOUSERSITE",
            )
        },
        "cells": [],
    }
    if args.mode == "comparative":
        sources = git("diff", "--name-only", "HEAD", "--", "python").splitlines()
        sources += git(
            "ls-files", "--others", "--exclude-standard", "python"
        ).splitlines()
        manifest["modified_runtime_sha256"] = {
            path: digest(ROOT / path) for path in sources
        }
    if args.sharegpt:
        manifest["sharegpt"] = {
            "path": str(args.sharegpt),
            "sha256": digest(args.sharegpt),
            "revision": args.sharegpt_revision,
        }
    commands = []
    fixtures = {}
    for cell in cells:
        directory = output / cell.name
        directory.mkdir()
        fixture_specs = []
        if cell.workload == "shared":
            if cell.seed not in fixtures:
                fixture = output / f"shared-seed{cell.seed}.jsonl"
                count = shared_fixture(
                    fixture,
                    cell.seed,
                    args.mode in ("smoke", "policy-smoke"),
                    short_restore=args.mode == "policy-short-restore",
                )
                fixtures[cell.seed] = (fixture, count, digest(fixture))
            fixture, count, fixture_hash = fixtures[cell.seed]
            if any(ref["fixture_sha256"] != fixture_hash for ref in reused.values()):
                raise RuntimeError("Phase 4 fixture differs from comparative fixture")
            fixture_specs = [
                (phase, fixture, count, 128 if args.mode == "comparative" else None)
                for phase in ("population", "replay")
            ]
        elif args.mode == "comparative":
            key = (cell.workload, cell.seed)
            if key not in fixtures:
                fixtures[key] = comparative_fixtures(output, *key)
            fixture_specs = fixtures[key]
        else:
            count = {"multiturn": 256, "sharegpt": 256, "generation": 128}[
                cell.workload
            ]
            fixture_specs = [("measure", None, count, None)]
        launch = server_command(args, cell, directory, target, draft)
        phases = [
            (
                label,
                benchmark_command(args, cell, directory, label, fixture, count, target),
                count,
                output_len,
            )
            for label, fixture, count, output_len in fixture_specs
        ]
        entry = asdict(cell) | {
            "name": cell.name,
            "seed": cell.seed,
            "server": launch,
            "phases": [
                {
                    "name": name,
                    "command": command,
                    "expected_requests": expected,
                    "expected_output_len": output_len,
                    "fixture": {"path": str(fixture), "sha256": digest(fixture)}
                    if fixture
                    else None,
                }
                for (name, command, expected, output_len), (_, fixture, _, _) in zip(
                    phases, fixture_specs
                )
            ],
        }
        if cell.workload == "shared":
            fixture = fixture_specs[0][1]
            entry["fixture"] = {"path": str(fixture), "sha256": fixture_hash}
        manifest["cells"].append(entry)
        commands.append((cell, directory, launch, phases, fixture_specs[0][1]))
    write_json(output / "manifest.json", manifest)
    print(
        f"{'Execute' if args.execute else 'Dry run'}: {len(cells)}/{len(scheduled)} new cells "
        f"({len(reused)} reused) in {output}",
        flush=True,
    )
    if args.execute:
        for cell, directory, launch, phases, fixture in commands:
            print(cell.name, flush=True)
            started = time.monotonic()
            status = "failed"
            try:
                execute_cell(args, cell, directory, launch, phases, env, fixture)
                status = "completed"
            finally:
                write_json(
                    directory / "cell-status.json",
                    {
                        "status": status,
                        "wall_seconds": time.monotonic() - started,
                    },
                )


if __name__ == "__main__":
    main()
