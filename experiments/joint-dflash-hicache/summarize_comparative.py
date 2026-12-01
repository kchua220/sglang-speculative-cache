"""Audit Phase 5C artifacts and produce one comparison row per measured phase."""

import argparse
import csv
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from run import CAPACITY_METRIC, RESTORE_METRIC, metric_values, write_json
from validate_policy import read_json

TRANSFER_COUNT = "sglang:load_back_duration_seconds_count"
TRANSFER_SUM = "sglang:load_back_duration_seconds_sum"
TRANSFER_BYTES = "sglang:load_back_bytes_total"
VERIFY_CALLS = "sglang:spec_verify_calls_total"
RETRACTIONS = "sglang:num_retracted_requests_total"


def index_cells(root, phase4):
    cells, reuse = {}, {}
    manifests = sorted(root.glob("*/manifest.json"))
    new = [read_json(path) for path in manifests]
    for path, manifest in zip(manifests, new):
        if manifest["mode"] != "comparative":
            continue
        reuse.update(manifest["reused_cells"])
        for cell in manifest["cells"]:
            folder = path.parent / cell["name"]
            if cell["name"] in cells:
                raise ValueError(f"Duplicate comparative cell {cell['name']}")
            if (folder / "cell-status.json").exists():
                cells[cell["name"]] = (folder, cell, "Phase 5C")
    if reuse:
        if phase4 is None:
            raise ValueError("The manifest references reused cells. Pass --phase4.")
        for previous in sorted(phase4.glob("*/manifest.json")):
            manifest = read_json(previous)
            for cell in manifest["cells"]:
                reused = reuse.get(cell["name"])
                folder = previous.parent / cell["name"]
                if not reused or folder.parent.name != Path(reused["path"]).parent.name:
                    continue
                if cell["name"] in cells:
                    continue
                if cell["fixture"]["sha256"] != reused["fixture_sha256"]:
                    raise ValueError(f"Fixture mismatch for {folder}")
                for current in new:
                    for key in ("packages", "image_digest"):
                        if current["environment"].get(key) != manifest[
                            "environment"
                        ].get(key):
                            raise ValueError(f"Environment {key} mismatch for {folder}")
                    gpu_fields = ("uuid", "driver_version")
                    for key in gpu_fields:
                        if (
                            current["environment"]["gpu"][0][key]
                            != manifest["environment"]["gpu"][0][key]
                        ):
                            raise ValueError(f"GPU {key} mismatch for {folder}")
                cells[cell["name"]] = (folder, cell, "Phase 4")
        if missing := set(reuse) - cells.keys():
            raise ValueError(f"Missing Phase 4 artifacts: {sorted(missing)}")
    return cells


def phase_row(folder, cell, source, phase, status):
    name = phase["name"]
    expected = phase["expected_requests"]
    output_len = phase.get("expected_output_len") or 128
    input_len = {"shared": 2176, "generation": 256}.get(cell["workload"])
    if name.startswith("turn-"):
        input_len = 640 + 256 * (int(name.split("-")[1]) - 1)
    result_path = folder / f"{name}.jsonl"
    result = read_json(result_path)
    warmup = read_json(folder / "warmup" / f"{name}.jsonl")
    for item in (warmup, result):
        if (
            item["completed"] != expected
            or len(item["errors"]) != expected
            or any(item["errors"])
            or item["output_lens"] != [output_len] * expected
            or item["input_lens"] != [input_len] * expected
        ):
            raise ValueError("request count, tokens or errors")
    before = metric_values((folder / f"{name}-before.prom").read_text())
    after = metric_values((folder / f"{name}-after.prom").read_text())
    for boundary in (before, after):
        if set(boundary.get(CAPACITY_METRIC, [])) != {cell["cap"]}:
            raise ValueError("unexpected effective KV capacity")

    def delta(metric):
        if metric not in after:
            return None
        change = sum(after[metric]) - sum(before.get(metric, []))
        if change < 0:
            raise ValueError(f"negative counter delta for {metric}")
        return change

    # Client JSONL is written just after the native timing window.
    end = result_path.stat().st_mtime
    start = end - result["duration"]
    samples = [
        json.loads(line)
        for line in (folder / f"{name}-samples.jsonl").read_text().splitlines()
    ]
    samples = [
        sample
        for sample in samples
        if start <= sample["time_unix"] <= end
        and "gpu" in sample
        and "metrics" in sample
    ]
    gpu_util = [int(s["gpu"][0]["utilization.gpu"]) for s in samples]
    gpu_mem = [int(s["gpu"][0]["memory.used"]) for s in samples]
    gpu_total = [int(s["gpu"][0]["memory.total"]) for s in samples]
    kv_free = [
        values[0]
        for s in samples
        if (values := s["metrics"].get("sglang:kv_available_tokens"))
    ]
    kv_busy = [1 - n / cell["cap"] for n in kv_free]
    if not (gpu_util and gpu_mem and kv_busy):
        raise ValueError("missing in-window GPU or KV utilization samples")

    policy_file = folder / f"{name}-policy.json"
    if policy_file.exists():
        policy = read_json(policy_file)["delta"]
        widths = {k: v for k, v in policy["verify_width_step_ct"].items() if v}
        if not widths:
            raise ValueError("missing executed verification widths")
        admission = policy["restore_admission_ct"]
    elif cell["variant"].startswith("static"):
        widths = {str(cell["width"]): "fixed"}
        admission = {}
    else:
        raise ValueError("missing policy telemetry")
    controlled = cell["variant"] in ("joint-hicache", "restore-budget-hicache")
    h2d_count = delta(TRANSFER_COUNT)
    h2d_seconds = delta(TRANSFER_SUM)
    cache = result["cache_report"]
    row = {
        "cell": cell["name"],
        "source": source,
        "workload": cell["workload"],
        "phase": name,
        "variant": cell["variant"],
        "seed": cell["seed"],
        "repetition": cell["repetition"],
        "client_cap": cell["concurrency"],
        "kv_cap": cell["cap"],
        "completed": expected,
        "input_tokens_per_request": input_len,
        "output_tokens_per_request": output_len,
        "duration_s": result["duration"],
        "requests_s": result["request_throughput"],
        "output_tokens_s": result["output_throughput"],
        "median_ttft_ms": result["median_ttft_ms"],
        "p95_ttft_ms": result["p95_ttft_ms"],
        "median_tpot_ms": result["median_tpot_ms"],
        "p95_tpot_ms": result["p95_tpot_ms"],
        "median_e2e_ms": result["median_e2e_latency_ms"],
        "p95_e2e_ms": result["p95_e2e_latency_ms"],
        "accept_length_server": result["accept_length"],
        "verify_calls": delta(VERIFY_CALLS),
        "gpu_util_mean_pct": mean(gpu_util),
        "gpu_mem_max_mib": max(gpu_mem),
        "gpu_mem_mean_mib": mean(gpu_mem),
        "gpu_mem_max_pct": max(
            100 * used / total for used, total in zip(gpu_mem, gpu_total)
        ),
        "gpu_kv_occupied_peak_pct": 100 * max(kv_busy),
        "gpu_samples": len(gpu_util),
        "cache_hit_pct": cache["cache_hit_rate_pct"],
        "device_cached_tokens": cache["device_cached_tokens"],
        "host_cached_tokens": cache["host_cached_tokens"],
        "cpu_restored_tokens": delta(RESTORE_METRIC),
        "h2d_copy_batches": h2d_count,
        "h2d_gpu_stream_ms": 1000 * h2d_seconds if h2d_seconds is not None else None,
        "h2d_active_mean_ms": 1000 * h2d_seconds / h2d_count
        if h2d_count and h2d_seconds is not None
        else None,
        "h2d_bytes": delta(TRANSFER_BYTES),
        "retractions": delta(RETRACTIONS),
        "verify_width_step_counts": json.dumps(widths, sort_keys=True),
        "regular_restore_tokens": admission.get("regular_token_ct", 0)
        if controlled
        else None,
        "restore_deferrals": admission.get("deferred_request_ct", 0)
        if controlled
        else None,
        "restore_bypass_passes": admission.get("bypass_pass_ct", 0)
        if controlled
        else None,
        "restore_bypass_tokens": admission.get("bypass_token_ct", 0)
        if controlled
        else None,
        "aged_restore_bypass_passes": admission.get("aged_bypass_pass_ct", 0)
        if controlled
        else None,
        "fixture_sha256": (phase.get("fixture") or cell["fixture"])["sha256"],
        "cell_wall_s": status["wall_seconds"],
        "window_start_unix": start,
        "window_end_unix": end,
    }
    return row, result["generated_texts"], result["ttfts"]


def matched_outputs(phases):
    for key, items in phases.items():
        control = items.get("dynamic-hicache")
        workload, concurrency, capacity, repetition, phase = key
        earlier = phases.get((workload, concurrency, capacity, 1, phase), {})
        for row, texts, ttfts in items.values():
            row["text_exact_vs_first_repeat"] = None
            if repetition > 1 and (first := earlier.get(row["variant"])):
                row["text_exact_vs_first_repeat"] = sum(
                    a == b for a, b in zip(texts, first[1], strict=True)
                )
            row["text_exact_vs_dynamic_hicache"] = None
            row["median_ttft_ms_exact_text_subset"] = None
            row["control_median_ttft_ms_exact_text_subset"] = None
            if control is None:
                continue
            if row["fixture_sha256"] != control[0]["fixture_sha256"]:
                raise ValueError(f"Mismatched fixture for {row['cell']}")
            matched = [
                i
                for i, (actual, expected) in enumerate(
                    zip(texts, control[1], strict=True)
                )
                if actual == expected
            ]
            row["text_exact_vs_dynamic_hicache"] = len(matched)
            if matched:
                row["median_ttft_ms_exact_text_subset"] = 1000 * median(
                    ttfts[i] for i in matched
                )
                row["control_median_ttft_ms_exact_text_subset"] = 1000 * median(
                    control[2][i] for i in matched
                )


def compile_audit(rows):
    caches = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    roots = {
        cache / name
        for cache in {caches, Path.home() / ".cache"}
        for name in ("sglang", "flashinfer", "triton")
    }
    roots.add(Path(tempfile.gettempdir()) / f"torchinductor_{Path.home().name}")
    artifacts = [
        (str(path), path.stat().st_mtime)
        for root in sorted(roots)
        for path in root.rglob("*")
        if path.suffix in (".so", ".cubin") and path.is_file()
    ]
    return {
        "checked_cache_roots": [str(root) for root in sorted(roots)],
        "checked_artifacts": len(artifacts),
        "artifact_writes_in_windows": [
            {"cell": row["cell"], "phase": row["phase"], "path": name, "mtime": mtime}
            for row in rows
            if row["source"] == "Phase 5C"
            for name, mtime in artifacts
            if row["window_start_unix"] <= mtime <= row["window_end_unix"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase4", type=Path)
    parser.add_argument("--check-compile", action="store_true")
    args = parser.parse_args()

    rows, invalid = [], []
    phases = defaultdict(dict)
    cells = index_cells(args.root, args.phase4)
    for folder, cell, source in cells.values():
        status = read_json(folder / "cell-status.json")
        try:
            if status["status"] != "completed":
                raise ValueError("cell failed")
            if cell["variant"] in ("joint-hicache", "restore-budget-hicache"):
                settings = read_json(folder / "server-info.json")
                fixed = {"target_ms": 25, "max_wait_ms": 250, "headroom_fraction": 0.10}
                if any(
                    settings[f"speculative_restore_{k}"] != v for k, v in fixed.items()
                ):
                    raise ValueError("restore policy thresholds changed")
            server = (folder / "server.log").read_text(errors="replace")
            if re.search(
                r"out of memory|CUDA_ERROR_OUT_OF_MEMORY|Traceback \(most recent",
                server,
                re.I,
            ):
                raise ValueError("OOM or traceback in server log")
            extracted = [
                phase_row(folder, cell, source, phase, status)
                for phase in cell["phases"]
            ]
        except (ValueError, OSError, KeyError) as exc:
            invalid.append({"cell": cell["name"], "issue": str(exc)})
            continue
        for row, texts, ttfts in extracted:
            key = tuple(
                row[k]
                for k in ("workload", "client_cap", "kv_cap", "repetition", "phase")
            )
            phases[key][cell["variant"]] = (row, texts, ttfts)
            rows.append(row)
    matched_outputs(phases)
    if rows:
        with (args.root / "summary.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "new_cells": len({r["cell"] for r in rows if r["source"] == "Phase 5C"}),
        "reused_cells": len({r["cell"] for r in rows if r["source"] == "Phase 4"}),
        "measured_phases": len(rows),
        "new_cell_wall_seconds": sum(
            {
                r["cell"]: r["cell_wall_s"] for r in rows if r["source"] == "Phase 5C"
            }.values()
        ),
        "new_attempted_wall_seconds": sum(
            read_json(folder / "cell-status.json")["wall_seconds"]
            for folder, _, source in cells.values()
            if source == "Phase 5C"
        ),
        "invalid": invalid,
    }
    if args.check_compile:
        summary["compilation"] = compile_audit(rows)
    write_json(args.root / "audit.json", summary)
    print(json.dumps(summary, indent=2))
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
