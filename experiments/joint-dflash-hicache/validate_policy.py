"""Audit GPU smoke and stress artifacts produced by run.py."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from run import CAPACITY_METRIC, metric_values


def read_json(path):
    return json.loads(path.read_text())


def expected_budget(observation, settings, width):
    cache = observation["hicache"]
    if not (
        cache["host_used_tokens"]
        and observation["num_running"]
        and observation["num_queued"]
    ):
        return None
    kv = observation["kv"]
    headroom = kv["available"] + kv["evictable"]
    reserve = max(
        2 * width * observation["num_running"],
        math.ceil(
            settings["speculative_restore_headroom_fraction"]
            * observation["kv_capacity_tokens"]
        ),
    )
    pending = cache["pending_restore_tokens"]
    cost = cache["load_back_ms_per_token"]
    burst = 2048
    transfer = (
        int(min(burst, settings["speculative_restore_target_ms"] / cost))
        if cost
        else burst
    )
    if (
        headroom > 2 * reserve
        and (
            kv["available"] >= reserve
            or 2 * cache["host_used_tokens"] < cache["host_capacity_tokens"]
        )
        and pending < transfer
        and transfer == burst
    ):
        return None
    return max(0, min(headroom - reserve, transfer - pending))


def audit_trace(path, settings, cell, problems):
    counts, widths, budgets = Counter(), Counter(), Counter()
    peaks = Counter()
    minimum = {}
    for line in path.read_text().splitlines() if path.exists() else ():
        record = json.loads(line)
        admission = record.get("restore_admission")
        if admission is not None:
            budget = record["budget_tokens"]
            bypass = admission["bypass_tokens"]
            normal = admission["restored_tokens"] - bypass
            age = admission["bypass_wait_ms"]
            if not 0 <= normal <= budget or admission["remaining_tokens"] != max(
                0, budget - admission["restored_tokens"]
            ):
                problems.add("restore admission exceeded budget")
            if (
                bypass
                and age is not None
                and age < settings["speculative_restore_max_wait_ms"]
            ):
                problems.add("premature age bypass")
            counts["deferrals"] += admission["deferred_requests"]
            counts["regular_tokens"] += normal
            counts["regular_passes"] += bool(normal)
            counts["bypass_tokens"] += bypass
            counts["bypass_passes"] += bool(bypass)
            counts["aged_bypass_passes"] += bool(bypass and age is not None)
            continue
        obs = record.get("observation")
        if obs is None:
            continue
        width = obs.get("num_verify_tokens_per_req")
        if width and obs["forward_mode"] == "DECODE":
            widths[width] += 1
        cache = obs.get("hicache")
        if cache is None:
            continue
        counts["cache_observations"] += 1
        kv = obs["kv"]
        if any(n < 0 for n in kv.values()) or sum(kv.values()) != cell["cap"]:
            problems.add("KV occupancy and capacity disagree")
        if not 0 <= cache["host_used_tokens"] <= cache["host_capacity_tokens"]:
            problems.add("host occupancy outside capacity")
        for metric, value in (
            ("gpu_free_bytes", obs.get("free_gpu_bytes")),
            ("gpu_kv_free", kv["available"]),
            ("gpu_kv_reclaimable", kv["available"] + kv["evictable"]),
        ):
            if value is not None:
                minimum[metric] = min(minimum.get(metric, value), value)
        cost = cache["load_back_ms_per_token"]
        if cost is not None and (not math.isfinite(cost) or cost <= 0):
            problems.add("invalid load-back timing")
        if cache["pending_restore_tokens"] < 0:
            problems.add("negative pending restore tokens")
        counts["timed_observations"] += cost is not None
        for metric, value in (
            ("host_used_tokens", cache["host_used_tokens"]),
            ("host_capacity_tokens", cache["host_capacity_tokens"]),
            ("pending_restore_tokens", cache["pending_restore_tokens"]),
            ("completed_restore_batches", cache["completed_restore_batches"]),
            ("load_back_ms_per_token", cost or 0),
            ("gpu_kv_used", kv["used"]),
            ("gpu_kv_evictable", kv["evictable"]),
        ):
            peaks[metric] = max(peaks[metric], value)
        budget = record["plan"].get("restore_budget_tokens")
        if budget != expected_budget(obs, settings, cell["width"]):
            problems.add(
                "restore budget disagrees with observed headroom or transfer cost"
            )
        if budget is not None:
            budgets[budget] += 1
            if record["plan"].get("verify_width", 16) < cell["width"]:
                counts["narrow_plans_with_budget"] += 1
    return {
        "counts": dict(counts),
        "decode_width_steps": dict(widths),
        "budget_histogram": dict(budgets),
        "peaks": dict(peaks),
        "minimum": minimum,
    }


def compare(reference, actual):
    if len(reference) != len(actual):
        raise ValueError("greedy probe row counts differ")
    divergences = []
    for index, (expected, observed) in enumerate(zip(reference, actual, strict=True)):
        if expected != observed:
            token = next(
                i
                for i, (a, b) in enumerate(zip(expected, observed, strict=True))
                if a != b
            )
            divergences.append(
                {
                    "row": index,
                    "token": token,
                    "control_id": expected[token],
                    "variant_id": observed[token],
                }
            )
    return {
        "exact": len(reference) - len(divergences),
        "total": len(reference),
        "first_divergences": divergences,
    }


def audit_campaign(root):
    manifest = read_json(root / "manifest.json")
    cells = manifest["cells"]
    control_name = next(
        (cell["name"] for cell in cells if cell["variant"] == "dynamic-hicache"), None
    )
    reference = root / control_name if control_name else None
    output = {}
    for cell in cells:
        name = cell["name"]
        folder = root / name
        settings = read_json(folder / "server-info.json")
        status = read_json(folder / "cell-status.json")
        problems = set()
        if status["status"] != "completed":
            problems.add("cell did not complete")
        log = (folder / "server.log").read_text(errors="replace")
        if re.search(
            r"Traceback \(most recent|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY", log
        ):
            problems.add("server exception or OOM")
        graph_use = Counter(
            re.findall(r"Decode batch[^\n]*cuda graph: (True|False)", log)
        )
        if not graph_use["True"]:
            problems.add("no observed decode graph replay")
        phases = {}
        for phase in cell["phases"]:
            label, expected = phase["name"], phase["expected_requests"]
            for boundary in ("before", "after"):
                metrics = metric_values(
                    (folder / f"{label}-{boundary}.prom").read_text()
                )
                if set(metrics.get(CAPACITY_METRIC, [])) != {cell["cap"]}:
                    problems.add(f"{label} KV capacity changed")
            result = read_json(folder / f"{label}.jsonl")
            summary = read_json(folder / f"{label}-summary.json")
            output_len = {
                "policy-smoke": 96,
                "policy-short-restore": 64,
            }.get(manifest["mode"], 128)
            if (
                result["completed"] != expected
                or any(result["errors"])
                or (result["output_lens"] != [output_len] * expected)
            ):
                problems.add(f"{label} incomplete generation")
            phases[label] = summary
        trace = audit_trace(folder / "width.jsonl", settings, cell, problems)
        if cell["variant"] in ("joint-hicache", "restore-budget-hicache") and (
            not trace["counts"].get("cache_observations")
            or (manifest["mode"] == "policy-stress" and not trace["budget_histogram"])
        ):
            problems.add("no restore budget observations")
        if (
            manifest["mode"] == "policy-short-restore"
            and cell["variant"] in ("joint-hicache", "restore-budget-hicache")
            and not trace["counts"].get("regular_tokens")
        ):
            problems.add("no ordinary within-budget GPU restore observed")
        output[cell["variant"]] = {
            "wall_seconds": status["wall_seconds"],
            "kv_capacity_tokens": cell["cap"],
            "decode_graph_batches_logged": graph_use,
            "timed_phases": phases,
            "policy_trace": trace,
            "greedy": (
                {
                    name: compare(
                        read_json(reference / f"greedy-{name}.json"),
                        read_json(folder / f"greedy-{name}.json"),
                    )
                    for name in ("isolated", "pressure")
                }
                if reference is not None and (folder / "greedy-isolated.json").exists()
                else {}
            ),
            "problems": sorted(problems),
        }
        idle = folder / "idle-restore.json"
        if idle.exists():
            output[cell["variant"]]["idle_restore"] = read_json(idle)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    result = audit_campaign(args.campaign)
    output = args.campaign / "validation.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    for variant, record in result.items():
        print(
            variant,
            record["policy_trace"]["decode_width_steps"],
            record["policy_trace"]["counts"],
            {
                name: f"{value['exact']}/{value['total']}"
                for name, value in record["greedy"].items()
            },
            record["problems"],
        )
    if any(record["problems"] for record in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
