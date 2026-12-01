"""Build Phase 6A tables from the local Phase 4 and Phase 5C archives."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, mean

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
sys.path.insert(0, str(EXPERIMENT))

from run import CAPACITY_METRIC, RESTORE_METRIC, metric_values  # noqa: E402
from summarize_comparative import (  # noqa: E402
    RETRACTIONS,
    TRANSFER_BYTES,
    TRANSFER_COUNT,
    TRANSFER_SUM,
    VERIFY_CALLS,
    index_cells,
)

VARIANTS = (
    "static",
    "dynamic",
    "static-hicache",
    "dynamic-hicache",
    "restore-budget-hicache",
    "joint-hicache",
)
LABELS = dict(
    zip(
        VARIANTS,
        (
            "Static b16",
            "Dynamic width",
            "Static + HiCache",
            "Dynamic + HiCache",
            "Restore budget",
            "Joint policy",
        ),
    )
)
CONTROL, BUDGET, JOINT = VARIANTS[-3:]
CAPS = (24576, 45056)
GROUP_FIELDS = ("workload", "client_cap", "kv_cap", "repetition", "phase")
LATENCIES = tuple(
    f"{q}_{kind}_ms" for q in ("median", "p95") for kind in ("ttft", "tpot", "e2e")
)
ADMISSION_FIELDS = (
    "regular_restore_tokens",
    "restore_deferrals",
    "restore_bypass_passes",
    "restore_bypass_tokens",
    "aged_restore_bypass_passes",
)
TRANSFER_COUNTERS = {
    "cpu_restored_tokens": RESTORE_METRIC,
    "h2d_bytes": TRANSFER_BYTES,
    "h2d_copy_batches": TRANSFER_COUNT,
    "h2d_gpu_stream_ms": TRANSFER_SUM,
    "cpu_backed_up_tokens": "sglang:hicache_backup_tokens_total",
    "d2h_bytes": "sglang:hicache_backup_bytes_total",
    "d2h_copy_batches": "sglang:hicache_backup_duration_seconds_count",
    "d2h_gpu_stream_ms": "sglang:hicache_backup_duration_seconds_sum",
}
EFFECT_METRICS = (
    "output_tokens_s",
    "requests_s",
    *LATENCIES,
    "host_cached_tokens",
    *TRANSFER_COUNTERS,
    "h2d_active_gb_s",
    "h2d_active_mean_ms",
    "h2d_ms_per_1k_tokens",
    "d2h_active_gb_s",
    "cache_hit_pct",
)
PLANNED_CONTRASTS = {
    ("dynamic", "static"),
    ("static-hicache", "static"),
    (CONTROL, "dynamic"),
    (CONTROL, "static-hicache"),
    (BUDGET, CONTROL),
    (JOINT, CONTROL),
    (JOINT, BUDGET),
}
TEXT_FIELDS = {
    "run",
    "cell",
    "source",
    "workload",
    "phase",
    "variant",
    "fixture_sha256",
    "verify_width_step_counts",
    "raw_directory",
}
INTEGER_FIELDS = (
    "seed",
    "repetition",
    "client_cap",
    "kv_cap",
    "completed",
    "input_tokens_per_request",
    "output_tokens_per_request",
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read_csv(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            yield {
                key: (
                    value
                    if key in TEXT_FIELDS
                    else None
                    if value == ""
                    else int(value)
                    if key in INTEGER_FIELDS
                    else float(value)
                )
                for key, value in row.items()
            }


def write_csv(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def snapshot(path):
    raw = path.read_text()
    metrics = metric_values(raw)
    # The benchmark parser omits the physical counters for GPU-to-host backups.
    for line in raw.splitlines():
        if line.startswith(
            ("sglang:hicache_backup_bytes_", "sglang:hicache_backup_duration_")
        ):
            name = line.split("{", 1)[0].split(maxsplit=1)[0]
            if name in TRANSFER_COUNTERS.values():
                sample = (
                    line.rsplit("}", 1)[-1].split() if "{" in line else line.split()[1:]
                )
                metrics.setdefault(name, []).append(float(sample[0]))
    return metrics


def phase4_index(root):
    cells = {}
    failed = []
    for path in sorted(root.glob("*/manifest.json")):
        for cell in read_json(path)["cells"]:
            folder = path.parent / cell["name"]
            status_path = folder / "cell-status.json"
            if status_path.is_file():
                status = read_json(status_path)["status"]
                if status == "completed":
                    cells[(path.parent.name, cell["name"])] = (folder, cell)
                else:
                    failed.append(
                        {
                            "run": path.parent.name,
                            "cell": cell["name"],
                            "status": status,
                        }
                    )
    return cells, failed


def read_phase(row, folder, cell, fixture_hashes):
    phase = row["phase"]
    require(
        (row["variant"], row["client_cap"], row["kv_cap"])
        == (cell["variant"], cell["concurrency"], cell["cap"]),
        f"Unexpected configuration: {folder}/{phase}",
    )
    spec = next(item for item in cell["phases"] if item["name"] == phase)
    fixture = spec.get("fixture") or cell["fixture"]
    fixture_file = folder.parent / Path(fixture["path"]).name
    if fixture_file not in fixture_hashes:
        fixture_hashes[fixture_file] = sha256(fixture_file)
    require(
        fixture_hashes[fixture_file] == fixture["sha256"],
        f"Fixture hash mismatch: {folder}",
    )
    expected = spec["expected_requests"]
    output_len = spec.get("expected_output_len") or 128
    measured = read_json(folder / f"{phase}.jsonl")
    warmup = read_json(folder / "warmup" / f"{phase}.jsonl")
    input_len = measured["input_lens"][0]
    for result in (measured, warmup):
        require(
            result["completed"] == expected
            and len(result["errors"]) == expected
            and not any(result["errors"])
            and result["output_lens"] == [output_len] * expected
            and result["input_lens"] == [input_len] * expected,
            f"Unexpected request completion or lengths: {folder}/{phase}",
        )
    comparisons = {
        "duration_s": "duration",
        "requests_s": "request_throughput",
        "output_tokens_s": "output_throughput",
    } | {name: name.replace("_e2e_", "_e2e_latency_") for name in LATENCIES}
    require(
        all(
            math.isclose(row[k], measured[v], rel_tol=1e-10)
            for k, v in comparisons.items()
        ),
        f"Archived summary and raw benchmark disagree: {folder}/{phase}",
    )
    require(
        math.isclose(row["output_tokens_s"], expected * output_len / row["duration_s"])
        and math.isclose(row["requests_s"], expected / row["duration_s"]),
        f"Throughput arithmetic: {folder}/{phase}",
    )
    require(
        all(math.isfinite(row[k]) and row[k] > 0 for k in LATENCIES)
        and all(
            row[f"p95_{k}_ms"] >= row[f"median_{k}_ms"] for k in ("ttft", "tpot", "e2e")
        ),
        f"Invalid latency: {folder}/{phase}",
    )
    before, after = (
        snapshot(folder / f"{phase}-{side}.prom") for side in ("before", "after")
    )
    require(
        all(set(s.get(CAPACITY_METRIC, [])) == {cell["cap"]} for s in (before, after)),
        f"GPU KV cap mismatch: {folder}/{phase}",
    )

    def delta(metric):
        if metric not in after:
            return None
        value = sum(after[metric]) - sum(before.get(metric, []))
        require(value >= 0, f"Negative {metric} delta: {folder}/{phase}")
        return value

    traffic = {name: delta(metric) for name, metric in TRANSFER_COUNTERS.items()}
    for name in ("h2d_gpu_stream_ms", "d2h_gpu_stream_ms"):
        if traffic[name] is not None:
            traffic[name] *= 1000
    h2d_ms = traffic["h2d_gpu_stream_ms"]
    h2d_batches = traffic["h2d_copy_batches"]
    restored = traffic["cpu_restored_tokens"]
    cache = measured["cache_report"]
    require(
        math.isclose(row["cache_hit_pct"], cache["cache_hit_rate_pct"]),
        f"Cache mismatch: {folder}",
    )
    enriched = row | {
        "seed": cell["seed"],
        "repetition": cell["repetition"],
        "hit_prompt_tokens": cache["total_cached_tokens"],
        "prompt_tokens": cache["total_prompt_tokens"],
        "completed": expected,
        "input_tokens_per_request": input_len,
        "output_tokens_per_request": output_len,
        "fixture_sha256": fixture["sha256"],
        "device_cached_tokens": cache["device_cached_tokens"],
        "host_cached_tokens": cache["host_cached_tokens"],
        **traffic,
        "verify_calls": delta(VERIFY_CALLS),
        "retractions": delta(RETRACTIONS),
        "h2d_active_mean_ms": h2d_ms / h2d_batches
        if h2d_ms is not None and h2d_batches
        else None,
        "h2d_ms_per_1k_tokens": 1000 * h2d_ms / restored
        if h2d_ms is not None and restored
        else None,
        "output_tokens": expected * output_len,
        "raw_directory": f"{folder.parent.name}/{folder.name}",
    }
    for direction in ("h2d", "d2h"):
        volume, time_ms = (
            traffic[f"{direction}_{k}"] for k in ("bytes", "gpu_stream_ms")
        )
        enriched[f"{direction}_active_gb_s"] = (
            volume / time_ms / 1e6 if volume is not None and time_ms else None
        )
    return enriched


def load_phase4(root, fixtures):
    cells, failed = phase4_index(root)
    rows = []
    for row in read_csv(root / "summary.csv"):
        folder, cell = cells[(row["run"], row["cell"])]
        row = row | {
            "source": "Phase 4",
            "workload": "shared",
            "variant": cell["variant"],
            "median_ttft_ms": row.pop("ttft_ms"),
            "median_tpot_ms": row.pop("tpot_ms"),
            "median_e2e_ms": row.pop("e2e_ms"),
            "gpu_kv_occupied_peak_pct": 100 * row.pop("kv_occupied_peak_fraction"),
        }
        rows.append(read_phase(row, folder, cell, fixtures))
    require(
        len(rows) == 28 and len(cells) == 14 and len(failed) == 1,
        "Incomplete Phase 4 archive",
    )
    return rows, failed


def load_phase5c(root, phase4, fixtures):
    cells = index_cells(root, phase4)
    rows = []
    for row in read_csv(root / "summary.csv"):
        folder, cell, source = cells[row["cell"]]
        require(row["source"] == source, f"Source mismatch: {folder}")
        require(
            read_json(folder / "cell-status.json")["status"] == "completed",
            f"Incomplete {folder}",
        )
        rows.append(read_phase(row, folder, cell, fixtures))
    groups = group_rows(rows)
    require(
        len(cells) == 66 and len(rows) == 144 and len(groups) == 24,
        "Incomplete Phase 5C archive",
    )
    require(
        all(set(group) == set(VARIANTS) for group in groups.values()),
        "Unmatched Phase 5C group",
    )
    require(
        sum(source == "Phase 4" for _, _, source in cells.values()) == 6,
        "Unexpected reuse count",
    )
    require(
        not any(row["retractions"] for row in rows),
        "Found retractions in compared measurements",
    )
    return rows


def group_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS)
        group = groups[key]
        require(
            row["variant"] not in group, f"Duplicate Phase row: {key}/{row['variant']}"
        )
        group[row["variant"]] = row
    for key, group in groups.items():
        for field in (
            "seed",
            "fixture_sha256",
            "completed",
            "input_tokens_per_request",
            "output_tokens_per_request",
        ):
            require(
                len({r[field] for r in group.values()}) == 1,
                f"Unmatched {field}: {key}",
            )
    return groups


def changes(candidate, reference):
    result = {}
    for name in EFFECT_METRICS:
        v, r = candidate.get(name), reference.get(name)
        if name in TRANSFER_COUNTERS:
            # Physical traffic is structurally zero with HiCache disabled.
            if candidate["variant"] in VARIANTS[:2]:
                v = 0
            if reference["variant"] in VARIANTS[:2]:
                r = 0
        if name == "cache_hit_pct":
            result["cache_hit_pp"] = v - r
        else:
            result[f"{name}_delta"] = v - r if v is not None and r is not None else None
            result[f"{name}_pct"] = 100 * (v / r - 1) if v is not None and r else None
    return result


def effects(rows):
    pairs = []
    for key, group in sorted(group_rows(rows).items()):
        present = [v for v in VARIANTS if v in group]
        for earlier, later in itertools.combinations(present, 2):
            candidate, reference = group[later], group[earlier]
            pairs.append(
                dict(zip(GROUP_FIELDS, key))
                | {
                    "candidate": later,
                    "reference": earlier,
                    "candidate_source": candidate["source"],
                    "reference_source": reference["source"],
                }
                | changes(candidate, reference)
            )
    return pairs


def summarize_effects(pairs):
    groups = defaultdict(list)
    for row in pairs:
        candidate, reference = row["candidate"], row["reference"]
        if (candidate, reference) in PLANNED_CONTRASTS:
            workload = row["workload"]
            phase = "all turns" if workload == "multiturn" else row["phase"]
            groups[(workload, phase, candidate, reference)].append(row)
    for (workload, phase, candidate, reference), values in sorted(groups.items()):
        rounds = [("all observed", values)]
        if any(r["repetition"] > 1 for r in values):
            rounds.append(("first only", [r for r in values if r["repetition"] == 1]))
        for label, subset in rounds:
            for name in EFFECT_METRICS:
                points = name == "cache_hit_pct"
                key = "cache_hit_pp" if points else f"{name}_pct"
                measured = [r[key] for r in subset if r[key] is not None]
                if not measured:
                    continue
                yield {
                    "workload": workload,
                    "phase": phase,
                    "rounds": label,
                    "candidate": candidate,
                    "reference": reference,
                    "metric": name,
                    "unit": "percentage points" if points else "percent",
                    "observations": len(measured),
                    "possible_observations": len(subset),
                    "lower_count": sum(v < 0 for v in measured),
                    "equal_count": sum(v == 0 for v in measured),
                    "higher_count": sum(v > 0 for v in measured),
                    "min": min(measured),
                    "max": max(measured),
                    "mean_delta_pp": mean(measured) if points else None,
                    "geomean_delta_pct": (
                        None
                        if points
                        else -100
                        if min(measured) == -100
                        else 100 * (geometric_mean(1 + v / 100 for v in measured) - 1)
                    ),
                }


def cross_campaign(phase4, phase5c):
    old = {(r["cell"], r["phase"]): r for r in phase4}
    return [
        {k: row[k] for k in (*GROUP_FIELDS, "variant", "cell")}
        | {"reference_phase": "Phase 4", "candidate_phase": "Phase 5C"}
        | {
            f"{source}_{field}": r[field]
            for source, r in (("phase4", old[key]), ("phase5c", row))
            for field in (
                "output_tokens_s",
                "h2d_bytes",
                "h2d_copy_batches",
                "h2d_gpu_stream_ms",
            )
        }
        | changes(row, old[key])
        for row in phase5c
        if row["source"] == "Phase 5C" and (key := (row["cell"], row["phase"])) in old
    ]


def repeated(rows):
    selected = defaultdict(list)
    for row in rows:
        if (row["workload"], row["client_cap"], row["kv_cap"]) == (
            "shared",
            64,
            CAPS[0],
        ):
            selected[(row["phase"], row["variant"])].append(row)
    return [
        {
            "phase": phase,
            "variant": variant,
            "round_1_source": a["source"],
            "round_2_source": b["source"],
        }
        | {
            f"round_{r['repetition']}_{field}": r[field]
            for r in (a, b)
            for field in (
                "output_tokens_s",
                "median_ttft_ms",
                "cpu_restored_tokens",
                "h2d_bytes",
                "h2d_copy_batches",
                "h2d_gpu_stream_ms",
            )
        }
        | changes(b, a)
        for (phase, variant), values in sorted(selected.items())
        for a, b in [sorted(values, key=lambda r: r["repetition"])]
    ]


def width_distribution(rows):
    for row in rows:
        widths = json.loads(row["verify_width_step_counts"])
        for width, count in sorted(widths.items(), key=lambda item: int(item[0])):
            fixed = count == "fixed"
            yield {k: row[k] for k in (*GROUP_FIELDS, "variant", "source")} | {
                "width": int(width),
                "is_fixed": fixed,
                "decode_batch_steps": None if fixed else count,
                "step_share_pct": 100 if fixed else 100 * count / sum(widths.values()),
            }


def throughput_points(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[row["cell"]].append(row)
    for name, phases in sorted(cells.items()):
        first = phases[0]
        duration = sum(row["duration_s"] for row in phases)
        prompts = sum(row["prompt_tokens"] for row in phases)
        yield {k: first[k] for k in GROUP_FIELDS[:-1] + ("variant", "source")} | {
            "cell": name,
            "phases": len(phases),
            "duration_s": duration,
            "output_tokens_s": sum(row["output_tokens"] for row in phases) / duration,
            "requests_s": sum(row["completed"] for row in phases) / duration,
            "cache_hit_pct": 100
            * sum(row["hit_prompt_tokens"] for row in phases)
            / prompts,
        }


def admission_totals(rows, diagnostics):
    output = []
    mapping = dict(
        zip(
            ADMISSION_FIELDS,
            (
                "regular_tokens",
                "deferrals",
                "bypass_passes",
                "bypass_tokens",
                "aged_bypass_passes",
            ),
        )
    )
    for variant in (BUDGET, JOINT):
        for workload in ("shared", "multiturn", "generation", "all"):
            subset = [
                r
                for r in rows
                if r["variant"] == variant and workload in (r["workload"], "all")
            ]
            output.append(
                {
                    "scope": "Phase 5C timed",
                    "workload": workload,
                    "variant": variant,
                    "phase_rows": len(subset),
                    "regular_restore_passes": None,
                }
                | {k: sum(r[k] for r in subset) for k in ADMISSION_FIELDS}
            )
        counts = diagnostics["short_restore"][variant]["counts"]
        output.append(
            {
                "scope": "Phase 5C preflight",
                "workload": "short restore",
                "variant": variant,
                "phase_rows": None,
                "regular_restore_passes": counts["regular_passes"],
            }
            | {k: counts[v] for k, v in mapping.items()}
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase4", "phase5c", "preflight"):
        parser.add_argument(
            f"--{name}",
            type=Path,
            default=EXPERIMENT / "runs" / f"runpod-{name}-2026-11-30"
            if name != "preflight"
            else EXPERIMENT / "runs/runpod-phase5c-preflight-2026-11-30",
        )
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = {}
    phase4, failed = load_phase4(args.phase4, fixtures)
    phase5c = load_phase5c(args.phase5c, args.phase4, fixtures)
    preflight_path = args.preflight / "preflight-summary.json"
    preflight = read_json(preflight_path)
    phase5c_pairs = effects(phase5c)
    tables = {
        "phase4_measurements": phase4,
        "phase5c_measurements": phase5c,
        "phase4_matched_effects": effects(phase4),
        "phase5c_matched_effects": phase5c_pairs,
        "contrast_summary": list(summarize_effects(phase5c_pairs)),
        "cross_campaign": cross_campaign(phase4, phase5c),
        "same_seed_repeats": repeated(phase5c),
        "width_distribution": list(width_distribution(phase5c)),
        "workload_throughput": list(throughput_points(phase5c)),
        "restore_admission": admission_totals(phase5c, preflight),
    }
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", rows)
    checks = [
        args.phase4 / "summary.csv",
        args.phase4 / "audit.json",
        args.phase5c / "summary.csv",
        args.phase5c / "audit.json",
        preflight_path,
    ]
    audit = {
        "source_sha256": {f"{p.parent.name}/{p.name}": sha256(p) for p in checks},
        "verified_fixture_files": len(fixtures),
        "phase4_excluded_attempts": failed,
        "phase5c_cells_by_workload": dict(
            Counter(w for _, w in {(r["cell"], r["workload"]) for r in phase5c})
        ),
        "phase5c_cell_sources": dict(
            Counter(s for _, s in {(r["cell"], r["source"]) for r in phase5c})
        ),
        "phase5c_measured_requests": sum(r["completed"] for r in phase5c),
        "rows": {name: len(rows) for name, rows in tables.items()},
    }
    write_json(args.output / "audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
