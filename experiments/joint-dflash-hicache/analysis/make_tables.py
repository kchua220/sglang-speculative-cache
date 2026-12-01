"""Export compact LaTeX booktabs tables alongside the full CSVs."""

import argparse
import csv
from pathlib import Path

from analyze import BUDGET, CAPS, HERE, JOINT, LABELS, VARIANTS, group_rows, read_csv

SHORT_LABELS = (
    "Static b16",
    "Dynamic",
    "Static HC",
    "Dynamic HC",
    "Restore budget",
    "Joint",
)
VARIANT_NOTE = (
    "HC denotes HiCache. Both restore-budget and joint use dynamic DFlash and HiCache."
)


def table(path, caption, layout, headers, rows):
    assert len(headers) == len(layout) and all(len(row) == len(layout) for row in rows)
    body = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{path.stem}}}",
        rf"\begin{{tabular}}{{@{{}}{layout}@{{}}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
        *(" & ".join(map(str, row)) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def shared_replay(groups, out):
    rows = []
    for cap in CAPS:
        for client in (4, 16, 64):
            for rep in (1, 2) if (client, cap) == (64, CAPS[0]) else (1,):
                point = groups[("shared", client, cap, rep, "replay")]
                rates = [
                    f"{point[v]['output_tokens_s']:,.0f}"
                    + (
                        r"\textsuperscript{*}"
                        if point[v]["source"] == "Phase 4"
                        else ""
                    )
                    for v in VARIANTS
                ]
                rows.append([f"{cap:,}", client, rep, *rates])
    table(
        out / "shared-replay.tex",
        "Shared-prefix replay throughput in output tokens/s. An asterisk marks a reused "
        f"Phase 4 observation. The two tight c64 rounds use the same input seed. {VARIANT_NOTE}",
        "rrcrrrrrr",
        ("KV tokens", "Concurrency", "Round", *SHORT_LABELS),
        rows,
    )


def tight_replay(groups, out):
    rows = []
    for rep in (1, 2):
        point = groups[("shared", 64, CAPS[0], rep, "replay")]
        for variant in VARIANTS:
            r = point[variant]
            label = LABELS[variant] + (
                r"\textsuperscript{*}" if r["source"] == "Phase 4" else ""
            )
            h2d = r["h2d_gpu_stream_ms"]
            rows.append(
                [
                    rep,
                    label,
                    f"{r['requests_s']:.2f}",
                    f"{r['median_ttft_ms'] / 1000:.2f}",
                    f"{r['p95_ttft_ms'] / 1000:.2f}",
                    f"{r['median_tpot_ms']:.1f}",
                    f"{r['median_e2e_ms'] / 1000:.2f}",
                    f"{r['cache_hit_pct']:.2f}",
                    f"{h2d / 1000:.1f}" if h2d is not None else r"\textemdash{}",
                ]
            )
    table(
        out / "tight-replay-metrics.tex",
        "Shared-prefix replay at c64 and 24,576 GPU KV tokens. TTFT, TPOT and E2E use "
        "medians unless marked P95. H2D time sums GPU-stream intervals. A dash denotes "
        "an absent transfer metric. An asterisk marks the reused Phase 4 result.",
        "clrrrrrrr",
        (
            "Round",
            "Configuration",
            "Req/s",
            "TTFT (s)",
            "P95 TTFT (s)",
            "TPOT (ms)",
            "E2E (s)",
            r"Hit (\%)",
            "H2D (s)",
        ),
        rows,
    )


def secondary(points, out):
    values = {
        (r["workload"], int(r["client_cap"]), int(r["kv_cap"]), r["variant"]): float(
            r["output_tokens_s"]
        )
        for r in points
    }
    rows = [
        [
            label,
            client,
            f"{cap:,}",
            *[f"{values[(workload, client, cap, v)]:,.0f}" for v in VARIANTS],
        ]
        for workload, label in (
            ("multiturn", "Multi-turn"),
            ("generation", "Generation-heavy"),
        )
        for client, cap in ((64, CAPS[0]), (16, CAPS[1]))
    ]
    table(
        out / "secondary-throughput.tex",
        "Output tokens/s for the two secondary workloads. Multi-turn throughput is total "
        f"tokens divided by the sum of the four turn durations. {VARIANT_NOTE}",
        "lrrrrrrrr",
        ("Workload", "Client cap", "KV tokens", *SHORT_LABELS),
        rows,
    )


def admission(admissions, out):
    rows = []
    for scope in ("all", "short restore"):
        for variant in (BUDGET, JOINT):
            r = next(
                r
                for r in admissions
                if (r["workload"], r["variant"]) == (scope, variant)
            )
            vals = [
                f"{int(float(r[k])):,}"
                for k in (
                    "regular_restore_tokens",
                    "restore_bypass_tokens",
                    "restore_deferrals",
                    "aged_restore_bypass_passes",
                )
            ]
            rows.append(
                [
                    "Timed campaign" if scope == "all" else "Short probe",
                    LABELS[variant],
                    *vals,
                ]
            )
    table(
        out / "restore-admission.tex",
        "Restore-admission events summed by scope. Deferrals count scheduler events and can "
        "include repeated attempts for the same request. Both policies took only age-qualified "
        "bypasses in these samples. The short probe is a diagnostic fixture.",
        "llrrrr",
        (
            "Scope",
            "Policy",
            "Ordinary tokens",
            "Bypassed tokens",
            "Deferrals",
            "Aged bypass passes",
        ),
        rows,
    )


def csv_dicts(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "tables")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = group_rows(read_csv(args.data / "phase5c_measurements.csv"))
    shared_replay(groups, args.output)
    tight_replay(groups, args.output)
    secondary(csv_dicts(args.data / "workload_throughput.csv"), args.output)
    admission(csv_dicts(args.data / "restore_admission.csv"), args.output)


if __name__ == "__main__":
    main()
