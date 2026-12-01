"""Render vector PDFs and 300 DPI PNGs from the Phase 6A tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from analyze import (  # noqa: E402
    BUDGET,
    CAPS,
    CONTROL,
    HERE,
    JOINT,
    LABELS,
    VARIANTS,
    group_rows,
    read_csv,
)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

INK, MUTED, GRID = "#1e2530", "#53616e", "#e1e6eb"
COLORS = dict(
    zip(VARIANTS, ("#394552", "#2274a5", "#946030", "#c44e0a", "#7861a1", "#007e69"))
)
MARKERS = dict(zip(VARIANTS, ("s", "o", "^", "D", "v", "P")))
LINES = dict(zip(VARIANTS, ("--", "-", ":", "-.", "--", "-")))
WIDTH_COLORS = {4: "#bdd7ec", 6: "#83acce", 8: "#397eae", 16: "#d9e1e7"}
REGIMES = ("c64 / 24,576 KV", "c16 / 45,056 KV")
REGIME_POINTS = ((64, CAPS[0]), (16, CAPS[1]))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#adb7c0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
    }
)


def save(fig, output, stem):
    fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(output / f"{stem}.png")
    plt.close(fig)


def series(ax, variant, x, y):
    return ax.plot(
        x,
        y,
        label=LABELS[variant],
        color=COLORS[variant],
        marker=MARKERS[variant],
        ms=4.6 if variant == JOINT else 3.8,
        lw=1.9 if variant == JOINT else 1.3,
        ls=LINES[variant],
    )[0]


def panel(ax, label, title, *, grid="y"):
    ax.set_title(f"({label}) {title}", loc="left", pad=6)
    ax.grid(axis=grid)


def shared_prefix(groups, output):
    fig, axs = plt.subplots(
        2, 2, figsize=(7.15, 4.55), sharex=True, sharey=True, layout="constrained"
    )
    legend = None
    for index, (cap, phase) in enumerate(
        (cap, phase) for cap in CAPS for phase in ("population", "replay")
    ):
        ax = axs.flat[index]
        panel(ax, "abcd"[index], f"{phase.capitalize()}, {cap:,} KV tokens")
        handles = []
        for variant in VARIANTS:
            values = [
                groups[("shared", c, cap, 1, phase)][variant]["output_tokens_s"]
                for c in (4, 16, 64)
            ]
            handles.append(series(ax, variant, range(3), values))
            if cap == CAPS[0]:
                value = groups[("shared", 64, cap, 2, phase)][variant][
                    "output_tokens_s"
                ]
                ax.plot(
                    (2, 2.16),
                    (values[-1], value),
                    color=COLORS[variant],
                    lw=0.6,
                    alpha=0.65,
                )
                ax.plot(
                    2.16,
                    value,
                    marker=MARKERS[variant],
                    ms=4.0,
                    mfc="white",
                    mec=COLORS[variant],
                    ls="none",
                )
        if legend is None:
            legend = handles
        ax.grid(axis="y")
        ax.set_ylim(0, 1500)
        ax.set_xlim(-0.16, 2.32)
        ax.set_xticks(range(3), ("4", "16", "64"))
        ax.yaxis.set_major_locator(MultipleLocator(400))
        if index % 2 == 0:
            ax.set_ylabel("Output tokens/s")
        if index >= 2:
            ax.set_xlabel("Client concurrency cap")
    legend.append(
        Line2D(
            [],
            [],
            label="Second round",
            marker="o",
            color=MUTED,
            mfc="white",
            ls="none",
        )
    )
    fig.legend(handles=legend, loc="outside upper center", ncol=4)
    save(fig, output, "shared-prefix-throughput")


def multiturn(groups, output):
    fig, axs = plt.subplots(
        2, 2, figsize=(7.15, 4.6), sharex=True, layout="constrained"
    )
    fields = ("output_tokens_s", "cache_hit_pct")
    legend = None
    for i, (client, cap) in enumerate(REGIME_POINTS):
        for j, field in enumerate(fields):
            ax = axs[i, j]
            panel(ax, "abcd"[2 * i + j], REGIMES[i])
            points = [
                groups[("multiturn", client, cap, 1, f"turn-{n}")] for n in range(1, 5)
            ]
            handles = [
                series(ax, v, range(1, 5), [point[v][field] for point in points])
                for v in VARIANTS
            ]
            if legend is None:
                legend = handles
            ax.set_xticks(range(1, 5))
            ax.set_xlim(0.85, 4.15)
            if j == 0:
                ax.set(ylim=(0, 1100), ylabel="Output tokens/s")
                ax.yaxis.set_major_locator(MultipleLocator(250))
            else:
                ax.set(ylim=(0, 100), ylabel="Prompt tokens reused")
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
                ax.yaxis.set_major_locator(MultipleLocator(25))
            if i == 1:
                ax.set_xlabel("Turn")
    fig.legend(handles=legend, loc="outside upper center", ncol=3)
    save(fig, output, "multi-turn-tradeoff")


def generation(groups, output):
    fig, axs = plt.subplots(
        1, 2, figsize=(7.15, 2.9), sharey=True, layout="constrained"
    )
    for j, (field, title) in enumerate(
        (
            ("output_tokens_s", "Output tokens/s"),
            ("p95_tpot_ms", "P95 TPOT (ms)"),
        )
    ):
        ax = axs[j]
        panel(ax, "ab"[j], title, grid="x")
        for i, variant in enumerate(VARIANTS):
            values = [
                groups[("generation", c, k, 1, "measure")][variant][field]
                for c, k in REGIME_POINTS
            ]
            ax.plot(values, [i, i], color=COLORS[variant], lw=0.8, alpha=0.7)
            for value, marker in zip(values, ("o", "^")):
                ax.plot(
                    value, i, marker=marker, color=COLORS[variant], ls="none", ms=5.5
                )
        ax.set_xlim(left=0)
    axs[0].set_yticks(range(6), [LABELS[v] for v in VARIANTS])
    axs[0].set_ylim(5.5, -0.5)
    fig.legend(
        handles=[
            Line2D([], [], label=label, marker=m, color=INK, ls="none")
            for label, m in zip(REGIMES, ("o", "^"))
        ],
        loc="outside upper center",
        ncol=2,
    )
    save(fig, output, "generation-heavy")


def mechanisms(groups, admissions, output):
    fig, axs = plt.subplots(1, 2, figsize=(7.15, 3.25), layout="constrained")
    left, right = axs
    panel(left, "a", "Tight c64 replay", grid="x")
    labels = []
    widths_plotted = set()
    for r in (1, 2):
        for v in (CONTROL, BUDGET, JOINT):
            labels.append(f"{LABELS[v]}, R{r}")
            widths = json.loads(
                groups[("shared", 64, CAPS[0], r, "replay")][v][
                    "verify_width_step_counts"
                ]
            )
            total = sum(widths.values())
            start = 0
            for w, n in sorted(widths.items(), key=lambda item: int(item[0])):
                w = int(w)
                widths_plotted.add(w)
                share = 100 * n / total
                left.barh(
                    len(labels) - 1,
                    share,
                    left=start,
                    height=0.67,
                    color=WIDTH_COLORS[w],
                    edgecolor="white",
                )
                if share >= 9:
                    left.text(
                        start + share / 2,
                        len(labels) - 1,
                        f"{share:.0f}%",
                        va="center",
                        ha="center",
                        fontsize=7,
                        color="white" if w <= 8 else INK,
                    )
                start += share
    left.set_yticks(range(len(labels)), labels)
    left.set_ylim(len(labels) - 0.4, -0.6)
    left.set(xlim=(0, 100), xlabel="Share of decode-batch steps")
    left.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    left.legend(
        handles=[
            Line2D(
                [],
                [],
                label=f"Width {w}",
                marker="s",
                ms=8,
                color=WIDTH_COLORS[w],
                ls="none",
            )
            for w in sorted(widths_plotted)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
    )

    panel(right, "b", "Within-budget restores", grid="x")
    selected = [r for r in admissions if r["workload"] in ("all", "short restore")]
    selected.sort(
        key=lambda r: (r["scope"] != "Phase 5C timed", VARIANTS.index(r["variant"]))
    )
    labels = []
    for i, r in enumerate(selected):
        normal, bypass = (
            int(float(r[k]))
            for k in ("regular_restore_tokens", "restore_bypass_tokens")
        )
        total = normal + bypass
        share = 100 * normal / total
        scope = "Timed" if r["workload"] == "all" else "Short probe"
        policy = "budget" if r["variant"] == BUDGET else "joint"
        labels.append(f"{scope} / {policy}")
        right.barh(i, share, height=0.55, color=COLORS[r["variant"]])
        right.text(share + 0.23, i, f"{share:.2f}%", va="center", ha="left", fontsize=7)
    right.set_yticks(range(len(labels)), labels)
    right.set_ylim(len(labels) - 0.4, -0.6)
    right.set(xlim=(0, 10.5), xlabel="Share of charged tokens")
    right.set_xticks(range(0, 11, 2))
    right.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    save(fig, output, "policy-mechanisms")


def transfer_variability(phase4, phase5c, output):
    fig, axs = plt.subplots(1, 2, figsize=(7.15, 2.85), layout="constrained")
    groups4, groups5 = group_rows(phase4), group_rows(phase5c)
    groups = [groups4[("shared", 64, CAPS[0], 1, "replay")]] + [
        groups5[("shared", 64, CAPS[0], rnd, "replay")] for rnd in (1, 2)
    ]
    panel(axs[0], "a", "Replay throughput")
    handles = [
        series(axs[0], v, range(3), [g[v]["output_tokens_s"] for g in groups])
        for v in ("dynamic", CONTROL)
    ]
    axs[0].set(ylim=(0, 560), ylabel="Output tokens/s")
    panel(axs[1], "b", "CPU-to-GPU transfer time")
    seconds = [g[CONTROL]["h2d_gpu_stream_ms"] / 1000 for g in groups]
    bars = axs[1].bar(range(3), seconds, color=COLORS[CONTROL], width=0.5)
    axs[1].bar_label(bars, fmt="%.1f", padding=3, fontsize=7.5)
    axs[1].set(ylim=(0, 90), ylabel="GPU-stream time summed (s)")
    for ax in axs:
        ax.set_xticks(range(3), ("Phase 4", "5C round 1", "5C round 2"))
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    save(fig, output, "transfer-variability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    phase4 = list(read_csv(args.data / "phase4_measurements.csv"))
    phase5c = list(read_csv(args.data / "phase5c_measurements.csv"))
    groups = group_rows(phase5c)
    with (args.data / "restore_admission.csv").open(newline="") as stream:
        admissions = list(csv.DictReader(stream))
    shared_prefix(groups, args.output)
    multiturn(groups, args.output)
    generation(groups, args.output)
    mechanisms(groups, admissions, args.output)
    transfer_variability(phase4, phase5c, args.output)


if __name__ == "__main__":
    main()
