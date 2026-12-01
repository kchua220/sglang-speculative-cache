# Phase 6A analysis bundle

The scripts read the preserved local Phase 4, Phase 5C, and short-restore preflight archives. They use CPU-only file processing and write derived files here.

## Rebuild

Use Python 3.12. Only figure rendering requires third-party packages. The requirements pin the versions used to generate the figures. A GitHub checkout can render the checked-in data with the final two commands. Run `analyze.py` when the local raw archives are available.

```bash
analysis=experiments/joint-dflash-hicache/analysis
python3.12 -m venv /tmp/joint-dflash-analysis-env
/tmp/joint-dflash-analysis-env/bin/python -m pip install -r "$analysis/requirements.txt"
/tmp/joint-dflash-analysis-env/bin/python "$analysis/analyze.py"
/tmp/joint-dflash-analysis-env/bin/python "$analysis/plot.py"
/tmp/joint-dflash-analysis-env/bin/python "$analysis/make_tables.py"
```

Set `--phase4`, `--phase5c`, and `--preflight` on `analyze.py` if the archives are elsewhere. Each script accepts `--output`. The renderers accept `--data` for an alternate analysis data directory. The LaTeX tables use `\usepackage{booktabs}` and are ready to include with `\input{}`.

## Evidence and comparison rules

- Phase 4 contributes 28 valid measured phases from 14 cells. The audit retains the failed 49,152-token attempt as an exclusion. It reported 47,586 effective tokens and had no measured performance output.
- Phase 5C contains 144 measured phases from 66 cells. Six Phase 4 static configurations without HiCache are reused in the primary matrix and identified by source. Independent cross-campaign comparisons use fresh Phase 5C observations only. The short-restore preflight supplies separate diagnostic admission counts.
- Shared prefix crosses c4/c16/c64 with both GPU KV caps. Multi-turn and generation-heavy test c64 at 24,576 tokens and c16 at 45,056 tokens. Shared population and replay are reported separately. Only the tight c64 shared-prefix point has a same-seed second round.
- Each paired row holds the workload, phase, seed, fixture, concurrency cap, GPU KV capacity, and output length constant. A positive relative difference means a larger number for the candidate. Lower is preferable for latency and transfer time. The analysis uses percentage-point differences for cache-hit rates and geometric means of observed ratios for positive-scale metrics. The descriptive contrast table shows all observed rounds and first-round-only shared-prefix results. It reports observation counts and ranges.
- Multi-turn overall throughput divides total tokens by summed turn durations. Individual turn latency quantiles remain separate. Width distributions count executed decode-batch steps. Static policies have a fixed width marker and no invented step count.
- H2D restore and D2H backup byte, batch, and time deltas come from raw Prometheus snapshots surrounding each phase. GPU-stream time can include gaps between copy submissions and excludes time before the recorded stream intervals. Stream-time sums may overlap other work. Active GB/s divides bytes by this summed time. Host hit counts and charged restore amounts use different accounting boundaries.
- Empty values indicate missing or inapplicable telemetry. Physical restore traffic is zero when HiCache is disabled. Pairwise traffic deltas use that structural zero, and relative changes from zero remain empty. The detailed files preserve the raw counter availability. Deferrals count scheduler events, so a single request may contribute more than once.

## Outputs

| Path | Contents |
|---|---|
| `data/phase4_measurements.csv`, `data/phase5c_measurements.csv` | Complete phase-level metrics, provenance, and derived transfer rates |
| `data/phase4_matched_effects.csv`, `data/phase5c_matched_effects.csv` | Matched absolute and relative differences over all available configuration pairs |
| `data/contrast_summary.csv` | Compact summaries of the width, HiCache, restore-budget, and joint contrasts |
| `data/cross_campaign.csv`, `data/same_seed_repeats.csv` | Historical versus fresh runs and within-campaign repeat variability |
| `data/workload_throughput.csv` | Rates and prompt-weighted cache reuse by cell |
| `data/width_distribution.csv`, `data/restore_admission.csv` | Decode-width histograms and admission counts |
| `data/audit.json` | Input hashes, fixture validation, exclusions, and row counts |
| `tables/` | Four LaTeX tables for shared replay, tight-cap latency and transfer, secondary workloads, and restore admission |
| `figures/` | Five figures in vector PDF and 300 DPI PNG |
| [Findings and attribution](findings.md) | Supported findings, hypotheses, limitations, and individual contributions |

## Figure placement

| Figure | Suggested placement | Caption context |
|---|---|---|
| Shared-prefix throughput | Main results | Show both GPU KV caps and both phases. Open markers indicate the second tight c64 round. The first-round static b16 curve uses the six Phase 4 baselines. |
| Multi-turn trade-off | Main results | The tighter c64 case has a turn-four reuse gain paired with lower throughput. These are fixed synthetic histories. |
| Policy mechanisms | Main results or ablation | The left panel shows the executed width share at tight c64 replay. The right panel shows ordinary admissions as a share of tokens charged to either controller. Timed and short-probe workloads differ. |
| Transfer variability | Threats to validity | Tight c64 shared-prefix replay. Dynamic + HiCache copied 38.09 GB in 83 batches in each of the three observations. The dynamic control without HiCache serves as a contemporaneous comparison. |
| Generation-heavy | Appendix or secondary results | Compare the two paired settings. Both runs use 512 output tokens per request and have effectively zero prefix reuse. |
