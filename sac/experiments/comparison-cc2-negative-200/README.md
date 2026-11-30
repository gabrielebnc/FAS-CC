# Held-out CC2 comparison

Nine completed runs: three policies on each fresh seed 1501–1503, 10,000 ticks per run. See [settings](settings.json), [summary](results.json), [per-seed CSV](per_seed.csv), [paired differences](paired_comparison.csv), [phase measurements](phase_results.csv), [action log](sac_actions.csv) and [overhead evolution](overhead_evolution.csv).

The new and previous SAC actors are frozen and deterministic. All runs use freshness cutoff 1,000 and the literal 750-to-900-car CC2 scenario. Fixed routing uses 0% exploration / 10 ticks. Actor weights and settings are preserved under `submissions/`; individual run directories include controller code, Docker metadata and raw trip records.

[Overhead PNG](overhead_comparison.png) · [Completed-trips PNG](completed_trips_comparison.png)

Plots average the three per-seed curves. Median curves use exact trip medians, rather than a median reconstructed from cumulative means. The red shading marks corridor slowdown (3,000–7,000), and the dotted line marks population increase (2,000). PNGs are 1,200 × 1,200 pixels.

Run from the repository's `sac/` directory with Docker and training/analysis requirements installed:

```sh
python experiments/comparison-cc2-negative-200/evaluate.py
```

Completed `metrics.json` files are reused. Use a new directory and fresh seeds for an independent stochastic repetition. The script audits scenario events, horizon and fixed cutoff, then writes reports and plots. The underlying run harness waits inside the background worker; no interactive monitoring is needed.
