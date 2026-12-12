# CrowdNav — Code Challenge 3

## Strategy overview

The adaptation strategy is a trained Soft Actor-Critic (SAC) policy that sets CrowdNav's rerouting interval. Its goal is to lower both the median trip overhead and the routing cost (the number of routes computed per run) below the course baseline.

| Routing parameter | How it is set | Value |
| --- | --- | --- |
| `re_route_every_ticks` | Chosen by the SAC actor every 500 ticks | 80–100 ticks (starts at 90) |
| `freshness_cut_off_value` | Fixed | 1,000 ticks |
| `route_random_sigma` | Fixed | 0 |
| All other knobs | Unchanged | Current values, including `total_car_counter` |

Every command sends all nine knobs. It uses the configuration currently reported by CrowdNav, with the decided values on top, so the scenario's car count is never changed.

### Why these settings

Before training, fixed configurations were compared against the baseline on ten scenarios with road closures and car-count changes:

- **Routing cost** falls roughly as `1 / interval`. At an interval of about 90, a run computes 10–20% fewer routes than the baseline in every scenario. Below about 80 the margin disappears in heavier scenarios.
- **Freshness cut-off.** Values of 1,000 ticks or more clearly beat the baseline's choices (200–900), mostly by removing very slow trips. Short cut-offs (300) were the worst.
- **Median trip overhead** is the hard part: it moves by only a few hundredths across all knobs, and the per-run noise is about 0.05. Removing the router's random cost noise (`route_random_sigma = 0`) consistently helped the faster half of the trips and never hurt.
- **Other knobs** (exploration, `edge_average_influence`, `max_speed_and_length_factor`) showed no benefit or made the median worse.

The actor therefore controls the one knob with a clear trade-off, inside the range that keeps both objectives below the baseline. The two-knob policies we trained also chose cut-offs outside the range shown to be safe.

## Adaptation process

The strategy follows the UPISAS MAPE-K loop:

- **Monitor:** read `car_stats` and the current configuration on every new simulation step.
- **Analyze:** every 500 ticks, build a 5-feature state from monitored data only:
  1. the window's mean trip overhead, recovered from CrowdNav's cumulative average and trip count;
  2. its relative change against the previous three windows;
  3. the number of driving cars;
  4. the change in that number over the window;
  5. the interval currently in force.
- **Plan:** the frozen SAC actor (two hidden ReLU layers, deterministic tanh output) maps the state to an interval, on a log scale between 80 and 100.
- **Execute:** send the full configuration and check that CrowdNav applied it, retrying up to three times.

The first command sets the start configuration (interval 90, cut-off 1,000, σ = 0). If the model cannot be loaded, or any step fails, the strategy keeps the current setting and continues. Monitoring, analysis and execution never raise, so the run is not interrupted.

### Training

- **Algorithm:** Stable-Baselines3 SAC with 3-step returns (γ = 0.95), so each decision is also credited with the effects of routing over the next ~1,500 ticks.
- **Episodes:** each episode is a full 10,000-tick run on a separate, freshly started CrowdNav stack. Scenarios are randomised: road closures (half of them on the most heavily used roads), reopenings, and car-count changes between 600 and 1,100. Training ran for 48 episodes (912 decisions), six in parallel, after a scripted warm-up across the interval range.
- **Reward** per 500-tick window:

  `−(median trip overhead of the window ÷ 2.1) − 3 · max(0, routes ÷ budget − 1)`

  The routes are counted exactly in training. The budget is 125% of the baseline's measured route rate per car-tick, multiplied by the number of cars and ticks in the window. The median term matches the graded statistic; the hinge term only penalises windows that overspend routes.
- **Export:** the trained actor is exported to `models/cc3_sac.json` and evaluated in plain Python. Exported and trained actions agree to within 3·10⁻⁷ on 1,000 test states.

The training and evaluation code is in `sac/` (see `sac/README.md`). It is not needed to run the strategy.

## Execution

Place the release files in the course UPISAS checkout:

```text
UPISAS/
├── run_challenge.py
├── models/
│   └── cc3_sac.json
└── UPISAS/
    ├── exemplars/
    │   └── crowdnav.py
    └── strategies/
        ├── cc3_strategy.py
        └── cc3_baseline.py
```

With a fresh CrowdNav simulation running, from the checkout root:

```sh
python run_challenge.py
```

No arguments are required.

- **Strategy:** `CC3Strategy` with `models/cc3_sac.json`.
- **Endpoint:** `http://localhost:8080` by default; set `CROWDNAV_ENDPOINT` to change it.
- **Stopping:** the runner performs one run and stops at the first observed step at or beyond 10,000. It does not start or restart the simulator.
- **Baseline:** `python run_challenge.py --strategy baseline` runs the course baseline (`cc3_baseline.py`, unmodified) on a separate fresh simulation. The default strategy does not need that file.

No machine-learning libraries are needed at run time.

## Local evaluation

The evaluation uses five seeds (2007–2011) that were not used in training; they were also used to confirm keeping σ = 0 and to accept this model. All strategies were run on the same ten generated scenarios with the same seeds. Each scenario's values are averages over the five per-run medians and route counts.

| Scenario | Baseline median | SAC median | Difference | Baseline routes | SAC routes | Difference | Both lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| gen-1 | 2.293 | 2.272 | −0.021 | 41,415 | 32,463 | −22% | yes |
| gen-2 | 2.105 | 2.122 | +0.017 | 38,703 | 31,624 | −18% | no |
| gen-3 | 2.121 | 2.103 | −0.018 | 32,805 | 28,867 | −12% | yes |
| gen-4 | 2.043 | 2.022 | −0.021 | 33,201 | 29,170 | −12% | yes |
| gen-5 | 2.101 | 2.064 | −0.037 | 34,009 | 30,416 | −11% | yes |
| top-1 | 2.239 | 2.228 | −0.011 | 39,305 | 33,291 | −15% | yes |
| top-2 | 2.167 | 2.148 | −0.019 | 38,853 | 31,724 | −18% | yes |
| top-3 | 2.079 | 2.030 | −0.048 | 36,193 | 30,817 | −15% | yes |
| top-4 | 2.170 | 2.149 | −0.021 | 41,382 | 33,222 | −20% | yes |
| top-5 | 2.087 | 2.066 | −0.022 | 37,189 | 29,639 | −20% | yes |

Overall:

- **Median overhead:** 2.120 against the baseline's 2.140, lower in 36 of 50 paired runs.
- **Routes:** 31,123 against 37,306, lower in every scenario.
- **Fixed-setting comparison:** the fixed configuration (interval 90, cut-off 1,000, σ = 0) scored the same, also 9 of 10 scenarios. The policy behaves almost constantly (intervals of 87–100).

On the assignment's own test scenario, over ten seeds (2007–2016), the SAC strategy's median was 2.071 against the baseline's 2.098 (lower in 8 of 10 runs), with 16% fewer routes. Split into two groups of five seeds, as in grading, both groups pass.

Splitting the runs into 1,000-tick slices shows where the median advantage comes from. It is earned while the baseline is searching: during its initial trials of five random configurations (ticks 0–3,000), some with short cut-offs or very short intervals, and again after the car count changes, when it searches anew. Once the baseline has settled on its best configuration, the two are level.

The routing-cost reduction holds in every scenario and seed set we tested. The median margin is smaller than the run-to-run noise of a single run (about 0.04), so each scenario is passed with a probability of about 80%. On an earlier set of fresh seeds (2004–2006), a policy of the same kind passed 6 of 10 scenarios with a margin close to zero, so the number of passed scenarios can vary between evaluations.
