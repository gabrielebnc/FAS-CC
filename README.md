# CrowdNav — Code Challenge 2

## Strategy overview

Our solution uses a trained Soft Actor-Critic (SAC) policy, **SAC-500t-360**, to reduce trip overhead while maintaining throughput under changing traffic conditions.

The strategy adapts two routing parameters:

| Parameter | Range | Initial value |
| --- | --- | --- |
| `exploration_percentage` | 0–10% | 0% |
| `re_route_every_ticks` | 10–150 ticks | 10 ticks |

The freshness cutoff is fixed at 1,000 ticks. All nine knobs are sent with each update, preserving the current values of the remaining parameters, including `total_car_counter`.

## How the strategy works

The SAC policy is integrated into the UPISAS MAPE-K loop:

- **Monitor:** Collect traffic statistics and current configurations through the CrowdNav exemplar every 0.05 seconds (polling interval).
- **Analyze:** Build an 11-feature observation from approximately 600 ticks of monitoring data: estimated median trip overhead and its trend, completion rate, active population and its trend, and the current and previous two routing parameter pairs.
- **Plan:** Use the trained actor to select the exploration percentage and rerouting interval.
- **Execute:** Apply the selected settings through the CrowdNav exemplar.

The initial configuration is applied at startup. SAC decisions begin at tick 1,000 and are scheduled every 500 ticks thereafter, provided sufficient monitoring data is available. The median is estimated from trip counts and cumulative overhead averages because the standard monitoring interface does not expose individual trip overheads.

### Training

The policy was trained on 360 decision windows. Its reward penalizes normalized mean trip overhead and low throughput. To account for delayed routing effects, training combines up to three consecutive rewards with weights of 1, 0.95 and 0.9025. During deployment, the actor uses the saved weights for deterministic inference without further training.

## How to run

Place the release files in the existing course UPISAS checkout:

```text
UPISAS/
├── run_challenge.py
├── models/
│   └── sac_500t_360.json
└── UPISAS/
    ├── exemplars/
    │   └── crowdnav.py
    └── strategies/
        ├── cc2_strategy.py
        └── cc2_baseline.py
```

Start CrowdNav with a fresh simulation before executing the strategy. For local testing, if the CrowdNav container is already running, restart it with:

```sh
docker restart crowdnav
```

From the UPISAS checkout root, run:

```sh
python run_challenge.py
```

**No command-line arguments are required.** The default strategy is `CC2Strategy`, using `models/sac_500t_360.json` and the endpoint `http://localhost:8080`. The endpoint can optionally be changed through the `CROWDNAV_ENDPOINT` environment variable.

The runner waits for a fresh, progressing simulation and stops at the first observed tick at or beyond 10,000. It does not start or restart CrowdNav itself and executes one run per invocation. When the grading environment manages the simulator, no manual restart is needed.

To run the official baseline instead, use a separate fresh simulation:

```sh
python run_challenge.py --strategy baseline
```

No additional machine-learning libraries or modifications to the standard CrowdNav simulator are required.

## Local evaluation

We compared SAC with the official baseline and a fixed strategy using SAC's initial configuration. The alternative scenario changes the timing and location of road disruptions and includes both population increases and decreases. The same trained model was used in both scenarios.

| Scenario | Runs per strategy | Baseline median | Fixed median | SAC median | Reduction vs. baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original test scenario | 5 | 2.3667 | 2.1204 | 2.1410 | 9.54% |
| Alternative scenario | 3 | 2.2670 | 2.0566 | 2.0397 | 10.03% |

Results are averages of exact per-run trip overhead medians. Shorter decision intervals and faster polling did not improve the average median, so we retained the original deployment settings.

These are local experiments with unpaired random seeds, not official grading results. Individual trip overheads were collected through local simulator-side CSV logging, which is not required by the submitted strategy. Runs include trips through the first observed tick at or beyond 10,000. SAC consistently outperformed the baseline in these experiments, but its advantage over the fixed strategy remains inconclusive.
