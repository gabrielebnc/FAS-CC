# CrowdNav — Code Challenge 2

## Strategy overview

The adaptation strategy uses a trained Soft Actor-Critic (SAC) policy, **SAC-500t-360**, to reduce trip overhead while maintaining throughput under changing traffic conditions.

| Routing parameter | Range | Initial value |
| --- | --- | --- |
| `exploration_percentage` | 0–10% | 0% |
| `re_route_every_ticks` | 10–150 ticks | 10 ticks |

The freshness cutoff is fixed at 1,000 ticks. Each configuration update includes all nine knobs and preserves the remaining parameters, including `total_car_counter`.

## Adaptation process

The strategy follows the UPISAS MAPE-K loop:

- **Monitor:** Retrieve traffic statistics and current configurations with a polling interval of 0.05 seconds.
- **Analyze:** Construct an 11-feature observation using approximately 600 ticks of monitoring data. The features include estimated median trip overhead, completion rate, active population, overhead and population trends, and the current and previous two routing parameter pairs.
- **Plan:** Use the trained SAC actor to select the routing parameters.
- **Execute:** Apply the configuration through the CrowdNav exemplar.

The initial configuration is applied at startup. SAC decisions are scheduled every 500 ticks, starting at tick 1,000, provided sufficient monitoring data is available. Median trip overhead is estimated from cumulative overhead averages and completed-trip counts.

### Training

The policy was trained on 360 decision windows. The reward penalizes normalized mean trip overhead and low throughput. Up to three consecutive rewards are combined with weights of 1, 0.95 and 0.9025 to account for delayed routing effects. Deployment uses the saved actor weights for deterministic inference without further training.

## Execution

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

A fresh CrowdNav simulation must be available before execution. For local testing, an existing CrowdNav container can be restarted with:

```sh
docker restart crowdnav
```

Run the following command from the UPISAS checkout root:

```sh
python run_challenge.py
```

No command-line arguments are required. The default strategy is `CC2Strategy`, using `models/sac_500t_360.json`. The default endpoint is `http://localhost:8080` and can be changed through the `CROWDNAV_ENDPOINT` environment variable.

The runner executes one simulation run and stops at the first observed tick at or beyond 10,000. It does not start or restart the simulator. No manual restart is required when the grading environment manages CrowdNav.

The official baseline can be executed on a separate fresh simulation with:

```sh
python run_challenge.py --strategy baseline
```

No additional machine-learning libraries or modifications to the standard CrowdNav simulator are required.

## Local evaluation

The SAC policy was evaluated against the official baseline and a fixed strategy using the initial SAC configuration. The alternative scenario introduces different road disruptions, event timings and population changes. Both scenarios use the same trained policy.

| Scenario | Runs per strategy | Baseline median | Fixed median | SAC median | Reduction vs. baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original test scenario | 5 | 2.3667 | 2.1204 | 2.1410 | 9.54% |
| Alternative scenario | 3 | 2.2670 | 2.0566 | 2.0397 | 10.03% |

The results represent averages of exact per-run trip overhead medians. Shorter decision intervals and faster polling did not improve the average median, so the original deployment settings were retained.

The local experiments used unpaired random seeds and simulator-side CSV logging to collect individual trip overheads through the first observed tick at or beyond 10,000. The submitted strategy does not depend on this logging. The results are not official grading results, and the advantage over the fixed strategy remains inconclusive.
