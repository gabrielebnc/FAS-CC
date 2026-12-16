# CrowdNav — Code Challenge 3

## Strategy overview

The adaptation strategy uses a trained Soft Actor-Critic (SAC) policy to reduce both the median trip overhead and the routing cost under changing traffic conditions.

| Routing parameter | Range | Initial value |
| --- | --- | --- |
| `re_route_every_ticks` | 60–130 ticks | 90 ticks |
| `freshness_cut_off_value` | 200–1,000 ticks | 600 ticks |

`route_random_sigma` is fixed at 0. Each configuration update includes all nine knobs and preserves the remaining parameters, including `total_car_counter`.

## Adaptation process

The strategy follows the UPISAS MAPE-K loop:

- **Monitor:** Retrieve traffic statistics and current configurations with a polling interval of 0.03 seconds.
- **Analyze:** Construct an 8-feature observation from the last 200 ticks of monitoring data, compared with the 600 ticks before them. The features include mean trip overhead, throughput per driving car, their trends, the active population and its change, and the current routing parameters.
- **Plan:** Use the trained SAC actor to select the routing parameters.
- **Execute:** Apply the configuration through the CrowdNav exemplar.

The initial configuration is applied at startup. SAC decisions are scheduled every 100 ticks, starting at tick 200. Mean trip overhead is recovered from cumulative overhead averages and completed-trip counts.

### Training

The policy was trained on about 4,100 decision windows from randomized scenarios with population changes, single and repeated road closures, and combinations of both. The reward penalizes the normalized median trip overhead of each 100-tick window and routing above a budget about 10% below the baseline's route rate. Five-step returns (γ = 0.99) account for delayed routing effects. Deployment uses the saved actor weights for deterministic inference without further training.

## Execution

Place the release files in the existing course UPISAS checkout:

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

A fresh CrowdNav simulation must be available before execution. For local testing, an existing CrowdNav container can be restarted with:

```sh
docker restart crowdnav
```

Run the following command from the UPISAS checkout root:

```sh
python run_challenge.py
```

No command-line arguments are required. The default strategy is `CC3Strategy`, using `models/cc3_sac.json`. The default endpoint is `http://localhost:8080` and can be changed through the `CROWDNAV_ENDPOINT` environment variable.

The runner executes one simulation run and stops at the first observed tick at or beyond 10,000. It does not start or restart the simulator. No manual restart is required when the grading environment manages CrowdNav.

The official baseline can be executed on a separate fresh simulation with:

```sh
python run_challenge.py --strategy baseline
```

No additional machine-learning libraries or modifications to the standard CrowdNav simulator are required.

## Local evaluation

The SAC policy was evaluated against the official baseline and a fixed strategy using the policy's typical configuration (interval 91 ticks, cut-off 700 ticks). The test scenario is the assignment's. The other scenarios combine population changes with road closures and reopenings: two generated like the test scenario, two on the most heavily used roads, and one with heavy load (up to 1,400 cars). All scenarios use the same trained policy.

| Scenario | Runs per strategy | Baseline median | Fixed median | SAC median | Reduction vs. baseline | Baseline routes | SAC routes | Reduction vs. baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original test scenario | 5 | 2.0740 | 2.0786 | 2.0764 | −0.11% | 39,143 | 31,948 | 18.4% |
| Generated scenario 1 | 5 | 2.1764 | 2.1053 | 2.1119 | 2.96% | 40,797 | 32,041 | 21.5% |
| Generated scenario 2 | 5 | 2.0494 | 2.0131 | 2.0065 | 2.09% | 35,933 | 29,908 | 16.8% |
| Busy-roads scenario 1 | 5 | 2.0904 | 2.0873 | 2.0472 | 2.07% | 37,397 | 31,625 | 15.4% |
| Busy-roads scenario 2 | 5 | 2.0757 | 2.0722 | 2.0915 | −0.76% | 38,038 | 30,115 | 20.8% |
| Heavy-load scenario | 5 | 2.6548 | 2.6663 | 2.6542 | 0.02% | 48,446 | 35,095 | 27.6% |

The results represent averages of exact per-run trip overhead medians and route counts. The routing cost was lower than the baseline's in every scenario; the median margin is small compared with the run-to-run variation.

The local experiments used paired random seeds and simulator-side logging to collect individual trip overheads and route counts through tick 10,000. The submitted strategy does not depend on this logging. The results are not official grading results, and the advantage over the fixed strategy remains inconclusive.
