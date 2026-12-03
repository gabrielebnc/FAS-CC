# CrowdNav Code Challenge 2

## Description of the model

**SAC-500t-360-2000_5** is a Soft Actor-Critic policy trained on 360 decision windows. It makes a decision every 500 simulation ticks, starting at tick 1,000. The actor outputs two routing parameters.

- `exploration_percentage` from 0% to 10% of vehicles.
- `re_route_every_ticks` from 10 to 150 ticks, rounded to the nearest integer.

The controller starts at 0% exploration and reroutes every 10 ticks. Local tuning led to two fixed routing settings that the controller applies from startup.

- `freshness_cut_off_value = 2000` keeps measured travel times eligible for use for up to 2,000 ticks.
- `average_edge_duration_factor = 0.5` sets the weight of measured edge travel times in the routing cost.

Each command sends all nine knobs, copying the scenario's car target and unrelated settings from CrowdNav.

Deployment loads the frozen actor from the JSON checkpoint and runs deterministic inference in Python. The critic, reward calculation, and training libraries are used only during training. The strategy needs only the dependencies already installed with UPISAS.

Every decision uses roughly 600 ticks of monitoring data. The actor observes recent trip overhead and its trend, trip completion rate, active population and its trend, and the current and previous two pairs of routing settings. The standard monitor exposes a cumulative average and a trip count. The strategy reconstructs the overhead added between snapshots, assigns the batch mean to each trip in that batch, and takes the median of those estimates. A single completion between snapshots yields its individual overhead.

### Delayed effects

Trips contribute to the reward in the window where they finish, even if they started under an earlier configuration. The reward penalizes normalized mean overhead and low throughput. During training, the critic combines up to three consecutive rewards with weights of 1, 0.95, and 0.9025. This lets later completions influence how it values an earlier action over roughly 1,500 ticks. At deployment, the actor receives the two preceding routing settings alongside the current pair, giving it context for trips that span multiple decisions.

We will explain the reasoning behind this approach and show how the training logic works in the code interview and implementation report.

## How to run the model

Place the submission files in the existing course UPISAS checkout with CrowdNav running and a fresh simulation available.

```text
UPISAS/
├── run_challenge.py
├── models/
│   └── sac_500t_360_2000_5.json
└── UPISAS/
    ├── exemplars/
    │   └── crowdnav.py
    └── strategies/
        ├── cc2_baseline.py
        └── cc2_strategy.py
```

Run the strategy from the checkout root.

```sh
python run_challenge.py
```

Select the course baseline with `--strategy baseline`.
