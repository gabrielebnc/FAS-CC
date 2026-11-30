# CrowdNav SAC checkpoints

## 200-window CC2 trial with negative median cost

This fresh trial uses the literal CC2 scenario in `wiki/cc2-grid.md`, with simulator seeds starting at 1301. The target increases from 750 to 900 at tick 2,000. Edges `2788#0`, `-2788#0`, `gneE35` and `-gneE35` are slowed to 1 m/s at tick 3,000 and restored to 25 m/s at tick 7,000. The scenario retains the supplied runtime-added-car trip clock behavior. Each episode lasts 10,000 ticks.

The user selected median overhead, fixed freshness cutoff 1,000 and actor rerouting bounds of 10–150 ticks. The two learned actions are exploration and rerouting. Exploration is linear, `0.1 * (u + 1) / 2`, across 0–10%. Rerouting uses the existing logarithmic interpolation with midpoint 60. The controller confirms the fixed cutoff before collecting observations and includes it in subsequent commands. All seven state features follow the previous median attempt.

The reward is `-median_after / overhead_scale - throughput_weight * max(0, 1 - completion_rate_after / rate_floor)`. The frozen overhead scale is 2.313854565302731. Empty windows receive the capped overhead cost of 30 divided by this scale plus the throughput penalty. Initial automatic entropy is 0.1. Standard SB3 critics consume the raw normalized action coordinates.

The first 32 transitions cover the Cartesian grid of exploration `{0, 0.01, 0.05, 0.1}` and rerouting `{10, 30, 60, 150}` twice, in shuffled passes. The normalized schedule is saved to `warmup_schedule.json` and restored on resume. Learning starts at transition 33 with batch size 32 and four gradient updates per transition, giving 672 updates after 200 windows.

Settlement is 2,400 ticks and the measurement interval is 600 ticks. Approximately 100 episodes and 1,000,000 simulation ticks collect 200 transitions. The background job audits median arithmetic, negative-overhead rewards, departure carryover, scenario events and fixed cutoff, then exports the actor. The full checkpoint is `experiments/sac-200-cc2-negative/checkpoint-000200/`, and the deployment bundle is `experiments/sac-200-cc2-negative-submission/`. Median deployment requires the trip-enabled CrowdNav API. Future comparisons should include fixed 0% exploration, 10-tick rerouting and cutoff 1,000, with both median and the published mean-based CC2 score reported.

[Full training and deployment settings](SAC_SETTINGS_cc2_negative_200.json) · [Job log](experiments/sac-200-cc2-negative.log) · [Job status](experiments/sac-200-cc2-negative-job.json)

The trial completed all 200 windows and 672 updates in 6 h 15 min. The exported model ID is `6ea549bd907d828098ca916ab77a9e06d5e0f7fc84db6d8daa6a4b81ad5aaef8`. Export passed 1,002 state checks with zero rounded-rerouting mismatches. Across 198 changed-routing windows, departure carryover was 0.217% and no window exceeded 8%.

Held-out evaluation is configured in `experiments/comparison-cc2-negative-200/`: three fresh seeds (1501–1503), 10,000 ticks each, comparing fixed 0% exploration / 10-tick rerouting, the previous median SAC-200 and this new SAC-200. All runs use freshness cutoff 1,000 and the literal 750-to-900-car CC2 scenario. Both SAC policies retain their exported weights, action mappings and timing; they start at 0% exploration / 60-tick rerouting. The fixed policy starts at 0% / 10. The previous actor preserves the initial cutoff 1,000. Whole-run median is primary; the published mean-based CC2 score, ordinary mean, p95, completed trips, complaints and teleports are reported separately. Several training choices and the training scenario changed together, so this comparison does not isolate a single change. The background evaluation generates 1,200-by-1,200 PNG plots of median overhead and completed trips, as well as per-seed, phase and action CSV logs.

## 200-window median-overhead attempt

This fresh attempt starts at simulator seed 801 and uses the same 10,000-tick population-and-corridor scenario. Settlement is 2,400 ticks after application confirmation, followed by a 600-tick measurement window containing all completed smart-car trips. The first decision is around tick 3,200. Two training transitions fit each episode, giving approximately 100 episodes and 1,000,000 simulation ticks for 200 windows.

The selected statistic is the exact median of individual trip overheads. It drives the reward, overhead state input and overhead-trend state input. Mean overhead remains a diagnostic. Median normalization is 2.313854565302731, calculated from 151,855 completed trips in the preceding training seeds 501–550. The seven inputs, corrected critic mapping, four gradient updates, initial automatic entropy 0.01, action ranges and throughput calibration are documented in the full settings file. A completed 200-window attempt has 672 gradient updates.

The bundled CrowdNav adds a run identifier and sequential trip index to trip events, and a read-only `GET /monitor/trips` endpoint returns the exact trip-count interval used by monitoring. The controller validates counts and sums before computing the median. The end boundary stays fixed while trip delivery catches up. Median deployment requires this updated CrowdNav API alongside the five-file actor bundle.

The 2,400-tick settlement is an empirical choice based on the blocked-road traces, whose virtual-boundary checks had 6.36% pooled departure carryover. Each new episode audits actual carryover and exact median arithmetic. The checkpoint will be saved to `experiments/sac-200-scenario-median/checkpoint-000200/`, with a deployable actor under `experiments/sac-200-scenario-median-submission/`.

[Full settings](SAC_SETTINGS_scenario_median_200.json) · [Normalization evidence](experiments/median-normalization-calibration.json) · [Training log](experiments/sac-200-scenario-median.log) · [Job status](experiments/sac-200-scenario-median-job.json)

The median attempt completed 200 windows and 672 updates across 100 episodes, seeds 801–900, totaling 1,000,000 simulation ticks. Export passed 1,002 parity checks with zero rounded-rerouting mismatches. Departure carryover was 2.28% across 194 changed-routing windows, and 15 windows exceeded 8%, giving 92.27% within the target. Its model ID is `747dba76a2a4177db71a9dde29df1098a3b91b40e0d29312ba59b1d26441eaac`. Fresh comparisons against fixed 0%/60 and the preceding mean-trained SAC-200 use seeds 1001–1003, ranking whole-run median overhead.

## 200-window disruption attempt with seven state inputs

The new attempt uses fresh weights, simulator seeds beginning at 501, and fresh 10,000-tick episodes. Every episode increases the target population from 750 to 1,000 at tick 2,000, blocks the central corridor at tick 3,000 and reopens it at tick 7,000. SUMO retains its 120-second teleport setting.

The seventh input is relative overhead change between consecutive completed measurement windows. Its first value in each episode is zero. The corrected critics collapse all nonpositive exploration outputs to the same zero-exploration input. Automatic entropy starts at 0.01, and four gradient updates follow each eligible transition. Warmup is 32 transitions and batch size is 32, giving 672 updates after 200 windows. Routing actions span 0–10% exploration and 30–150 rerouting ticks.

Settlement is provisionally 1,050 ticks, followed by 600 measurement ticks. Each episode writes an exact reward-window audit and departure carryover counts. Congestion may exceed the 8% carryover target. The relative-overhead reward and throughput penalty use all completed trips in their measurement windows. Input scales and throughput calibration are recorded in the full settings file.

The full checkpoint, replay buffer, optimizers, entropy and RNG states will be saved under `experiments/sac-200-scenario-trend/checkpoint-000200/`. The background job exports the three Python files, requirements and JSON actor to `experiments/sac-200-scenario-trend-submission/`. Further evaluation follows the user's next request. A later extension to 400 restores this checkpoint and collects 200 additional transitions on the next fresh seeds.

[Full training and deployment settings](SAC_SETTINGS_scenario_200.json) · [Job log](experiments/sac-200-scenario-trend.log) · [Job status](experiments/sac-200-scenario-trend-job.json)

This attempt completed 200 windows and 672 updates over 50 episodes, seeds 501–550, totaling 500,000 simulation ticks. The exported seven-input actor passed 1,002 parity checks with zero rounded-rerouting mismatches. Measured departure carryover was 11.37% across 198 changed-routing windows, and 140 of those windows exceeded 8%. The 1,050-tick settlement target requires further assessment against congestion. The checkpoint model ID is `d89305cefe2f924ddf6c01483755a6df253f25945669d59b6c852fda9d810074`.

| Setting | Original SAC | Lower entropy and shorter wait |
| --- | --- | --- |
| Full training and deployment settings | [Original settings](experiments/sac-200-native/SAC_SETTINGS.json) | [Combined settings](SAC_SETTINGS_alpha01_settle1200.json) |
| Automatic entropy coefficient at training start | 1.0 | 0.1 |
| Target entropy | −2 | −2 |
| Settlement after confirmed application, in training and deployment | 1,800 ticks | 1,200 ticks |
| Reward measurement after settlement | 600 ticks | 600 ticks |
| Nominal first decision from episode start, including 200 warmup ticks | Tick 2,600 | Tick 2,000 |
| Nominal interval between subsequent decisions, plus application and polling delay | 2,400 ticks | 1,800 ticks |
| Training budget | 200 transitions | 200 transitions |
| Learning starts / batch size | 32 / 32 | 32 / 32 |
| Checkpoint selection | Final at 200 transitions | Final at 200 transitions |
| Training checkpoint directory | `experiments/sac-200-native/checkpoint-000200/` | `experiments/sac-200-alpha01-settle1200/checkpoint-000200/` |
| Deployment actor path | `experiments/sac-200-native-submission/checkpoint.json` | `experiments/sac-200-alpha01-settle1200-submission/checkpoint.json` |

Each run starts with fresh weights, learner seed 0, and simulator seed 110. The simulator seed advances by one per 100,000-tick episode. A shorter wait allows more transitions per episode, so the two runs can reach their budgets on different seeds. Each transition uses a completed post-action measurement window. Both runs target 750 cars and apply one gradient update per transition starting at transition 33.

Both use six state features and the same reward, the relative reduction in mean completed-trip overhead minus a penalty for throughput below the calibrated floor. The frozen actor deterministically selects route exploration from 0–50% and a rerouting interval from 30–600 ticks. Entropy tuning applies during training.

The original actor has 168 gradient updates. Its [export parity report](experiments/sac-200-native-submission-parity.json) and [seed 301 comparison](experiments/comparison-sac-200-seed301/results.csv) identify the evaluated model.

The combined run completed 200 transitions and 168 gradient updates in 2 h 2 min. The four 100,000-tick episodes contributed 53, 53, 53 and 41 transitions. The learned entropy coefficient finished at 0.0951, compared with 0.9506 in the original run. All 200 reward windows matched the raw trip records. The exported actor agreed with the training model on 1,002 states, including every rounded rerouting interval. [Training result](experiments/sac-200-alpha01-settle1200/training_result.json) · [Window audits](experiments/sac-200-alpha01-settle1200/window-audits.json) · [Export parity](experiments/sac-200-alpha01-settle1200-submission-parity.json)

## 600-window run starting at the fixed benchmark

This fresh run starts each episode at 0% route exploration and a 60-tick rerouting interval. Route exploration is `0.10 × max(0, u)`. The second actor output maps −1, 0 and +1 to 30, 60 and 150 ticks, with logarithmic interpolation on each side and integer rounding. State features describe the physical settings. Initial entropy is 0.1 with automatic tuning. Each action settles for 1,200 ticks before a 600-tick reward window. The relative-overhead reward and throughput floor follow the previous trial.

Training saves full checkpoints at windows 200, 400 and 600 in `experiments/sac-600-low-exploration/checkpoint-NNNNNN/`, as well as at episode boundaries. After training, the job exports a five-file deployment bundle for each milestone to `experiments/sac-600-low-exploration-submission-{window}/`. For matched evaluation, start CrowdNav with the same 0%/60-tick configuration before running each controller. [Full settings](SAC_SETTINGS_600_low_exploration.json) · [Job log](experiments/sac-600-low-exploration.log)
