# SAC training module for CC2

Code that trained the deployed policy (SAC-500t-360, `../models/sac_500t_360.json`). Nothing here is needed to
run the submission; it is only for retraining, resuming or exporting an actor.

## What it trains

A Soft Actor-Critic agent (Stable-Baselines3) that decides every 500 simulation ticks, from tick 1,000, in the
CC2 local scenario (750 to 900 cars, corridor slowed from tick 3,000 to 7,000, 10,000 ticks).

| | |
| --- | --- |
| Actions | `exploration_percentage` 0–10% (linear) and `re_route_every_ticks` 10–150 (log scale, midpoint 60). The freshness cutoff is fixed at 1,000. |
| State (11 values) | Median trip overhead, completion rate, active cars and its trend, overhead trend, current exploration and rerouting, and the two preceding pairs. All use the trailing 600 ticks. |
| Reward | `-mean_overhead / 2.3138545653 - max(0, 1 - completion_rate / 0.2723333333)` over the 500 ticks before each decision. Trips are counted when they finish, whichever settings they started under. |
| Learner | 3-step returns (the critic combines up to three rewards, weights 1, 0.95, 0.9025), γ 0.95, batch 32, 4 gradient steps per transition after a 32-transition warm-up, actors 2×32, critics 2×64. Full list in `config/sac_500t_360.json`. |

During training the median comes from the exact per-trip overheads, which the simulator worker logs. The deployed
strategy estimates it from the standard monitor, as described in the top-level README.

## Layout

| File | Role |
| --- | --- |
| `train.py` | `train` and `export` commands, SAC setup, checkpoints, warm-up schedule |
| `controller.py` | Settings, window measurement, observation, reward, decision controller with command confirmation, frozen actor |
| `environment.py` | One isolated Docker stack per episode, and the Gym environment around the controller |
| `client.py` | HTTP client for the CrowdNav API |
| `audit.py` | Recomputes every window and reward of an episode from the raw trip events |
| `simulation_worker.py` | Runs inside the simulator container: seeds SUMO, logs every trip, applies the CC2 scenario, stops at the horizon |
| `config/sac_500t_360.json` | The configuration of the run that produced the deployed model |
| `docker/api.Dockerfile` | Builds the CrowdNav API image with a Kafka client the broker accepts |

## Setup

Python 3.10 or newer (the reference run used 3.12) and Docker with the Compose plugin. Training also needs the
course CrowdNav backbone (`Crowdnav-FAS2024`), unmodified. It was tested against upstream commit `9d376aa`.
Nothing of it is copied into this repository: the containers mount its `crowdnav/` and `api/` folders, and the
worker adds what training needs (trip log, CC2 scenario, fixed seed) from inside the simulator process.

```sh
cd sac
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export CROWDNAV_DIR=/path/to/Crowdnav-FAS2024
docker build -t crowdnav-sac/simulation:local $CROWDNAV_DIR/crowdnav
docker build -f docker/api.Dockerfile -t crowdnav-sac/api:local $CROWDNAV_DIR/api
```

The API image needs its own Dockerfile because upstream leaves `aiokafka` unpinned. The latest release writes
records that the Kafka broker image rejects, which makes `/execute` fail with `CorruptRecordException`; the
Dockerfile pins 0.12.0. Each episode starts its own Kafka, API and simulator stack and removes it afterwards
(about 1.1 GB each).

## Train

```sh
.venv/bin/python train.py train --config config/sac_500t_360.json --output experiments/run-1 \
    --crowdnav-dir "$CROWDNAV_DIR"
```

The reference run was 540 transitions (30 episodes of 18 decisions, seeds 1901–1930), about 1.9 hours.
`--transitions N` overrides the budget; it must end on an episode boundary (a multiple of 18). One episode takes
about four minutes. `runtime.hard_limit_minutes` and `training.stop_starting_episodes_after_minutes` in the
configuration bound the wall-clock time.

The output directory receives, per episode, the decisions, raw trips and an audit under `episodes/`; a
`learning.jsonl` with every transition; full checkpoints (`checkpoint-NNNNNN/`, including replay buffer, optimizer
and RNG state) after each episode; a deployable actor at each `checkpoint_windows` milestone
(`submission-NNNNNN.json`); and a snapshot of the source and package versions, and the CrowdNav commit used (`crowdnav.json`).

Resume from a checkpoint with `--resume experiments/run-1/checkpoint-000360`. The configuration's `environment`
section must match the checkpoint, and `training.transitions` counts the additional transitions.

## Export and deploy

```sh
.venv/bin/python train.py export --checkpoint experiments/run-1/checkpoint-000360 --output sac_500t_360.json
```

Export refuses an untrained actor, checks the JSON actor against Stable-Baselines3 on 1,002 states (including the
rounded rerouting interval), and writes `<name>-parity.json` beside it. To deploy, copy the JSON to `../models/`
and select it in `UPISAS/strategies/cc2_strategy.py` (`DEFAULT_CHECKPOINT`). The model's settings carry the
window length, decision interval and scales that the strategy reads.

## Evaluation

Training reward does not establish performance. Compare a candidate with the supplied baseline and a fixed
0% / 10-tick / 1,000-cutoff policy on fresh matched seeds, using the published `total_trip_overhead_average`.
This module does not include an evaluation harness.
