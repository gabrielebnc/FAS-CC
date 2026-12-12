# SAC training module for CC3

Code that trained the deployed policy (`../models/cc3_sac.json`) and produced the evaluation in the top-level
README. Nothing here is needed to run the submission; it is only for retraining, exporting or re-evaluating.

## What it trains

A Soft Actor-Critic agent (Stable-Baselines3) that sets `re_route_every_ticks` every 500 ticks of a
10,000-tick run. The freshness cut-off (1,000) and `route_random_sigma` (0) are fixed and sent with every command.

| | |
| --- | --- |
| Action | One value in [−1, 1], mapped log-uniformly to an interval of 80–100 ticks. |
| State (5 values) | The window's mean trip overhead ÷ 2.7, its relative change against the previous three windows, driving cars ÷ 750, the change in cars over the window ÷ 750, and the interval in force (scaled to [−1, 1]). All come from the standard monitor. |
| Reward | `10 · (1 − median / 2.1 − 3 · max(0, routes / budget − 1))` for the 500 ticks after each decision. `median` is the exact median of the window's trip overheads (the graded statistic); `routes` is the router's exact call count; `budget` is 0.00548 routes per car-tick (125% of the baseline's rate) times the window's mean driving cars and ticks. |
| Learner | 3-step returns (γ 0.95), batch 32, 4 gradient steps per new transition once replay holds 100, actor 2×32, critics 2×64. Full list in `config/cc3_sac.json`. |
| Episodes | Rounds of 6 parallel episodes, each on its own CrowdNav stack. The first 6 episodes use scripted intervals (80, 87, 93, 100); later ones sample the current actor. Scenarios: 15% the assignment's test scenario, the rest generated like it (more cars, a junction closed, a second road closed, fewer cars), half of them on the ten most heavily used roads. |

The deployed model is round 8 (48 episodes, 912 decisions, about 45 minutes).

## Layout

| File | Role |
| --- | --- |
| `train.py` | `train` and `export` commands: rounds of parallel episodes, replay, checkpoints, warm-up, export with parity check |
| `controller.py` | Settings, window measurement, state, action mapping, reward, decision controller with command confirmation, frozen actor |
| `environment.py` | One isolated Docker stack (Kafka, API, simulator) per run, and the exact summary of a finished run |
| `client.py` | HTTP client for the CrowdNav API, plus the trip and route logs the worker writes |
| `simulation_worker.py` | Runs inside the simulator container: seeds SUMO, logs every trip, counts routes, applies the scenario, stops at the horizon |
| `scenarios.py` | The assignment's test scenario and the generator of scenarios shaped like it |
| `evaluate.py` | Paired evaluation of strategies (baseline, deployed SAC strategy, fixed configurations) on the same scenarios and seeds |
| `config/cc3_sac.json` | The configuration of the run that produced the deployed model |
| `docker/api.Dockerfile` | Builds the CrowdNav API image with a Kafka client the broker accepts |

## Setup

Python 3.10 or newer (the reference run used 3.12) and Docker with the Compose plugin. Training also needs the
course CrowdNav backbone (`Crowdnav-FAS2024`), unmodified. Nothing of it is copied into this repository: the
containers mount its `crowdnav/` and `api/` folders, and the worker adds what training needs (trip and route logs,
scenario, fixed seed) from inside the simulator process.

```sh
cd sac
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export CROWDNAV_DIR=/path/to/Crowdnav-FAS2024
docker build -t crowdnav-sac/simulation:local $CROWDNAV_DIR/crowdnav
docker build -f docker/api.Dockerfile -t crowdnav-sac/api:local $CROWDNAV_DIR/api
```

The API image needs its own Dockerfile because upstream leaves `aiokafka` unpinned. The latest release writes
records that the Kafka broker image rejects, which makes `/execute` fail with `CorruptRecordException`; the
Dockerfile pins 0.12.0. Each run starts its own Kafka, API and simulator stack and removes it afterwards (about
0.9 GB each), so six parallel episodes need about 6 GB of Docker memory.

## Train

```sh
.venv/bin/python train.py train --config config/cc3_sac.json --output experiments/run-1
```

Each round writes `rounds.jsonl` (one summary line), `learning.jsonl` (every transition), the episodes'
decisions, trips and routes under `episodes/`, a full checkpoint (`checkpoint-NNNNNN/`, with replay buffer) and,
once learning has started, a deployable actor (`submission-NNNNNN.json`). A copy of the code and configuration
goes to `source/`. A failed episode (for example a stalled stack) is logged and discarded, never half-added to
replay. `--rounds N` overrides the number of rounds; `--resume experiments/run-1/checkpoint-000456` continues
from a checkpoint.

## Export and deploy

```sh
.venv/bin/python train.py export --checkpoint experiments/run-1/checkpoint-000912 --output cc3_sac.json
```

Export refuses an untrained actor, checks the JSON actor against Stable-Baselines3 on 1,000 states (including
the rounded interval), and writes `<name>-parity.json` beside it. To deploy, copy the JSON to
`../models/cc3_sac.json`. The model's settings carry the scales, bounds and fixed knobs the strategy reads.

## Evaluate

Training reward does not establish performance: the per-run noise of the median (about 0.04) is larger than the
effects being learned. `evaluate.py` runs strategies on the same scenarios and seeds and records each run's exact
median overhead and route count:

```sh
.venv/bin/python evaluate.py --arm baseline --arm "sac:shipped@../models/cc3_sac.json" \
    --arm "static:re=90,fresh=1000,sigma=0.0" --scenario cc3-test --seeds 2007-2016 --parallel 6 \
    --output experiments/eval-1 --baseline-file ../UPISAS/strategies/cc3_baseline.py \
    --upisas-repo /path/to/course/UPISAS
```

`--scenario` takes `cc3-test` or a JSON file of events. The deployed strategy and the course baseline run
unmodified; only their transport goes through the release exemplar.
