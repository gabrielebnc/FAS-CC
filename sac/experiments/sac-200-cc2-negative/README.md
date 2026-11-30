# CC2 SAC-200: negative normalized median reward

This experiment trains a fresh SAC policy for 200 measured windows (672 gradient updates) and evaluates the final checkpoint on three held-out seeds. It is an experiment archive, not a replacement for the submission or default strategy.

## Settings and artifacts

- [Full training and deployment settings](../../SAC_SETTINGS_cc2_negative_200.json)
- [Checkpoint notes](../../CHECKPOINTS.md)
- [Resumable checkpoint](checkpoint-000200/): model, optimizers, entropy, replay, RNG state and next simulator seed.
- [Deployment bundle](../sac-200-cc2-negative-submission/): three Python files, requirements and JSON actor. Exact median features require the included trip-enabled CrowdNav API.
- [Training source snapshot](source/), [learning log](learning.jsonl), [reward-window audits](window-audits.json) and [carryover summary](carryover-summary.json).
- [Comparisons, raw trip logs and plots](../comparison-cc2-negative-200/).

Exploration spans 0–10% with linear mapping. Rerouting spans 10–150 ticks with logarithmic interpolation around 60. Freshness cutoff stays at 1,000. The seven inputs retain median overhead and its trend. Reward is negative normalized median overhead minus the existing throughput penalty. Automatic entropy starts at 0.1. The first 32 transitions cover two shuffled passes through 16 predefined physical configurations. Each action settles for 2,400 ticks and is measured for 600 ticks.

The literal CC2 scenario starts at 750 cars, targets 900 at tick 2,000, slows four corridor edges to 1 m/s at tick 3,000 and restores 25 m/s at tick 7,000. Training used 100 episodes of 10,000 ticks on seeds 1301–1400.

This addition retains the final training checkpoint and complete comparison traces. Intermediate training checkpoints and raw training-episode traces remain local; the aggregate audits and learning records are included here. Existing historical artifacts already in the branch are preserved.

## Held-out results

Each policy ran once on each of seeds 1501–1503 for 10,000 ticks. All policies used freshness cutoff 1,000. The fixed policy used 0% exploration and 10-tick rerouting throughout. Both SAC policies started at 0% / 60 ticks and used their exported deterministic actors and original timing. The previous actor preserves the initial cutoff 1,000.

| Policy | Mean of per-run median overhead | Mean overhead | Completed trips per run |
| --- | ---: | ---: | ---: |
| Fixed 0% / 10 | 2.1489 | 2.7920 | 3,922.3 |
| Previous median SAC-200 | 2.1411 | 2.7373 | 3,868.0 |
| New median SAC-200 | 2.1475 | 2.7843 | 3,820.3 |

The new model's median overhead was 0.06% lower than fixed, with 2.60% fewer completed trips. The previous model had better overhead averages. Three stochastic seeds provide limited evidence, and several training choices and the training scenario changed together. These results do not isolate the effect of any single change.
