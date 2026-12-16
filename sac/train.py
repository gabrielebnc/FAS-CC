"""Train and export the fast-adaptation CC3 SAC actor.

Episodes run in parallel on isolated CrowdNav stacks. Each round uses a frozen
snapshot of the stochastic actor. Completed episodes are inserted into replay
contiguously, with a terminal flag at the end of each episode, before learning.
Scenario families are scheduled deterministically with stratified quotas.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import gymnasium as gym
import numpy as np
import requests
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

from controller import FEATURES, DECIDED, DecisionController, FrozenActor, Settings, action_configuration, log_scale
from environment import DEFAULTS, ROOT, DockerRun, summarize, write_json
import scenarios

EPISODE_TICKS = 10_000


def decisions_per_episode(settings):
    """First decision at observation_ticks, final reward at EPISODE_TICKS."""
    remaining = EPISODE_TICKS - settings.observation_ticks
    if remaining <= 0 or remaining % settings.decision_ticks:
        raise ValueError("Episode horizon must align with the decision schedule")
    return remaining // settings.decision_ticks


class Spaces(gym.Env):
    """Carries the observation and action spaces; episodes run outside Gym."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(FEATURES),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)


def make_model(learner, seed):
    torch.set_num_threads(1)
    model = SAC("MlpPolicy", Spaces(), seed=seed, **learner)
    model.set_logger(configure(format_strings=[]))
    return model


def snapshot_policy(model):
    """A NumPy copy of the stochastic actor, so episode threads never touch torch."""
    actor = model.actor
    hidden = [(layer.weight.detach().cpu().numpy().copy(), layer.bias.detach().cpu().numpy().copy())
              for layer in actor.latent_pi if isinstance(layer, torch.nn.Linear)]
    mean_head, log_std_head = [(m.weight.detach().cpu().numpy().copy(), m.bias.detach().cpu().numpy().copy())
                               for m in (actor.mu, actor.log_std)]

    def act(state, generator):
        values = np.asarray(state, dtype=np.float32)
        for weight, bias in hidden:
            values = np.maximum(weight @ values + bias, 0.0)
        mean = mean_head[0] @ values + mean_head[1]
        log_std = np.clip(log_std_head[0] @ values + log_std_head[1], -20.0, 2.0)
        return np.tanh(mean + np.exp(log_std) * generator.standard_normal(mean.shape)).astype(np.float32)
    return act


def warmup_actions(
    intervals, freshness_values, settings,
    generator, steps, hold_steps
):
    """Explore combinations and maintain them for several decisions."""

    if not intervals or any(
        not settings.reroute_min <= i <= settings.reroute_max
        for i in intervals
    ):
        raise ValueError("Invalid warm-up rerouting intervals")

    if not freshness_values or any(
        not settings.cutoff_min <= f <= settings.cutoff_max
        for f in freshness_values
    ):
        raise ValueError("Invalid warm-up freshness values")

    if hold_steps <= 0:
        raise ValueError("hold_steps must be positive")

    actions = [
        [
            log_scale(i, settings.reroute_min, settings.reroute_max),
            log_scale(f, settings.cutoff_min, settings.cutoff_max)
        ]
        for i in intervals
        for f in freshness_values
    ]

    schedule = []

    while len(schedule) < steps:
        for k in generator.permutation(len(actions)):
            schedule.extend(
                list(actions[k]) for _ in range(hold_steps)
            )

    return schedule[:steps]


def allocate_families(count, weights):
    """Largest-remainder quotas, with at least one slot per enabled pattern when feasible."""
    names = list(scenarios.FAMILY_PATTERNS)
    if set(weights) != set(names):
        raise ValueError("Specify weights for all five scenario families")
    if any(not isinstance(weights[n], (int, float)) or not math.isfinite(weights[n]) or weights[n] < 0
           for n in names) or sum(weights.values()) <= 0:
        raise ValueError("Scenario weights must be finite, nonnegative and not all zero")
    targets = {n: count * weights[n] / sum(weights.values()) for n in names}
    quota = {n: math.floor(targets[n]) for n in names}
    order = sorted(names, key=lambda n: targets[n] - quota[n], reverse=True)
    for n in order[:count - sum(quota.values())]:
        quota[n] += 1
    minimum = {n: len(scenarios.FAMILY_PATTERNS[n]) if weights[n] > 0 else 0 for n in names}
    if count >= sum(minimum.values()):
        for n in names:
            while quota[n] < minimum[n]:
                donors = [d for d in names if quota[d] > minimum[d]]
                donor = max(donors, key=lambda d: quota[d] - targets[d])
                quota[donor] -= 1
                quota[n] += 1
    return quota


def scenario_schedule(training, block=0):
    """One reproducible block of configured rounds, covering every enabled pattern.

    All patterns within each family cycle in shuffled passes, so their counts
    differ by at most one. A first pass across enabled families is put at the
    start of the first block if the warm-up has enough episodes. The rest are
    shuffled. --rounds can stop early; full-block coverage is then not guaranteed.
    """
    mix = training["scenario_mix"]
    count = training["rounds"] * training["parallel"]
    if count <= 0:
        raise ValueError("Training rounds and parallel count must be positive")
    if mix.get("cc3_test", 0) != 0:
        raise ValueError("Keep the official CC3 test held out (scenario_mix.cc3_test = 0)")
    if not 0 <= mix["top_load"] <= 1:
        raise ValueError("top_load must lie in [0, 1]")
    rng = random.Random(mix["first_seed"] + 1000003 * block + training["learner_seed"])
    quotas = allocate_families(count, mix["families"])
    by_family = {}
    for family, quota in quotas.items():
        patterns = []
        while len(patterns) < quota:
            cycle = list(scenarios.FAMILY_PATTERNS[family])
            rng.shuffle(cycle)
            patterns.extend(cycle)
        by_family[family] = [(family, p) for p in patterns[:quota]]
    first = []
    enabled = [f for f, cases in by_family.items() if cases]
    if block == 0 and training["warmup_episodes"] >= len(enabled):
        first = [by_family[f].pop(0) for f in enabled]
        rng.shuffle(first)
    rest = [case for cases in by_family.values() for case in cases]
    rng.shuffle(rest)
    schedule = first + rest
    # Balance the preferred road pool for scenarios that actually use roads.
    road_slots = [i for i, (f, _) in enumerate(schedule) if f not in ("stable", "population_only")]
    rng.shuffle(road_slots)
    busy_slots = set(road_slots[:round(len(road_slots) * mix["top_load"])])
    return [dict(family=f, pattern=p, road_pool="top_load" if i in busy_slots else "all",
                 scenario_seed=mix["first_seed"] + block * count + i)
            for i, (f, p) in enumerate(schedule)]


def training_scenario(index, roads, busy_roads, training, schedule_cache):
    """Select an indexed, reproducible scenario; seeds never depend on thread order."""
    block_size = training["rounds"] * training["parallel"]
    block, offset = divmod(index, block_size)
    if block not in schedule_cache:
        schedule_cache[block] = scenario_schedule(training, block)
    case = dict(schedule_cache[block][offset])
    pool = busy_roads if case["road_pool"] == "top_load" else roads
    if not pool:
        raise ValueError(f"Empty road pool: {case['road_pool']}")
    family, pattern, events = scenarios.generate_case(
        case["scenario_seed"], pool, family=case["family"], pattern=case["pattern"], all_pairs=roads)
    case.update(name=f"{pattern}-{index:03d}", family=family, pattern=pattern, events=events)
    return case


def run_episode(spec):
    """One full episode on its own stack; never return a partial trajectory."""
    directory = spec["directory"]
    run = DockerRun(directory, spec["seed"], EPISODE_TICKS, spec["crowdnav_dir"], spec["crowdnav_image"],
                    spec["api_image"], initial=DEFAULTS, scenario=spec["events"])
    generator = np.random.default_rng(spec["seed"])
    transitions, log = [], None
    expected_steps = decisions_per_episode(spec["settings"])
    try:
        client = run.start()
        log = (directory / "decisions.jsonl").open("w", buffering=1)
        controller = DecisionController(client, spec["settings"],
                                        log=lambda record: log.write(json.dumps(record, allow_nan=False) + "\n"))
        progress = dict(step=None, time=time.monotonic())
        while controller.phase != "ready":
            poll(controller, progress)
        while True:
            if len(transitions) >= expected_steps:
                raise RuntimeError("Episode exceeded its expected number of decisions")
            if spec["scripted"] is not None:
                action = spec["scripted"][len(transitions)]
            else:
                action = spec["policy"](controller.state, generator)
            count = controller.transition_count
            controller.plan(action)
            while controller.transition_count == count:
                poll(controller, progress)
            transitions.append(controller.transition)
            if controller.transition["after"]["end_step"] >= EPISODE_TICKS:
                break
        if len(transitions) != expected_steps or transitions[-1]["after"]["end_step"] != EPISODE_TICKS:
            raise RuntimeError("Incomplete or misaligned episode; discard its transitions")
        run.wait_finished()
        return dict(name=spec["name"], seed=spec["seed"], family=spec["family"], pattern=spec["pattern"],
                    scenario_seed=spec["scenario_seed"], road_pool=spec["road_pool"],
                    warmup=spec["scripted"] is not None, transitions=transitions, summary=summarize(directory))
    finally:
        if log is not None:
            log.close()
        run.close()


def poll(controller, progress):
    """One monitor/analyze/execute pass. A stall or integration failure ends the episode."""
    try:
        if controller.monitor():
            controller.analyze()
            if controller.latest.step != progress["step"]:
                progress.update(step=controller.latest.step, time=time.monotonic())
            controller.execute()
    except requests.RequestException:
        pass
    if time.monotonic() - progress["time"] > 120:
        raise TimeoutError("No new CrowdNav snapshot for 120 seconds")
    time.sleep(0.03)


def add_episode(model, transitions):
    """Insert a complete episode in order so n-step returns never cross episodes."""
    for position, record in enumerate(transitions):
        done = position == len(transitions) - 1
        model.replay_buffer.add(np.asarray(record["state"], dtype=np.float32)[None],
                                np.asarray(record["next_state"], dtype=np.float32)[None],
                                np.asarray(record["action"], dtype=np.float32)[None],
                                np.array([record["reward"]], dtype=np.float32),
                                np.array([done]), [{"TimeLimit.truncated": False}])
        model.num_timesteps += 1


def save_checkpoint(model, directory, settings, episodes, config, successful_patterns):
    directory.mkdir(parents=True, exist_ok=False)
    model.save(directory / "model.zip")
    model.save_replay_buffer(directory / "replay.pkl")
    write_json(directory / "settings.json", asdict(settings))
    write_json(directory / "config.json", config)
    packages = {name: importlib.metadata.version(name) for name in ("stable-baselines3", "torch", "gymnasium", "numpy")}
    write_json(directory / "progress.json", dict(transitions=model.num_timesteps, gradient_updates=model._n_updates,
                                                 episodes=episodes, packages=packages,
                                                 successful_patterns=dict(successful_patterns)))


def export_actor(checkpoint, output):
    """Write portable JSON after checking against SB3 deterministic inference."""
    model = SAC.load(checkpoint / "model.zip", device="cpu")
    if model._n_updates == 0:
        raise ValueError("Refusing to export an actor with zero learning updates")
    settings = Settings.from_dict(json.loads((checkpoint / "settings.json").read_text()))
    layers = [layer for layer in model.actor.latent_pi if isinstance(layer, torch.nn.Linear)] + [model.actor.mu]
    data = dict(model_id=hashlib.sha256((checkpoint / "model.zip").read_bytes()).hexdigest(),
                features=list(FEATURES), settings=asdict(settings), gradient_updates=model._n_updates,
                layers=[dict(weight=layer.weight.detach().cpu().tolist(), bias=layer.bias.detach().cpu().tolist())
                        for layer in layers])
    actor = FrozenActor(data)
    states = np.random.default_rng(0).uniform(-1.5, 2.5, (1000, len(FEATURES))).astype(np.float32)
    expected, _ = model.predict(states, deterministic=True)
    actual = np.array([actor(state) for state in states])
    error = float(np.max(np.abs(expected - actual)))
    if error > 1e-5:
        raise ValueError(f"Export disagrees with SAC inference: max error={error}")
    if any(action_configuration(a, {}, settings) != action_configuration(b, {}, settings)
           for a, b in zip(expected, actual)):
        raise ValueError("Exported actor rounds to different knobs")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, data)
    report = dict(model_id=data["model_id"], states_checked=len(states), max_action_error=error,
                  gradient_updates=model._n_updates)
    write_json(output.with_name(output.stem + "-parity.json"), report)
    return report


def train(args):
    config = json.loads(args.config.read_text())
    settings = Settings.from_dict(config["environment"])
    training = config["training"]
    steps = decisions_per_episode(settings)
    rounds_to_run = training["rounds"] if args.rounds is None else args.rounds
    if rounds_to_run <= 0 or training["parallel"] <= 0:
        raise ValueError("Training rounds and parallel count must be positive")
    schedule_cache = {}
    scenario_schedule(training)  # fail on an invalid recipe before starting Docker
    if not 0 <= training["warmup_episodes"] or not 0 < training["learning_starts"] <= config["learner"]["buffer_size"]:
        raise ValueError("Invalid warm-up or replay learning threshold")
    if training["updates_per_transition"] <= 0:
        raise ValueError("updates_per_transition must be positive")
    warmup_actions(training["warmup_reroute"], training["warmup_freshness"], settings, np.random.default_rng(0), steps, training["exploration_hold_steps"])


    roads = scenarios.main_roads(args.crowdnav_dir / "crowdnav/app/map/eichstaedt.net.xml")
    busy_roads = [pair for pair in roads if pair[0] in training["top_load_roads"]]
    if not roads or (training["scenario_mix"]["top_load"] and not busy_roads):
        raise ValueError("Required road pool is empty; check the CrowdNav network")

    successful_patterns = Counter()
    if args.resume:
        # Reject old five-feature models, and any changes to the current recipe.
        saved_config = args.resume / "config.json"
        if not saved_config.is_file() or json.loads(saved_config.read_text()) != config:
            raise ValueError("Checkpoint recipe differs; start a fresh model and replay buffer")
        if json.loads((args.resume / "settings.json").read_text()) != asdict(settings):
            raise ValueError("Checkpoint controller settings differ")
        model = SAC.load(args.resume / "model.zip", env=Spaces(), device="cpu")
        model.set_logger(configure(format_strings=[]))
        model.load_replay_buffer(args.resume / "replay.pkl")
        progress = json.loads((args.resume / "progress.json").read_text())
        episodes = progress["episodes"]
        successful_patterns.update(progress.get("successful_patterns", {}))
    else:
        model = make_model(config["learner"], training["learner_seed"])
        episodes = 0

    # Validate all planned scenarios before launching any expensive simulations.
    total = rounds_to_run * training["parallel"]
    planned = [training_scenario(i, roads, busy_roads, training, schedule_cache)
               for i in range(episodes, episodes + total)]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output / "config.json")
    for source in [*ROOT.glob("*.py"), *ROOT.glob("config/*.json")]:
        destination = output / "source" / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    write_json(output / "scenario_schedule.json", [dict(case, episode_index=i, simulator_seed=training["first_simulator_seed"] + i,
                                                          warmup=(i < training["warmup_episodes"] or i % training["parallel"] == (i // training["parallel"]) % training["parallel"]))
               for i, case in enumerate(planned, start=episodes)])
    print(json.dumps(dict(expected_decisions_per_episode=steps, planned_episodes=total,
                          planned_transitions=steps * total,
                          families=dict(Counter(c["family"] for c in planned)),
                          patterns=dict(Counter(c["pattern"] for c in planned))), indent=2), flush=True)
    started = time.monotonic()
    with (output / "learning.jsonl").open("a", buffering=1) as learning, \
            (output / "rounds.jsonl").open("a", buffering=1) as rounds:
        for round_number in range(1, rounds_to_run + 1):
            policy = snapshot_policy(model)
            specs = []
            offset = (round_number - 1) * training["parallel"]
            for index, case in enumerate(planned[offset:offset + training["parallel"]], start=episodes):
                scripted = None

                batch = index // training["parallel"]
                slot = index % training["parallel"]

                exploratory = (
                    index < training["warmup_episodes"]
                    or slot == batch % training["parallel"]
                )

                if exploratory:
                    rng = np.random.default_rng(
                        np.random.SeedSequence([training["learner_seed"], index])
                    )

                    scripted = warmup_actions(
                        training["warmup_reroute"],
                        training["warmup_freshness"],
                        settings,
                        rng,
                        steps,
                        training["exploration_hold_steps"]
                    )

                
                specs.append(dict(**case, seed=training["first_simulator_seed"] + index,
                                  directory=output / "episodes" / f"episode-{index:04d}-{case['name']}",
                                  settings=settings, policy=policy, scripted=scripted,
                                  crowdnav_dir=args.crowdnav_dir, crowdnav_image=args.crowdnav_image,
                                  api_image=args.api_image))
            with ThreadPoolExecutor(len(specs)) as pool:
                futures = [pool.submit(run_episode, spec) for spec in specs]
                results = []
                for spec, future in zip(specs, futures):
                    try:
                        results.append(future.result())
                    except Exception:
                        directory = spec["directory"].parent
                        directory.mkdir(parents=True, exist_ok=True)
                        (directory / f"failed-{spec['directory'].name}.txt").write_text(traceback.format_exc())
                        print(f"episode {spec['name']} failed and is discarded", flush=True)
            episodes += len(specs)

            added = 0
            for result in results:
                add_episode(model, result["transitions"])
                added += len(result["transitions"])
                successful_patterns[result["pattern"]] += 1
                for number, record in enumerate(result["transitions"]):
                    learning.write(json.dumps(dict(
                        episode=result["name"], seed=result["seed"], family=result["family"],
                        pattern=result["pattern"], scenario_seed=result["scenario_seed"], road_pool=result["road_pool"],
                        warmup=result["warmup"], decision=number, decision_step=record["decision_step"],
                        confirmed_step=record["confirmed_step"], state=record["state"], next_state=record["next_state"],
                        action=record["action"], reward=record["reward"], median=record["normalized_median"],
                        route_excess=record["route_excess"], routes=record["routes"], cars=record["mean_cars"],
                        knobs={key: record["requested_configuration"][key] for key in DECIDED}), allow_nan=False) + "\n")
            updates = 0
            if added and model.replay_buffer.size() >= training["learning_starts"]:
                updates = training["updates_per_transition"] * added
                model.train(gradient_steps=updates, batch_size=model.batch_size)

            stats = dict(round=round_number, episodes=episodes, transitions=model.num_timesteps, added=added,
                         failed=len(specs) - len(results), updates=updates, gradient_updates=model._n_updates,
                         successful_patterns=dict(successful_patterns),
                         alpha=float(model.log_ent_coef.detach().exp().item()),
                         minutes=round((time.monotonic() - started) / 60, 1))
            if results:
                stats.update(mean_return=float(np.mean([sum(t["reward"] for t in r["transitions"]) for r in results])),
                             mean_median_overhead=float(np.mean([r["summary"]["median_overhead"] for r in results])),
                             mean_routes=float(np.mean([r["summary"]["routes"] for r in results])))
            if results and model._n_updates > 0:
                states = np.asarray([
                    t["state"]
                    for result in results
                    for t in result["transitions"]
                ], dtype=np.float32)

                actions, _ = model.predict(
                    states,
                    deterministic=True
                )

                configs = [
                    action_configuration(action, {}, settings)
                    for action in actions
                ]

                intervals = np.asarray([
                    c["re_route_every_ticks"]
                    for c in configs
                ])

                freshness = np.asarray([
                    c["freshness_cut_off_value"]
                    for c in configs
                ])

                route_ratios = np.asarray([
                    t["route_ratio"]
                    for result in results
                    for t in result["transitions"]
                ])

                stats["actor_diagnostics"] = {
                    "reroute_mean": float(intervals.mean()),
                    "reroute_std": float(intervals.std()),
                    "reroute_min": int(intervals.min()),
                    "reroute_max": int(intervals.max()),

                    "reroute_low_saturation": float(
                        np.mean(actions[:, 0] <= -0.9)
                    ),
                    "reroute_high_saturation": float(
                        np.mean(actions[:, 0] >= 0.9)
                    ),

                    "freshness_mean": float(freshness.mean()),
                    "freshness_std": float(freshness.std()),
                    "freshness_min": int(freshness.min()),
                    "freshness_max": int(freshness.max()),

                    "freshness_low_saturation": float(
                        np.mean(actions[:, 1] <= -0.9)
                    ),
                    "freshness_high_saturation": float(
                        np.mean(actions[:, 1] >= 0.9)
                    ),

                    "route_ratio_mean": float(route_ratios.mean()),
                    "budget_violation_fraction": float(
                        np.mean(route_ratios > 1.0)
                    )
                }
            rounds.write(json.dumps(stats, allow_nan=False) + "\n")
            print(json.dumps(stats), flush=True)
            if not added:
                # Avoid continuing with an entirely failed round or overwriting a checkpoint.
                raise RuntimeError("No complete episodes in this round; inspect the failure logs")
            checkpoint = output / f"checkpoint-{model.num_timesteps:06d}"
            save_checkpoint(model, checkpoint, settings, episodes, config, successful_patterns)
            if model._n_updates:
                export_actor(checkpoint, output / f"submission-{model.num_timesteps:06d}.json")
    enabled_patterns = {p for f, ps in scenarios.FAMILY_PATTERNS.items()
                        if training["scenario_mix"]["families"][f] > 0 for p in ps}
    missing = sorted(enabled_patterns - set(successful_patterns))
    if missing:
        print(f"WARNING: No completed training episodes for patterns: {missing}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="mode", required=True)
    t = commands.add_parser("train")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--rounds", type=int, help="override the number of rounds to execute")
    t.add_argument("--resume", type=Path, help="compatible checkpoint directory to continue from")
    t.add_argument("--crowdnav-dir", type=Path, default=os.environ.get("CROWDNAV_DIR"))
    t.add_argument("--crowdnav-image", default="crowdnav-sac/simulation:local")
    t.add_argument("--api-image", default="crowdnav-sac/api:local")
    e = commands.add_parser("export")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "export":
        print(json.dumps(export_actor(args.checkpoint, args.output), indent=2))
    elif args.crowdnav_dir is None:
        parser.error("--crowdnav-dir (or $CROWDNAV_DIR) is required")
    else:
        args.crowdnav_dir = Path(args.crowdnav_dir)
        train(args)


if __name__ == "__main__":
    main()
