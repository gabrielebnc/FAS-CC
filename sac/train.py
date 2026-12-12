"""Train and export the CC3 SAC actor, collecting episodes on several isolated stacks in parallel.

    python train.py train  --config config/cc3_sac.json --output experiments/run-1 --crowdnav-dir $CROWDNAV_DIR
    python train.py export --checkpoint experiments/run-1/checkpoint-000912 --output cc3_sac.json

Training proceeds in rounds. Each round runs `parallel` episodes at once, all acting with a snapshot of the
actor taken at the start of the round (SAC is off-policy, so the delay is harmless). The finished episodes are
then added to replay one after another, each contiguous and in order with `done` on its last transition:
Stable-Baselines3's n-step buffer reads the next positions of the same environment index, so interleaving
episodes would silently mix their rewards. Gradient steps follow each round.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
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
DECISIONS = EPISODE_TICKS // 500 - 1  # one per 500-tick boundary after the first window


class Spaces(gym.Env):
    """Carries the observation and action spaces; episodes run outside Gym."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(FEATURES),), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)


def make_model(learner, seed):
    torch.set_num_threads(1)
    model = SAC("MlpPolicy", Spaces(), seed=seed, **learner)
    model.set_logger(configure(format_strings=[]))
    return model


def snapshot_policy(model):
    """A NumPy copy of the stochastic actor, so episode threads never touch torch."""
    actor = model.actor
    hidden = [(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy())
              for layer in actor.latent_pi if isinstance(layer, torch.nn.Linear)]
    mean_head, log_std_head = [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy())
                               for m in (actor.mu, actor.log_std)]

    def act(state, generator):
        values = np.asarray(state, dtype=np.float32)
        for weight, bias in hidden:
            values = np.maximum(weight @ values + bias, 0.0)
        mean = mean_head[0] @ values + mean_head[1]
        log_std = np.clip(log_std_head[0] @ values + log_std_head[1], -20.0, 2.0)
        return np.tanh(mean + np.exp(log_std) * generator.standard_normal(mean.shape)).astype(np.float32)
    return act


def warmup_actions(intervals, settings, generator, steps):
    """Scripted actions that cover the given intervals in shuffled passes."""
    actions = [[log_scale(i, settings.reroute_min, settings.reroute_max)] for i in intervals]
    schedule = []
    while len(schedule) < steps:
        schedule.extend(actions[k] for k in generator.permutation(len(actions)))
    return schedule[:steps]


def training_scenario(index, roads, busy_roads, mix):
    """Episode `index` runs the CC3 test scenario or a random one shaped like it."""
    rng = random.Random(index)
    if rng.random() < mix["cc3_test"]:
        return "cc3-test", scenarios.resolve("cc3-test")
    pool = busy_roads if rng.random() < mix["top_load"] else roads
    return f"gen-{index}", scenarios.generate(mix["first_seed"] + index, pool)


def run_episode(spec):
    """One full episode on its own stack. Returns its transitions and summary, or raises."""
    directory = spec["directory"]
    run = DockerRun(directory, spec["seed"], EPISODE_TICKS, spec["crowdnav_dir"], spec["crowdnav_image"],
                    spec["api_image"], initial=DEFAULTS, scenario=spec["events"])
    generator = np.random.default_rng(spec["seed"])
    transitions, log = [], None
    try:
        client = run.start()
        log = (directory / "decisions.jsonl").open("w", buffering=1)
        controller = DecisionController(client, spec["settings"],
                                        log=lambda record: log.write(json.dumps(record, allow_nan=False) + "\n"))
        progress = dict(step=None, time=time.monotonic())
        while controller.phase != "ready":
            poll(controller, progress)
        while True:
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
        run.wait_finished()
        return dict(name=spec["name"], seed=spec["seed"], transitions=transitions, summary=summarize(directory))
    finally:
        if log is not None:
            log.close()
        run.close()


def poll(controller, progress):
    """One monitor/analyze/execute pass. A stall or an integration failure ends the episode."""
    try:
        if controller.monitor():
            controller.analyze()
            if controller.latest.step != progress["step"]:
                progress.update(step=controller.latest.step, time=time.monotonic())
            controller.execute()
    except requests.RequestException:
        pass  # transient HTTP trouble; the stall timer below decides whether to give up
    if time.monotonic() - progress["time"] > 120:
        raise TimeoutError("No new CrowdNav snapshot for 120 seconds")
    time.sleep(0.03)


def add_episode(model, transitions):
    """Add one finished episode to replay, contiguous and in order, with `done` on the last transition."""
    for position, record in enumerate(transitions):
        done = position == len(transitions) - 1
        model.replay_buffer.add(np.asarray(record["state"], dtype=np.float32)[None],
                                np.asarray(record["next_state"], dtype=np.float32)[None],
                                np.asarray(record["action"], dtype=np.float32)[None],
                                np.array([record["reward"]], dtype=np.float32),
                                np.array([done]), [{"TimeLimit.truncated": False}])
        model.num_timesteps += 1


def save_checkpoint(model, directory, settings, episodes):
    directory.mkdir(parents=True, exist_ok=False)
    model.save(directory / "model.zip")
    model.save_replay_buffer(directory / "replay.pkl")
    write_json(directory / "settings.json", asdict(settings))
    packages = {name: importlib.metadata.version(name) for name in ("stable-baselines3", "torch", "gymnasium", "numpy")}
    write_json(directory / "progress.json", dict(transitions=model.num_timesteps, gradient_updates=model._n_updates,
                                                 episodes=episodes, packages=packages))


def export_actor(checkpoint, output):
    """Write the deterministic actor as portable JSON, after checking it against Stable-Baselines3."""
    model = SAC.load(checkpoint / "model.zip", device="cpu")
    if model._n_updates == 0:
        raise ValueError("Refusing to export an actor with zero learning updates")
    settings = Settings.from_dict(json.loads((checkpoint / "settings.json").read_text()))
    layers = [layer for layer in model.actor.latent_pi if isinstance(layer, torch.nn.Linear)] + [model.actor.mu]
    data = dict(model_id=hashlib.sha256((checkpoint / "model.zip").read_bytes()).hexdigest(),
                features=list(FEATURES), settings=asdict(settings), gradient_updates=model._n_updates,
                layers=[dict(weight=layer.weight.detach().cpu().tolist(), bias=layer.bias.detach().cpu().tolist())
                        for layer in layers])
    # The JSON actor must reproduce SB3's deterministic actions and the knobs they round to.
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
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, output / "config.json")
    for source in [*ROOT.glob("*.py"), *ROOT.glob("config/*.json")]:  # the code that produced this run
        destination = output / "source" / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    roads = scenarios.main_roads(args.crowdnav_dir / "crowdnav/app/map/eichstaedt.net.xml")
    busy_roads = [pair for pair in roads if pair[0] in training["top_load_roads"]]
    if args.resume:
        model = SAC.load(args.resume / "model.zip", env=Spaces(), device="cpu")
        model.set_logger(configure(format_strings=[]))
        model.load_replay_buffer(args.resume / "replay.pkl")
        episodes = json.loads((args.resume / "progress.json").read_text())["episodes"]
    else:
        model = make_model(config["learner"], training["learner_seed"])
        episodes = 0
    generator = np.random.default_rng(training["learner_seed"] + episodes)
    started = time.monotonic()
    learning = (output / "learning.jsonl").open("a", buffering=1)
    rounds = (output / "rounds.jsonl").open("a", buffering=1)

    for round_number in range(1, (args.rounds or training["rounds"]) + 1):
        policy = snapshot_policy(model)
        specs = []
        for index in range(episodes, episodes + training["parallel"]):
            name, events = training_scenario(index, roads, busy_roads, training["scenario_mix"])
            scripted = None
            if index < training["warmup_episodes"]:
                scripted = warmup_actions(training["warmup_reroute"], settings, generator, DECISIONS)
            specs.append(dict(name=name, events=events, seed=training["first_simulator_seed"] + index,
                              directory=output / "episodes" / f"episode-{index:04d}-{name}",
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
                (spec["directory"].parent / f"failed-{spec['directory'].name}.txt").write_text(traceback.format_exc())
                print(f"episode {spec['name']} failed and is discarded", flush=True)
        episodes += len(specs)

        added = 0
        for result in results:
            add_episode(model, result["transitions"])
            added += len(result["transitions"])
            for number, record in enumerate(result["transitions"]):
                learning.write(json.dumps(dict(
                    episode=result["name"], seed=result["seed"], decision=number, state=record["state"],
                    action=record["action"], reward=record["reward"], median=record["normalized_median"],
                    route_excess=record["route_excess"], routes=record["routes"], cars=record["mean_cars"],
                    knobs={key: record["requested_configuration"][key] for key in DECIDED}), allow_nan=False) + "\n")
        updates = 0
        if added and model.replay_buffer.size() >= training["learning_starts"]:
            updates = training["updates_per_transition"] * added
            model.train(gradient_steps=updates, batch_size=model.batch_size)

        stats = dict(round=round_number, episodes=episodes, transitions=model.num_timesteps, added=added,
                     failed=len(specs) - len(results), updates=updates, gradient_updates=model._n_updates,
                     alpha=float(model.log_ent_coef.detach().exp().item()),
                     minutes=round((time.monotonic() - started) / 60, 1))
        if results:
            stats.update(mean_return=float(np.mean([sum(t["reward"] for t in r["transitions"]) for r in results])),
                         mean_median_overhead=float(np.mean([r["summary"]["median_overhead"] for r in results])),
                         mean_routes=float(np.mean([r["summary"]["routes"] for r in results])))
        rounds.write(json.dumps(stats, allow_nan=False) + "\n")
        print(json.dumps(stats), flush=True)
        checkpoint = output / f"checkpoint-{model.num_timesteps:06d}"
        save_checkpoint(model, checkpoint, settings, episodes)
        if model._n_updates:
            export_actor(checkpoint, output / f"submission-{model.num_timesteps:06d}.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="mode", required=True)
    t = commands.add_parser("train")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--rounds", type=int, help="override the configured number of rounds")
    t.add_argument("--resume", type=Path, help="checkpoint directory to continue from")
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
