"""Train and export the CC2 SAC actor. The deployed strategy never imports this module.

    python train.py train  --config config/sac_500t_360.json --output experiments/run-1
    python train.py export --checkpoint experiments/run-1/checkpoint-000360 --output sac_500t_360.json

SAC losses, twin critics, target updates and entropy tuning come from Stable-Baselines3. The explicit
loop below controls the costly simulator episodes and the checkpoints. Resuming always starts a fresh
simulator episode.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import signal
import subprocess
import time

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure

from controller import FEATURES, FrozenActor, Settings, action_configuration
from environment import CrowdNavEnv, ROOT, write_json


class BudgetExpired(Exception):
    pass


def make_model(env, learner_seed, options):
    torch.set_num_threads(1)
    parameters = dict(policy_kwargs=dict(net_arch=dict(pi=[32, 32], qf=[64, 64])),
                      learning_rate=3e-4, buffer_size=50_000, learning_starts=256, batch_size=64,
                      gamma=0.95, tau=0.005, train_freq=1, gradient_steps=1, ent_coef="auto",
                      target_entropy=-2.0, device="cpu", seed=learner_seed)
    parameters.update(options)
    if type(parameters["gradient_steps"]) is not int or parameters["gradient_steps"] < 1:
        raise ValueError("gradient_steps must be a positive integer")
    model = SAC("MlpPolicy", env, **parameters)
    model.set_logger(configure(format_strings=[]))
    return model


def save_checkpoint(model, directory, settings, next_simulator_seed, learner_seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    model.save(directory / "model.zip")  # Includes actor, critic and entropy optimizers.
    model.save_replay_buffer(directory / "replay.pkl")
    torch.save(dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                    action_space=model.action_space.np_random.bit_generator.state), directory / "rng.pt")
    write_json(directory / "settings.json", asdict(settings))
    write_json(directory / "progress.json", dict(
        transitions=model.num_timesteps, gradient_updates=model._n_updates,
        next_simulator_seed=next_simulator_seed, learner_seed=learner_seed,
        boundary="fresh_episode", packages={name: importlib.metadata.version(name)
                                            for name in ("stable-baselines3", "torch", "gymnasium", "numpy", "requests")},
    ))


def load_checkpoint(directory, env, settings):
    directory = Path(directory)
    if Settings.from_dict(json.loads((directory / "settings.json").read_text())) != settings:
        raise ValueError("Checkpoint settings differ: replay rewards and features would be incompatible")
    model = SAC.load(directory / "model.zip", env=env, device="cpu")
    model.set_logger(configure(format_strings=[]))
    model.load_replay_buffer(directory / "replay.pkl")
    progress = json.loads((directory / "progress.json").read_text())
    # Load only our own local trusted checkpoint; this file includes Python RNG tuples.
    rng = torch.load(directory / "rng.pt", map_location="cpu", weights_only=False)
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    model.action_space.np_random.bit_generator.state = rng["action_space"]
    return model, progress


def add_transition(model, state, action, value, next_state, truncated, *, terminated=False):
    # The physical knobs are logged separately; replay keeps the normalized action.
    # A time limit bootstraps from this measured next_state, never a reset state.
    model.replay_buffer.add(
        np.asarray(state, dtype=np.float32)[None], np.asarray(next_state, dtype=np.float32)[None],
        np.asarray(action, dtype=np.float32)[None], np.array([value], dtype=np.float32),
        np.array([terminated or truncated]), [dict(**{"TimeLimit.truncated": truncated})],
    )
    model.num_timesteps += 1
    if model.num_timesteps > model.learning_starts and model.replay_buffer.size() >= model.batch_size:
        model.train(gradient_steps=model.gradient_steps, batch_size=model.batch_size)


def make_warmup_schedule(configurations, settings, generator, steps):
    """Cover the physical grid in shuffled passes before sampling the actor."""
    actions = []
    for config in configurations:
        if set(config) != {"exploration_percentage", "re_route_every_ticks"}:
            raise ValueError("Each warmup configuration must specify exploration and rerouting")
        exploration, reroute = config["exploration_percentage"], config["re_route_every_ticks"]
        if (not isinstance(exploration, (int, float)) or not math.isfinite(exploration)
                or not 0 <= exploration <= settings.exploration_max
                or type(reroute) is not int or not settings.reroute_min <= reroute <= settings.reroute_max):
            raise ValueError("Warmup configuration is outside the action bounds")
        u = 2 * exploration / settings.exploration_max - 1
        midpoint = settings.reroute_midpoint
        ratio = midpoint / settings.reroute_min if reroute < midpoint else settings.reroute_max / midpoint
        v = math.log(reroute / midpoint) / math.log(ratio)
        action = np.asarray([u, v], dtype=np.float32)
        physical = action_configuration(action, {}, settings)
        if (not math.isclose(physical["exploration_percentage"], exploration, abs_tol=1e-8)
                or physical["re_route_every_ticks"] != reroute):
            raise ValueError("Warmup action failed its physical mapping check")
        actions.append(action.tolist())
    if not actions or len({tuple(action) for action in actions}) != len(actions):
        raise ValueError("Warmup configurations must be nonempty and distinct")
    schedule = []
    while len(schedule) < steps:
        schedule.extend(actions[index] for index in generator.permutation(len(actions)))
    return schedule[:steps]


def crowdnav_revision(directory):
    """Record which CrowdNav the run used: its git commit and any local modifications."""
    def git(*arguments):
        result = subprocess.run(["git", "-C", str(directory), *arguments], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    return dict(path=str(Path(directory).resolve()), commit=git("rev-parse", "HEAD"),
                modified_files=(git("status", "--porcelain") or "").splitlines() if git("rev-parse", "HEAD") else None)


def run_training(args, config):
    """Collect the configured number of transitions. Returns the training diagnostics."""
    training = config["training"]
    transitions = args.transitions or training["transitions"]
    episode_ticks = training["max_episode_ticks"]
    settings = Settings.from_dict(config["environment"])
    output = args.output
    shutil.copyfile(args.config, output / "SAC_SETTINGS.json")
    for source in [*ROOT.glob("*.py"), ROOT / "requirements.txt", *ROOT.glob("config/*.json")]:
        destination = output / "source" / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    write_json(output / "settings.json", asdict(settings))
    (output / "packages.txt").write_text("\n".join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())) + "\n")
    write_json(output / "crowdnav.json", crowdnav_revision(args.crowdnav_dir))
    write_json(output / "experiment.json", dict(
        kind="training", python=platform.python_version(), learner_seed=training["learner_seed"],
        first_simulator_seed=training["first_simulator_seed"], requested_transitions=transitions,
        episode_ticks=episode_ticks, resume=str(args.resume) if args.resume else None,
        learner_options=config["learner"]))
    milestones = set(training.get("checkpoint_windows", []))
    scenario = config["scenario"]["mode"] if config.get("scenario", {}).get("enabled") else None
    env = CrowdNavEnv(output / "episodes", settings, config["initial_configuration"], args.crowdnav_dir,
                      episode_ticks, training["first_simulator_seed"], args.crowdnav_image, args.api_image,
                      scenario=scenario)
    start_time = time.monotonic()
    try:
        if args.resume:
            model, progress = load_checkpoint(args.resume, env, settings)
            env.next_seed = progress["next_simulator_seed"]
            learner_seed = progress["learner_seed"]
        else:
            model = make_model(env, training["learner_seed"], config["learner"])
            learner_seed = training["learner_seed"]
        configurations = training.get("warmup_configurations")
        warmup = None
        if configurations is not None:
            if args.resume:
                warmup = json.loads((args.resume.parent / "warmup_schedule.json").read_text())
                if len(warmup) != model.learning_starts:
                    raise ValueError("Saved warmup schedule disagrees with learning_starts")
            else:
                warmup = make_warmup_schedule(configurations, settings, model.action_space.np_random,
                                              model.learning_starts)
            write_json(output / "warmup_schedule.json", warmup)
        initial_actor = [parameter.detach().clone() for parameter in model.actor.parameters()]
        initial_critic = [parameter.detach().clone() for parameter in model.critic.parameters()]
        initial_target = [parameter.detach().clone() for parameter in model.critic_target.parameters()]
        initial_alpha = float(model.log_ent_coef.detach().item())
        target = model.num_timesteps + transitions
        budget_stop = False
        stop_minutes = training.get("stop_starting_episodes_after_minutes")
        with (output / "learning.jsonl").open("w", buffering=1) as learning:
            while model.num_timesteps < target:
                if stop_minutes and time.monotonic() - start_time >= 60 * stop_minutes:
                    budget_stop = True
                    break
                state, _ = env.reset()
                terminated = False
                while not terminated:
                    if model.num_timesteps < model.learning_starts:
                        action = (np.asarray(warmup[model.num_timesteps], dtype=np.float32)
                                  if warmup is not None else model.action_space.sample())
                        action_source = "predefined_warmup" if warmup is not None else "random_warmup"
                    else:
                        action, _ = model.predict(state, deterministic=False)
                        action_source = "stochastic_actor"
                    next_state, value, terminated, _, _ = env.step(action)
                    budget_end = model.num_timesteps + 1 == target
                    if budget_end and not terminated:
                        raise RuntimeError("The sample budget must end at the simulator horizon")
                    add_transition(model, state, action, value, next_state, False, terminated=terminated)
                    learning.write(json.dumps(dict(
                        transition=model.num_timesteps, episode=env.episode, simulator_seed=env.current_seed,
                        reward=value, state=list(map(float, state)), action=list(map(float, action)),
                        gradient_updates=model._n_updates, action_source=action_source,
                        alpha=float(model.log_ent_coef.detach().exp().item()), terminal=terminated,
                        time_limit=False, reason="horizon" if terminated else None,
                        **model.logger.name_to_value), allow_nan=False) + "\n")
                    print(f"SAC transition {model.num_timesteps}: reward={value:.4f}, "
                          f"updates={model._n_updates}, seed={env.current_seed}", flush=True)
                    state = next_state
                    if model.num_timesteps in milestones and not terminated:
                        save_checkpoint(model, output / f"checkpoint-{model.num_timesteps:06d}",
                                        settings, env.next_seed, learner_seed)
                env.close()
                save_checkpoint(model, output / f"checkpoint-{model.num_timesteps:06d}", settings,
                                env.next_seed, learner_seed)
                if model.num_timesteps in milestones:
                    export_actor(output / f"checkpoint-{model.num_timesteps:06d}",
                                 output / f"submission-{model.num_timesteps:06d}.json")

        def changed(previous, parameters):
            return any(not torch.equal(a, b.detach()) for a, b in zip(previous, parameters))

        diagnostics = dict(budget_stop=budget_stop, transitions=model.num_timesteps,
                           gradient_updates=model._n_updates, replay_size=model.replay_buffer.size(),
                           actor_changed=changed(initial_actor, model.actor.parameters()),
                           critics_changed=changed(initial_critic, model.critic.parameters()),
                           targets_changed=changed(initial_target, model.critic_target.parameters()),
                           entropy_changed=float(model.log_ent_coef.detach().item()) != initial_alpha,
                           wall_seconds=time.monotonic() - start_time,
                           performance_claim="requires held-out evaluation")
        write_json(output / "training_result.json", diagnostics)
        return diagnostics
    finally:
        env.close()


def train(args):
    """Run training under the configured wall-clock limit, export the latest checkpoint, record status."""
    config = json.loads(args.config.read_text())
    output = args.output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start = time.monotonic()

    def report(status, detail):
        completed = sorted(p.parent for p in output.glob("checkpoint-*/progress.json"))
        progress = json.loads((completed[-1] / "progress.json").read_text()) if completed else {}
        write_json(output / "status.json", dict(
            status=status, started_utc=started, updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            wall_seconds=round(time.monotonic() - start), saved_windows=progress.get("transitions", 0),
            gradient_updates=progress.get("gradient_updates", 0), detail=detail))

    def expire(signum, frame):
        raise BudgetExpired("Wall-clock training limit reached")

    report("running", "Training is collecting serial episodes.")
    limit = config.get("runtime", {}).get("hard_limit_minutes")
    if limit:
        signal.signal(signal.SIGALRM, expire)
        signal.alarm(limit * 60)
    try:
        try:
            result = run_training(args, config)
            status = "budget-limited" if result["budget_stop"] else "completed"
        except BudgetExpired:
            status = "budget-limited"
        finally:
            signal.alarm(0)
        checkpoints = sorted(p.parent for p in output.glob("checkpoint-*/progress.json"))
        if checkpoints:
            latest = checkpoints[-1]
            submission = output / (latest.name.replace("checkpoint-", "submission-") + ".json")
            if not submission.exists() and json.loads((latest / "progress.json").read_text())["gradient_updates"]:
                export_actor(latest, submission)
        report(status, "Performance evaluation is pending.")
    except BaseException as exc:
        report("failed", f"{type(exc).__name__} — {exc}")
        raise


def export_actor(checkpoint, output):
    """Write the deterministic actor as portable JSON, after checking it against SB3 inference.

    The file is the model for UPISAS/strategies/cc2_strategy.py (copy it to models/).
    """
    checkpoint, output = Path(checkpoint), Path(output)
    model = SAC.load(checkpoint / "model.zip", device="cpu")
    settings = Settings.from_dict(json.loads((checkpoint / "settings.json").read_text()))
    if model._n_updates == 0:
        raise ValueError("Refusing to export an actor with zero learning updates")
    layers = [layer for layer in model.actor.latent_pi if isinstance(layer, torch.nn.Linear)]
    layers.append(model.actor.mu)
    data = dict(model_id=hashlib.sha256((checkpoint / "model.zip").read_bytes()).hexdigest(),
                features=list(FEATURES), settings=settings.deployment_dict(), gradient_updates=model._n_updates,
                layers=[dict(weight=layer.weight.detach().cpu().tolist(), bias=layer.bias.detach().cpu().tolist())
                        for layer in layers])
    actor = FrozenActor(data)
    generator = np.random.default_rng(0)
    states = np.column_stack([generator.uniform(0, 10, 1000), generator.uniform(0, 4, 1000),
                              generator.uniform(0, 2, 1000), generator.uniform(-1, 1, 1000),
                              generator.uniform(-1, 1, 1000), generator.uniform(-1, 1, 1000)]).astype(np.float32)
    states = np.vstack([states, np.array([[0, 0, 0, 0, -1, -1], [30, 4, 2, -1, 1, 1]], dtype=np.float32)])
    states = np.column_stack([states, np.concatenate([generator.uniform(-1, 5, 1000), [0, 29]])]).astype(np.float32)
    history = generator.uniform(-1, 1, (len(states), 4)).astype(np.float32)
    states = np.column_stack([states, history])
    expected, _ = model.predict(states, deterministic=True)
    actual = np.array([actor(state) for state in states])
    maximum = float(np.max(np.abs(expected - actual)))
    if maximum > 1e-5:
        raise ValueError(f"Export disagrees with SAC inference: max error={maximum}")
    mismatches = [index for index, (a, b) in enumerate(zip(expected, actual))
                  if action_configuration(a, {}, settings)["re_route_every_ticks"]
                  != action_configuration(b, {}, settings)["re_route_every_ticks"]]
    if mismatches:
        raise ValueError(f"Rounded physical actions disagree for states {mismatches}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, data)
    # Verification evidence stays next to the model, outside the file the strategy loads.
    report = dict(model_id=data["model_id"], states_checked=len(states), max_action_error=maximum,
                  rounded_rerouting_mismatches=0, gradient_updates=model._n_updates)
    write_json(output.with_name(output.stem + "-parity.json"), report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    sub = subparsers.add_parser("train", help="collect episodes and learn; --resume continues a checkpoint")
    sub.add_argument("--config", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--transitions", type=int, help="override the configured transition budget")
    sub.add_argument("--resume", type=Path, help="checkpoint directory; its settings must match the config")
    sub.add_argument("--crowdnav-dir", type=Path, default=os.environ.get("CROWDNAV_DIR"),
                     help="CrowdNav checkout whose crowdnav/ and api/ folders the containers mount "
                          "(default: $CROWDNAV_DIR)")
    sub.add_argument("--crowdnav-image", default="crowdnav-sac/simulation:local")
    sub.add_argument("--api-image", default="crowdnav-sac/api:local")
    export = subparsers.add_parser("export", help="write a checkpoint's actor as deployable JSON")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "export":
        print(json.dumps(export_actor(args.checkpoint, args.output), indent=2))
    else:
        if args.transitions is not None and args.transitions <= 0:
            parser.error("--transitions must be positive")
        if args.crowdnav_dir is None:
            parser.error("--crowdnav-dir (or $CROWDNAV_DIR) is required")
        train(args)


if __name__ == "__main__":
    main()
