"""Local training infrastructure: isolated Docker episodes and the Gym adapter.

The deployed strategy never imports this module.
"""

import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import uuid

import gymnasium as gym
import numpy as np
import requests

from audit import verify
from client import CrowdNavClient
from controller import DecisionController


ROOT = Path(__file__).resolve().parent
SCENARIOS = (None, "cc2")


def command(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=300).stdout


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def mount(source, target, writable=False):
    return dict(type="bind", source=str(source.resolve()), target=target, read_only=not writable)


class DockerRun:
    """Own exactly one fresh Kafka/API/SUMO stack, with no shared Kafka state."""

    def __init__(self, directory, seed, ticks, crowdnav_dir, crowdnav_image, api_image, initial, scenario=None):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario {scenario!r}")
        self.crowdnav_dir = Path(crowdnav_dir).resolve()
        for part in ("crowdnav/app", "api/app", "api/specifications"):
            if not (self.crowdnav_dir / part).is_dir():
                raise ValueError(f"{crowdnav_dir} is not a CrowdNav checkout: missing {part}")
        self.directory, self.seed, self.ticks = Path(directory).resolve(), seed, ticks
        self.initial = dict(initial)
        self.scenario = scenario
        self.images = dict(crowdnav=crowdnav_image, api=api_image)
        self.compose = None
        self.endpoint = None

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        write_json(self.directory / "initial.json", self.initial)
        keys = dict(explorationPercentage="exploration_percentage", reRouteEveryTicks="re_route_every_ticks",
                    routeRandomSigma="route_random_sigma", maxSpeedAndLengthFactor="max_speed_and_length_factor",
                    averageEdgeDurationFactor="average_edge_duration_factor",
                    freshnessUpdateFactor="freshness_update_factor", freshnessCutOffValue="freshness_cut_off_value")
        write_json(self.directory / "knobs.json", {camel: self.initial[snake] for camel, snake in keys.items()})
        shutil.copyfile(ROOT / "simulation_worker.py", self.directory / "simulation_worker.py")
        metadata = dict(seed=self.seed, ticks=self.ticks, initial=self.initial,
                        scenario=self.scenario, images={}, source_sha256={})
        for role, reference in self.images.items():
            metadata["images"][role] = command("docker", "image", "inspect", reference, "--format", "{{.Id}}").strip()
        for base in (ROOT, self.crowdnav_dir):
            sources = base.glob("*.py") if base == ROOT else [
                *(base / "crowdnav/app").rglob("*.py"), *(base / "api/app").rglob("*.py")]
            for path in sources:
                metadata["source_sha256"][f"{base.name}/{path.relative_to(base)}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(self.directory / "metadata.json", metadata)
        services = {
            "kafka": dict(image="spotify/kafka:latest", environment=dict(ADVERTISED_HOST="kafka", ADVERTISED_PORT="9092"),
                          healthcheck=dict(test=["CMD-SHELL", "bash -c 'echo > /dev/tcp/localhost/9092'"],
                                           interval="2s", timeout="2s", retries=60)),
            "http-server": dict(image=self.images["api"], ports=["127.0.0.1::8080"],
                                depends_on={"kafka": {"condition": "service_healthy"}},
                                command=["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"],
                                volumes=[mount(self.crowdnav_dir / "api/app", "/code/app"),
                                         mount(self.crowdnav_dir / "api/specifications", "/code/specifications")]),
            "crowdnav": dict(image=self.images["crowdnav"],
                             depends_on={"kafka": {"condition": "service_healthy"}},
                             entrypoint=["python", "/results/simulation_worker.py"],
                             environment=dict(SIMULATION_SEED=str(self.seed), SIMULATION_TICKS=str(self.ticks),
                                              CROWDNAV_TEST_SCENARIO=self.scenario or "0",
                                              PYTHONHASHSEED=str(self.seed), PYTHONUNBUFFERED="1"),
                             volumes=[mount(self.crowdnav_dir / "crowdnav", "/app"),
                                      mount(self.directory / "knobs.json", "/app/knobs.json"),
                                      mount(self.directory, "/results", writable=True)]),
        }
        config = self.directory / "compose.json"
        write_json(config, dict(services=services))
        self.compose = ["docker", "compose", "-p", "crowdnav-sac-" + uuid.uuid4().hex[:10], "-f", str(config)]
        try:
            command(*self.compose, "up", "-d", "--wait", "kafka", "http-server")
            address = command(*self.compose, "port", "http-server", "8080").strip()
            self.endpoint = "http://127.0.0.1:" + address.rsplit(":", 1)[1]
            deadline = time.monotonic() + 120
            while True:
                try:
                    response = requests.get(self.endpoint + "/", timeout=3)
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Training API did not start")
                    time.sleep(0.2)
            command(*self.compose, "up", "-d", "crowdnav")
        except BaseException:
            self.close()
            raise
        return CrowdNavClient(self.endpoint, self.directory / "trips.jsonl")

    def wait_finished(self, timeout=None):
        # The timeout must cover the simulator's tail after the final decision.
        if timeout is None:
            timeout = max(300, self.ticks * 0.05)
        deadline = time.monotonic() + timeout
        next_check = time.monotonic()
        while not (self.directory / "result.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Simulation did not reach its horizon")
            if time.monotonic() >= next_check:
                rows = command(*self.compose, "ps", "-a", "--format", "json")
                states = json.loads(rows) if rows.lstrip().startswith("[") else [
                    json.loads(line) for line in rows.splitlines() if line.strip()]
                if any(row.get("State") == "exited" for row in states):
                    if not (self.directory / "result.json").exists():
                        raise RuntimeError("A simulator service exited early; inspect containers.log")
                next_check = time.monotonic() + 5
            time.sleep(0.2)
        return json.loads((self.directory / "result.json").read_text())

    def close(self):
        if self.compose is not None:
            try:
                (self.directory / "containers.log").write_text(command(*self.compose, "logs", "--no-color"))
            finally:
                command(*self.compose, "down", "-v", "--remove-orphans")
                self.compose = None


def summarize(directory):
    directory = Path(directory)
    result = json.loads((directory / "result.json").read_text())
    trips = [json.loads(line) for line in (directory / "trips.jsonl").read_text().splitlines()]
    if len(trips) != result["trip_count"] or any(not 200 < t["tick"] <= result["final_step"] for t in trips):
        raise ValueError("Raw trip count or horizon mismatch")
    if trips:
        overheads = [trip["overhead"] for trip in trips]
        exact_mean = statistics.mean(overheads)
        published_sum = (len(trips) + 1) * result["published_overhead"]
        if not np.isclose(sum(overheads), published_sum, rtol=1e-8):
            raise ValueError("Published sum disagrees with individual trip events")
        result.update(mean_overhead=exact_mean, median_overhead=statistics.median(overheads),
                      p95_overhead=float(np.quantile(overheads, 0.95)),
                      mean_duration=statistics.mean(trip["duration"] for trip in trips),
                      p95_duration=float(np.quantile([trip["duration"] for trip in trips], 0.95)),
                      complaint_rate=sum(t["complaint"] for t in trips) / len(trips))
    write_json(directory / "summary.json", result)
    return result


class CrowdNavEnv(gym.Env):
    """One Gym step is one confirmed decision interval with its completed reward window."""

    metadata = {"render_modes": []}

    def __init__(self, output, settings, initial, crowdnav_dir, episode_ticks=10_000, simulator_seed=101,
                 crowdnav_image="crowdnav-sac/simulation:local", api_image="crowdnav-sac/api:local",
                 scenario=None):
        super().__init__()
        self.output, self.settings, self.episode_ticks = Path(output), settings, episode_ticks
        self.initial, self.scenario = dict(initial), scenario
        self.crowdnav_dir = crowdnav_dir
        self.images = (crowdnav_image, api_image)
        self.episode = 0
        self.next_seed = simulator_seed
        self.current_seed = None
        self.run = self.controller = self.client = self.stream = None
        self.last_progress = time.monotonic()
        self.last_step = None
        self.last_record = None
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        inf = np.inf
        # overhead, completion rate, population, population trend, exploration, rerouting,
        # overhead trend, then the two preceding (exploration, rerouting) pairs.
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0, 0, -inf, -1, -1, -inf, -1, -1, -1, -1], dtype=np.float32),
            high=np.array([inf, inf, inf, inf, 1, 1, inf, 1, 1, 1, 1], dtype=np.float32))
        self.output.mkdir(parents=True, exist_ok=True)

    def _log(self, record):
        enriched = dict(episode=self.episode, simulator_seed=self.current_seed, **record)
        self.stream.write(json.dumps(enriched, allow_nan=False) + "\n")

    def _poll(self):
        try:
            if self.controller.monitor():
                self.controller.analyze()
                if self.controller.latest.step != self.last_step:
                    self.last_step, self.last_progress = self.controller.latest.step, time.monotonic()
                self.controller.execute()
        except requests.RequestException as exc:
            self._log(dict(event="http_error", error=str(exc)))
        except (RuntimeError, ValueError, KeyError) as exc:
            self._log(dict(event="integration_failure", phase=self.controller.phase, error=str(exc)))
            raise
        if time.monotonic() - self.last_progress > 120:
            raise TimeoutError("No new CrowdNav snapshot for 120 seconds")
        time.sleep(0.03)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.episode += 1
        self.current_seed = self.next_seed if seed is None else int(seed)
        self.next_seed = self.current_seed + 1
        directory = self.output / f"episode-{self.episode:04d}-seed-{self.current_seed}"
        self.run = DockerRun(directory, self.current_seed, self.episode_ticks, self.crowdnav_dir, *self.images,
                             initial=self.initial, scenario=self.scenario)
        try:
            self.client = self.run.start()
            self.stream = (directory / "decisions.jsonl").open("w", buffering=1)
            self.controller = DecisionController(self.client, self.settings, log=self._log)
            self.last_progress, self.last_step = time.monotonic(), None
            while self.controller.phase != "ready":
                self._poll()
        except BaseException:
            self.close()
            raise
        return np.array(self.controller.state, dtype=np.float32), dict(simulator_seed=self.current_seed)

    def step(self, action):
        count = self.controller.transition_count
        self.controller.plan(action)
        while self.controller.transition_count == count:
            self._poll()
        record = self.controller.transition
        self.last_record = dict(record)
        terminated = record["after"]["end_step"] == self.episode_ticks
        if terminated:
            self.finish_episode()
        return (np.asarray(record["next_state"], dtype=np.float32), float(record["reward"]),
                terminated, False, dict(record, simulator_seed=self.current_seed))

    def finish_episode(self):
        self.run.wait_finished()
        summary = summarize(self.run.directory)
        audit = verify(self.run.directory)
        write_json(self.run.directory / "window_audit.json", audit)
        self._log(dict(event="episode_finished", summary=summary, window_audit=audit))

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.run is not None:
            self.run.close()
            self.run = None
