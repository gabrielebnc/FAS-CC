"""One isolated CrowdNav stack (Kafka, API, simulator) per run, and the summary of a finished run.

The deployed strategy never imports this module.
"""

import json
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import uuid

import numpy as np
import requests

from client import CrowdNavClient
import scenarios

ROOT = Path(__file__).resolve().parent
# CrowdNav's own startup configuration (upstream knobs.json plus the router's built-in defaults).
DEFAULTS = dict(route_random_sigma=0.2, exploration_percentage=0.0, max_speed_and_length_factor=1,
                average_edge_duration_factor=1, freshness_update_factor=10, freshness_cut_off_value=90,
                re_route_every_ticks=60, total_car_counter=750, edge_average_influence=140)
# knobs.json, which the simulator reads at startup, uses camel-case names.
STARTUP_KNOBS = dict(explorationPercentage="exploration_percentage", reRouteEveryTicks="re_route_every_ticks",
                     routeRandomSigma="route_random_sigma", maxSpeedAndLengthFactor="max_speed_and_length_factor",
                     averageEdgeDurationFactor="average_edge_duration_factor",
                     freshnessUpdateFactor="freshness_update_factor", freshnessCutOffValue="freshness_cut_off_value")


def command(*args):
    try:
        return subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            timeout=300
        ).stdout

    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Docker command failed: {exc.cmd}\n"
            f"Exit code: {exc.returncode}\n"
            f"STDOUT: {exc.stdout}\n"
            f"STDERR: {exc.stderr}"
        ) from exc

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def mount(source, target, writable=False):
    return dict(type="bind", source=str(source.resolve()), target=target, read_only=not writable)


class DockerRun:
    """Own exactly one fresh Kafka/API/SUMO stack, with no shared Kafka state."""

    def __init__(self, directory, seed, ticks, crowdnav_dir, crowdnav_image, api_image, initial, scenario=None, protect_population=True):
        self.crowdnav_dir = Path(crowdnav_dir).resolve()
        for part in ("crowdnav/app", "api/app", "api/specifications"):
            if not (self.crowdnav_dir / part).is_dir():
                raise ValueError(f"{crowdnav_dir} is not a CrowdNav checkout: missing {part}")
        self.directory, self.seed, self.ticks = Path(directory).resolve(), seed, ticks
        self.initial, self.events = dict(initial), scenarios.resolve(scenario)
        self.images = dict(crowdnav=crowdnav_image, api=api_image)
        self.compose = self.endpoint = None
        self.protect_population = protect_population

    def start(self):
        """Start the stack and return a client once the API answers."""
        self.directory.mkdir(parents=True, exist_ok=False)
        write_json(self.directory / "initial.json", self.initial)
        write_json(self.directory / "scenario.json", self.events)
        write_json(self.directory / "knobs.json", {camel: self.initial[snake] for camel, snake in STARTUP_KNOBS.items()})
        shutil.copyfile(ROOT / "simulation_worker.py", self.directory / "simulation_worker.py")
        healthy = {"kafka": {"condition": "service_healthy"}}
        services = {
            "kafka": dict(image="spotify/kafka:latest", environment=dict(ADVERTISED_HOST="kafka", ADVERTISED_PORT="9092"),
                          healthcheck=dict(test=["CMD-SHELL", "bash -c 'echo > /dev/tcp/localhost/9092'"],
                                           interval="2s", timeout="2s", retries=60)),
            "http-server": dict(image=self.images["api"], ports=["127.0.0.1::8080"], depends_on=healthy,
                                command=["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"],
                                volumes=[mount(self.crowdnav_dir / "api/app", "/code/app"),
                                         mount(self.crowdnav_dir / "api/specifications", "/code/specifications")]),
            "crowdnav": dict(image=self.images["crowdnav"], depends_on=healthy,
                             entrypoint=["python", "/results/simulation_worker.py"],
                             environment=dict(SIMULATION_SEED=str(self.seed), SIMULATION_TICKS=str(self.ticks),
                                              PYTHONHASHSEED=str(self.seed), PYTHONUNBUFFERED="1",
                                              PROTECT_POPULATION=("1" if self.protect_population else "0")),
                             volumes=[mount(self.crowdnav_dir / "crowdnav", "/app"),
                                      mount(self.directory / "knobs.json", "/app/knobs.json"),
                                      mount(self.directory, "/results", writable=True)]),
        }
        compose_file = self.directory / "compose.json"
        write_json(compose_file, dict(services=services))
        self.compose = ["docker", "compose", "-p", "crowdnav-sac-" + uuid.uuid4().hex[:10], "-f", str(compose_file)]
        try:
            command(*self.compose, "up", "-d", "--wait", "kafka", "http-server")
            address = command(*self.compose, "port", "http-server", "8080").strip()
            self.endpoint = "http://127.0.0.1:" + address.rsplit(":", 1)[1]
            self._wait_for_api()
            command(*self.compose, "up", "-d", "crowdnav")
        except BaseException:
            self.close()
            raise
        return CrowdNavClient(self.endpoint, self.directory / "trips.jsonl")

    def _wait_for_api(self, timeout=120):
        deadline = time.monotonic() + timeout
        while True:
            try:
                requests.get(self.endpoint + "/", timeout=3).raise_for_status()
                return
            except requests.RequestException:
                if time.monotonic() > deadline:
                    raise TimeoutError("The CrowdNav API did not start")
                time.sleep(0.2)

    def wait_finished(self, timeout=None):
        """Wait for the worker's result.json; fail early if a service exits first."""
        deadline = time.monotonic() + (timeout or max(300, self.ticks * 0.05))
        next_check = time.monotonic()
        while not (self.directory / "result.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Simulation did not reach its horizon")
            if time.monotonic() >= next_check:
                rows = command(*self.compose, "ps", "-a", "--format", "json")
                states = json.loads(rows) if rows.lstrip().startswith("[") else [
                    json.loads(line) for line in rows.splitlines() if line.strip()]
                if any(row.get("State") == "exited" for row in states) and not (self.directory / "result.json").exists():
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


def summarize(directory, strict=False):
    """Add the exact overhead statistics of a finished run to its result and write summary.json."""
    directory = Path(directory)
    result = json.loads((directory / "result.json").read_text())
    trips = [json.loads(line) for line in (directory / "trips.jsonl").read_text().splitlines()]
    if len(trips) != result["trip_count"] or any(not 200 < t["tick"] <= result["final_step"] for t in trips):
        raise ValueError("Raw trip count or horizon mismatch")
    if trips:
        overheads = [trip["overhead"] for trip in trips]
        if not np.isclose(sum(overheads), (len(trips) + 1) * result["published_overhead"], rtol=1e-8):
            raise ValueError("Published overhead disagrees with the individual trips")
        result.update(mean_overhead=statistics.mean(overheads), median_overhead=statistics.median(overheads),
                      p95_overhead=float(np.quantile(overheads, 0.95)))
    route_records = [
        json.loads(line)
        for line in (directory / "routes.jsonl").read_text().splitlines()
    ]
    if strict:
        if result["final_step"] != 10000:
            raise ValueError("Incomplete simulation")

        if not trips:
            raise ValueError("No completed trips")

        if result.get("population_violations", 0):
            raise ValueError("Scenario population was overwritten")

        measured = [
            r for r in route_records
            if r["step"] > 200
        ]

        expected_steps = list(
            range(201, result["final_step"] + 1)
        )

        if [r["step"] for r in measured] != expected_steps:
            raise ValueError("Incomplete routing measurements")

        if any(
            "routing_duration" not in r
            or not np.isfinite(r["routing_duration"])
            or r["routing_duration"] < 0
            for r in measured
        ):
            raise ValueError("Invalid routing durations")

    durations = [
        r["routing_duration"]
        for r in route_records
        if "routing_duration" in r and r["step"] > 200
    ]

    if durations:
        result["median_routing_duration"] = statistics.median(durations)
        result["mean_routing_duration"] = statistics.mean(durations)

    full_durations = [
        r["routing_duration"]
        for r in route_records
        if "routing_duration" in r
    ]

    if full_durations:
        result["median_routing_duration_full"] = (
            statistics.median(full_durations)
        )
    write_json(directory / "summary.json", result)
    return result
