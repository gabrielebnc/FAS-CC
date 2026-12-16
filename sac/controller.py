"""CC3 fast-adaptation training controller.

The actor uses only standard monitoring data. Decisions are periodic, observations
use rolling windows, and each reward covers the interval between consecutive
observed decision boundaries. Exact trip medians and router counts are training-only.
"""

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

import requests

KNOBS = (
    "route_random_sigma", "exploration_percentage", "max_speed_and_length_factor",
    "average_edge_duration_factor", "freshness_update_factor", "freshness_cut_off_value",
    "re_route_every_ticks", "total_car_counter", "edge_average_influence",
)
FEATURES = (
    "overhead",
    "overhead_ratio",
    "normalized_throughput",
    "normalized_throughput_ratio",
    "population",
    "population_change",
    "reroute",
    "freshness",
)
DECIDED = ("re_route_every_ticks", "freshness_cut_off_value", "route_random_sigma")


@dataclass(frozen=True)
class Settings:
    decision_ticks: int
    observation_ticks: int
    reference_ticks: int
    overhead_scale: float
    completion_rate_scale: float
    population_scale: int
    reroute_min: int
    reroute_max: int
    start_reroute: int
    cutoff_min: int
    cutoff_max: int
    cutoff: int
    route_random_sigma: float
    median_reference: float
    route_rate_budget: float
    route_penalty: float
    reward_offset: float
    reward_scale: float
    retry_ticks: int
    max_attempts: int

    def __post_init__(self):
        for name in ("decision_ticks", "observation_ticks", "reference_ticks",
                     "population_scale", "reroute_min", "reroute_max", "start_reroute",
                     "cutoff", "retry_ticks", "max_attempts"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.observation_ticks < self.decision_ticks:
            raise ValueError("Observation window must cover at least one decision interval")
        if self.observation_ticks % self.decision_ticks:
            raise ValueError("observation_ticks must be a multiple of decision_ticks")
        if not self.reroute_min < self.start_reroute < self.reroute_max:
            raise ValueError("start_reroute must lie strictly inside the action bounds")
        for name in ("overhead_scale", "completion_rate_scale", "median_reference",
                     "route_rate_budget", "reward_scale"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("route_penalty", "route_random_sigma"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not math.isfinite(self.reward_offset):
            raise ValueError("reward_offset must be finite")
        if not 0 < self.cutoff_min < self.cutoff < self.cutoff_max:
            raise ValueError("Invalid freshness action bounds")

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def clip_unit(value):
    return max(-1.0, min(1.0, value))


def log_scale(value, low, high):
    """Map [low, high] log-uniformly to [-1, 1], clipped."""
    return clip_unit(2 * math.log(max(value, low) / low) / math.log(high / low) - 1)


def action_configuration(action, current, settings):
    """Map two SAC actions to rerouting and freshness."""
    if len(action) != 2:
        raise ValueError("SAC action must contain two values")

    u, v = map(float, action)

    if not (-1 <= u <= 1 and -1 <= v <= 1):
        raise ValueError("SAC actions must lie in [-1, 1]")

    s = settings

    interval = s.reroute_min * (
        s.reroute_max / s.reroute_min
    ) ** ((u + 1) / 2)

    freshness = s.cutoff_min * (
        s.cutoff_max / s.cutoff_min
    ) ** ((v + 1) / 2)

    return dict(
        current,
        re_route_every_ticks=round(interval),
        freshness_cut_off_value=round(freshness),
        route_random_sigma=s.route_random_sigma
    )


def configurations_match(actual, expected):
    # The car target belongs to the scenario, not to the strategy.
    return set(actual) == set(expected) and all(
        math.isclose(actual[key], expected[key], rel_tol=1e-9, abs_tol=1e-9)
        for key in expected if key != "total_car_counter")


@dataclass(frozen=True)
class Boundary:
    step: int
    trips: int
    overhead_sum: float
    population: int

    @classmethod
    def from_stats(cls, stats):
        for key in ("step", "total_trips", "driving_car_counter"):
            if type(stats[key]) is not int or stats[key] < 0:
                raise ValueError(f"Invalid monitoring counter: {key}")
        if not math.isfinite(stats["total_trip_overhead_average"]) or stats["total_trip_overhead_average"] < 0:
            raise ValueError("Invalid monitored overhead average")
        n = stats["total_trips"]
        # CrowdNav increments n before addToAverage: published average = sum / (n + 1).
        return cls(stats["step"], n, (n + 1) * stats["total_trip_overhead_average"], stats["driving_car_counter"])


def monitoring_window(start, end):
    """Window statistics reconstructed solely from the standard monitor."""
    ticks, trips = end.step - start.step, end.trips - start.trips
    overhead_sum = end.overhead_sum - start.overhead_sum
    if ticks <= 0 or trips < 0 or overhead_sum < -1e-7:
        raise RuntimeError("CrowdNav counters reset during a measurement")
    overhead_sum = max(0.0, overhead_sum)
    return dict(start_step=start.step, end_step=end.step, ticks=ticks, trips=trips,
                mean_overhead=overhead_sum / trips if trips else None,
                completion_rate=trips / ticks,
                population_start=start.population, population_end=end.population)


def measurement(start, end, overheads):
    """Training-only reward measurement with exact individual-trip median."""
    window = monitoring_window(start, end)
    if len(overheads) != window["trips"]:
        raise RuntimeError("The trip log does not hold every trip of the window")
    if not math.isclose(sum(overheads), end.overhead_sum - start.overhead_sum,
                        rel_tol=1e-8, abs_tol=1e-7):
        raise RuntimeError("The trip log disagrees with the monitored cumulative overhead")
    return dict(window, overhead=median(overheads) if overheads else None)


def boundary_at_or_before(boundaries, tick):
    """Latest observed boundary at/before tick, or earliest available during startup."""
    for boundary in reversed(boundaries):
        if boundary.step <= tick:
            return boundary
    return boundaries[0]


def observation_windows(boundaries, end, settings):
    """Recent rolling window and a separate, preceding reference window.

    Missing tick snapshots are not interpolated: use the last observed boundary
    at or before each target and normalize using the actual elapsed ticks.
    During startup the reference may be shorter than requested or absent.
    """
    start = boundary_at_or_before(boundaries, end.step - settings.observation_ticks)
    reference_start = boundary_at_or_before(boundaries, start.step - settings.reference_ticks)
    recent = monitoring_window(start, end)
    reference = (monitoring_window(reference_start, start)
                 if reference_start.step < start.step else None)
    return recent, reference, reference_start


def relative_change(value, reference):
    """Bound the relative change; absent references provide no trend signal."""
    if value is None or reference is None:
        return 0.0
    return clip_unit((value - reference) / max(reference, 1e-6))


def normalized_throughput(window, settings):
    if window is None:
        return None

    population = max(
        1.0,
        (window["population_start"] +
         window["population_end"]) / 2
    )

    return (
        window["completion_rate"]
        * settings.population_scale
        / population
    )

def observation(window, reference, config, settings):
    """Eight features in the exact order declared by FEATURES."""
    s = settings

    mean = window["mean_overhead"]
    reference_mean = (
        reference["mean_overhead"]
        if reference is not None else None
    )

    overhead = mean if mean is not None else (
        reference_mean if reference_mean is not None
        else s.overhead_scale
    )

    rate = normalized_throughput(window, s)
    reference_rate = normalized_throughput(reference, s)

    change = (
        window["population_end"] - window["population_start"]
    ) / s.population_scale

    return [
        overhead / s.overhead_scale,
        relative_change(mean, reference_mean),
        rate / s.completion_rate_scale,
        relative_change(rate, reference_rate),
        window["population_end"] / s.population_scale,
        clip_unit(change),
        log_scale(
            config["re_route_every_ticks"],
            s.reroute_min,
            s.reroute_max
        ),
        log_scale(
            config["freshness_cut_off_value"],
            s.cutoff_min,
            s.cutoff_max
        )
    ]


def reward(window, routes, cars, settings):
    """Minimize trip overhead subject to a routing budget."""

    median_overhead = (
        window["overhead"]
        if window["overhead"] is not None
        else 30.0
    )

    budget = (
        settings.route_rate_budget
        * cars
        * window["ticks"]
    )

    if not math.isfinite(budget) or budget <= 0:
        raise RuntimeError(
            "Routing budget must be positive in a reward window"
        )

    normalized = median_overhead / settings.median_reference
    route_ratio = routes / budget
    excess = max(0.0, route_ratio - 1.0)

    raw = (
        -normalized
        - settings.route_penalty * excess
    )

    return dict(
        reward=(raw + settings.reward_offset)
               * settings.reward_scale,
        normalized_median=normalized,
        route_ratio=route_ratio,
        route_excess=excess,
        routes=routes,
        mean_cars=cars
    )

def dense(layer, values):
    return [sum(w * x for w, x in zip(row, values)) + bias for row, bias in zip(layer["weight"], layer["bias"])]


class FrozenActor:
    """Evaluate exported ReLU layers and the tanh mean head with standard Python."""

    def __init__(self, data):
        self.data = data
        self.settings = Settings.from_dict(data["settings"])
        if data["features"] != list(FEATURES) or len(data["layers"]) != 3:
            raise ValueError("Exported actor has an incompatible layout")
        width = len(FEATURES)
        for layer in data["layers"]:
            weights, biases = layer["weight"], layer["bias"]
            if not biases or len(weights) != len(biases) or any(len(row) != width for row in weights):
                raise ValueError("Invalid layer dimensions")
            if not all(math.isfinite(v) for v in [*biases, *(w for row in weights for w in row)]):
                raise ValueError("Nonfinite weights")
            width = len(biases)
        if width != 2:
            raise ValueError("Expected two actor outputs")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def __call__(self, state):
        values = [float(v) for v in state]
        if len(values) != len(FEATURES) or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid actor observation")
        *hidden, head = self.data["layers"]
        for layer in hidden:
            values = [max(0.0, x) for x in dense(layer, values)]
        return [math.tanh(x) for x in dense(head, values)]


class DecisionController:
    """Periodic SAC decisions with rolling observations and command confirmation.

    First decision at observation_ticks, then every decision_ticks. The actual
    observed boundary can be slightly later than its scheduled tick. Rewards
    partition the time after the first decision without overlap. One command
    may be in flight; failed or unconfirmed training episodes are discarded.
    """

    def __init__(self, client, settings, log=None):
        self.client, self.settings = client, settings
        self.log = log or (lambda record: None)
        self.phase = "acquire"
        self.snapshot = self.latest = self.config = self.expected = None
        self.window_start = self.state = self.pending = self.transition = None
        self.deadline = self.last_attempt_step = None
        self.attempts = self.transition_count = 0
        self.boundaries = deque()

    def monitor(self):
        self.snapshot = self.client.snapshot()
        return self.snapshot is not None

    def analyze(self):
        if self.snapshot is None:
            return False
        self.observe(self.snapshot)
        return self.phase == "ready"

    def observe(self, snapshot):
        s = self.settings
        current = Boundary.from_stats(snapshot["car_stats"])
        config = {key: snapshot["configs"][key] for key in KNOBS}
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in config.values()):
            raise ValueError("Invalid routing configuration")
        if self.latest is not None:
            if current.step < self.latest.step or current.trips < self.latest.trips:
                raise RuntimeError("CrowdNav reset; discard the episode")
            if current.step == self.latest.step:
                return
        self.latest, self.config = current, config
        self.boundaries.append(current)
        if self.phase == "acquire":
            start = dict(re_route_every_ticks=s.start_reroute, freshness_cut_off_value=s.cutoff,
                         route_random_sigma=s.route_random_sigma)
            self.expected = dict(config, **start)
            self.phase = "initialize"
            self.log(dict(event="start_configuration_requested", step=current.step, configuration=self.expected))
        if self.phase == "initialize":
            if not configurations_match(config, self.expected):
                return
            self.phase, self.deadline = "periodic", s.observation_ticks
            self.log(dict(event="acquisition", step=current.step, configuration=config))
        if self.phase == "await_application":
            if configurations_match(config, self.expected):
                if current.step >= self.deadline:
                    raise RuntimeError("Action confirmed too late for its reward window")
                self._confirm()
            elif not configurations_match(config, self.pending["old_configuration"]):
                raise RuntimeError("Unexpected configuration while awaiting application")
            elif current.step >= self.deadline:
                raise RuntimeError("Action not confirmed within its decision interval")
            return
        if not configurations_match(config, self.expected):
            raise RuntimeError("Configuration drift; discard the episode")
        if self.phase == "periodic" and current.step >= self.deadline:
            self._close_window(current, config)

    def _close_window(self, end, config):
        s = self.settings
        if end.step >= self.deadline + s.decision_ticks:
            raise RuntimeError("Missed a complete decision window")
        recent, reference, reference_start = observation_windows(self.boundaries, end, s)
        state = observation(recent, reference, config, s)
        if self.pending is None:
            self.log(dict(event="initial_window", window=recent, reference_window=reference, state=state))
        else:
            start = self.window_start
            # Only the reward needs exact trip overheads and exact router counts.
            after = measurement(start, end, self.client.trip_overheads(start.trips, end.trips))
            routes, cars = self.client.route_window(start.step, end.step)
            self.transition = dict(**self.pending, after=after, next_state=state,
                                   observation_window=recent, reference_window=reference,
                                   **reward(after, routes, cars, s))
            self.transition_count += 1
            self.log(dict(event="transition", **self.transition))
        # Retain the reference's first boundary and every later snapshot.
        while self.boundaries[0].step < reference_start.step:
            self.boundaries.popleft()
        self.window_start, self.state, self.pending = end, state, None
        self.deadline += s.decision_ticks
        self.phase = "ready"

    def plan(self, action):
        if self.phase != "ready":
            raise RuntimeError("A complete observation is required before planning")
        desired = action_configuration(action, self.config, self.settings)
        self.pending = dict(state=list(self.state), action=[float(x) for x in action], decision_step=self.latest.step,
                            old_configuration=dict(self.config), requested_configuration=desired)
        self.expected = desired
        self.attempts, self.last_attempt_step = 0, None
        self.phase = "await_application"
        if configurations_match(self.config, desired):
            self._confirm()

    def _confirm(self):
        self.pending["confirmed_step"] = self.latest.step
        self.phase = "periodic"
        self.log(dict(event="application_confirmed", **self.pending))

    def execute(self):
        if self.phase not in ("initialize", "await_application"):
            return False
        step = self.latest.step
        if self.last_attempt_step is not None and step - self.last_attempt_step < self.settings.retry_ticks:
            return False
        if self.attempts >= self.settings.max_attempts:
            raise RuntimeError("Configuration was not confirmed after the allowed attempts")
        self.last_attempt_step = step
        self.attempts += 1
        # All nine knobs are sent; preserve the scenario's latest car target.
        command = dict(self.config, **{key: self.expected[key] for key in DECIDED})
        try:
            self.client.apply(command)
        except (requests.RequestException, RuntimeError) as exc:
            self.log(dict(event="command_failed", step=step, attempt=self.attempts, error=str(exc)))
            return False
        self.log(dict(event="command_accepted", step=step, attempt=self.attempts, configuration=command))
        return True
