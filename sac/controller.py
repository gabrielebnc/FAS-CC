"""The CC2 measurement contract: settings, observations, reward, decision controller, frozen actor.

Learning belongs to train.py. This file knows only how a decision window is measured, how an
action becomes a routing configuration, how a command is confirmed, and how the exported actor
is evaluated. The deployed strategy (UPISAS/strategies/cc2_strategy.py) implements the same
observation and action mapping without this module.
"""

from collections import deque
from dataclasses import asdict, dataclass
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
CONTROLLED = ("exploration_percentage", "re_route_every_ticks")
FEATURES = (
    "overhead", "completion_rate", "population", "population_trend", "exploration", "rerouting",
    "overhead_trend", "exploration_lag1", "rerouting_lag1", "exploration_lag2", "rerouting_lag2",
)

# Checkpoints written by the earlier, more general trainer carry these fields. They are accepted
# only with the values this recipe implements. The deployed strategy still checks the last two.
RECIPE_CONSTANTS = dict(
    settlement_ticks=0, initial_settlement_ticks=0, application_reserve_ticks=0,
    zero_exploration_for_negative_actions=False, include_overhead_trend=True,
    overhead_statistic="median", reward_mode="negative_normalized_overhead",
)
IGNORED_LEGACY_FIELDS = ("warmup_ticks",)


@dataclass(frozen=True)
class Settings:
    reactive_interval_ticks: int
    window_ticks: int
    overhead_scale: float
    rate_scale: float
    rate_floor: float
    population_scale: int
    trend_ticks: int
    exploration_max: float
    reroute_min: int
    reroute_midpoint: int
    reroute_max: int
    fixed_freshness_cutoff: int
    throughput_weight: float
    retry_ticks: int
    max_attempts: int
    version: str
    calibration: str

    def __post_init__(self):
        for key in ("reactive_interval_ticks", "window_ticks", "population_scale", "trend_ticks",
                    "retry_ticks", "max_attempts", "reroute_min", "reroute_midpoint", "reroute_max",
                    "fixed_freshness_cutoff"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("overhead_scale", "rate_scale", "rate_floor", "exploration_max"):
            value = getattr(self, key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
        if not isinstance(self.throughput_weight, (int, float)) or not (
                math.isfinite(self.throughput_weight) and self.throughput_weight >= 0):
            raise ValueError("throughput_weight must be nonnegative and finite")
        if self.exploration_max > 1 or not self.reroute_min < self.reroute_midpoint < self.reroute_max:
            raise ValueError("Invalid action bounds")

    @classmethod
    def from_dict(cls, data):
        data = {key: value for key, value in data.items() if key not in IGNORED_LEGACY_FIELDS}
        for key, expected in RECIPE_CONSTANTS.items():
            if data.pop(key, expected) != expected:
                raise ValueError(f"Unsupported setting {key}={data.get(key)!r}: "
                                 f"this trainer implements the periodic CC2 recipe only")
        return cls(**data)

    def deployment_dict(self):
        """Settings as stored in an exported actor, including the fields the deployed strategy checks."""
        return {**asdict(self), "overhead_statistic": "median",
                "zero_exploration_for_negative_actions": False}


def action_configuration(action, current, settings):
    """Map a normalized SAC action in [-1, 1]^2 to a routing configuration."""
    if len(action) != 2 or any(not math.isfinite(float(x)) or not -1 <= x <= 1 for x in action):
        raise ValueError("SAC action must contain two finite values in [-1, 1]")
    config = dict(current)
    config["freshness_cut_off_value"] = settings.fixed_freshness_cutoff
    u, v = map(float, action)
    config[CONTROLLED[0]] = settings.exploration_max * ((u + 1) / 2)
    midpoint = settings.reroute_midpoint
    endpoint = settings.reroute_min if v < 0 else settings.reroute_max
    interval = midpoint * (endpoint / midpoint) ** abs(v)
    config[CONTROLLED[1]] = max(settings.reroute_min, min(settings.reroute_max, round(interval)))
    return config


def configurations_match(actual, expected):
    # Target population is an external workload input, not a routing decision.
    return set(actual) == set(expected) and all(
        math.isclose(actual[key], expected[key], rel_tol=1e-9, abs_tol=1e-9)
        for key in expected if key != "total_car_counter")


@dataclass(frozen=True)
class Boundary:
    step: int
    trips: int
    overhead_sum: float
    duration_sum: float
    complaints: int
    population: int

    @classmethod
    def from_stats(cls, stats):
        for key in ("step", "total_trips", "total_complaints", "driving_car_counter"):
            if type(stats[key]) is not int or stats[key] < 0:
                raise ValueError(f"Invalid monitoring counter: {key}")
        for key in ("total_trip_overhead_average", "total_trip_average"):
            if not math.isfinite(stats[key]) or stats[key] < 0:
                raise ValueError(f"Invalid monitoring average: {key}")
        n = stats["total_trips"]
        # CrowdNav increments n before addToAverage: its average is sum / (n + 1).
        return cls(stats["step"], n, (n + 1) * stats["total_trip_overhead_average"],
                   (n + 1) * stats["total_trip_average"], stats["total_complaints"],
                   stats["driving_car_counter"])


def measurement(start, end, overheads=None):
    """Summarize the trips completed between two boundaries.

    With the individual trip overheads, the window statistic is their exact median (the state
    feature). Without them it is the mean taken from the cumulative sums (the reward).
    """
    ticks, trips = end.step - start.step, end.trips - start.trips
    if ticks <= 0 or trips < 0 or end.complaints < start.complaints:
        raise RuntimeError("CrowdNav counters reset during a measurement")
    overhead_sum = end.overhead_sum - start.overhead_sum
    duration_sum = end.duration_sum - start.duration_sum
    if overhead_sum < -1e-7 or duration_sum < -1e-7:
        raise RuntimeError("Cumulative trip sums decreased")
    mean_overhead = overhead_sum / trips if trips else None
    selected, statistic = mean_overhead, "mean"
    if overheads is not None:
        if len(overheads) != trips:
            raise RuntimeError("Exact median requires every completed trip in the window")
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in overheads):
            raise ValueError("Invalid individual trip overhead")
        if not math.isclose(sum(overheads), overhead_sum, rel_tol=1e-8, abs_tol=1e-7):
            raise RuntimeError("Trip-window values disagree with monitored cumulative overhead")
        selected, statistic = (median(overheads) if trips else None), "median"
    return dict(start_step=start.step, end_step=end.step, ticks=ticks, completed_trips=trips,
                start_trip_count=start.trips, end_trip_count=end.trips, overhead_sum=overhead_sum,
                overhead=selected, overhead_statistic=statistic, mean_overhead=mean_overhead,
                duration=duration_sum / trips if trips else None,
                completion_rate=trips / ticks,
                complaint_rate=(end.complaints - start.complaints) / trips if trips else None,
                population_start=start.population, population_end=end.population,
                population_slope=(end.population - start.population) / ticks,
                low_confidence=trips < 30)


def observation(window, config, settings, previous_window=None):
    """The seven current-situation features. Routing history is appended by the controller."""
    # Undefined measured overhead stays null in logs. Only the state uses the cap.
    overhead = window["overhead"] if window["overhead"] is not None else 30.0
    trend = 0.0
    if previous_window is not None and previous_window["overhead"] is not None and window["overhead"] is not None:
        previous = previous_window["overhead"]
        trend = (window["overhead"] - previous) / max(previous, 1e-6)
    return [overhead / settings.overhead_scale, window["completion_rate"] / settings.rate_scale,
            window["population_end"] / settings.population_scale,
            window["population_slope"] * settings.trend_ticks / settings.population_scale,
            2 * config[CONTROLLED[0]] / settings.exploration_max - 1,
            2 * math.log(config[CONTROLLED[1]] / settings.reroute_min)
            / math.log(settings.reroute_max / settings.reroute_min) - 1,
            trend]


def reward(after, settings):
    """Negative normalized mean overhead of the reward window, minus a low-throughput penalty."""
    penalty = settings.throughput_weight * max(0, 1 - after["completion_rate"] / settings.rate_floor)
    # A window with no completions receives the capped travel cost too.
    overhead = after["overhead"] if after["overhead"] is not None else 30.0
    normalized = overhead / settings.overhead_scale
    return dict(reward=-normalized - penalty,
                reward_source="negative_normalized_overhead" if after["overhead"] is not None
                else "no_completion_penalty",
                normalized_overhead=normalized, throughput_penalty=penalty)


class FrozenActor:
    """Evaluate exported ReLU layers and the tanh mean head with standard Python."""

    def __init__(self, data):
        self.data = data
        self.settings = Settings.from_dict(data["settings"])
        if data["features"] != list(FEATURES):
            raise ValueError("Exported actor has an incompatible feature order")
        if len(data["layers"]) != 3:
            raise ValueError("Expected two actor hidden layers and one mean head")
        width = len(FEATURES)
        for layer in data["layers"]:
            weights, biases = layer["weight"], layer["bias"]
            if not biases or len(weights) != len(biases) or any(len(row) != width for row in weights):
                raise ValueError("Invalid checkpoint layer dimensions")
            if any(not math.isfinite(value) for row in weights for value in row) or any(
                    not math.isfinite(value) for value in biases):
                raise ValueError("Checkpoint contains nonfinite weights")
            width = len(biases)
        if width != 2:
            raise ValueError("Expected two actor outputs")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def __call__(self, state):
        values = [float(value) for value in state]
        if len(values) != len(FEATURES) or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid actor observation")
        for index, layer in enumerate(self.data["layers"]):
            values = [sum(w * x for w, x in zip(row, values)) + bias
                      for row, bias in zip(layer["weight"], layer["bias"])]
            if index < len(self.data["layers"]) - 1:
                values = [max(0.0, x) for x in values]
        return [math.tanh(x) for x in values]


class DecisionController:
    """One outstanding action per decision interval, with confirmation of each command.

    The training environment calls monitor(), analyze(), plan(action) and execute(). A decision is
    possible once `phase` is "ready". A reset, unexpected knob change, or unconfirmed command
    raises; the caller logs the failure and starts a fresh run, so invalid transitions never reach
    replay. Duplicate snapshots do not advance the state machine.

    Decision boundaries are the multiples of `reactive_interval_ticks` from twice that interval.
    The state at each boundary uses the trailing `window_ticks` of completed trips. The reward
    window runs from the previous boundary to the current one, so trips that departed under earlier
    settings contribute to it.
    """

    def __init__(self, client, settings, log=None):
        self.client = client
        self.settings = settings
        self.log = log or (lambda record: None)
        self.phase = "acquire"
        self.snapshot = self.latest = self.config = self.expected = None
        self.window = self.state = self.pending = self.transition = None
        self.deadline = self.last_attempt_step = None
        self.attempts = self.transition_count = 0
        self.boundaries = deque()
        self.configuration_history = deque(maxlen=2)
        self.reward_start = self.frozen_boundaries = None

    def monitor(self):
        snapshot = self.client.snapshot()
        if snapshot is None:
            return False
        self.snapshot = snapshot
        return True

    def analyze(self):
        if self.snapshot is None:
            return False
        self.observe(self.snapshot)
        return self.phase == "ready"

    def observe(self, snapshot):
        s = self.settings
        current = Boundary.from_stats(snapshot["car_stats"])
        config = {key: snapshot["configs"][key] for key in KNOBS}
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in config.values()):
            raise ValueError("Invalid routing configuration")
        if self.latest is not None:
            if current.step < self.latest.step or current.trips < self.latest.trips:
                raise RuntimeError("CrowdNav reset; discard the pending transition")
            if current.step == self.latest.step:
                # The same snapshot can be seen again before the simulator advances.
                if self.phase == "periodic" and self.frozen_boundaries:
                    self._periodic_window(current, config)
                return
        if self.config is not None and config["total_car_counter"] != self.config["total_car_counter"]:
            self.log(dict(event="workload_changed", step=current.step,
                          previous_target=self.config["total_car_counter"],
                          target=config["total_car_counter"]))
        self.latest, self.config = current, config
        self.boundaries.append(current)
        cutoff = current.step - s.window_ticks
        while len(self.boundaries) > 1 and self.boundaries[1].step <= cutoff:
            self.boundaries.popleft()

        if self.phase == "acquire":
            # Every episode starts from 0% exploration, the shortest rerouting interval and the
            # fixed freshness cutoff. Request them if the simulator started elsewhere.
            self.expected = dict(config, freshness_cut_off_value=s.fixed_freshness_cutoff,
                                 exploration_percentage=0.0, re_route_every_ticks=s.reroute_min)
            if not configurations_match(config, self.expected):
                self.phase = "initialize"
                self.log(dict(event="startup_configuration_requested", step=current.step,
                              configuration=self.expected))
        if self.phase == "initialize":
            if not configurations_match(config, self.expected):
                return
            self.phase = "acquire"
        if not (0 <= config[CONTROLLED[0]] <= s.exploration_max
                and s.reroute_min <= config[CONTROLLED[1]] <= s.reroute_max):
            raise RuntimeError("Monitored configuration is outside SAC action bounds")
        if self.phase == "acquire":
            self.expected = dict(config)
            self.phase = "periodic"
            self.deadline = 2 * s.reactive_interval_ticks
            self.log(dict(event="acquisition", step=current.step, configuration=config,
                          settlement_deadline=self.deadline))
        if self.phase == "await_application":
            if configurations_match(config, self.expected):
                self._confirm()
            elif not configurations_match(config, self.pending["old_configuration"]):
                raise RuntimeError("Unexpected configuration while awaiting application")
            return
        if not configurations_match(config, self.expected):
            raise RuntimeError("Configuration drift; discard the pending transition")
        if self.phase == "periodic":
            self._periodic_window(current, config)

    def _periodic_window(self, current, config):
        s = self.settings
        if current.step < self.deadline:
            return
        interval = s.reactive_interval_ticks
        if current.step >= self.deadline + interval:
            raise RuntimeError("Missed a complete decision interval")
        if self.frozen_boundaries is None:
            start = self.boundaries[0]
            if current.step - start.step < s.window_ticks:
                return
            # Fix the window boundaries, so a retry after a failed read measures the same window.
            self.frozen_boundaries = start, current
        start, end = self.frozen_boundaries
        window = measurement(start, end, self.client.trip_overheads(start.trips, end.trips))
        state = observation(window, config, s, self.window)
        current_pair = state[4:6]
        if not self.configuration_history:
            self.configuration_history.extend([current_pair, current_pair])
        for pair in reversed(self.configuration_history):
            state.extend(pair)
        if self.pending is None:
            self.log(dict(event="initial_window", window=window, state=state))
        else:
            after = measurement(self.reward_start, end)
            self.transition = dict(**self.pending, after=after, state_window=window,
                                   next_state=state, reward_version=s.version,
                                   overhead_scale=s.overhead_scale, rate_floor=s.rate_floor,
                                   throughput_weight=s.throughput_weight, **reward(after, s))
            self.transition_count += 1
            self.log(dict(event="transition", **self.transition))
        self.configuration_history.append(current_pair)
        self.reward_start = end
        self.frozen_boundaries = None
        self.deadline += interval
        self.window, self.state = window, state
        self.pending = None
        self.phase = "ready"

    def plan(self, action):
        if self.phase != "ready":
            raise RuntimeError("A complete stable window is required before planning")
        desired = action_configuration(action, self.config, self.settings)
        self.pending = dict(state=list(self.state), action=[float(x) for x in action],
                            before=dict(self.window), decision_step=self.latest.step,
                            old_configuration=dict(self.config), requested_configuration=desired)
        self.expected = desired
        self.attempts = 0
        self.last_attempt_step = None
        self.phase = "await_application"
        if configurations_match(self.config, desired):
            self._confirm()
        return True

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
            raise RuntimeError("Configuration was not confirmed after three attempts")
        self.last_attempt_step = step
        self.attempts += 1
        # The API forwards every knob in the payload, so send all nine: the latest monitored values
        # (including the scenario-controlled car target) with the decided routing knobs on top.
        command = dict(self.config, **{key: self.expected[key] for key in (*CONTROLLED, "freshness_cut_off_value")})
        try:
            self.client.apply(command)
        except (requests.RequestException, RuntimeError) as exc:
            self.log(dict(event="command_failed", step=step, attempt=self.attempts, error=str(exc)))
            return False
        if self.pending is not None:
            self.pending["accepted_step"] = step
        self.log(dict(event="command_accepted", step=step, attempt=self.attempts, configuration=command))
        return True
