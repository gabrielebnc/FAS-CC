"""The CC3 measurement contract: settings, window measurement, state, action, reward, decision controller,
frozen actor.

The actor sets `re_route_every_ticks` every 500 ticks; the freshness cut-off and `route_random_sigma` stay at
fixed values sent with every command. The state uses only what the monitor exposes. The reward uses what
only training can see: the exact median of the window's trip overheads (the graded statistic) and the
router's exact call count. The deployed strategy (UPISAS/strategies/cc3_strategy.py) implements the same
state and action mapping without this module.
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
FEATURES = ("overhead", "overhead_ratio", "population", "population_change", "reroute")
DECIDED = ("re_route_every_ticks", "freshness_cut_off_value", "route_random_sigma")  # set by every command


@dataclass(frozen=True)
class Settings:
    decision_ticks: int
    overhead_scale: float       # window mean overhead that maps to a state value of 1
    population_scale: int
    history_windows: int        # earlier windows the overhead ratio compares against
    reroute_min: int
    reroute_max: int
    start_reroute: int          # every run starts here
    cutoff: int                 # fixed freshness_cut_off_value
    route_random_sigma: float   # fixed; 0 removes the router's random noise on free-flow edge costs
    median_reference: float     # reward: window median overhead / this
    route_rate_budget: float    # reward: routes per car-tick allowed before the penalty starts
    route_penalty: float        # reward: weight on the relative excess over the route budget
    reward_offset: float        # centres the reward near zero
    reward_scale: float         # window-to-window differences are small; scaling lets SAC resolve them
    retry_ticks: int
    max_attempts: int

    def __post_init__(self):
        if not 0 < self.reroute_min < self.start_reroute < self.reroute_max:
            raise ValueError("start_reroute must lie strictly inside the action bounds")

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def log_scale(value, low, high):
    """Map [low, high] log-uniformly to [-1, 1], clipped."""
    return max(-1.0, min(1.0, 2 * math.log(value / low) / math.log(high / low) - 1))


def action_configuration(action, current, settings):
    """The configuration for a SAC action in [-1, 1]: the interval on a log scale, the fixed cut-off and sigma."""
    if len(action) != 1:
        raise ValueError("SAC action must be one value")
    u = float(action[0])
    if not -1 <= u <= 1:
        raise ValueError("SAC action must lie in [-1, 1]")
    s = settings
    interval = s.reroute_min * (s.reroute_max / s.reroute_min) ** ((u + 1) / 2)
    return dict(current, re_route_every_ticks=round(interval), freshness_cut_off_value=s.cutoff,
                route_random_sigma=s.route_random_sigma)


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
        # CrowdNav increments n before addToAverage: its average is sum / (n + 1).
        return cls(stats["step"], n, (n + 1) * stats["total_trip_overhead_average"], stats["driving_car_counter"])


def measurement(start, end, overheads):
    """The trips completed between two boundaries: exact median (reward) and mean (state)."""
    ticks, trips = end.step - start.step, end.trips - start.trips
    overhead_sum = end.overhead_sum - start.overhead_sum
    if ticks <= 0 or trips < 0 or overhead_sum < -1e-7:
        raise RuntimeError("CrowdNav counters reset during a measurement")
    if len(overheads) != trips:
        raise RuntimeError("The trip log does not hold every trip of the window")
    if not math.isclose(sum(overheads), overhead_sum, rel_tol=1e-8, abs_tol=1e-7):
        raise RuntimeError("The trip log disagrees with the monitored cumulative overhead")
    return dict(start_step=start.step, end_step=end.step, ticks=ticks, trips=trips,
                overhead=median(overheads) if trips else None,
                mean_overhead=overhead_sum / trips if trips else None,
                population_start=start.population, population_end=end.population)


def observation(window, history, config, settings):
    """The state. `history` holds the mean overheads of earlier windows (newest last)."""
    s, history = settings, list(history)[-settings.history_windows:]
    mean = window["mean_overhead"]
    if mean is None:
        mean = history[-1] if history else s.overhead_scale
    ratio = 0.0
    if history:
        reference = sum(history) / len(history)
        ratio = max(-1.0, min(1.0, (mean - reference) / max(reference, 1e-6)))
    change = (window["population_end"] - window["population_start"]) / s.population_scale
    return [mean / s.overhead_scale,                                                   # overhead
            ratio,                                                                     # overhead_ratio
            window["population_end"] / s.population_scale,                             # population
            max(-1.0, min(1.0, change)),                                               # population_change
            log_scale(config["re_route_every_ticks"], s.reroute_min, s.reroute_max)]   # reroute


def reward(window, routes, cars, settings):
    """Negative normalised window median overhead, minus the relative excess over the route budget."""
    median_overhead = window["overhead"] if window["overhead"] is not None else 30.0  # no trip completed
    budget = settings.route_rate_budget * cars * window["ticks"]
    excess = max(0.0, routes / budget - 1.0)
    normalized = median_overhead / settings.median_reference
    raw = -normalized - settings.route_penalty * excess
    # Every episode has the same number of decisions, so a constant shift and a scale leave the best policy unchanged.
    return dict(reward=(raw + settings.reward_offset) * settings.reward_scale,
                normalized_median=normalized, route_excess=excess, routes=routes, mean_cars=cars)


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
        if width != 1:
            raise ValueError("Expected one actor output")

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
    """One outstanding action per decision window, with confirmation of each command.

    The trainer calls monitor(), analyze(), plan(action) and execute(). A decision is possible once `phase`
    is "ready". A reset, an unexpected knob change or an unconfirmed command raises; the trainer discards the
    whole episode, so invalid transitions never reach replay.

    Every episode first commands the start configuration. Decisions fall on the multiples of `decision_ticks`.
    The state at a boundary describes the window since the previous boundary; the reward of the decision
    taken there is measured over the following window.
    """

    def __init__(self, client, settings, log=None):
        self.client, self.settings = client, settings
        self.log = log or (lambda record: None)
        self.phase = "acquire"
        self.snapshot = self.latest = self.config = self.expected = None
        self.window_start = self.state = self.pending = self.transition = None
        self.deadline = self.last_attempt_step = None
        self.attempts = self.transition_count = 0
        self.means = deque(maxlen=settings.history_windows)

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
        if self.phase == "acquire":
            start = dict(re_route_every_ticks=s.start_reroute, freshness_cut_off_value=s.cutoff,
                         route_random_sigma=s.route_random_sigma)
            self.expected = dict(config, **start)
            self.window_start = current
            self.phase = "initialize"
            self.log(dict(event="start_configuration_requested", step=current.step, configuration=self.expected))
        if self.phase == "initialize":
            if not configurations_match(config, self.expected):
                return
            self.phase, self.deadline = "periodic", s.decision_ticks
            self.log(dict(event="acquisition", step=current.step, configuration=config))
        if self.phase == "await_application":
            if configurations_match(config, self.expected):
                self._confirm()
            elif not configurations_match(config, self.pending["old_configuration"]):
                raise RuntimeError("Unexpected configuration while awaiting application")
            return
        if not configurations_match(config, self.expected):
            raise RuntimeError("Configuration drift; discard the episode")
        if self.phase == "periodic" and current.step >= self.deadline:
            self._close_window(current, config)

    def _close_window(self, end, config):
        s, start = self.settings, self.window_start
        if end.step >= self.deadline + s.decision_ticks:
            raise RuntimeError("Missed a complete decision window")
        window = measurement(start, end, self.client.trip_overheads(start.trips, end.trips))
        state = observation(window, self.means, config, s)
        if self.pending is None:
            self.log(dict(event="initial_window", window=window, state=state))
        else:
            routes, cars = self.client.route_window(start.step, end.step)
            self.transition = dict(**self.pending, after=window, next_state=state, **reward(window, routes, cars, s))
            self.transition_count += 1
            self.log(dict(event="transition", **self.transition))
        if window["mean_overhead"] is not None:
            self.means.append(window["mean_overhead"])
        self.window_start, self.state, self.pending = end, state, None
        self.deadline += s.decision_ticks
        self.phase = "ready"

    def plan(self, action):
        if self.phase != "ready":
            raise RuntimeError("A complete window is required before planning")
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
        # The API forwards every knob in the payload: send all nine, the latest monitored values with the
        # decided ones on top (so the scenario's car target is kept).
        command = dict(self.config, **{key: self.expected[key] for key in DECIDED})
        try:
            self.client.apply(command)
        except (requests.RequestException, RuntimeError) as exc:
            self.log(dict(event="command_failed", step=step, attempt=self.attempts, error=str(exc)))
            return False
        self.log(dict(event="command_accepted", step=step, attempt=self.attempts, configuration=command))
        return True
