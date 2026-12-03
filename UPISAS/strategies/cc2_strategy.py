"""Frozen SAC controller for the stock CrowdNav monitoring and execution API."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import requests
from UPISAS.strategy import Strategy


KNOBS = (
    "route_random_sigma", "exploration_percentage", "max_speed_and_length_factor",
    "average_edge_duration_factor", "freshness_update_factor", "freshness_cut_off_value",
    "re_route_every_ticks", "total_car_counter", "edge_average_influence",
)
CONTROLLED = ("exploration_percentage", "re_route_every_ticks")
FEATURES = ("overhead", "completion_rate", "population", "population_trend",
            "exploration", "rerouting")
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "sac_500t_360.json"


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Settings:
    settlement_ticks: int = 1800
    window_ticks: int = 600
    warmup_ticks: int = 200
    overhead_scale: float = 3.0
    rate_scale: float = 0.3
    rate_floor: float = 0.2
    population_scale: int = 750
    trend_ticks: int = 600
    exploration_max: float = 0.5
    reroute_min: int = 30
    reroute_max: int = 600
    throughput_weight: float = 1.0
    retry_ticks: int = 200
    max_attempts: int = 3
    version: str = "relative-overhead-v1"
    calibration: str = "pilot-only-unvalidated"
    zero_exploration_for_negative_actions: bool = False
    reroute_midpoint: int | None = None
    include_overhead_trend: bool = False
    overhead_statistic: str = "mean"
    reward_mode: str = "relative_improvement"
    fixed_freshness_cutoff: int | None = None
    initial_settlement_ticks: int | None = None
    application_reserve_ticks: int = 600
    reactive_interval_ticks: int | None = None
    # Optional explicit state/reward split in a future checkpoint export.
    observation_statistic: str | None = None
    reward_statistic: str | None = None

    def __post_init__(self):
        for key in ("window_ticks", "population_scale", "trend_ticks",
                    "retry_ticks", "max_attempts", "reroute_min", "reroute_max"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.settlement_ticks) is not int or self.settlement_ticks < 0:
            raise ValueError("Invalid settlement_ticks")
        if self.reactive_interval_ticks is not None and (
                type(self.reactive_interval_ticks) is not int or self.reactive_interval_ticks < 1):
            raise ValueError("Invalid reactive decision interval")
        if type(self.warmup_ticks) is not int or self.warmup_ticks < 0:
            raise ValueError("Invalid warmup_ticks")
        for key in ("overhead_scale", "rate_scale", "rate_floor", "exploration_max"):
            value = getattr(self, key)
            if not finite_number(value) or value <= 0:
                raise ValueError(f"Invalid {key}")
        if self.exploration_max > 1 or self.reroute_min >= self.reroute_max:
            raise ValueError("Invalid action bounds")
        if self.reroute_midpoint is not None and not (
                type(self.reroute_midpoint) is int
                and self.reroute_min < self.reroute_midpoint < self.reroute_max):
            raise ValueError("Invalid reroute midpoint")
        if any(type(x) is not bool for x in (self.include_overhead_trend,
                                             self.zero_exploration_for_negative_actions)):
            raise ValueError("Invalid boolean setting")
        if self.fixed_freshness_cutoff is not None and not (
                type(self.fixed_freshness_cutoff) is int and self.fixed_freshness_cutoff > 0):
            raise ValueError("Invalid fixed freshness cutoff")
        for statistic in (self.overhead_statistic, self.observation_statistic,
                          self.reward_statistic):
            if statistic is not None and statistic not in ("mean", "median"):
                raise ValueError("Unsupported overhead statistic")
        if not self.reactive_interval_ticks and (self.observation_statistic or self.overhead_statistic) != "mean":
            raise ValueError("Checkpoint requires median observations; the original CrowdNav API "
                             "only exposes aggregate means. Export a model trained with mean observations.")


def feature_names(settings):
    names = FEATURES + (("overhead_trend",) if settings.include_overhead_trend else ())
    if settings.reactive_interval_ticks:
        names += ("exploration_lag1", "rerouting_lag1", "exploration_lag2", "rerouting_lag2")
    return names


def action_configuration(action, current, settings):
    """Preserve the exact action mapping used by the exported actor."""
    if len(action) != 2 or any(not finite_number(x) or not -1 <= x <= 1 for x in action):
        raise ValueError("Expected two normalized SAC actions")
    config = dict(current)
    u, v = action
    share = max(0.0, u) if settings.zero_exploration_for_negative_actions else (u + 1) / 2
    config[CONTROLLED[0]] = settings.exploration_max * share
    if settings.reroute_midpoint is None:
        interval = math.exp(math.log(settings.reroute_min) + (v + 1) / 2
                            * math.log(settings.reroute_max / settings.reroute_min))
    else:
        endpoint = settings.reroute_min if v < 0 else settings.reroute_max
        interval = settings.reroute_midpoint * (endpoint / settings.reroute_midpoint) ** abs(v)
    config[CONTROLLED[1]] = max(settings.reroute_min, min(settings.reroute_max, round(interval)))
    if settings.fixed_freshness_cutoff is not None:
        config["freshness_cut_off_value"] = settings.fixed_freshness_cutoff
    return config


def configurations_match(actual, expected):
    return all(math.isclose(actual[key], expected[key], rel_tol=1e-9, abs_tol=1e-9)
               for key in KNOBS if key != "total_car_counter")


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
        average = stats["total_trip_overhead_average"]
        if not finite_number(average) or average < 0:
            raise ValueError("Invalid cumulative overhead")
        n = stats["total_trips"]
        # Same cumulative-sum reconstruction as the official CC2 baseline.
        return cls(stats["step"], n, (n + 1) * average, stats["driving_car_counter"])


def measurement(start, end):
    ticks, trips = end.step - start.step, end.trips - start.trips
    total = end.overhead_sum - start.overhead_sum
    if ticks <= 0 or trips < 0 or total < -1e-7:
        raise RuntimeError("Invalid measurement window or reset counters")
    return dict(start_step=start.step, end_step=end.step, completed_trips=trips,
                overhead=total / trips if trips else None,
                completion_rate=trips / ticks, population_end=end.population,
                population_slope=(end.population - start.population) / ticks)


def estimated_median(boundaries):
    """Use each interval's mean once per completion since the previous snapshot."""
    batches = []
    count = 0
    previous = boundaries[0]
    for current in boundaries:
        trips = current.trips - previous.trips
        if trips:
            total = current.overhead_sum - previous.overhead_sum
            if trips < 0 or total < -1e-7:
                raise ValueError("Trip counters decreased in the observation window")
            batches.append((max(0.0, total) / trips, trips))
            count += trips
        previous = current
    if not count:
        return None
    # The two central ranks coincide for an odd number of trips.
    lower = upper = None
    seen = 0
    for value, trips in sorted(batches):
        seen += trips
        if lower is None and seen > (count - 1) // 2:
            lower = value
        if seen > count // 2:
            upper = value
            break
    return (lower + upper) / 2


def observation(window, config, settings, previous_window=None):
    """Exact exported state feature order and normalization."""
    overhead = window["overhead"] if window["overhead"] is not None else 30.0
    state = [overhead / settings.overhead_scale,
             window["completion_rate"] / settings.rate_scale,
             window["population_end"] / settings.population_scale,
             window["population_slope"] * settings.trend_ticks / settings.population_scale,
             2 * config[CONTROLLED[0]] / settings.exploration_max - 1,
             2 * math.log(config[CONTROLLED[1]] / settings.reroute_min)
             / math.log(settings.reroute_max / settings.reroute_min) - 1]
    if settings.include_overhead_trend:
        trend = 0.0
        if (previous_window is not None and previous_window["overhead"] is not None
                and window["overhead"] is not None):
            previous = previous_window["overhead"]
            trend = (window["overhead"] - previous) / max(previous, 1e-6)
        state.append(trend)
    return state


class FrozenActor:
    """Evaluate the exported two ReLU layers and tanh mean head without PyTorch."""

    def __init__(self, data):
        self.settings = Settings(**data["settings"])
        self.features = feature_names(self.settings)
        if data["features"] != list(self.features):
            raise ValueError("Checkpoint feature order is incompatible")
        self.layers = data["layers"]
        self.model_id = data.get("model_id", "unknown")
        if len(self.layers) != 3:
            raise ValueError("Expected two hidden layers and a mean head")
        width = len(self.features)
        for layer in self.layers:
            weights, biases = layer["weight"], layer["bias"]
            if not biases or len(weights) != len(biases) or any(len(row) != width for row in weights):
                raise ValueError("Invalid checkpoint layer dimensions")
            if not all(finite_number(x) for row in weights for x in row) or not all(
                    finite_number(x) for x in biases):
                raise ValueError("Invalid checkpoint weights")
            width = len(biases)
        if width != 2:
            raise ValueError("Expected two actor outputs")

    @classmethod
    def load(cls, checkpoint):
        return cls(json.loads(Path(checkpoint).read_text(encoding="utf-8")))

    def __call__(self, state):
        values = list(state)
        if len(values) != len(self.features) or not all(finite_number(x) for x in values):
            raise ValueError("Invalid actor observation")
        for index, layer in enumerate(self.layers):
            values = [sum(w * x for w, x in zip(row, values)) + bias
                      for row, bias in zip(layer["weight"], layer["bias"])]
            if index < len(self.layers) - 1:
                values = [max(0.0, x) for x in values]
        if not all(finite_number(x) for x in values):
            raise ValueError("Invalid actor output")
        return [math.tanh(x) for x in values]


class CC2Strategy(Strategy):
    """Monitor, analyze, plan, execute; one pending action at a time."""

    def __init__(self, exemplar, checkpoint=None, final_step=10_000):
        super().__init__(exemplar)
        self.actor = FrozenActor.load(checkpoint or DEFAULT_CHECKPOINT)
        self.settings = self.actor.settings
        self.final_step = final_step
        self.phase = "acquire"
        self.latest = self.config = self.expected = None
        self.start = self.window = self.state = None
        self.pending = None
        self.deadline = self.last_attempt_step = None
        self.attempts = 0
        self.initialized = False
        self.retry_after = 0
        self.boundaries = deque()
        self.previous_settings = deque(maxlen=2)
        self.next_decision = 2 * (self.settings.reactive_interval_ticks or 0)
        self.log(f"Loaded SAC model {self.actor.model_id}")

    @staticmethod
    def log(message):
        print(f"[CC2] {message}", flush=True)

    def monitor(self, **kwargs):
        snapshot = self.exemplar.snapshot()
        Boundary.from_stats(snapshot["car_stats"])
        config = snapshot["configs"]
        if any(not finite_number(config[key]) or config[key] < 0 for key in KNOBS):
            raise ValueError("Invalid monitored configuration")
        for key in ("car_stats", "configs"):
            self.knowledge.monitored_data[key] = [snapshot[key]]
        return True

    def _in_bounds(self):
        s = self.settings
        return (0 <= self.config[CONTROLLED[0]] <= s.exploration_max
                and s.reroute_min <= self.config[CONTROLLED[1]] <= s.reroute_max
                and (s.fixed_freshness_cutoff is None
                     or self.config["freshness_cut_off_value"] == s.fixed_freshness_cutoff))

    def _initial_configuration(self):
        # The periodic actor starts at its minimum rerouting interval.
        desired = dict(self.config)
        desired[CONTROLLED[0]] = 0.0
        desired[CONTROLLED[1]] = (self.settings.reroute_min if self.settings.reactive_interval_ticks
                                  else max(self.settings.reroute_min, min(self.settings.reroute_max, 60)))
        if self.settings.fixed_freshness_cutoff is not None:
            desired["freshness_cut_off_value"] = self.settings.fixed_freshness_cutoff
        return desired

    def _queue(self, desired):
        self.expected = dict(desired)
        self.pending = {key: desired[key] for key in CONTROLLED}
        if self.settings.fixed_freshness_cutoff is not None:
            self.pending["freshness_cut_off_value"] = desired["freshness_cut_off_value"]
        self.knowledge.plan_data = dict(desired)
        self.attempts = 0
        self.last_attempt_step = None
        self.phase = "await_application"
        if configurations_match(self.config, self.expected):
            self._confirm()

    def _settle(self, initial=False):
        self.expected = dict(self.config)
        origin = max(self.latest.step, self.settings.warmup_ticks) if initial else self.latest.step
        self.deadline = origin + self.settings.settlement_ticks
        self.start = None
        self.phase = "settle"

    def _confirm(self):
        self.log(f"Configuration confirmed at step {self.latest.step}: {self.pending}")
        self.pending = None
        if self.settings.reactive_interval_ticks:
            self.phase = "periodic"
        else:
            self._settle(initial=not self.initialized)
        self.initialized = True

    def _recover(self, reason):
        """Discard an invalid window, not the entire simulation."""
        self.log(f"Recovering at step {self.latest.step}: {reason}")
        self.pending = None
        self.expected = None
        self.start = self.window = self.state = None
        self.knowledge.plan_data = {}
        self.phase = "acquire"
        self.boundaries.clear()
        self.previous_settings.clear()
        self.next_decision = 2 * (self.settings.reactive_interval_ticks or 0)
        self.retry_after = self.latest.step + self.settings.retry_ticks

    def _periodic_decision(self, current, config):
        if current.step < self.next_decision or current.step >= self.final_step:
            return False
        start = self.boundaries[0]
        if current.step - start.step < self.settings.window_ticks:
            return False
        try:
            window = measurement(start, current)
            window["overhead"] = estimated_median(self.boundaries)
            state = observation(window, config, self.settings, self.window)
        except (RuntimeError, ValueError) as exc:
            self._recover(str(exc))
            return False
        pair = state[4:6]
        if not self.previous_settings:
            self.previous_settings.extend((pair, pair))
        for earlier in reversed(self.previous_settings):
            state.extend(earlier)
        self.previous_settings.append(pair)
        interval = self.settings.reactive_interval_ticks
        self.next_decision = (current.step // interval + 1) * interval
        self.window, self.state = window, state
        self.knowledge.analysis_data = dict(window=window, state=state)
        self.phase = "ready"
        return True

    def analyze(self):
        data = self.knowledge.monitored_data
        current = Boundary.from_stats(data["car_stats"][-1])
        config = {key: data["configs"][-1][key] for key in KNOBS}
        if self.latest is not None and current.step == self.latest.step:
            return False
        if self.latest is not None and (current.step < self.latest.step or current.trips < self.latest.trips):
            self.latest, self.config = current, config
            self.initialized = False
            self._recover("simulation counters reset")
            return False
        self.latest, self.config = current, config
        s = self.settings
        if s.reactive_interval_ticks:
            self.boundaries.append(current)
            while len(self.boundaries) > 1 and self.boundaries[1].step <= current.step - s.window_ticks:
                self.boundaries.popleft()

        if self.phase == "acquire":
            if current.step < self.retry_after:
                return False
            if not self.initialized or not self._in_bounds():
                self._queue(self._initial_configuration())
            elif s.reactive_interval_ticks:
                self.expected = dict(config)
                self.phase = "periodic"
            else:
                self._settle()
            return False

        if self.phase == "await_application":
            # Refresh expected unrelated knobs from monitoring; never control workload.
            self.expected = dict(config, **self.pending)
            if configurations_match(config, self.expected):
                self._confirm()
            return False

        if not configurations_match(config, self.expected):
            self._recover("routing configuration changed outside the pending command")
            return False

        if self.phase == "periodic":
            return self._periodic_decision(current, config)
        if self.phase == "settle" and current.step >= self.deadline:
            self.start = current
            self.deadline = current.step + s.window_ticks
            self.phase = "measure"
        elif self.phase == "measure" and current.step >= self.deadline:
            try:
                window = measurement(self.start, current)
                state = observation(window, config, s, self.window)
            except (RuntimeError, ValueError) as exc:
                self._recover(str(exc))
                return False
            self.window, self.state = window, state
            self.knowledge.analysis_data = dict(window=window, state=state)
            self.phase = "ready"

        # Match the archived deployment's horizon guard: leave time to observe
        # the effect of an action, including a 600-tick application reserve.
        reserve = s.settlement_ticks + s.window_ticks + 600
        return self.phase == "ready" and current.step + reserve < self.final_step

    def plan(self):
        if self.phase != "ready":
            return False
        try:
            action = self.actor(self.state)
            desired = action_configuration(action, self.config, self.settings)
        except (RuntimeError, ValueError, OverflowError) as exc:
            self._recover(f"invalid actor decision: {exc}")
            return False
        self._queue(desired)
        self.log(f"Decision at step {self.latest.step}: action={action}, "
                 f"exploration={desired[CONTROLLED[0]]:.4f}, rerouting={desired[CONTROLLED[1]]}")
        return True

    def execute(self, adaptation=None, endpoint_suffix="execute", with_validation=False):
        """Retry pending commands; always send the nine current knobs."""
        if self.phase != "await_application" or self.pending is None:
            return False
        step = self.latest.step
        if self.last_attempt_step is not None and step - self.last_attempt_step < self.settings.retry_ticks:
            return False
        if self.attempts >= self.settings.max_attempts:
            self._recover("configuration not confirmed after maximum attempts")
            return False
        # Rebuild from the most recent monitored configuration on every retry.
        payload = dict(self.knowledge.monitored_data["configs"][-1])
        payload.update(self.pending)
        self.expected = dict(payload)
        self.knowledge.plan_data = dict(payload)
        self.attempts += 1
        self.last_attempt_step = step
        try:
            self.exemplar.apply(payload)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            self.log(f"Command attempt {self.attempts} failed: {exc}")
            return False
        self.log(f"Command accepted at step {step}; awaiting monitored confirmation")
        return True
