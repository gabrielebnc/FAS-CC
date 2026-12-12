"""Code Challenge 3: a frozen SAC actor sets the rerouting interval every 500 ticks.

Every 500 ticks the strategy measures the trips completed since the previous decision (their mean overhead,
rebuilt from CrowdNav's cumulative average), the number of driving cars and the interval in force. The actor
maps that state to the next interval. The freshness cut-off and route_random_sigma stay at the model's fixed
values, sent with every command. A run starts from a known-good setting, and any failure falls back to it, so
the strategy never stops the run: monitoring, analysis and commands never raise.
"""

from collections import deque
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

import requests
from UPISAS.strategy import Strategy


DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "cc3_sac.json"
KNOBS = (
    "route_random_sigma", "exploration_percentage", "max_speed_and_length_factor",
    "average_edge_duration_factor", "freshness_update_factor", "freshness_cut_off_value",
    "re_route_every_ticks", "total_car_counter", "edge_average_influence",
)
FEATURES = ["overhead", "overhead_ratio", "population", "population_change", "reroute"]


@dataclass(frozen=True)
class Settings:
    """The model's recipe. The defaults are the deployed model's values, used if the model cannot be loaded."""
    decision_ticks: int = 500
    overhead_scale: float = 2.7
    population_scale: int = 750
    history_windows: int = 3
    reroute_min: int = 80
    reroute_max: int = 100
    start_reroute: int = 90
    cutoff: int = 1000
    route_random_sigma: float = 0.0
    retry_ticks: int = 20
    max_attempts: int = 3

    def knobs(self, interval):
        """The knobs every command sets: the interval and the two fixed values."""
        return dict(re_route_every_ticks=interval, freshness_cut_off_value=self.cutoff,
                    route_random_sigma=self.route_random_sigma)


def log_scale(value, low, high):
    return max(-1.0, min(1.0, 2 * math.log(value / low) / math.log(high / low) - 1))


class FrozenActor:
    """Two ReLU layers and a deterministic tanh output, with the exported settings."""

    def __init__(self, path):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(Settings)}
        self.settings = Settings(**{k: v for k, v in model["settings"].items() if k in known})
        if model["features"] != FEATURES:
            raise ValueError("Incompatible model feature order")
        self.layers, width = model["layers"], len(FEATURES)
        for layer in self.layers:
            weights, biases = layer["weight"], layer["bias"]
            if not biases or len(weights) != len(biases) or any(len(row) != width for row in weights):
                raise ValueError("Invalid actor layer")
            if not all(math.isfinite(x) for x in [*biases, *(w for row in weights for w in row)]):
                raise ValueError("Nonfinite actor weights")
            width = len(biases)
        if len(self.layers) != 3 or width != 1:
            raise ValueError("Expected two hidden layers and one output")
        self.model_id = model.get("model_id")

    def interval(self, state):
        """The rerouting interval the actor chooses in this state."""
        values = [float(x) for x in state]
        if len(values) != len(FEATURES) or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid actor state")
        *hidden, head = self.layers
        for layer in hidden:
            values = [max(0.0, x) for x in dense(layer, values)]
        action = math.tanh(dense(head, values)[0])
        s = self.settings
        return round(s.reroute_min * (s.reroute_max / s.reroute_min) ** ((action + 1) / 2))


def dense(layer, values):
    return [sum(w * x for w, x in zip(row, values)) + bias for row, bias in zip(layer["weight"], layer["bias"])]


@dataclass(frozen=True)
class Snapshot:
    step: int
    trips: int
    overhead_sum: float
    population: int

    @classmethod
    def from_stats(cls, stats):
        step, trips, population = (stats[k] for k in ("step", "total_trips", "driving_car_counter"))
        average = stats["total_trip_overhead_average"]
        if (any(type(n) is not int or n < 0 for n in (step, trips, population))
                or type(average) not in (int, float) or not math.isfinite(average) or average < 0):
            raise ValueError("Invalid CrowdNav trip or population statistics")
        # CrowdNav publishes the accumulated overhead divided by (trips + 1).
        return cls(step, trips, (trips + 1) * average, population)


def settings_match(config, desired):
    return all(math.isclose(config[key], value, rel_tol=1e-9, abs_tol=1e-9)
               for key, value in desired.items() if key != "total_car_counter")


class CC3Strategy(Strategy):
    def __init__(self, exemplar, model=None, final_step=10_000):
        super().__init__(exemplar)
        try:
            self.actor = FrozenActor(model or DEFAULT_MODEL)
            self.settings = self.actor.settings
            print(f"[CC3] Loaded SAC model {self.actor.model_id}", flush=True)
        except Exception as exc:  # without a usable model the strategy holds the known-good setting
            self.actor, self.settings = None, Settings()
            print(f"[CC3] No usable model ({exc}); holding the start setting", flush=True)
        self.final_step = final_step
        self.reset()

    def reset(self):
        self.latest = self.window_start = self.state = None
        self.phase = "acquire"
        self.expected = self.pending = None
        self.deadline = self.settings.decision_ticks
        self.means = deque(maxlen=self.settings.history_windows)
        self.attempts, self.next_attempt = 0, 0
        self.knowledge.analysis_data.clear()

    def monitor(self, **kwargs):
        try:
            data = self.exemplar.snapshot()
            config = data["configs"]
            if any(type(config[k]) not in (int, float) or not math.isfinite(config[k]) or config[k] < 0 for k in KNOBS):
                return False
            for key in ("car_stats", "configs"):
                self.knowledge.monitored_data[key] = [data[key]]
            return True
        except Exception as exc:
            print(f"[CC3] Monitoring failed: {exc}", flush=True)
            return False

    def analyze(self):
        try:
            return self._analyze()
        except Exception as exc:
            print(f"[CC3] Analysis failed ({exc}); resynchronising", flush=True)
            self.reset()
            return False

    def _analyze(self):
        """True when a 500-tick window has closed and `self.state` holds the next decision's state."""
        data = self.knowledge.monitored_data
        if not data.get("car_stats"):
            return False
        config, s = data["configs"][-1], self.settings
        current = Snapshot.from_stats(data["car_stats"][-1])
        previous = self.latest
        if previous is not None and current.step == previous.step:
            return False
        if previous is not None and (current.step < previous.step or current.trips < previous.trips):
            self.reset()
        self.latest = current
        if current.step >= self.final_step:
            return False

        # Start: command the start setting and wait until CrowdNav reports it.
        if self.phase == "acquire":
            self.window_start = current
            self._queue(s.knobs(s.start_reroute))
            self.phase = "start"
        if self.phase == "start":
            if not settings_match(config, self.expected):
                return False
            self.pending, self.phase = None, "periodic"
            return False

        # A command in flight: wait for its confirmation (execute() retries it).
        if self.pending is not None:
            if settings_match(config, self.expected):
                self.pending = None
            return False
        if not settings_match(config, self.expected):
            self.expected = dict(config)  # someone else changed a knob: adopt it and carry on
        if current.step < self.deadline:
            return False
        if current.step >= self.deadline + s.decision_ticks:  # polling fell behind: realign to the boundaries
            self.deadline = (current.step // s.decision_ticks) * s.decision_ticks

        # Close the window and build the state.
        start, end = self.window_start, current
        trips = end.trips - start.trips
        mean = max(end.overhead_sum - start.overhead_sum, 0.0) / trips if trips else None
        if mean is None:
            mean = self.means[-1] if self.means else s.overhead_scale
        history = list(self.means)
        ratio = 0.0
        if history:
            reference = sum(history) / len(history)
            ratio = max(-1.0, min(1.0, (mean - reference) / max(reference, 1e-6)))
        change = (end.population - start.population) / s.population_scale
        self.state = [mean / s.overhead_scale, ratio, end.population / s.population_scale,
                      max(-1.0, min(1.0, change)), log_scale(config["re_route_every_ticks"], s.reroute_min, s.reroute_max)]
        if trips:
            self.means.append(mean)
        self.window_start = end
        self.deadline += s.decision_ticks
        return True

    def _queue(self, knobs):
        config = self.knowledge.monitored_data["configs"][-1]
        self.expected = dict(config, **knobs)
        self.pending = None if settings_match(config, knobs) else knobs  # nothing to send if already in force
        self.attempts, self.next_attempt = 0, self.latest.step

    def plan(self):
        try:
            state, self.state = self.state, None
            if state is None:
                return False
            interval = self.settings.start_reroute if self.actor is None else self.actor.interval(state)
            knobs = self.settings.knobs(interval)
            self._queue(knobs)
            print(f"[CC3] Decision at step {self.latest.step}: {knobs}", flush=True)
            return True
        except Exception as exc:
            print(f"[CC3] Planning failed ({exc}); keeping the current setting", flush=True)
            return False

    def execute(self, **kwargs):
        try:
            if self.pending is None or self.latest is None:
                return False
            step = self.latest.step
            if step >= self.final_step or step < self.next_attempt:
                return False
            if self.attempts >= self.settings.max_attempts and self.phase != "start":
                print(f"[CC3] Command unconfirmed at step {step}; waiting for the next decision", flush=True)
                self.pending = None
                self.expected = dict(self.knowledge.monitored_data["configs"][-1])
                return False
            # The scenario owns the car count: send all nine current knobs with the decided three on top.
            payload = dict(self.knowledge.monitored_data["configs"][-1], **self.pending)
            self.knowledge.plan_data = payload
            self.attempts += 1
            self.next_attempt = step + self.settings.retry_ticks
            self.exemplar.apply(payload)
            return True
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            print(f"[CC3] Command attempt {self.attempts} failed: {exc}", flush=True)
            return False
        except Exception as exc:
            print(f"[CC3] Unexpected execute failure: {exc}", flush=True)
            return False
