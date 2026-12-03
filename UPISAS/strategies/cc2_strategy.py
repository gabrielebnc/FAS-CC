"""Deploy the frozen SAC-500t-360-2000_5 policy using CrowdNav's standard HTTP monitor."""

from collections import deque
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

import requests
from UPISAS.strategy import Strategy


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "sac_500t_360_2000_5.json"
KNOBS = (
    "route_random_sigma", "exploration_percentage", "max_speed_and_length_factor",
    "average_edge_duration_factor", "freshness_update_factor", "freshness_cut_off_value",
    "re_route_every_ticks", "total_car_counter", "edge_average_influence",
)
FEATURES = (
    "overhead", "completion_rate", "population", "population_trend",
    "exploration", "rerouting", "overhead_trend",
    "exploration_lag1", "rerouting_lag1", "exploration_lag2", "rerouting_lag2",
)


@dataclass(frozen=True)
class Settings:
    """Only the checkpoint parameters used during deployment."""
    window_ticks: int
    reactive_interval_ticks: int
    overhead_scale: float
    rate_scale: float
    population_scale: int
    trend_ticks: int
    exploration_max: float
    reroute_min: int
    reroute_midpoint: int
    reroute_max: int
    fixed_freshness_cutoff: int
    retry_ticks: int
    max_attempts: int


class FrozenActor:
    def __init__(self, path):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        settings = model["settings"]
        if (tuple(model["features"]) != FEATURES or settings.get("overhead_statistic") != "median"
                or settings.get("zero_exploration_for_negative_actions") is not False):
            raise ValueError("Expected a SAC-500t-360 compatible checkpoint")
        self.settings = Settings(**{f.name: settings[f.name] for f in fields(Settings)})
        if not all(math.isfinite(value) and value > 0 for value in vars(self.settings).values()):
            raise ValueError("Invalid checkpoint scales or intervals")
        if not (self.settings.reroute_min < self.settings.reroute_midpoint < self.settings.reroute_max
                and self.settings.exploration_max <= 1):
            raise ValueError("Invalid checkpoint action bounds")
        self.layers = model["layers"]
        width = len(FEATURES)
        for layer in self.layers:
            weights, biases = layer["weight"], layer["bias"]
            if (len(weights) != len(biases) or not biases or any(len(row) != width for row in weights)
                    or not all(math.isfinite(x) for row in weights for x in row)
                    or not all(math.isfinite(x) for x in biases)):
                raise ValueError("Invalid actor layer")
            width = len(biases)
        if len(self.layers) != 3 or width != 2:
            raise ValueError("Expected two hidden layers and a two-action output")
        print(f"[CC2] Loaded SAC model {model['model_id']}", flush=True)

    def routing_settings(self, state):
        """Two ReLU layers and a deterministic tanh output, followed by action scaling."""
        values = state
        for index, layer in enumerate(self.layers):
            values = [sum(w * x for w, x in zip(row, values)) + bias
                      for row, bias in zip(layer["weight"], layer["bias"])]
            if index < len(self.layers) - 1:
                values = [max(0.0, x) for x in values]
        exploration, reroute = map(math.tanh, values)
        s = self.settings
        end = s.reroute_min if reroute < 0 else s.reroute_max
        interval = s.reroute_midpoint * (end / s.reroute_midpoint) ** abs(reroute)
        return dict(exploration_percentage=s.exploration_max * ((exploration + 1) / 2),
                    re_route_every_ticks=round(interval))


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


def estimated_median(snapshots):
    """Weight each observed batch mean by its trip count. A one-trip batch is exact."""
    batches = []
    previous = snapshots[0]
    for current in snapshots:
        count = current.trips - previous.trips
        if count:
            total = current.overhead_sum - previous.overhead_sum
            if count < 0 or total < -1e-7:
                raise ValueError("Cumulative trip measurements decreased")
            batches.append((max(total, 0.0) / count, count))
        previous = current
    if not batches:
        return None

    trips = snapshots[-1].trips - snapshots[0].trips
    # Find the two central ranks without expanding the batches into individual trips.
    lower = None
    seen = 0
    for value, count in sorted(batches):
        seen += count
        if lower is None and seen > (trips - 1) // 2:
            lower = value
        if seen > trips // 2:
            return (lower + value) / 2


def settings_match(config, desired):
    return all(math.isclose(config[key], value, rel_tol=1e-9, abs_tol=1e-9)
               for key, value in desired.items() if key != "total_car_counter")


class CC2Strategy(Strategy):
    def __init__(self, exemplar, checkpoint=None, final_step=10_000):
        super().__init__(exemplar)
        self.actor = FrozenActor(checkpoint or DEFAULT_CHECKPOINT)
        self.settings = self.actor.settings
        self.fixed_settings = {
            "freshness_cut_off_value": self.settings.fixed_freshness_cutoff,
            "average_edge_duration_factor": 0.5,
        }
        self.final_step = final_step
        self.latest = None
        self.snapshots = deque()
        self.history = deque(maxlen=2)
        self.previous_median = None
        self.next_decision = 2 * self.settings.reactive_interval_ticks
        self.pending = None
        self.started = False
        self.expected = None
        self.resume_at = 0

    def monitor(self, **kwargs):
        data = self.exemplar.snapshot()
        config = data["configs"]
        if any(type(config[k]) not in (int, float) or not math.isfinite(config[k])
               or config[k] < 0 for k in KNOBS):
            raise ValueError("Invalid monitored routing configuration")
        for key in ("car_stats", "configs"):
            self.knowledge.monitored_data[key] = [data[key]]
        return True

    def _observation(self, config):
        s = self.settings
        first, last = self.snapshots[0], self.snapshots[-1]
        ticks = last.step - first.step
        overhead = estimated_median(self.snapshots)
        trend = 0.0
        if overhead is not None and self.previous_median is not None:
            trend = (overhead - self.previous_median) / max(self.previous_median, 1e-6)
        self.previous_median = overhead

        pair = [2 * config["exploration_percentage"] / s.exploration_max - 1,
                2 * math.log(config["re_route_every_ticks"] / s.reroute_min)
                / math.log(s.reroute_max / s.reroute_min) - 1]
        if not self.history:
            self.history.extend([pair, pair])
        state = [(30.0 if overhead is None else overhead) / s.overhead_scale,
                 (last.trips - first.trips) / ticks / s.rate_scale,
                 last.population / s.population_scale,
                 (last.population - first.population) / ticks * s.trend_ticks / s.population_scale,
                 *pair, trend, *self.history[-1], *self.history[0]]
        self.history.append(pair)
        return state

    def analyze(self):
        data = self.knowledge.monitored_data
        config = data["configs"][-1]
        current = Snapshot.from_stats(data["car_stats"][-1])
        previous = self.latest
        if previous is not None and current.step == previous.step:
            return False
        self.latest = current
        if previous is not None and (current.step < previous.step or current.trips < previous.trips):
            self.started = False
            self._restart_window(current.step)
            return False
        self.snapshots.append(current)
        s = self.settings
        while len(self.snapshots) > 1 and self.snapshots[1].step <= current.step - s.window_ticks:
            self.snapshots.popleft()
        if current.step >= self.final_step or current.step < self.resume_at:
            return False
        if self.pending is not None:
            if settings_match(config, self.pending):
                print(f"[CC2] Configuration confirmed at step {current.step}: {self.pending}", flush=True)
                self.pending = None
                self.expected = config
                self.started = True
            return False
        if self.expected is None:
            if (not self.started or not settings_match(config, self.fixed_settings)
                    or config["exploration_percentage"] > s.exploration_max
                    or not s.reroute_min <= config["re_route_every_ticks"] <= s.reroute_max):
                self._queue(dict(exploration_percentage=0.0, re_route_every_ticks=s.reroute_min))
            else:
                self.expected = config
            return False
        if not settings_match(config, self.expected):
            self._restart_window(current.step)
            return False
        if current.step < self.next_decision or current.step - self.snapshots[0].step < s.window_ticks:
            return False
        try:
            self.knowledge.analysis_data = {"state": self._observation(config)}
        except ValueError:
            self._restart_window(current.step)
            raise
        self.next_decision = (current.step // s.reactive_interval_ticks + 1) * s.reactive_interval_ticks
        return True

    def _restart_window(self, step):
        self.snapshots.clear()
        self.history.clear()
        self.previous_median = None
        self.resume_at = step + self.settings.retry_ticks
        self.expected = None
        self.pending = None
        self.next_decision = 2 * self.settings.reactive_interval_ticks
        self.knowledge.analysis_data.clear()

    def _queue(self, settings):
        settings = dict(settings, **self.fixed_settings)
        config = self.knowledge.monitored_data["configs"][-1]
        self.expected = dict(config, **settings)
        self.knowledge.plan_data = self.expected
        self.pending = settings
        if settings_match(config, settings):
            self.pending = None
            self.started = True
        self.attempts = 0
        self.next_attempt = self.latest.step

    def plan(self):
        state = self.knowledge.analysis_data.pop("state", None)
        if state is None:
            return False
        settings = self.actor.routing_settings(state)
        self._queue(settings)
        print(f"[CC2] Decision at step {self.latest.step}: {settings}", flush=True)
        return True

    def execute(self, **kwargs):
        if self.pending is None:
            return False
        step = self.latest.step
        if step >= self.final_step or step < self.next_attempt:
            return False
        if self.attempts >= self.settings.max_attempts:
            print(f"[CC2] Command unconfirmed at step {step}. Collecting a fresh window.", flush=True)
            self._restart_window(step)
            return False
        # The scenario owns the car target. Copy all nine current knobs on every attempt.
        payload = dict(self.knowledge.monitored_data["configs"][-1], **self.pending)
        self.knowledge.plan_data = payload
        self.attempts += 1
        self.next_attempt = step + self.settings.retry_ticks
        try:
            self.exemplar.apply(payload)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            print(f"[CC2] Command attempt {self.attempts} failed: {exc}", flush=True)
            return False
        return True
