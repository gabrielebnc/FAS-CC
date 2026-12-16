"""Code Challenge 3: a frozen SAC actor sets the rerouting interval and freshness cut-off every 100 ticks.

The observation uses the standard CrowdNav monitor only: a 200-tick window of completed trips (mean overhead
rebuilt from CrowdNav's cumulative average, throughput) and the 600 ticks before it as a trend reference, the
number of driving cars and the knobs in force. Commands send all nine knobs, keeping the scenario's car count.
The strategy never stops the run: failures are logged, the decision schedule resynchronises, and without a
usable model the start setting is held.
"""

from collections import deque
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

from UPISAS.strategy import Strategy

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "cc3_sac.json"
KNOBS = (
    "route_random_sigma", "exploration_percentage", "max_speed_and_length_factor",
    "average_edge_duration_factor", "freshness_update_factor", "freshness_cut_off_value",
    "re_route_every_ticks", "total_car_counter", "edge_average_influence",
)
FEATURES = (
    "overhead", "overhead_ratio", "normalized_throughput", "normalized_throughput_ratio",
    "population", "population_change", "reroute", "freshness",
)
DECIDED = ("re_route_every_ticks", "freshness_cut_off_value", "route_random_sigma")


@dataclass(frozen=True)
class Settings:
    """The model's recipe. The defaults are the deployed model's values, used if the model cannot be loaded."""
    decision_ticks: int = 100
    observation_ticks: int = 200
    reference_ticks: int = 600
    overhead_scale: float = 2.7
    completion_rate_scale: float = 0.3
    population_scale: int = 750
    reroute_min: int = 60
    reroute_max: int = 130
    start_reroute: int = 90
    cutoff_min: int = 200
    cutoff_max: int = 1000
    cutoff: int = 600
    route_random_sigma: float = 0.0
    retry_ticks: int = 20
    max_attempts: int = 3

    def __post_init__(self):
        if self.observation_ticks < self.decision_ticks or self.observation_ticks % self.decision_ticks:
            raise ValueError("observation_ticks must be a multiple of decision_ticks")
        if not self.reroute_min < self.start_reroute < self.reroute_max:
            raise ValueError("start_reroute must lie inside the action bounds")

    def start(self):
        """The knobs of the start setting."""
        return dict(re_route_every_ticks=self.start_reroute, freshness_cut_off_value=self.cutoff,
                    route_random_sigma=self.route_random_sigma)


def clip_unit(value):
    return max(-1.0, min(1.0, value))


def log_scale(value, low, high):
    """Map [low, high] log-uniformly to [-1, 1], clipped."""
    return clip_unit(2 * math.log(max(value, low) / low) / math.log(high / low) - 1)


def action_configuration(action, current, settings):
    """Map the two actor outputs in [-1, 1] to the interval and cut-off, on log scales, on top of `current`."""
    u, v = map(float, action)
    if not (-1 <= u <= 1 and -1 <= v <= 1):
        raise ValueError("SAC actions must lie in [-1, 1]")
    s = settings
    interval = s.reroute_min * (s.reroute_max / s.reroute_min) ** ((u + 1) / 2)
    cutoff = s.cutoff_min * (s.cutoff_max / s.cutoff_min) ** ((v + 1) / 2)
    return dict(current, re_route_every_ticks=round(interval), freshness_cut_off_value=round(cutoff),
                route_random_sigma=s.route_random_sigma)


def configurations_match(actual, expected):
    """Same knobs and values; the car target belongs to the scenario, not to the strategy."""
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
        average = stats["total_trip_overhead_average"]
        if not math.isfinite(average) or average < 0:
            raise ValueError("Invalid monitored overhead average")
        trips = stats["total_trips"]
        # CrowdNav publishes the accumulated overhead divided by (trips + 1).
        return cls(stats["step"], trips, (trips + 1) * average, stats["driving_car_counter"])


def monitoring_window(start, end):
    """Statistics of the trips completed between two boundaries."""
    ticks, trips = end.step - start.step, end.trips - start.trips
    overhead_sum = end.overhead_sum - start.overhead_sum
    if ticks <= 0 or trips < 0 or overhead_sum < -1e-7:
        raise RuntimeError("CrowdNav counters reset during a measurement")
    overhead_sum = max(0.0, overhead_sum)
    return dict(ticks=ticks, trips=trips, mean_overhead=overhead_sum / trips if trips else None,
                completion_rate=trips / ticks, population_start=start.population, population_end=end.population)


def boundary_at_or_before(boundaries, tick):
    """The latest boundary at or before tick, or the earliest one during startup."""
    for boundary in reversed(boundaries):
        if boundary.step <= tick:
            return boundary
    return boundaries[0]


def observation_windows(boundaries, end, settings):
    """The recent window and the reference window before it (shorter or absent during startup)."""
    start = boundary_at_or_before(boundaries, end.step - settings.observation_ticks)
    reference_start = boundary_at_or_before(boundaries, start.step - settings.reference_ticks)
    recent = monitoring_window(start, end)
    reference = monitoring_window(reference_start, start) if reference_start.step < start.step else None
    return recent, reference, reference_start


def relative_change(value, reference):
    """Bounded relative change; without a reference there is no trend."""
    if value is None or reference is None:
        return 0.0
    return clip_unit((value - reference) / max(reference, 1e-6))


def normalized_throughput(window, settings):
    if window is None:
        return None
    population = max(1.0, (window["population_start"] + window["population_end"]) / 2)
    return window["completion_rate"] * settings.population_scale / population


def observation(window, reference, config, settings):
    """The eight features, in the order of FEATURES."""
    s = settings
    mean = window["mean_overhead"]
    reference_mean = reference["mean_overhead"] if reference is not None else None
    overhead = mean if mean is not None else reference_mean if reference_mean is not None else s.overhead_scale
    rate, reference_rate = normalized_throughput(window, s), normalized_throughput(reference, s)
    change = (window["population_end"] - window["population_start"]) / s.population_scale
    return [
        overhead / s.overhead_scale,
        relative_change(mean, reference_mean),
        rate / s.completion_rate_scale,
        relative_change(rate, reference_rate),
        window["population_end"] / s.population_scale,
        clip_unit(change),
        log_scale(config["re_route_every_ticks"], s.reroute_min, s.reroute_max),
        log_scale(config["freshness_cut_off_value"], s.cutoff_min, s.cutoff_max),
    ]


def dense(layer, values):
    return [sum(w * x for w, x in zip(row, values)) + bias for row, bias in zip(layer["weight"], layer["bias"])]


class FrozenActor:
    """Two ReLU layers and a deterministic tanh output, with the exported settings."""

    def __init__(self, path):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(Settings)}
        self.settings = Settings(**{k: v for k, v in model["settings"].items() if k in known})
        if model["features"] != list(FEATURES) or len(model["layers"]) != 3:
            raise ValueError("Exported actor has an incompatible layout")
        self.layers, width = model["layers"], len(FEATURES)
        for layer in self.layers:
            weights, biases = layer["weight"], layer["bias"]
            if not biases or len(weights) != len(biases) or any(len(row) != width for row in weights):
                raise ValueError("Invalid layer dimensions")
            if not all(math.isfinite(v) for v in [*biases, *(w for row in weights for w in row)]):
                raise ValueError("Nonfinite weights")
            width = len(biases)
        if width != 2:
            raise ValueError("Expected two actor outputs")
        self.model_id = model.get("model_id")

    def __call__(self, state):
        values = [float(v) for v in state]
        if len(values) != len(FEATURES) or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid actor observation")
        *hidden, head = self.layers
        for layer in hidden:
            values = [max(0.0, x) for x in dense(layer, values)]
        return [math.tanh(x) for x in dense(head, values)]


class CC3Strategy(Strategy):
    """Uses the standard CrowdNav monitor and execute endpoints only."""

    def __init__(self, exemplar, model=None, final_step=10_000):
        super().__init__(exemplar)
        try:
            self.actor = FrozenActor(model or DEFAULT_MODEL)
            self.settings = self.actor.settings
            print(f"[CC3] Loaded SAC model {self.actor.model_id}", flush=True)
        except Exception as exc:  # without a usable model the strategy holds the start setting
            self.actor, self.settings = None, Settings()
            print(f"[CC3] No usable model ({exc}); holding the start setting", flush=True)
        self.final_step = final_step
        self.reset()

    def reset(self):
        self.latest = self.config = self.state = None
        self.phase = "acquire"
        self.expected = self.pending = None
        self.deadline = self.settings.observation_ticks
        self.boundaries = deque()
        self.attempts, self.last_attempt_step = 0, None
        self.knowledge.analysis_data.clear()

    def monitor(self, **kwargs):
        try:
            data = self.exemplar.snapshot()
            config = {key: data["configs"][key] for key in KNOBS}
            if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in config.values()):
                raise ValueError("Invalid routing configuration")
            Boundary.from_stats(data["car_stats"])
            self.knowledge.monitored_data["car_stats"] = [data["car_stats"]]
            self.knowledge.monitored_data["configs"] = [config]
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
        """True when a decision is due and `self.state` holds its observation."""
        data = self.knowledge.monitored_data
        if not data.get("car_stats"):
            return False
        current = Boundary.from_stats(data["car_stats"][-1])
        config, s = data["configs"][-1], self.settings
        if self.latest is not None:
            if current.step < self.latest.step or current.trips < self.latest.trips:
                self.reset()
            elif current.step == self.latest.step:
                return False
        self.latest, self.config = current, config
        if current.step >= self.final_step:
            return False
        self.boundaries.append(current)

        # Start: command the start setting and wait until CrowdNav reports it.
        if self.phase == "acquire":
            self._queue(dict(config, **s.start()))
            self.phase = "initialize"
        if self.phase == "initialize":
            if not configurations_match(config, self.expected):
                if not self._attempts_exhausted(current.step):
                    return False
                self._abandon("Start configuration unconfirmed")
            else:
                self.pending, self.phase = None, "periodic"
                self.deadline = s.observation_ticks
                print(f"[CC3] Start configuration confirmed at step {current.step}", flush=True)

        # A command in flight: wait for its confirmation (execute() retries it).
        if self.phase == "await_application":
            if configurations_match(config, self.expected):
                print(f"[CC3] Configuration confirmed at step {current.step}", flush=True)
                self.pending, self.phase = None, "periodic"
                if current.step < self.deadline:
                    return False
            elif (current.step >= self.deadline or self._attempts_exhausted(current.step)
                  or not configurations_match(config, self.pending["old_configuration"])):
                self._abandon("Configuration unconfirmed or changed unexpectedly")
            else:
                return False

        if not configurations_match(config, self.expected):
            self.expected = dict(config)  # someone else changed a knob: adopt it and carry on
            print(f"[CC3] Configuration drift at step {current.step}; using monitored values", flush=True)
        if current.step < self.deadline or len(self.boundaries) < 2:
            return False
        if current.step >= self.deadline + s.decision_ticks:
            # Polling fell behind: make one fresh decision, aligned to the schedule.
            self.deadline = (current.step // s.decision_ticks) * s.decision_ticks
            print(f"[CC3] Realigned decision schedule at step {current.step}", flush=True)

        recent, reference, reference_start = observation_windows(self.boundaries, current, s)
        self.state = observation(recent, reference, config, s)
        while self.boundaries[0].step < reference_start.step:
            self.boundaries.popleft()
        self.deadline += s.decision_ticks
        return True

    def _queue(self, desired):
        self.expected = desired
        self.attempts, self.last_attempt_step = 0, None
        self.pending = (None if configurations_match(self.config, desired) else
                        dict(old_configuration=dict(self.config), knobs={key: desired[key] for key in DECIDED}))

    def _attempts_exhausted(self, step):
        return (self.attempts >= self.settings.max_attempts and self.last_attempt_step is not None
                and step - self.last_attempt_step >= self.settings.retry_ticks)

    def _abandon(self, reason):
        print(f"[CC3] {reason} at step {self.latest.step}; keeping monitored settings", flush=True)
        self.pending, self.phase = None, "periodic"
        self.expected = dict(self.config)

    def plan(self):
        try:
            state, self.state = self.state, None
            if state is None:
                return False
            s = self.settings
            if self.actor is None:
                desired = dict(self.config, **s.start())
            else:
                desired = action_configuration(self.actor(state), self.config, s)
            self._queue(desired)
            self.phase = "await_application" if self.pending is not None else "periodic"
            self.knowledge.plan_data = dict(desired)
            knobs = {key: desired[key] for key in DECIDED}
            print(f"[CC3] Decision at step {self.latest.step}: {knobs}; state={state}", flush=True)
            return True
        except Exception as exc:
            print(f"[CC3] Planning failed ({exc}); keeping current settings", flush=True)
            return False

    def execute(self, **kwargs):
        try:
            if self.pending is None or self.latest is None:
                return False
            step, s = self.latest.step, self.settings
            if step >= self.final_step or self.attempts >= s.max_attempts:
                return False
            if self.last_attempt_step is not None and step - self.last_attempt_step < s.retry_ticks:
                return False
            # The scenario owns the car count: send all nine current knobs with the decided three on top.
            payload = dict(self.config, **self.pending["knobs"])
            self.knowledge.plan_data = payload
            self.attempts += 1
            self.last_attempt_step = step
            self.exemplar.apply(payload)
            return True
        except Exception as exc:  # a failed attempt is retried after retry_ticks
            print(f"[CC3] Command attempt {self.attempts} failed: {exc}", flush=True)
            return False
