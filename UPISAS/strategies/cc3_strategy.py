"""CC3 fast-adaptation deployment: standalone frozen SAC actor and MAPE-K loop.

The observation and action contract mirrors sac/controller.py. No training
libraries, exact trip logs, routing counts or scenario schedules are required.
Normal decisions start at observation_ticks and repeat every decision_ticks.
On integration failures deployment keeps running and resynchronizes instead of
aborting the simulation as the training controller would.
"""

from collections import deque
from dataclasses import dataclass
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
    decision_ticks: int = 100
    observation_ticks: int = 200
    reference_ticks: int = 600
    overhead_scale: float = 2.7
    completion_rate_scale: float = 0.3
    population_scale: int = 750
    reroute_min: int = 30
    reroute_max: int = 150
    start_reroute: int = 90
    cutoff_min: int = 200
    cutoff_max: int = 1000
    cutoff: int = 600
    route_random_sigma: float = 0.0
    median_reference: float = 2.1
    route_rate_budget: float = 0.00548
    route_penalty: float = 0.3
    reward_offset: float = 1.0
    reward_scale: float = 10.0
    retry_ticks: int = 20
    max_attempts: int = 3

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
    
def dense(layer, values):
    return [sum(w * x for w, x in zip(row, values)) + bias for row, bias in zip(layer["weight"], layer["bias"])]


class FrozenActor:
    """Evaluate exported ReLU layers and the tanh mean head with standard Python."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.data = data
        self.model_id = data.get("model_id")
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
        return cls(path)

    def __call__(self, state):
        values = [float(v) for v in state]
        if len(values) != len(FEATURES) or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid actor observation")
        *hidden, head = self.data["layers"]
        for layer in hidden:
            values = [max(0.0, x) for x in dense(layer, values)]
        return [math.tanh(x) for x in dense(head, values)]


    def interval(self, state):
        return action_configuration(self(state), {}, self.settings)["re_route_every_ticks"]


class CC3Strategy(Strategy):
    """Use the standard CrowdNav monitor and execute endpoint only."""

    def __init__(self, exemplar, model=None, final_step=10_000):
        super().__init__(exemplar)
        try:
            self.actor = FrozenActor(model or DEFAULT_MODEL)
            self.settings = self.actor.settings
            print(f"[CC3] Loaded SAC model {self.actor.model_id}", flush=True)
        except Exception as exc:
            self.actor, self.settings = None, Settings()
            print(f"[CC3] No usable model ({exc}); holding the fixed start setting", flush=True)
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

    def monitor(self, snapshot=None, **kwargs):
        try:
            data = (
                self.exemplar.snapshot()
                if snapshot is None
                else snapshot
            )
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

        if self.phase == "acquire":
            self._queue(dict(config, re_route_every_ticks=s.start_reroute,
                             freshness_cut_off_value=s.cutoff, route_random_sigma=s.route_random_sigma))
            self.phase = "initialize"
        if self.phase == "initialize":
            if not configurations_match(config, self.expected):
                # Bound initialization retries as well. If the startup command
                # fails, keep running and retry the start knobs at a later decision.
                if not self._attempts_exhausted(current.step):
                    return False
                self._abandon("Start configuration unconfirmed")
            else:
                self.pending, self.phase = None, "periodic"
                self.deadline = s.observation_ticks
                print(f"[CC3] Start configuration confirmed at step {current.step}", flush=True)

        if self.phase == "await_application":
            if configurations_match(config, self.expected):
                print(f"[CC3] Configuration confirmed at step {current.step}", flush=True)
                self.pending, self.phase = None, "periodic"
                if current.step < self.deadline:
                    return False  # same confirmation handling as training
            elif (current.step >= self.deadline or self._attempts_exhausted(current.step)
                  or not configurations_match(config, self.pending["old_configuration"])):
                self._abandon("Configuration unconfirmed or changed unexpectedly")
            else:
                return False

        if not configurations_match(config, self.expected):
            # External configuration drift: unlike training, deployment must not abort.
            self.expected = dict(config)
            print(f"[CC3] Configuration drift at step {current.step}; using monitored values", flush=True)
        if current.step < self.deadline or len(self.boundaries) < 2:
            return False
        if current.step >= self.deadline + s.decision_ticks:
            # Missed boundaries cannot be reconstructed. Make one fresh decision,
            # without fabricating intermediate observations or catch-up actions.
            self.deadline = (current.step // s.decision_ticks) * s.decision_ticks
            print(f"[CC3] Realigned decision schedule at step {current.step}", flush=True)

        recent, reference, reference_start = observation_windows(self.boundaries, current, s)
        self.state = observation(recent, reference, config, s)
        while self.boundaries[0].step < reference_start.step:
            self.boundaries.popleft()
        self.knowledge.analysis_data.update({"state": list(self.state),
                                             "observation_window": recent,
                                             "reference_window": reference})
        self.deadline += s.decision_ticks
        return True

    def _queue(self, desired):
        self.expected = desired
        self.attempts, self.last_attempt_step = 0, None
        self.pending = (None if configurations_match(self.config, desired) else
                        dict(old_configuration=dict(self.config),
                             knobs={key: desired[key] for key in DECIDED}))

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
                desired = dict(self.config, re_route_every_ticks=s.start_reroute,
                               freshness_cut_off_value=s.cutoff, route_random_sigma=s.route_random_sigma)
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
            # The scenario owns the car target; send the latest monitored value.
            payload = dict(self.config, **self.pending["knobs"])
            self.knowledge.plan_data = payload
            self.attempts += 1
            self.last_attempt_step = step
            self.exemplar.apply(payload)
            return True
        except Exception as exc:
            print(f"[CC3] Command attempt {self.attempts} failed: {exc}", flush=True)
            return False
