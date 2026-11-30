"""Rule-based CrowdNav baseline using recent completed-trip overhead."""

import json
import math

import requests

from UPISAS.strategy import Strategy


class MyStrategy(Strategy):
    """Rule-based baseline: review overhead every 200 ticks and select three rules.

    Start at 0% exploration / 60-tick rerouting. Then use 0% / 30 when
    overhead is high, 5% / 90 when low, and 0% / 60 in between. All other
    controls, including the current car population, are preserved.
    """

    KNOBS = (
        "route_random_sigma", "exploration_percentage", "max_speed_and_length_factor",
        "average_edge_duration_factor", "freshness_update_factor", "freshness_cut_off_value",
        "re_route_every_ticks", "total_car_counter", "edge_average_influence",
    )

    WINDOW_TICKS = 200
    MIN_COMPLETED_TRIPS = 10
    LOW_OVERHEAD = 2.0
    HIGH_OVERHEAD = 2.5
    APPLICATION_RETRY_TICKS = 200

    def __init__(self, exemplar):
        super().__init__(exemplar)
        self._reset()

    def _reset(self):
        self.window_start = None
        self.next_review = None
        self.target = None
        self.command_step = None
        self.last_step = -1
        self.last_trips = -1

    @staticmethod
    def _snapshot(stats):
        # CrowdNav increments totalTrips BEFORE addToAverage(n, average, x),
        # so average = exact_sum / (n + 1), rather than exact_sum / n.
        trips = stats["total_trips"]
        return (stats["step"], trips,
                (trips + 1) * stats["total_trip_overhead_average"])

    def _start_window(self, stats):
        self.window_start = self._snapshot(stats)
        self.next_review = (stats["step"] // self.WINDOW_TICKS + 1) * self.WINDOW_TICKS

    def _request(self, exploration, reroute):
        self.target = {"exploration_percentage": exploration,
                       "re_route_every_ticks": reroute}
        self.command_step = None
        return True

    def analyze(self):
        stats = self.knowledge.monitored_data["car_stats"][-1]
        config = self.knowledge.monitored_data["configs"][-1]
        step, trips = stats["step"], stats["total_trips"]
        if step < self.last_step or trips < self.last_trips:
            self._reset()
        self.last_step, self.last_trips = step, trips

        if self.target is not None:
            if all(config[key] == value for key, value in self.target.items()):
                self.target = None
                self.command_step = None
                self._start_window(stats)
                return False
            # HTTP success confirms queue acceptance, not application in SUMO.
            return (self.command_step is None
                    or step - self.command_step >= self.APPLICATION_RETRY_TICKS)

        if self.window_start is None:
            if config["exploration_percentage"] != 0 or config["re_route_every_ticks"] != 60:
                return self._request(0.0, 60)
            self._start_window(stats)
            return False

        if step < self.next_review:
            return False

        start_step, start_trips, start_sum = self.window_start
        scheduled_step = self.next_review
        self.next_review = (step // self.WINDOW_TICKS + 1) * self.WINDOW_TICKS
        completed = trips - start_trips
        if completed < self.MIN_COMPLETED_TRIPS:
            # Keep accumulating evidence, but review only at the next boundary.
            self._log(step, scheduled_step, start_step, completed, None, "insufficient_trips", config)
            return False

        recent = ((trips + 1) * stats["total_trip_overhead_average"] - start_sum) / completed
        if not math.isfinite(recent) or recent < 0:
            raise ValueError("Invalid recent trip overhead; check CrowdNav aggregation")
        if recent >= self.HIGH_OVERHEAD:
            exploration, reroute, rule = 0.0, 30, "high_overhead"
        elif recent <= self.LOW_OVERHEAD:
            exploration, reroute, rule = 0.05, 90, "low_overhead"
        else:
            exploration, reroute, rule = 0.0, 60, "moderate_overhead"
        self.knowledge.analysis_data["recent_overhead"] = recent
        self.window_start = self._snapshot(stats)
        target = {**config, "exploration_percentage": exploration, "re_route_every_ticks": reroute}
        self._log(step, scheduled_step, start_step, completed, recent, rule, target)
        if all(config[key] == target[key] for key in ("exploration_percentage", "re_route_every_ticks")):
            return False
        return self._request(exploration, reroute)

    @staticmethod
    def _log(step, scheduled, start, trips, overhead, rule, config):
        print("[RuleBased] " + json.dumps({
            "step": step, "scheduled_step": scheduled, "window_start": start,
            "completed_trips": trips, "recent_overhead": overhead, "rule": rule,
            "exploration_percentage": config["exploration_percentage"],
            "re_route_every_ticks": config["re_route_every_ticks"],
        }, allow_nan=False), flush=True)

    def plan(self):
        if self.target is None:
            return False
        config = self.knowledge.monitored_data["configs"][-1]
        self.knowledge.plan_data = {key: config[key] for key in self.KNOBS}
        self.knowledge.plan_data.update(self.target)
        return True

    def execute(self, adaptation=None, endpoint_suffix="execute", with_validation=False):
        # CrowdNav's schema limits edge_average_influence to 0..1 even though its default is 140.
        # Send the complete config without that incorrect execute-schema validation.
        payload = self.knowledge.plan_data if adaptation is None else adaptation
        if set(payload) != set(self.KNOBS):
            raise ValueError("Every adaptation must include all nine CrowdNav knobs")
        response = requests.put(
            f"{self.exemplar.base_endpoint}/{endpoint_suffix}/", json=payload, timeout=5,
        )
        response.raise_for_status()
        result = response.json()
        if result.get("status") != "success":
            raise RuntimeError(f"CrowdNav rejected adaptation: {result}")
        print(f"[Execute] Command accepted: {payload}", flush=True)
        self.command_step = self.last_step
        return True

    def _perform_get_request(self, endpoint_suffix):
        response = requests.get(f"{self.exemplar.base_endpoint}/{endpoint_suffix}/", timeout=5)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Waiting for a CrowdNav monitoring snapshot")
        return payload
