import random

from UPISAS.strategy import Strategy

BUDGET = 5                  # configurations tried per situation
SETTLE_TRIPS = 30           # trips ignored after a change (the new setting takes effect)
EVAL_TRIPS = 100            # trips measured per configuration
NEW_SITUATION = 0.15        # car count more than 15% away -> a new situation
REROUTE = (30, 90)          # search range for re_route_every_ticks
FRESHNESS = (200, 900)      # search range for freshness_cut_off_value (steps of 50)
W_OVERHEAD, W_ROUTING = 0.7, 0.3
START = {"re_route_every_ticks": 60, "freshness_cut_off_value": 300}


def window_overhead(earlier, later):
    """Mean overhead of the trips that finished between two car_stats snapshots.

    CrowdNav reports a running average that divides by (trips + 1),
    so the sum of all overheads so far is average * (trips + 1).
    """
    trips = later["total_trips"] - earlier["total_trips"]
    total_later = later["total_trip_overhead_average"] * (later["total_trips"] + 1)
    total_earlier = earlier["total_trip_overhead_average"] * (earlier["total_trips"] + 1)
    return (total_later - total_earlier) / trips


class CC3Baseline(Strategy):
    def __init__(self, exemplar):
        super().__init__(exemplar)
        self.random = random.Random(1)   
        self.situations = {}             
        self.current = None             
        self.knobs = None                
        self.window_start = None
        self.settling = True             
        self.routing_samples, self.car_samples = [], []
        self.to_apply = None

    def _situation_for(self, cars):
        for center in self.situations:
            if abs(cars - center) <= NEW_SITUATION * center:
                return center
        self.situations[cars] = {"tried": [], "best": None}
        print(f"[Baseline] new situation: about {cars:.0f} cars, trying {BUDGET} configurations")
        return cars

    def _first_try(self, situation):
        """Best configuration of the closest situation that has one, else START."""
        known = [(abs(c - situation), s["best"]) for c, s in self.situations.items() if s["best"]]
        return min(known, key=lambda k: k[0])[1] if known else dict(START)

    def _next_try(self, situation):
        s = self.situations[situation]
        if s["best"] is not None:
            return s["best"]
        if not s["tried"]:
            return self._first_try(situation)
        return {"re_route_every_ticks": self.random.randint(*REROUTE),
                "freshness_cut_off_value": self.random.randrange(FRESHNESS[0], FRESHNESS[1] + 1, 50)}

    def _apply(self, knobs, stats):
        self.knobs, self.to_apply = knobs, knobs
        self.settling, self.window_start = True, stats
        self.routing_samples, self.car_samples = [], []
        return True

    def analyze(self):
        stats = self.knowledge.monitored_data["car_stats"][-1]
        self.routing_samples.append(stats["routing_duration"])
        self.car_samples.append(stats["driving_car_counter"])
        if self.window_start is None:                      
            self.window_start = stats
            return False

        trips = stats["total_trips"] - self.window_start["total_trips"]
        if self.settling:
            if trips < SETTLE_TRIPS:
                return False
            if self.current is None:                       
                self.current = self._situation_for(sum(self.car_samples) / len(self.car_samples))
                return self._apply(self._next_try(self.current), stats)
            self.settling, self.window_start = False, stats  
            self.routing_samples, self.car_samples = [], []
            return False
        if trips < EVAL_TRIPS:
            return False

        overhead = window_overhead(self.window_start, stats)
        routing = sum(self.routing_samples) / len(self.routing_samples)
        cars = sum(self.car_samples) / len(self.car_samples)
        self.window_start = stats
        self.routing_samples, self.car_samples = [], []

        situation = self._situation_for(cars)
        if situation != self.current:                       
            self.current = situation
            print(f"[Baseline] step {stats['step']}: traffic changed to about {cars:.0f} cars")
            return self._apply(self._next_try(situation), stats)

        s = self.situations[situation]
        if s["best"] is not None:                          
            return False

        s["tried"].append(((overhead, routing), self.knobs))
        first_o, first_r = s["tried"][0][0]
        costs = [W_OVERHEAD * o / first_o + W_ROUTING * r / first_r for (o, r), _ in s["tried"]]
        print(f"[Baseline] step {stats['step']}: tried {self.knobs['re_route_every_ticks']}/"
              f"{self.knobs['freshness_cut_off_value']}: overhead {overhead:.3f}, "
              f"routing {routing:.2f} ms/tick, cost {costs[-1]:.3f}")
        if len(s["tried"]) < BUDGET:
            return self._apply(self._next_try(situation), stats)
        s["best"] = s["tried"][costs.index(min(costs))][1]
        print(f"[Baseline] situation ~{situation:.0f} cars: best configuration "
              f"{s['best']['re_route_every_ticks']}/{s['best']['freshness_cut_off_value']}")
        return self._apply(s["best"], stats)

    def plan(self):
        # Send all nine knobs: start from the current ones, change only two.
        new_config = dict(self.knowledge.monitored_data["configs"][-1])
        new_config.update(self.to_apply)
        self.knowledge.plan_data = new_config
        return True
