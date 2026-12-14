"""Seeded training scenarios for fast CC3 adaptation.

The simulator worker consumes ordinary car-target and edge-speed events. Scenario
families and event schedules are training-only: the actor never observes them.
The published CC3 test remains available separately for held-out evaluation.
"""

import math
import random
import xml.etree.ElementTree as ET

HORIZON = 10_000
INITIAL_CARS = 750
NORMAL_SPEED = 25.0

_JUNCTION = ("2674#1", "-2674#1", "2750", "-2750")
_SECOND = ("2706#1", "-2706#1")
CC3_TEST = (
    dict(tick=2000, cars=900),
    dict(tick=2500, speed=1.0, edges=_JUNCTION),
    dict(tick=5500, speed=25.0, edges=_JUNCTION),
    dict(tick=6000, speed=1.0, edges=_SECOND),
    dict(tick=8000, speed=25.0, edges=_SECOND, cars=750),
)
SCENARIOS = {"none": (), "cc3-test": CC3_TEST}

DEFAULT_FAMILIES = {
    "stable": 0.10,
    "population_only": 0.20,
    "blockage_only": 0.20,
    "repeated_blockages": 0.20,
    "combined": 0.30,
}
FAMILY_PATTERNS = {
    "stable": ("stable",),
    "population_only": ("population_rise_fall", "population_waves"),
    "blockage_only": ("early_block", "late_block", "long_block", "moving_block"),
    "repeated_blockages": ("alternating_short_blocks", "repeated_overlapping_blocks"),
    "combined": ("junction_and_second_block", "more_cars_late_short_blocks",
                 "fewer_cars_long_block", "more_cars_second_half_block",
                 "more_cars_overlapping_blocks", "heavy_load_long_corridor"),
}


def resolve(scenario):
    """Return a sorted, independent copy of a named scenario or event list."""
    if scenario is None:
        return []
    events = []
    for event in (SCENARIOS[scenario] if isinstance(scenario, str) else scenario):
        event = dict(event)
        if "edges" in event:
            event["edges"] = list(event["edges"])
        if not {"cars", "speed"} & event.keys() or ("speed" in event) != ("edges" in event):
            raise ValueError(f"Malformed scenario event {event}")
        events.append(event)
    return sorted(events, key=lambda event: event["tick"])


def main_roads(net_file):
    """Two-way main-road pairs: (edge, reverse edge, source node, target node)."""
    edges = {}
    for edge in ET.parse(net_file).getroot().findall("edge"):
        lanes = edge.findall("lane")
        if (edge.get("function") != "internal" and len(lanes) == 2
                and all(float(lane.get("speed")) == NORMAL_SPEED for lane in lanes)):
            edges[edge.get("id")] = (edge.get("from"), edge.get("to"))
    return [(edge, "-" + edge, a, b) for edge, (a, b) in sorted(edges.items())
            if not edge.startswith("-") and edges.get("-" + edge) == (b, a)]


def both_directions(*pairs):
    return [edge for pair in pairs for edge in pair[:2]]


def choose_family(rng, families=None):
    weights = DEFAULT_FAMILIES if families is None else families
    if set(weights) != set(FAMILY_PATTERNS):
        raise ValueError("Family weights must specify all five scenario families")
    values = [weights[name] for name in FAMILY_PATTERNS]
    if any(not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in values):
        raise ValueError("Family weights must be finite and nonnegative")
    if not any(values):
        raise ValueError("At least one scenario family must have positive weight")
    return rng.choices(list(FAMILY_PATTERNS), weights=values, k=1)[0]


class _Generator:
    def __init__(self, rng, pairs, all_pairs):
        self.rng = rng
        self.pool = sorted(set(map(tuple, pairs)))
        self.all = sorted(set(self.pool) | set(map(tuple, all_pairs or ())))
        self.pool = self.pool or self.all
        self.events = []

    def time(self, low, high):
        # Arbitrary integer ticks, rather than decision-aligned multiples of 100.
        return self.rng.randint(low, high)

    def cars(self, tick, count):
        self.events.append(dict(tick=tick, cars=count))

    def road(self, exclude=()):
        exclude = set(exclude)
        candidates = [p for p in self.pool if p not in exclude]
        if not candidates:
            candidates = [p for p in self.all if p not in exclude]
        if not candidates:
            raise ValueError("Not enough distinct two-way main roads")
        return self.rng.choice(candidates)

    def path(self, length, *, prefer_same_road=False):
        """Connected non-cyclic stretches, preferring the selected road pool and same-road continuations."""
        def paths(pool):
            found = []
            def visit(path, node, visited):
                if len(path) == length:
                    found.append(tuple(path))
                    return
                for p in pool:
                    a, b = p[2:]
                    if node == a and b not in visited:
                        visit([*path, p], b, visited | {b})
                    elif node == b and a not in visited:
                        visit([*path, p], a, visited | {a})
            for p in self.pool:
                for a, b in (p[2:], p[2:][::-1]):
                    visit([p], b, {a, b})
            return found
        candidates = paths(self.pool) or paths(self.all)
        if not candidates:
            raise ValueError(f"No connected path of {length} main-road sections")
        def score(path):
            return sum(a[0].split("#")[0] == b[0].split("#")[0]
                       for a, b in zip(path, path[1:]))
        if prefer_same_road:
            best = max(map(score, candidates))
            candidates = [p for p in candidates if score(p) == best]
        return self.rng.choice(candidates)

    def block(self, start, end, *roads, speed=None):
        if not 0 < start < end < HORIZON:
            raise ValueError("Block must begin and end inside the episode")
        edges = both_directions(*roads)
        speed = self.rng.choice((1.0, 1.0, 2.0, 3.0)) if speed is None else speed
        self.events.extend([dict(tick=start, speed=speed, edges=edges),
                            dict(tick=end, speed=NORMAL_SPEED, edges=edges)])

    def generate(self, pattern):
        t, pick = self.time, self.rng.choice
        if pattern == "stable":
            pass
        elif pattern == "population_rise_fall":
            self.cars(t(800, 2800), pick((850, 900, 1000, 1100)))
            self.cars(t(4800, 7800), pick((550, 600, 650, 750)))
        elif pattern == "population_waves":
            for lo, hi, targets in ((600, 1600, (550, 600, 650)),
                                    (2400, 3600, (900, 1000, 1100)),
                                    (4400, 5800, (650, 750)),
                                    (6800, 8200, (850, 1000, 1150)),
                                    (9000, 9600, (600, 750))):
                self.cars(t(lo, hi), pick(targets))
        elif pattern == "early_block":
            start = t(350, 1400)
            self.block(start, start + t(1000, 3500), self.road())
        elif pattern == "late_block":
            start = t(5100, 7200)
            self.block(start, min(start + t(1200, 3000), 9700), self.road())
        elif pattern == "long_block":
            self.block(t(500, 1400), t(7800, 9600), self.road())
        elif pattern == "moving_block":
            start = t(800, 2600)
            speed = pick((1.0, 2.0))
            for road in self.path(pick((2, 3)), prefer_same_road=True):
                end = start + t(700, 1600)
                self.block(start, end, road, speed=speed)
                start = end  # reopen the previous stretch as the next closes
        elif pattern == "alternating_short_blocks":
            a = self.road()
            b = self.road((a,))
            start = t(700, 2100)
            for i in range(t(4, 7)):
                end = start + t(200, 650)
                self.block(start, end, (a, b)[i % 2])
                start = end + t(180, 550)
        elif pattern == "repeated_overlapping_blocks":
            a = self.road()
            b = self.road((a,))
            start = t(900, 2400)
            for _ in range(t(3, 5)):
                end = start + t(350, 650)
                self.block(start, end, a)
                offset = t(100, 250)
                self.block(start + offset, end + t(100, 350), b)
                start = end + t(400, 800)
        elif pattern == "junction_and_second_block":
            more = t(1000, 2600)
            self.cars(more, pick((850, 900, 1000, 1100)))
            junction = self.path(2)
            start = more + t(200, 1000)
            end = start + t(1800, 3000)
            self.block(start, end, *junction)
            second = end + t(150, 600)
            self.block(second, min(second + t(900, 2100), 9600), self.road(junction))
            self.cars(t(7900, 9500), pick((600, 750)))
        elif pattern == "more_cars_late_short_blocks":
            self.cars(t(1000, 3000), pick((850, 900, 1000, 1100)))
            a = self.road()
            b = self.road((a,))
            first = t(5500, 6900)
            end = first + t(250, 650)
            self.block(first, end, a)
            second = end + t(200, 750)
            self.block(second, second + t(250, 650), b)
        elif pattern == "fewer_cars_long_block":
            self.cars(t(300, 1800), pick((550, 600, 650)))
            self.block(t(500, 1900), t(8000, 9700), self.road())
        elif pattern == "more_cars_second_half_block":
            self.cars(t(1000, 3200), pick((850, 900, 1000, 1100)))
            start = t(5000, 6800)
            self.block(start, min(start + t(1500, 3300), 9800), self.road())
        elif pattern == "more_cars_overlapping_blocks":
            self.cars(t(600, 2500), pick((900, 1000, 1100)))
            a = self.road()
            b = self.road((a,))
            start = t(1800, 3900)
            end = start + t(1800, 3200)
            self.block(start, end, a)
            self.block(start + t(400, 1200), min(end + t(300, 1700), 9800), b)
        elif pattern == "heavy_load_long_corridor":
            self.cars(t(600, 2100), pick((1050, 1100, 1200)))
            self.block(t(1500, 2900), t(9200, 9850), *self.path(pick((2, 3)), prefer_same_road=True), speed=1.0)
        else:
            raise ValueError(f"Unknown scenario pattern {pattern!r}")
        return resolve(self.events)


def _validate_generated(events, pairs):
    """Guard against conflicting closures, invalid edges and out-of-range events."""
    valid_edges = set(both_directions(*pairs))
    blocked, seen = set(), set()
    for event in events:
        tick = event["tick"]
        if type(tick) is not int or not 0 < tick < HORIZON:
            raise ValueError(f"Invalid scenario tick: {tick}")
        if "cars" in event:
            if type(event["cars"]) is not int or event["cars"] <= 0 or (tick, "cars") in seen:
                raise ValueError(f"Invalid or conflicting population event: {event}")
            seen.add((tick, "cars"))
        if "speed" in event:
            edges = event["edges"]
            if (not edges or len(set(edges)) != len(edges) or not set(edges) <= valid_edges
                    or any((e[1:] if e.startswith("-") else "-" + e) not in edges for e in edges)):
                raise ValueError(f"Invalid two-way road event: {event}")
            for edge in edges:
                if (tick, edge) in seen:
                    raise ValueError(f"Conflicting speed events at tick {tick}: {edge}")
                seen.add((tick, edge))
                if event["speed"] == NORMAL_SPEED:
                    if edge not in blocked:
                        raise ValueError(f"Reopening an unblocked road: {edge}")
                    blocked.remove(edge)
                else:
                    if edge in blocked or not 0 < event["speed"] < NORMAL_SPEED:
                        raise ValueError(f"Invalid closure: {edge}")
                    blocked.add(edge)
    if blocked:
        raise ValueError(f"Roads never reopened: {sorted(blocked)}")


def generate_case(seed, pairs, *, family=None, pattern=None, families=None, all_pairs=None):
    """Return (family, pattern, events), reproducible from the scenario seed.

    `pairs` is the preferred road pool; `all_pairs` supplies connected or distinct
    roads when the preferred pool cannot support a pattern. `family` or `pattern`
    may be forced for balanced episode schedules and independent evaluation.
    """
    rng = random.Random(seed)
    if pattern is not None:
        matches = [f for f, patterns in FAMILY_PATTERNS.items() if pattern in patterns]
        if not matches or (family is not None and family != matches[0]):
            raise ValueError(f"Invalid family/pattern combination: {family}, {pattern}")
        family = matches[0]
    elif family is None:
        family = choose_family(rng, families)
    if family not in FAMILY_PATTERNS:
        raise ValueError(f"Unknown scenario family {family!r}")
    if pattern is None:
        pattern = rng.choice(FAMILY_PATTERNS[family])
    generator = _Generator(rng, pairs, all_pairs)
    events = generator.generate(pattern)
    _validate_generated(events, generator.all)
    return family, pattern, events


def generate(seed, pairs, *, family=None, pattern=None, families=None, all_pairs=None):
    """Backward-compatible event-list interface used by the current trainer."""
    return generate_case(seed, pairs, family=family, pattern=pattern,
                         families=families, all_pairs=all_pairs)[2]
