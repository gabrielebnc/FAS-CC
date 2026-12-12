"""Scenario events: data the simulator worker applies before the simulation step named by `tick`.

An event has a `tick` and any of: `cars` (new total car target) and `speed` with `edges` (max speed set on
each named edge). The grader's scenarios use exactly these two kinds of change.
"""

import random
import xml.etree.ElementTree as ET

# The Code Challenge 3 test scenario from the assignment.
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


def resolve(scenario):
    """The events of a scenario name or event list (None: no events), checked and sorted by tick."""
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
    """Two-way pairs of main roads (two lanes, 25 m/s): [(edge, reverse edge, node a, node b)]."""
    edges = {}
    for edge in ET.parse(net_file).getroot().findall("edge"):
        lanes = edge.findall("lane")
        if edge.get("function") != "internal" and len(lanes) == 2 and float(lanes[0].get("speed")) == 25.0:
            edges[edge.get("id")] = (edge.get("from"), edge.get("to"))
    pairs = []
    for edge, (a, b) in sorted(edges.items()):
        reverse = edge[1:] if edge.startswith("-") else "-" + edge
        if not edge.startswith("-") and edges.get(reverse) == (b, a):
            pairs.append((edge, reverse, a, b))
    return pairs


def generate(seed, pairs):
    """A random scenario shaped like the CC3 one: more cars, a junction blocked, a second road blocked, fewer cars.

    Roads, car levels and timings are drawn from the seed; blocked roads are both directions of main roads.
    """
    rng = random.Random(seed)
    more_cars_tick, fewer_cars_tick = rng.randrange(1500, 3001, 100), rng.randrange(7500, 8501, 100)
    junctions = [(p, q) for i, p in enumerate(pairs) for q in pairs[i + 1:] if {p[2], p[3]} & {q[2], q[3]}]
    junction = rng.choice(junctions)
    road = rng.choice([p for p in pairs if p not in junction])  # disjoint, so reopening one never cancels the other
    junction_closed = rng.randrange(more_cars_tick + 300, more_cars_tick + 1501, 100)
    junction_open = min(junction_closed + rng.randrange(2000, 3501, 100), 9000)
    road_closed = rng.randrange(junction_open - 500, junction_open + 1001, 100)
    road_open = min(road_closed + rng.randrange(1500, 2501, 100), 9000)
    events = [dict(tick=more_cars_tick, cars=rng.choice((850, 900, 1000, 1100))),
              dict(tick=junction_closed, speed=1.0, edges=both_directions(*junction)),
              dict(tick=junction_open, speed=25.0, edges=both_directions(*junction)),
              dict(tick=road_closed, speed=1.0, edges=both_directions(road)),
              dict(tick=road_open, speed=25.0, edges=both_directions(road)),
              dict(tick=fewer_cars_tick, cars=rng.choice((750, 600)))]
    return sorted(events, key=lambda event: event["tick"])


def both_directions(*pairs):
    return [edge for pair in pairs for edge in pair[:2]]
