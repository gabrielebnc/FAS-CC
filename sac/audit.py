"""Audit a finished training episode: recompute every window and reward from the raw trip events."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def verify(directory):
    directory = Path(directory)
    trips = [json.loads(line) for line in (directory / "trips.jsonl").read_text().splitlines()]
    records = [json.loads(line) for line in (directory / "decisions.jsonl").read_text().splitlines()]
    transitions = [record for record in records if record["event"] == "transition"]
    by_window = {(r["after"]["start_step"], r["after"]["end_step"]): r for r in transitions}

    windows, previous_end = [], None
    for record in records:
        if record["event"] == "initial_window":
            windows.append(record["window"])
        elif record["event"] == "transition":
            windows.extend([record["after"], record["state_window"]])
            if previous_end is not None and record["after"]["start_step"] != previous_end:
                raise ValueError("Reward windows have a gap or overlap")
            previous_end = record["after"]["end_step"]
            if record["confirmed_step"] < record["decision_step"]:
                raise ValueError("Application confirmation precedes decision")

    carryover = []
    maximum_mean = maximum_statistic = maximum_reward = 0
    reward_windows_checked = 0
    for window in windows:
        events = [trip for trip in trips if window["start_step"] < trip["tick"] <= window["end_step"]]
        if len(events) != window["completed_trips"]:
            raise ValueError("Window trip count disagrees with raw events")
        exact_mean = None
        if events:
            values = [trip["overhead"] for trip in events]
            exact_mean = sum(values) / len(values)
            maximum_mean = max(maximum_mean, abs(exact_mean - window["mean_overhead"]))
            if window["overhead_statistic"] not in ("mean", "median"):
                raise ValueError("Unknown overhead statistic in the recorded window")
            exact = median(values) if window["overhead_statistic"] == "median" else exact_mean
            maximum_statistic = max(maximum_statistic, abs(exact - window["overhead"]))
            if not math.isclose(exact, window["overhead"], rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Window overhead disagrees with raw events")
            if not math.isclose(exact_mean, window["mean_overhead"], rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("Window mean diagnostic disagrees with raw events")
        record = by_window.get((window["start_step"], window["end_step"]))
        if record is None:
            continue
        normalized = (exact_mean if exact_mean is not None else 30.0) / record["overhead_scale"]
        rate = len(events) / (window["end_step"] - window["start_step"])
        penalty = record["throughput_weight"] * max(0, 1 - rate / record["rate_floor"])
        expected = -normalized - penalty
        maximum_reward = max(maximum_reward, abs(record["reward"] - expected))
        if (not math.isclose(record["normalized_overhead"], normalized, rel_tol=1e-8, abs_tol=1e-8)
                or not math.isclose(record["reward"], expected, rel_tol=1e-8, abs_tol=1e-8)):
            raise ValueError("Reward disagrees with normalized overhead and throughput penalty")
        reward_windows_checked += 1
        old = sum(trip["departure_tick"] < record["confirmed_step"] for trip in events)
        changed = any(not math.isclose(record["old_configuration"][key], record["requested_configuration"][key])
                      for key in ("exploration_percentage", "re_route_every_ticks"))
        carryover.append(dict(decision_step=record["decision_step"], confirmed_step=record["confirmed_step"],
                              window_start=window["start_step"], window_end=window["end_step"],
                              routing_changed=changed, completed_trips=len(events),
                              departed_before_confirmation=old,
                              fraction=old / len(events) if events else None))

    changed = [window for window in carryover if window["routing_changed"] and window["completed_trips"]]
    total = sum(window["completed_trips"] for window in changed)
    old = sum(window["departed_before_confirmation"] for window in changed)
    return dict(transitions=len(transitions), windows_checked=len(windows), maximum_mean_error=maximum_mean,
                maximum_statistic_error=maximum_statistic, reward_windows_checked=reward_windows_checked,
                maximum_reward_error=maximum_reward, carryover_windows=carryover,
                changed_routing_carryover_fraction=old / total if total else None,
                changed_routing_windows_over_eight_percent=sum(window["fraction"] > .08 for window in changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory), indent=2))
