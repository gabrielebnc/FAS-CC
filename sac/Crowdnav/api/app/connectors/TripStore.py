"""Bounded, indexed completed-trip data for exact monitoring-window medians."""

from collections import OrderedDict
import math


class TripStore:
    def __init__(self, max_runs=2, max_trips=20000):
        self.max_runs, self.max_trips = max_runs, max_trips
        self.runs = OrderedDict()

    def add(self, event):
        run_id, index = event.get("trip_run_id"), event.get("trip_index")
        if run_id is None or index is None:
            return  # Legacy mean-only producers have no indexed trip protocol.
        value = event["overhead"]
        if (not isinstance(run_id, str) or not run_id or type(index) is not int or index < 1
                or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError("Invalid indexed trip event")
        history = self.runs.setdefault(run_id, OrderedDict())
        if index in history and history[index] != value:
            raise ValueError("Conflicting data for the same completed trip")
        history[index] = value
        if len(history) > self.max_trips:
            history.popitem(last=False)
        self.runs.move_to_end(run_id)
        if len(self.runs) > self.max_runs:
            self.runs.popitem(last=False)

    def window(self, run_id, start_count, end_count):
        if start_count < 0 or end_count < start_count:
            raise ValueError("Invalid trip-count boundaries")
        if start_count == end_count:
            return []
        history = self.runs.get(run_id)
        if not history or next(reversed(history)) < end_count:
            raise LookupError("Trip consumer has not reached the requested boundary")
        try:
            return [history[index] for index in range(start_count + 1, end_count + 1)]
        except KeyError as error:
            raise ValueError("Trip window has expired or contains missing events") from error
