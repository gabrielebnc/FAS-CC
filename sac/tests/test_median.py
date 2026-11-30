"""Verify exact trip-window medians, asynchronous delivery, and deployment parity."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import requests

from test_sac import FakeCrowdNav, SevenFeatureEnv, snapshot
from training import add_transition, export_actor, load_checkpoint, make_model, save_checkpoint
from training_runtime import INITIAL
from UPISAS.exemplars.crowdnav import CrowdNav
from UPISAS.strategies.my_strategy import Boundary, FrozenActor, SACStrategy, Settings, measurement
from verify_run import verify

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trip_store_test", ROOT / "Crowdnav/api/app/connectors/TripStore.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TripStore = module.TripStore


class MedianCrowdNav(FakeCrowdNav):
    def __init__(self):
        super().__init__()
        self.delayed = False
        self.windows = {("run-a", 1, 4): [1, 2, 20], ("run-a", 6, 9): [3, 9, 30]}

    def trip_overheads(self, run_id, start_count, end_count):
        if self.delayed:
            raise requests.HTTPError("Trip consumer is catching up")
        return self.windows[(run_id, start_count, end_count)]


class MedianMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(Settings(), settlement_ticks=10, window_ticks=10, warmup_ticks=0,
                                overhead_statistic="median", include_overhead_trend=True)
        self.exemplar = MedianCrowdNav()
        self.strategy = SACStrategy(self.exemplar, self.settings)

    def observe(self, *args, **kwargs):
        self.strategy.observe(dict(snapshot(*args, **kwargs), trip_run_id="run-a"))

    def ready(self):
        self.observe(0)
        self.observe(10, 1, 2, 20)
        self.observe(20, 4, 25, 250)

    def test_median_drives_state_trend_and_reward(self):
        self.ready()
        self.assertEqual(self.strategy.window["overhead"], 2)
        self.assertAlmostEqual(self.strategy.window["mean_overhead"], 23 / 3)
        self.assertAlmostEqual(self.strategy.state[0], 2 / self.settings.overhead_scale)
        self.strategy.plan([-1, -1])
        self.strategy.execute()
        applied = self.exemplar.commands[-1]
        self.observe(27, 5, 100, 1000, applied)
        self.observe(37, 6, 105, 1050, applied)
        self.observe(47, 9, 147, 1470, applied)
        record = self.strategy.transition
        self.assertEqual(record["after"]["overhead"], 9)
        self.assertEqual(record["after"]["mean_overhead"], 14)
        self.assertEqual(record["reward"], -3.5)
        self.assertEqual(record["next_state"][-1], 3.5)

    def test_trip_consumer_delay_preserves_the_original_end_boundary(self):
        self.observe(0)
        self.observe(10, 1, 2, 20)
        self.exemplar.delayed = True
        with self.assertRaises(requests.HTTPError):
            self.observe(20, 4, 25, 250)
        self.exemplar.delayed = False
        self.observe(25, 5, 28, 280)
        self.assertEqual(self.strategy.window["end_step"], 20)
        self.assertEqual(self.strategy.window["end_trip_count"], 4)
        self.assertEqual(self.strategy.window["overhead"], 2)

    def test_exact_even_median_and_missing_data_validation(self):
        start = Boundary.from_stats(snapshot(10, 1, 2, 20)["car_stats"])
        end = Boundary.from_stats(snapshot(20, 5, 38, 380)["car_stats"])
        result = measurement(start, end, [1, 2, 3, 30], "median")
        self.assertEqual(result["overhead"], 2.5)
        self.assertEqual(result["mean_overhead"], 9)
        for values in (None, [1, 2, 3], [1, 2, 3, 31]):
            with self.assertRaises(RuntimeError):
                measurement(start, end, values, "median")
        empty_end = replace(start, step=20)
        self.assertIsNone(measurement(start, empty_end, [], "median")["overhead"])

    def test_old_monitor_or_run_change_fails_explicitly(self):
        with self.assertRaisesRegex(RuntimeError, "trip-enabled"):
            self.strategy.observe(snapshot(0))
        self.ready()
        with self.assertRaisesRegex(RuntimeError, "run changed"):
            self.strategy.observe(dict(snapshot(21, 4, 25, 250), trip_run_id="run-b"))

    def test_audit_verifies_individual_trip_median(self):
        trips = [dict(tick=31 + i, departure_tick=15, overhead=value)
                 for i, value in enumerate((1, 2, 3, 30))]
        record = dict(event="transition", decision_step=15, confirmed_step=20, settlement_deadline=30,
                      old_configuration=INITIAL, requested_configuration=dict(INITIAL, re_route_every_ticks=30),
                      after=dict(start_step=30, end_step=40, completed_trips=4,
                                 overhead=2.5, mean_overhead=9, overhead_statistic="median"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "trips.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trips))
            path = root / "decisions.jsonl"
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(verify(root)["maximum_statistic_error"], 0)
            record["after"]["overhead"] = 9
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "overhead disagrees"):
                verify(root)


class TripProtocolTests(unittest.TestCase):
    def test_runs_retries_and_retention_have_distinct_boundaries(self):
        store = TripStore(max_runs=2, max_trips=3)
        for run, value in (("a", 2), ("b", 7)):
            for i in (1, 2, 3):
                store.add(dict(trip_run_id=run, trip_index=i, overhead=value))
        self.assertEqual(store.window("a", 0, 3), [2, 2, 2])
        self.assertEqual(store.window("b", 0, 3), [7, 7, 7])
        store.add(dict(trip_run_id="a", trip_index=3, overhead=2))
        with self.assertRaises(ValueError):
            store.add(dict(trip_run_id="a", trip_index=3, overhead=9))
        with self.assertRaises(LookupError):
            store.window("a", 2, 4)
        store.add(dict(trip_run_id="a", trip_index=4, overhead=4))
        with self.assertRaises(ValueError):
            store.window("a", 0, 4)
        self.assertEqual(store.window("a", 1, 4), [2, 2, 4])

    def test_client_validates_trip_protocol_and_preserves_retryable_errors(self):
        exemplar = CrowdNav("http://example.invalid")
        response = requests.Response()
        response.status_code = 200
        data = dict(run_id="a", start_count=1, end_count=4, overheads=[1, 2, 20])
        response._content = json.dumps(data).encode()
        exemplar.session.get = Mock(return_value=response)
        try:
            self.assertEqual(exemplar.trip_overheads("a", 1, 4), [1, 2, 20])
            response.status_code = 503
            with self.assertRaises(requests.HTTPError):
                exemplar.trip_overheads("a", 1, 4)
            response.status_code = 410
            with self.assertRaises(RuntimeError):
                exemplar.trip_overheads("a", 1, 4)
            response.status_code = 200
            data["run_id"] = "b"
            response._content = json.dumps(data).encode()
            with self.assertRaises(RuntimeError):
                exemplar.trip_overheads("a", 1, 4)
        finally:
            exemplar.close()

    def test_median_checkpoint_export_and_resume_preserve_the_measurement_contract(self):
        settings = replace(Settings(), include_overhead_trend=True, overhead_statistic="median",
                           zero_exploration_for_negative_actions=True)
        model = make_model(SevenFeatureEnv(), learning_starts=0, batch_size=2,
                           options=dict(gradient_steps=4), effective_exploration=True)
        state = np.array([1, 1, 1, 0, -1, 0, .2], dtype=np.float32)
        for value in (.1, -.2, .05):
            add_transition(model, state, [-.3, .2], value, state, False)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            save_checkpoint(model, checkpoint, settings, 802, 0)
            loaded, _ = load_checkpoint(checkpoint, SevenFeatureEnv(), settings)
            self.assertEqual(loaded.gradient_steps, 4)
            export_actor(checkpoint, root / "submission")
            actor = FrozenActor.load(root / "submission/checkpoint.json")
            self.assertEqual(actor.settings.overhead_statistic, "median")
            expected, _ = loaded.predict(state, deterministic=True)
            np.testing.assert_allclose(actor(state), expected, atol=1e-5)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                load_checkpoint(checkpoint, SevenFeatureEnv(), replace(settings, overhead_statistic="mean"))


if __name__ == "__main__":
    unittest.main()
