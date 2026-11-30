"""Regression checks for absolute-cost SAC training and physical warmup coverage."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from stable_baselines3.sac.policies import SACPolicy

from test_sac import FakeCrowdNav, SevenFeatureEnv, snapshot
from training import add_transition, export_actor, load_checkpoint, make_model, make_warmup_schedule, save_checkpoint
from training_runtime import INITIAL
from UPISAS.strategies.my_strategy import FrozenActor, SACStrategy, Settings, action_configuration, reward
from verify_run import verify


class NegativeOverheadTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(Settings(), reward_mode="negative_normalized_overhead",
                                overhead_scale=2.5, rate_floor=.2)

    def test_reward_depends_on_current_cost_and_throughput(self):
        after = dict(overhead=5, completion_rate=.3)
        for previous in (None, 1, 5, 30):
            result = reward(dict(overhead=previous), after, self.settings)
            self.assertEqual(result["reward"], -2)
            self.assertEqual(result["normalized_overhead"], 2)
        self.assertEqual(reward(dict(overhead=5), dict(overhead=10, completion_rate=.3), self.settings)["reward"], -4)
        self.assertEqual(reward(dict(overhead=5), dict(overhead=5, completion_rate=.1), self.settings)["reward"], -2.5)

    def test_no_completions_receive_the_capped_cost_and_throughput_penalty(self):
        empty = reward(dict(overhead=5), dict(overhead=None, completion_rate=0), self.settings)
        slow = reward(dict(overhead=5), dict(overhead=30, completion_rate=1 / 600), self.settings)
        self.assertEqual(empty["reward"], -13)
        self.assertLess(empty["reward"], slow["reward"])

    def test_audit_checks_the_negative_cost_against_the_next_state(self):
        trips = [dict(tick=31, departure_tick=15, overhead=2.5)]
        record = dict(event="transition", decision_step=15, confirmed_step=20, settlement_deadline=30,
                      old_configuration=INITIAL, requested_configuration=dict(INITIAL, re_route_every_ticks=30),
                      after=dict(start_step=30, end_step=40, completed_trips=1,
                                 overhead=2.5, mean_overhead=2.5, overhead_statistic="median"),
                      next_state=[1, 1, 1, 0, -1, 0, 0], normalized_overhead=1,
                      throughput_penalty=.2, reward=-1.2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "trips.jsonl").write_text(json.dumps(trips[0]) + "\n")
            path = root / "decisions.jsonl"
            path.write_text(json.dumps(record) + "\n")
            self.assertEqual(verify(root)["reward_windows_checked"], 1)
            record["reward"] = .1
            path.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "Reward disagrees"):
                verify(root)


class WarmupTests(unittest.TestCase):
    def setUp(self):
        self.settings = replace(Settings(), exploration_max=.1, reroute_min=10, reroute_max=150,
                                reroute_midpoint=60, zero_exploration_for_negative_actions=False)
        self.grid = [dict(exploration_percentage=p, re_route_every_ticks=r)
                     for p in (0, .01, .05, .1) for r in (10, 30, 60, 150)]

    def test_linear_exploration_uses_the_full_action_interval(self):
        for u, expected in ((-1, 0), (-.5, .025), (0, .05), (.5, .075), (1, .1)):
            physical = action_configuration([u, 0], INITIAL, self.settings)
            self.assertAlmostEqual(physical["exploration_percentage"], expected)

    def test_two_shuffled_passes_cover_every_predefined_physical_pair(self):
        schedule = make_warmup_schedule(self.grid, self.settings, np.random.default_rng(0), 32)
        repeated = make_warmup_schedule(self.grid, self.settings, np.random.default_rng(0), 32)
        self.assertEqual(schedule, repeated)
        self.assertEqual(len(schedule), 32)
        physical = [action_configuration(action, INITIAL, self.settings) for action in schedule]
        pairs = [(round(row["exploration_percentage"], 8), row["re_route_every_ticks"]) for row in physical]
        self.assertEqual(set(Counter(pairs).values()), {2})
        self.assertEqual(len(set(pairs[:16])), 16)
        self.assertEqual(len(set(pairs[16:])), 16)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "warmup_schedule.json"
            path.write_text(json.dumps(schedule))
            self.assertEqual(json.loads(path.read_text()), schedule)

    def test_invalid_warmup_configurations_fail_before_simulation(self):
        invalid = ([], [self.grid[0], self.grid[0]],
                   [dict(exploration_percentage=.2, re_route_every_ticks=30)],
                   [dict(exploration_percentage=0, re_route_every_ticks=5)],
                   [dict(exploration_percentage=0, re_route_every_ticks=30, total_car_counter=900)])
        for grid in invalid:
            with self.assertRaises(ValueError):
                make_warmup_schedule(grid, self.settings, np.random.default_rng(0), 32)

    def test_standard_critics_and_new_reward_contract_survive_export_and_resume(self):
        settings = replace(self.settings, include_overhead_trend=True,
                           reward_mode="negative_normalized_overhead")
        model = make_model(SevenFeatureEnv(), options=dict(learning_starts=32, batch_size=32,
                           gradient_steps=4, ent_coef="auto_0.1"), effective_exploration=False)
        self.assertIs(type(model.policy), SACPolicy)
        self.assertAlmostEqual(float(model.log_ent_coef.detach().exp()), .1, places=6)
        state = np.array([1, 1, 1, 0, -1, 0, 0], dtype=np.float32)
        schedule = make_warmup_schedule(self.grid, settings, model.action_space.np_random, 32)
        for action in schedule:
            add_transition(model, state, action, -1, state, False)
        self.assertEqual(model._n_updates, 0)
        add_transition(model, state, [-.5, .2], -1.1, state, False)
        self.assertEqual(model._n_updates, 4)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint"
            save_checkpoint(model, checkpoint, settings, 1302, 0)
            loaded, _ = load_checkpoint(checkpoint, SevenFeatureEnv(), settings)
            self.assertIs(type(loaded.policy), SACPolicy)
            self.assertEqual(loaded.num_timesteps, 33)
            export_actor(checkpoint, root / "submission")
            actor = FrozenActor.load(root / "submission/checkpoint.json")
            self.assertEqual(actor.settings.reward_mode, "negative_normalized_overhead")
            self.assertFalse(actor.settings.zero_exploration_for_negative_actions)
            expected, _ = loaded.predict(state, deterministic=True)
            np.testing.assert_allclose(actor(state), expected, atol=1e-5)


class FixedFreshnessTests(unittest.TestCase):
    def test_selected_cc2_configuration(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "SAC_SETTINGS_cc2_negative_200.json").read_text())
        settings = Settings(**config["environment"])
        self.assertEqual(settings.fixed_freshness_cutoff, 1000)
        self.assertEqual((settings.reroute_min, settings.reroute_max), (10, 150))
        self.assertEqual(settings.overhead_statistic, "median")
        self.assertEqual(settings.reward_mode, "negative_normalized_overhead")
        self.assertEqual(config["learner"]["ent_coef"], "auto_0.1")
        self.assertFalse(config["training"]["critic_uses_effective_exploration"])
        self.assertEqual(config["scenario"]["mode"], "cc2")
        self.assertEqual(config["scenario"]["population_change"]["target_cars"], 900)
        schedule = make_warmup_schedule(config["training"]["warmup_configurations"], settings,
                                        np.random.default_rng(0), config["learner"]["learning_starts"])
        self.assertEqual(len(schedule), 32)
        for action in schedule:
            self.assertEqual(action_configuration(action, INITIAL, settings)["freshness_cut_off_value"], 1000)

    def test_startup_confirms_the_fixed_control_before_measuring(self):
        settings = replace(Settings(), exploration_max=.1, reroute_min=10, reroute_max=150,
                           reroute_midpoint=60, fixed_freshness_cutoff=1000,
                           settlement_ticks=10, window_ticks=10, warmup_ticks=0)
        exemplar = FakeCrowdNav()
        strategy = SACStrategy(exemplar, settings)
        strategy.observe(snapshot(0))
        self.assertEqual(strategy.phase, "initialize")
        strategy.execute()
        command = exemplar.commands[-1]
        self.assertEqual(command, dict(exploration_percentage=0, re_route_every_ticks=60,
                                       freshness_cut_off_value=1000))
        self.assertNotIn("total_car_counter", command)
        applied = dict(INITIAL, **command)
        strategy.observe(snapshot(5, 0, 0, 0, applied))
        self.assertEqual(strategy.phase, "settle")
        self.assertEqual(strategy.deadline, 15)
        strategy.observe(snapshot(15, 1, 2, 20, applied))
        strategy.observe(snapshot(25, 3, 8, 80, applied))
        self.assertEqual(strategy.phase, "ready")
        self.assertEqual(strategy.transition_count, 0)
        strategy.plan([0, 0])
        strategy.execute()
        self.assertEqual(exemplar.commands[-1]["freshness_cut_off_value"], 1000)
        next_config = dict(applied, **exemplar.commands[-1])
        strategy.observe(snapshot(30, 3, 8, 80, next_config))
        with self.assertRaisesRegex(RuntimeError, "drift"):
            strategy.observe(snapshot(35, 3, 8, 80, dict(next_config, freshness_cut_off_value=500)))

    def test_training_start_already_has_fixed_freshness(self):
        settings = replace(Settings(), fixed_freshness_cutoff=1000)
        exemplar = FakeCrowdNav()
        strategy = SACStrategy(exemplar, settings)
        strategy.observe(snapshot(0, config=dict(INITIAL, freshness_cut_off_value=1000)))
        self.assertEqual(strategy.phase, "settle")
        self.assertEqual(exemplar.commands, [])


if __name__ == "__main__":
    unittest.main()
