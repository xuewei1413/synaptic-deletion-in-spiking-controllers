"""Synthetic engineering, decision and information-isolation checks."""

import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .model import VoltageMemory, operation, schedule, probe, rollout
from .policy import targets, candidates, choose, controls
from .checks import check, probe_check, intervention_check
from ..e6_long_memory.model import LongMemory
from ..e2_m1.environment import capture
from ..e1_m1.common import gym


class Encoder:
    def encode(self, obs):
        return np.full(8, 2.5)


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17605)
        signs = np.ones(128)
        signs[88:] = -1
        self.w0 = (rng.random((128, 128)) < .12) * (.6 * signs[None, :])
        np.fill_diagonal(self.w0, 0)
        self.w0[:, 126:] = 0
        self.w0[126, 8], self.w0[127, 100] = .6, -.6
        self.wd = self.w0.copy()
        self.wd[8:32, 8:32] = 0
        self.initial = rng.normal(0, .2, 128)
        env = gym.make("CartPole-v1")
        try:
            obs, _ = env.reset(seed=0)
            env._elapsed_steps = 498
            self.snapshot = capture(env, obs)
        finally:
            env.close()

    def test_operation_bounds(self):
        for args in ((None, .6, None), (126, .6, 2), (7, .6, 2), (8, .5, 2), (8, .6, 3), (8, float("nan"), 2)):
            with self.assertRaises(ValueError):
                operation(*args)

    def test_schedule_single_site_and_release(self):
        op = operation(8, -1.8, 14)
        q = schedule(op, 0)
        self.assertEqual(q[14, 8], -1.8)
        self.assertEqual(np.count_nonzero(q), 1)
        self.assertFalse(schedule(op, 1).any())
        self.assertFalse(schedule(operation(), 0).any())

    def test_no_operation_compatibility(self):
        a = LongMemory(self.w0, self.wd, self.initial, "memory_rebuild")
        b = VoltageMemory(self.w0, self.wd, self.initial)
        for _ in range(3):
            aa, ac, at = a.forward(np.full(8, .3))
            ba, bc, bt = b.forward(np.full(8, .3), np.zeros((20, 128)))
            self.assertEqual(aa, ba)
            np.testing.assert_array_equal(ac, bc)
            for key in bt:
                if key in at:
                    np.testing.assert_array_equal(at[key], bt[key], err_msg=key)

    def test_target_generation_uses_only_prediction(self):
        pre = np.zeros((20, 128))
        pre[2, 8], pre[14, 100] = .399, .401
        result = targets(self.w0, self.wd, pre)
        self.assertEqual([t["node"] for t in result], [8, 100])
        self.assertEqual([t["type"] for t in result], [1, -1])

    def test_finite_pool_budget(self):
        pool = candidates([{"node": 8}, {"node": 100}])
        self.assertEqual(len(pool), 17)
        self.assertEqual(sum(o["target"] is None for o in pool), 1)
        self.assertEqual(8 * 17, 136)
        self.assertEqual(8 * (17 + 5), 176)

    def test_no_operation_when_no_predicted_improvement(self):
        outcomes = [{"case_id": "z", "windows": 20, "failure": True, "cost": 0.},
                    {"case_id": "a", "windows": 20, "failure": True, "cost": .6}]
        self.assertEqual(choose(outcomes, "z")["selected_case_id"], "z")

    def test_no_operation_when_already_complete(self):
        outcomes = [{"case_id": "z", "windows": 20, "failure": False, "cost": 0.},
                    {"case_id": "a", "windows": 20, "failure": False, "cost": .6}]
        self.assertEqual(choose(outcomes, "z")["selected_case_id"], "z")

    def test_failure_at_cap_not_equal_to_success(self):
        outcomes = [{"case_id": "z", "windows": 20, "failure": True, "cost": 0.},
                    {"case_id": "a", "windows": 20, "failure": False, "cost": .6}]
        self.assertEqual(choose(outcomes, "z")["selected_case_id"], "a")

    def test_longer_prediction_then_smaller_cost(self):
        outcomes = [{"case_id": "z", "windows": 10, "failure": True, "cost": 0.},
                    {"case_id": "a", "windows": 19, "failure": True, "cost": 1.8},
                    {"case_id": "b", "windows": 19, "failure": True, "cost": .6}]
        self.assertEqual(choose(outcomes, "z")["selected_case_id"], "b")

    def test_stable_tie_break(self):
        outcomes = [{"case_id": "z", "windows": 10, "failure": True, "cost": 0.},
                    {"case_id": "b", "windows": 19, "failure": True, "cost": .6},
                    {"case_id": "a", "windows": 19, "failure": True, "cost": .6}]
        self.assertEqual(choose(outcomes[::-1], "z")["selected_case_id"], "a")

    def test_random_controls_reproducible_and_equal_budget(self):
        chosen = [{"node": 8}, {"node": 100}]
        op = operation(8, .6, 2)
        a, am = controls(self.w0, self.wd, chosen, op, 176)
        b, bm = controls(self.w0, self.wd, chosen, op, 176)
        self.assertEqual((a, am), (b, bm))
        self.assertEqual(len({o["target"] for o in a}), 5)
        self.assertTrue(all(o["target"] not in (8, 100) and o["delta"] == .6 and o["tick"] == 2 and o["cost"] == .6 for o in a))

    def test_no_op_has_no_five_duplicate_controls(self):
        ops, meta = controls(self.w0, self.wd, [{"node": 8}, {"node": 100}], operation(), 176)
        self.assertEqual(ops, [])
        self.assertIn("not_applicable", meta)

    def test_hidden_future_command_is_in_probe(self):
        post, reference = np.zeros(128), np.zeros(128)
        post[9], reference[9] = .39, -.8
        q = schedule(operation(9, .6, 2), 0)
        args = (post, reference, np.zeros(128, bool), np.zeros((128, 128)), np.zeros(8), q, 0)
        a, b = probe(*args), probe_check(*args)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(a[1][9], 2)
        self.assertEqual(probe(*args[:5], np.zeros_like(q), 0)[1][9], 17)

    def test_all_candidates_full_state_native_and_independent(self):
        for op in candidates([{"node": 8}, {"node": 100}]):
            args = (self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)
            t = rollout(*args, prediction=False)
            p = rollout(*args, prediction=True, variant="full_reference")
            for key in t:
                np.testing.assert_array_equal(t[key], p[key], err_msg=key)
            self.assertTrue(check(t, *args[:3], args[3], args[4], op, prediction=False)["passed"])
            self.assertTrue(check(p, *args[:3], args[3], args[4], op, prediction=True, full=True)["passed"])

    def test_compact_saved_memory_reconstruction(self):
        op = operation(100, -.6, 14)
        p = rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)
        result = check(p, self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)
        self.assertLessEqual(result["max_core"], 20)
        self.assertLessEqual(result["max_cache"], 16)

    def test_injection_corruption_detected(self):
        op = operation(8, .6, 2)
        p = rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)
        p["voltage_injection"][0, 2, 8] += .1
        with self.assertRaises(AssertionError):
            check(p, self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)

    def test_actual_intervention_and_prefix(self):
        base = rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, operation(), prediction=False)
        op = operation(8, -1.8, 14)
        t = rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, op, prediction=False)
        self.assertTrue(intervention_check(t, base, op)["passed"])

    def test_future_observations_rejected(self):
        with self.assertRaises(ValueError):
            rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, operation(), replay=np.zeros((2, 4)))

    def test_truth_cannot_precede_selection_and_forecasts(self):
        from .run import permit_truth
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(AssertionError):
                permit_truth(Path(directory))

    def test_independent_ranking(self):
        from .run import independently_best
        outcomes = [{"case_id": "z", "windows": 10, "failure": True, "cost": 0.},
                    {"case_id": "a", "windows": 20, "failure": False, "cost": .6}]
        self.assertEqual(independently_best(outcomes, "z"), choose(outcomes, "z")["selected_case_id"])

    def test_all_candidate_coverage_not_only_winner(self):
        from .analysis import evaluate_group
        g = {"id": "g", "network_seed": 1, "source_anchor_id": "a", "elapsed_steps": 0}
        rows = [{"case_id": "g__z", "truth_windows": 10, "true_failure": True, "cost": 0., "target": None,
                 "whole_actions_exact": True, "whole_output_spikes_exact": True, "prediction_windows": 10},
                {"case_id": "g__a", "truth_windows": 20, "true_failure": True, "cost": .6, "target": 8,
                 "whole_actions_exact": False, "whole_output_spikes_exact": False, "prediction_windows": 9}]
        d = {"selected_case_id": "g__z", "selected_operation": operation(), "random_case_ids": [],
             "reverse_case_id": None, "shifted_case_id": None}
        result = evaluate_group(g, rows, d, rows)
        self.assertTrue(result["candidate_opportunity_exists"])
        self.assertEqual(result["candidate_survival_regret"], 10)
        self.assertFalse(result["matches_best_candidate_behavior"])


def startup_checks():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    for module in ("snn_mechanism_study.experiments.e4_pathway.test_pathway",
                   "snn_mechanism_study.experiments.e7_unseen_intervention.test_prediction",
                   "snn_mechanism_study.experiments.e6_long_memory.test_model"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(module))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    return {"passed": True, "tests": result.testsRun, "new_tests": unittest.defaultTestLoader.loadTestsFromTestCase(Tests).countTestCases(),
            "new_formal_truth_generated": 0, "log": stream.getvalue()}
