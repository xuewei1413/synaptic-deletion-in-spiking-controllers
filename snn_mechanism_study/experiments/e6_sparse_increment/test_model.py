"""Synthetic numerical checks; no new biological or task truth data."""

import unittest
import numpy as np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e6_prediction_pilot.test_pilot import network, Encoder
from .model import SparseIncrement
from .records import events, event_rates, adjacent_matches, rollout, check_prediction


class IncrementTests(unittest.TestCase):
    def test_unregistered_budget(self):
        with self.assertRaises(ValueError):
            SparseIncrement(np.zeros((128, 128)), np.zeros((128, 128)), np.zeros(128), 7)

    def test_bad_drive(self):
        ctrl = SparseIncrement(np.zeros((128, 128)), np.zeros((128, 128)), np.zeros(128))
        for drive in (np.zeros(128), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                ctrl.forward(drive)

    def test_full_matches_native_across_windows(self):
        w, _, _ = network()
        wd = w.copy()
        wd[8:40, 8:40] = 0
        initial = np.random.RandomState(15).uniform(-.3, .39, 128)
        ctrl, v = SparseIncrement(w, wd, initial, 118), initial.copy()
        for value in (0., .1, -.05, 0.):
            obs = np.full(4, value)
            action, counts, v, truth = window(wd, Encoder(), v, obs, True)
            a, c, trace = ctrl.forward(Encoder().encode(obs) * 1.0 / 5.0)
            self.assertEqual(a, action)
            np.testing.assert_array_equal(c, counts)
            for name in ("v_pre", "v_post", "spikes"):
                np.testing.assert_array_equal(trace["dense_" + name], truth[name])
        self.assertEqual(ctrl.stats["discarded_values"], 0)
        self.assertLess(ctrl.stats["formula_max_residual"], 1e-12)

    def test_sham_all_sizes_exact(self):
        w, _, _ = network()
        obs, v = np.zeros(4), np.zeros(128)
        a, c, _, t = window(w, Encoder(), v, obs, True)
        for k in (8, 16, 32, 118):
            ctrl = SparseIncrement(w, w, v, k)
            ap, cp, tr = ctrl.forward(Encoder().encode(obs) * 1.0 / 5.0)
            self.assertEqual(a, ap)
            np.testing.assert_array_equal(c, cp)
            np.testing.assert_array_equal(tr["dense_v_pre"], t["v_pre"])
            self.assertEqual(ctrl.stats["max_voltage_corrections"], 0)
            self.assertEqual(ctrl.stats["max_signed_events"], 0)

    def chain(self, remember=True):
        w = np.zeros((128, 128))
        w[8, 9], w[126, 8] = .6, .6
        wd = w.copy()
        wd[8, 9] = 0
        v = np.zeros(128)
        v[9] = .5
        return SparseIncrement(w, wd, v, 8, remember).forward(np.zeros(8))[2]

    def test_same_voltage_different_spike_survives(self):
        t = self.chain()
        self.assertEqual(t["reference_post"][1, 8], 0)
        self.assertEqual(t["dense_v_post"][1, 8], 0)
        self.assertEqual(t["propagated_events"][1, 8], -1)
        self.assertEqual(t["reference_spikes"][2, 126], True)
        self.assertEqual(t["dense_spikes"][2, 126], False)

    def test_event_ablation_breaks_chain(self):
        t = self.chain(False)
        self.assertEqual(t["propagated_events"][1, 8], 0)
        self.assertEqual(t["dense_spikes"][2, 126], True)

    def test_events_reset_at_window_boundary(self):
        w = np.zeros((128, 128))
        w[126, 8] = .6
        ctrl = SparseIncrement(w, w, np.zeros(128))
        _, _, first = ctrl.forward(np.zeros(8))
        ctrl.rv[8] = .5
        _, _, second = ctrl.forward(np.zeros(8))
        self.assertFalse(second["dense_spikes"][0, 126])
        self.assertTrue(second["dense_spikes"][1, 126])

    def test_inhibitory_removed_sign(self):
        w = np.zeros((128, 128))
        w[8, 9] = -.6
        wd = w.copy()
        wd[8, 9] = 0
        v = np.zeros(128)
        v[9] = .5
        ctrl = SparseIncrement(w, wd, v)
        _, _, t = ctrl.forward(np.zeros(8))
        self.assertAlmostEqual(t["dense_v_pre"][1, 8] - t["reference_pre"][1, 8], .6)

    def test_pruning_capacity_and_formula(self):
        w, _, _ = network()
        wd = w.copy()
        wd[8:126, 8:126] = 0
        ctrl = SparseIncrement(w, wd, np.zeros(128), 8)
        _, _, t = ctrl.forward(np.full(8, .7))
        self.assertTrue(np.all(t["correction_mask"][:, 8:126].sum(axis=1) <= 8))
        self.assertGreater(ctrl.stats["discarded_values"], 0)
        self.assertLess(ctrl.stats["formula_max_residual"], 1e-12)

    def test_wrong_signed_event_is_fp_and_fn(self):
        m = event_rates(events(np.array([1, 0, -1]), np.array([-1, 1, -1])))
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 2))

    def test_empty_event_denominators(self):
        m = event_rates(events(np.zeros(2), np.zeros(2)))
        self.assertIsNone(m["precision"])
        self.assertIsNone(m["recall"])
        self.assertIsNone(m["f1"])

    def test_adjacent_matching_does_not_double_match(self):
        p, t = np.zeros((1, 20, 2)), np.zeros((1, 20, 2))
        p[0, 2:4, 0], t[0, 3, 0] = 1, 1
        self.assertEqual(adjacent_matches(p, t), 1)

    def test_closed_loop_forbids_replay(self):
        with self.assertRaises(ValueError):
            rollout(None, None, None, None, {}, "closed_loop", 8, replay=np.zeros((20, 4)))

    def test_fixed_input_requires_replay(self):
        with self.assertRaises(ValueError):
            rollout(None, None, None, None, {}, "fixed_input", 8)

    def test_independent_saved_reconstruction(self):
        w, _, _ = network()
        wd = w.copy()
        wd[8:126, 8:30] = 0
        env = {"wrappers": [{"fields": {"_elapsed_steps": 20}}]}
        data, _ = rollout(w, wd, np.zeros(128), Encoder(), env, "fixed_input", 8,
            replay=np.zeros((3, 4)))
        self.assertTrue(check_prediction(data, w, wd, np.zeros(128), Encoder(), 8, True)["passed"])


if __name__ == "__main__":
    unittest.main()
