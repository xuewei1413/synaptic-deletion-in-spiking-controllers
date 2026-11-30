"""Synthetic checks and reconstruction tests; no task truth generation."""

import unittest
import numpy as np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e6_sparse_increment.model import SparseIncrement
from snn_mechanism_study.experiments.e6_prediction_pilot.test_pilot import network, Encoder
from .model import RiskRetention, MODELS, choose, output_distance, ledger_step
from .records import rollout, check_prediction


class RetentionTests(unittest.TestCase):
    def test_bad_variant(self):
        with self.assertRaises(ValueError):
            RiskRetention(np.zeros((128, 128)), np.zeros((128, 128)), np.zeros(128), "unknown")

    def test_bad_input(self):
        w = np.zeros((128, 128))
        ctrl = RiskRetention(w, w, np.zeros(128))
        for a in (np.zeros(128), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                ctrl.forward(a)

    def test_distance_direction_and_inhibition(self):
        w = np.zeros((128, 128))
        w[126, 99], w[99, 35], w[35, 99] = -.6, .6, .6
        d = output_distance(w)
        self.assertEqual((d[126], d[99], d[35], d[100]), (0, 1, 2, 129))

    def test_flip_takes_priority_over_amplitude(self):
        delta, flip, score = np.zeros(128), np.zeros(128, bool), np.zeros(128)
        delta[8:30], delta[29], flip[29] = -3., -.6, True
        m = choose(delta, flip, score, 16)
        self.assertTrue(m[29])
        self.assertEqual(m[8:126].sum(), 16)

    def test_score_breaks_amplitude_ties(self):
        d, f, s = np.zeros(128), np.zeros(128, bool), np.zeros(128)
        d[8:30], s[29] = -.6, .1
        self.assertTrue(choose(d, f, s, 16)[29])

    def test_interfaces_are_not_hidden_budget(self):
        d, f, s = np.ones(128), np.zeros(128, bool), np.zeros(128)
        m = choose(d, f, s, 16)
        self.assertEqual(int(m.sum()), 26)
        self.assertTrue(m[126] and m[127])

    def test_ledger_capacity_and_evictions(self):
        risk, dropped = np.zeros(128), np.zeros(128)
        dropped[8:40] = .6
        ids, values, rejected, count = ledger_step(risk, dropped, 16)
        np.testing.assert_array_equal(ids, np.arange(8, 24))
        self.assertEqual((len(values), rejected, count), (16, .6, 16))

    def test_retention_does_not_erase_risk(self):
        risk = np.zeros(128)
        risk[88] = .6
        ids, values, _, _ = ledger_step(risk, np.zeros(128), 16)
        self.assertEqual(ids.tolist(), [88])
        self.assertAlmostEqual(values[0], .48)

    def test_ledger_excludes_interfaces(self):
        ids, _, _, _ = ledger_step(np.ones(128), np.ones(128), 16)
        self.assertTrue(np.all((ids >= 8) & (ids < 126)))

    def test_ledger_not_added_to_voltage(self):
        w = np.zeros((128, 128))
        a, b = RiskRetention(w, w, np.zeros(128), "risk16_memory16"), RiskRetention(w, w, np.zeros(128), "risk16_memory16")
        a.risk_indices, a.risk_values = np.array([88]), np.array([6.])
        ta, tb = a.forward(np.zeros(8))[2], b.forward(np.zeros(8))[2]
        np.testing.assert_array_equal(ta["dense_v_pre"], tb["dense_v_pre"])
        self.assertGreater(ta["risk_after"][-1, 88], 0)

    def test_no_next_window_probe(self):
        w, _, _ = network()
        ctrl = RiskRetention(w, w, np.zeros(128))
        tr = ctrl.forward(np.ones(8) * .16)[2]
        self.assertTrue(tr["probe_available"][:19].all())
        self.assertFalse(tr["probe_available"][19])
        self.assertFalse(tr["probe_keep"][19].any())

    def test_all_full_controls_match_native(self):
        w, _, _ = network()
        wd = w.copy()
        wd[8:75, 8:75] = 0
        for name in MODELS:
            v = np.random.RandomState(321).uniform(-.3, .39, 128)
            ctrl = RiskRetention(w, wd, v, name, full_control=True)
            for obs in (np.zeros(4), np.full(4, .1), np.full(4, -.05)):
                a, c, v, truth = window(wd, Encoder(), v, obs, True)
                ap, cp, trace = ctrl.forward(Encoder().encode(obs) / 5.)
                self.assertEqual(a, ap)
                np.testing.assert_array_equal(c, cp)
                for key in ("v_pre", "v_post", "spikes"):
                    np.testing.assert_array_equal(trace["dense_" + key], truth[key])
            self.assertEqual(ctrl.stats["discarded_values"], 0)

    def test_magnitude32_matches_old_implementation(self):
        w, _, _ = network()
        wd = w.copy()
        wd[8:126, 8:65] = 0
        a, b = RiskRetention(w, wd, np.zeros(128), "magnitude32"), SparseIncrement(w, wd, np.zeros(128), 32)
        for value in (.16, .18, .14):
            aa, ac, at = a.forward(np.full(8, value))
            ba, bc, bt = b.forward(np.full(8, value))
            self.assertEqual(aa, ba)
            np.testing.assert_array_equal(ac, bc)
            for key in bt:
                np.testing.assert_array_equal(at[key], bt[key])

    def test_sham_all_variants_exact(self):
        w, _, _ = network()
        _, c, _, tr = window(w, Encoder(), np.zeros(128), np.zeros(4), True)
        for name in MODELS:
            model = RiskRetention(w, w, np.zeros(128), name)
            _, cp, tp = model.forward(np.full(8, .16))
            np.testing.assert_array_equal(cp, c)
            np.testing.assert_array_equal(tp["dense_v_pre"], tr["v_pre"])
            self.assertFalse(tp["risk_after"].any())

    def test_window_clears_previous_spikes(self):
        w = np.zeros((128, 128))
        w[126, 9] = .6
        m = RiskRetention(w, w, np.zeros(128))
        m.forward(np.zeros(8))
        m.rv[9] = .5
        t = m.forward(np.zeros(8))[2]
        self.assertFalse(t["dense_spikes"][0, 126])
        self.assertTrue(t["dense_spikes"][1, 126])

    def test_closed_loop_cannot_read_replay(self):
        with self.assertRaises(ValueError):
            rollout(None, None, None, None, {}, "closed_loop", "risk16", replay=np.zeros((2, 4)))

    def test_fixed_input_requires_replay(self):
        with self.assertRaises(ValueError):
            rollout(None, None, None, None, {}, "fixed_input", "risk16")

    def test_all_saved_reconstructions(self):
        w, _, _ = network()
        wd = w.copy()
        wd[8:126, 8:50] = 0
        for name in MODELS:
            d, _ = rollout(w, wd, np.zeros(128), Encoder(), {"wrappers": [{"fields": {"_elapsed_steps": 20}}]},
                           "fixed_input", name, replay=np.zeros((3, 4)))
            self.assertTrue(check_prediction(d, w, wd, np.zeros(128), Encoder(), name)["passed"])


if __name__ == "__main__":
    unittest.main()
