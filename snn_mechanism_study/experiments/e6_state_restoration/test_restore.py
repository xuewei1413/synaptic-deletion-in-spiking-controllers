"""Small artificial networks and recorded-state tests; no scientific samples."""

import copy
import unittest
import numpy as np
from snn_mechanism_study.experiments.e6_risk_retention.model import RiskRetention
from .model import Restored, rollout, ROLES
from .storage import role_spec, distances
from .checks import check


def fixture(role="baseline"):
    rng = np.random.default_rng(7351)
    w = (rng.random((128, 128)) < .08).astype(float) * .6
    w[:, 126:] = 0
    np.fill_diagonal(w, 0)
    w[:, 9::4] *= -1
    wd = w.copy()
    wd[8:126:5, 8:126:3] = 0
    initial = rng.uniform(-.8, .3, 128)
    spec = {"late": {"q": 3, "neuron": 21, "true_value": -.5, "delta": .2, "control_neuron": 22},
        "early": [{"q": 2, "neuron": 21}], "end_q": 40}
    return Restored(w, wd, initial, spec, role), w, wd, initial, spec


class Tests(unittest.TestCase):
    def test_baseline_matches_frozen_full_fields(self):
        new, w, wd, initial, _ = fixture()
        old = RiskRetention(w, wd, initial, "risk16")
        for drive in (np.linspace(.03, .5, 8), np.linspace(.4, .01, 8), np.ones(8) * .1):
            new.entry()
            na, nc, nt = new.forward(drive)
            oa, oc, ot = old.forward(drive)
            self.assertEqual(na, oa)
            np.testing.assert_array_equal(nc, oc)
            for key in nt.keys() & ot.keys():
                np.testing.assert_array_equal(nt[key], ot[key], err_msg=key)

    def test_full_reference_matches_native(self):
        model, _, wd, state, _ = fixture("full_reference")
        state = state.copy()
        for drive in (np.ones(8) * .2, np.arange(8) / 13.):
            model.entry()
            a, counts, trace = model.forward(drive)
            prev, c = np.zeros(128), np.zeros(128, int)
            for tick in range(20):
                u = .8 * state
                u += wd @ prev if prev.any() else np.zeros(128)
                u[:8] += drive
                s = u >= .4
                state = np.where(s, 0., u)
                np.testing.assert_array_equal(trace["dense_v_pre"][tick], u)
                prev = s.astype(float)
                c += s
            np.testing.assert_array_equal(counts, c)
            self.assertEqual(a, int(np.argmax(c[-2:])))

    def test_oracle_after_reset_does_not_change_past_spike(self):
        model, *_ = fixture("oracle_once")
        _, _, trace = model.forward(np.ones(8) * .1)
        self.assertEqual(trace["effective_v_post"][3, 21], -.5)
        np.testing.assert_array_equal(trace["dense_v_pre"] >= .4, trace["dense_spikes"])
        self.assertEqual(len(model.operations), 1)
        self.assertTrue(trace["forced_mask"][3, 21])

    def test_opposite_and_position_amplitudes(self):
        for role, j, sign in (("wrong_sign", 21, -1), ("wrong_site", 22, 1)):
            model, *_ = fixture(role)
            model.forward(np.ones(8) * .1)
            op = model.operations[0]
            self.assertEqual(op["neuron"], j)
            self.assertAlmostEqual(op["after"] - op["before"], sign * .2)

    def test_once_and_interval_lengths(self):
        one, *_ = fixture("protect_once")
        many, *_ = fixture("protect_interval")
        for model in (one, many):
            for _ in range(2):
                model.entry()
                model.forward(np.ones(8) * .1)
        self.assertEqual(len(one.operations), 1)
        self.assertEqual(len(many.operations), 38)

    def test_boundary_clear_is_before_next_drive(self):
        model, *_ = fixture("clear_boundary")
        model.entry()
        model.forward(np.ones(8) * .1)
        reference = model.rv.copy()
        _, state, clear = model.entry()
        self.assertTrue(clear[21])
        self.assertEqual(state[21], reference[21])
        self.assertEqual(model.operations[-1]["phase"], "window_entry")

    def test_nonoracle_spec_has_no_neural_truth(self):
        _, _, _, _, spec = fixture()
        case = {"spec": spec}
        for role in ("baseline", "protect_once", "protect_interval", "clear_boundary", "full_reference"):
            s = role_spec(case, role)
            self.assertNotIn("true_value", s["late"])
            self.assertNotIn("delta", s["late"])
        self.assertEqual(case["spec"], spec)

    def test_directed_distance(self):
        w = np.zeros((128, 128))
        w[126, 30], w[30, 40] = -.6, .6
        d = distances(w)
        self.assertEqual((d[126], d[30], d[40], d[41]), (0, 1, 2, 129))

    def test_future_scheduled_operations_not_applied_early(self):
        m, *_ = fixture("oracle_once")
        m.spec = copy.deepcopy(m.spec)
        m.spec["late"]["q"] = 99
        m.forward(np.ones(8) * .1)
        self.assertEqual(m.operations, [])

    def test_all_roles_saved_reconstruction(self):
        class Encoder:
            def encode(self, observation):
                return np.arange(8) / 9. + observation[0]
        for role in ROLES:
            _, w, wd, initial, spec = fixture(role)
            spec = role_spec({"spec": spec}, role)
            encoder = Encoder()
            environment = {"wrappers": [{"fields": {"_elapsed_steps": 40}}]}
            replay = np.asarray([[.1, 0, 0, 0], [.2, 0, 0, 0]])
            data, meta = rollout(w, wd, initial, encoder, environment, spec, role, "fixed_input", replay)
            self.assertTrue(check(data, meta, w, wd, initial, encoder, spec, role)["passed"])

    def test_nonoracle_rollout_rejects_true_value_interface(self):
        _, w, wd, initial, spec = fixture()
        with self.assertRaisesRegex(ValueError, "Non-oracle"):
            rollout(w, wd, initial, None, {}, spec, "protect_interval", "fixed_input", np.zeros((1, 4)))


if __name__ == "__main__":
    unittest.main()
