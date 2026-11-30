"""Engineering checks; these fixtures are not new experimental conditions."""

from copy import copy
import unittest
import numpy as np

from .e5e_boundary_protection_model import BoundaryMemory, BOUNDARY
from .e5_predictive_correction.model import VoltageMemory
from .e5e_repeated import Pulse, predicted_window


def model(arm):
    return BoundaryMemory(np.zeros((128, 128)), np.zeros((128, 128)), np.zeros(128), arm)


def prime(actor):
    actor.window = BOUNDARY
    actor.rv[57] = -.48
    raw, fired = np.zeros(128), np.zeros(128, bool)
    fired[57] = True
    actor.protect(raw, fired, np.zeros(128, bool), np.zeros(128, bool))
    return actor


class ProtectionTests(unittest.TestCase):
    def test_own_zero_overrides_reference(self):
        actor = prime(model("reset57"))
        self.assertEqual(actor.guard, (57, 0.))
        self.assertEqual(actor.state()[57], 0.)

    def test_clear_saves_but_does_not_use(self):
        actor = prime(model("clear57"))
        self.assertEqual(actor.guard, (57, 0.))
        self.assertEqual(actor.state()[57], -.48)

    def test_none_never_allocates(self):
        actor = prime(model("none"))
        self.assertIsNone(actor.guard)

    def test_copy_does_not_consume_original_guard(self):
        actor = prime(model("reset57"))
        actor.window += 1
        other = copy(actor)
        other.forward(np.zeros(8))
        self.assertIsNotNone(actor.guard)
        self.assertIsNone(other.guard)

    def test_guard_consumed_only_once(self):
        actor = prime(model("reset57"))
        actor.window += 1
        _, _, data = actor.forward(np.zeros(8))
        self.assertTrue(data["guard_incoming_mask"][0, 57])
        self.assertEqual(int(data["guard_incoming_mask"].sum()), 1)
        self.assertIsNone(actor.guard)

    def test_guard_not_triggered_in_other_window(self):
        actor = model("reset57")
        actor.rv[57] = -.48
        fired = np.zeros(128, bool)
        fired[57] = True
        actor.protect(np.zeros(128), fired, np.zeros(128, bool), np.zeros(128, bool))
        self.assertIsNone(actor.guard)

    def test_reset_arm_rejects_nonfiring_value(self):
        actor = model("reset57")
        actor.window = BOUNDARY
        actor.rv[57] = -.48
        actor.protect(np.zeros(128), np.zeros(128, bool), np.zeros(128, bool), np.zeros(128, bool))
        self.assertIsNone(actor.guard)

    def test_no_protection_matches_frozen_zero_pulse_kernel(self):
        initial = np.linspace(-.7, .8, 128)
        w = np.zeros((128, 128))
        a, b = BoundaryMemory(w, w, initial, "none"), VoltageMemory(w, w, initial)
        for _ in range(2):
            pa, pc, pt = a.forward(np.ones(8) * .13)
            ta, tc, tt = b.forward(np.ones(8) * .13, np.zeros((20, 128)))
            self.assertEqual(pa, ta)
            np.testing.assert_array_equal(pc, tc)
            for key in tt:
                np.testing.assert_array_equal(pt[key], tt[key])
            np.testing.assert_array_equal(a.state(), b.state())

    def test_local_pulses_match_frozen_causal_fork(self):
        class IdentityEncoder:
            def encode(self, observation):
                return observation
        rng = np.random.default_rng(73)
        w = (rng.random((128, 128)) < .08).astype(float) * .6
        w[:, 1::3] *= -1.
        np.fill_diagonal(w, 0.)
        w[:, 126:] = 0.
        wd = w.copy()
        wd[20:35, 40:55] = 0.
        initial = np.linspace(-.7, .8, 128)
        a, b = BoundaryMemory(w, wd, initial, "none"), VoltageMemory(w, wd, initial)
        prior, enc, obs = None, IdentityEncoder(), np.linspace(.1, .9, 8)
        for pulse in (Pulse(0, 57, .6, 0), Pulse(0, 21, -1.8, 14), None):
            pa, pc, pt = a.forward(obs / 5., pulse)
            ta, tc, tt, b = predicted_window(b, prior, w, wd, initial, enc, obs, pulse)
            self.assertEqual(pa, ta)
            np.testing.assert_array_equal(pc, tc)
            for key in tt:
                np.testing.assert_array_equal(pt[key], tt[key])
            np.testing.assert_array_equal(a.state(), b.state())
            prior = tt


if __name__ == "__main__":
    unittest.main()
