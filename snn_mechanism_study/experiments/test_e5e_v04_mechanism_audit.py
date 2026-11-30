"""Focused arithmetic checks, not empirical validation samples."""

import unittest
import numpy as np

from .e5e_v04_mechanism_audit import history_budget, position


class HistoryBudgetTests(unittest.TestCase):
    def test_single_projection_decays_into_next_pre(self):
        d = {name: np.zeros((4, 1)) for name in
             ("state_error", "previous_error", "projection", "synaptic", "reset", "commands", "p_raw", "t_post")}
        d["projection"][0, 0] = .6
        d["state_error"][:, 0] = [.6, .48, .384, .3072]
        d["previous_error"][:, 0] = [0., .6, .48, .384]
        row = history_budget(d, 3, 0)
        self.assertAlmostEqual(row["sum"], .6 * .8 ** 3)
        self.assertEqual(len(row["projections"]), 1)

    def test_reset_cancels_history(self):
        d = {name: np.zeros((4, 1)) for name in
             ("state_error", "previous_error", "projection", "synaptic", "reset", "commands", "p_raw", "t_post")}
        d["projection"][0, 0] = .6
        d["reset"][1, 0] = -.48
        d["state_error"][:, 0] = [.6, 0., 0., 0.]
        d["previous_error"][:, 0] = [0., .6, 0., 0.]
        row = history_budget(d, 3, 0)
        self.assertEqual(row["sum"], 0.)
        self.assertEqual(row["projections"], [])

    def test_last_q_projection_does_not_affect_same_pre(self):
        d = {name: np.zeros((3, 1)) for name in
             ("state_error", "previous_error", "projection", "synaptic", "reset", "commands", "p_raw", "t_post")}
        d["projection"][2, 0] = 100.
        self.assertEqual(history_budget(d, 2, 0)["sum"], 0.)

    def test_mixed_signed_terms(self):
        d = {name: np.zeros((3, 1)) for name in
             ("state_error", "previous_error", "projection", "synaptic", "reset", "commands", "p_raw", "t_post")}
        d["projection"][0, 0], d["synaptic"][1, 0] = .6, -.6
        d["state_error"][:, 0] = [.6, -.12, -.096]
        d["previous_error"][:, 0] = [0., .6, -.12]
        self.assertAlmostEqual(history_budget(d, 2, 0)["sum"], -.096)

    def test_positions_are_explicit(self):
        self.assertEqual(position(4082, 127)["window_index"], 204)
        self.assertEqual(position(4082, 127)["tick_ordinal"], 3)
        self.assertEqual(position(3902, 82)["window_ordinal"], 196)


if __name__ == "__main__":
    unittest.main()
