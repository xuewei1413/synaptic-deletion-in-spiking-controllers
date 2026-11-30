import unittest

import numpy as np

from .e6_restoration_recurrence_audit import discrete_comparison, first_event_after


class RecurrenceChecks(unittest.TestCase):
    def test_release_is_exclusive_and_neurons_are_sliced(self):
        delta = np.zeros((80, 128), dtype=int)
        delta[39, 120] = 1
        delta[40, 127] = 1
        delta[44, 32] = -1
        self.assertEqual(first_event_after(delta, 39, 8, 126), (44, 32))
        self.assertEqual(first_event_after(delta, 39, 126, 128), (40, 127))

    def test_empty_event_set(self):
        self.assertIsNone(first_event_after(np.zeros((40, 128)), 39, 8, 126))

    def test_equal_discrete_states_need_not_mean_equal_voltages(self):
        p = {key: np.zeros((3, 2)) for key in ("observations", "actions", "counts", "dense_spikes", "reference_post", "effective_v_post")}
        other = {key: value.copy() for key, value in p.items()}
        other["effective_v_post"][2, 1] = .03
        result = discrete_comparison(p, other, 1)
        self.assertTrue(result["actions_equal"])
        self.assertTrue(result["dense_spikes_equal"])
        self.assertEqual(result["max_effective_voltage_difference"], .03)

    def test_posthoc_two_step_threshold_example(self):
        keep, drop = -.6, 0.
        keep, drop = .8 * keep, .8 * drop
        self.assertFalse(keep >= .4)
        self.assertFalse(drop >= .4)
        keep, drop = .8 * keep + .6, .8 * drop + .6
        self.assertAlmostEqual(keep, .216)
        self.assertFalse(keep >= .4)
        self.assertTrue(drop >= .4)


if __name__ == "__main__":
    unittest.main()
