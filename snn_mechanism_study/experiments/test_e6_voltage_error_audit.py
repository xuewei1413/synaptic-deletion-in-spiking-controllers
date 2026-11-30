"""Small arithmetic tests; these do not generate experimental trajectories."""

import unittest
from .e6_voltage_error_audit import np, previous, history, terms


class VoltageErrorTests(unittest.TestCase):
    def test_window_start_is_not_zeroed(self):
        start = np.asarray([[1., 2.], [3., 4.]])
        post = np.arange(8).reshape(2, 2, 2)
        v = previous(start, post)
        np.testing.assert_array_equal(v[:, 0], start)
        np.testing.assert_array_equal(v[:, 1], post[:, 0])

    def test_signed_history_decay(self):
        c = np.asarray([[1.], [-.5], [0.], [0.]])
        s = np.zeros_like(c, dtype=bool)
        value, _ = history(c, s, 3, 0)
        self.assertAlmostEqual(value, .8 ** 3 - .5 * .8 ** 2)

    def test_reset_erases_older_not_new_injection(self):
        c = np.asarray([[1.], [2.], [0.]])
        s = np.asarray([[False], [True], [False]])
        value, contributions = history(c, s, 2, 0)
        self.assertAlmostEqual(value, 1.6)
        self.assertEqual(len(contributions), 1)

    def test_equal_spike_requirement(self):
        with self.assertRaises(AssertionError):
            terms({"dense_spikes": np.asarray([True])}, {"dense_spikes": np.asarray([False])})

    def test_empty_prior_history(self):
        value, c = history(np.zeros((1, 1)), np.zeros((1, 1), bool), 0, 0)
        self.assertEqual(value, 0)
        self.assertEqual(c, [])


if __name__ == "__main__":
    unittest.main()
