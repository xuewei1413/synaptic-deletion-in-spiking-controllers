"""Synthetic recurrence tests; not new network validation."""

import unittest
import numpy as np

from .e5e_v04_mechanism_audit import difference_terms
from .e5e_v04_independent_review import physical_update


def synthetic_pair():
    weights = np.zeros((3, 3))
    weights[2, 1] = .6
    initial = np.asarray([.5, .6, 0.])
    result = []
    for compressed in (True, False):
        state, rows = initial.copy(), {}
        starts = []
        for w in range(2):
            starts.append(state.copy())
            previous = np.zeros(3)
            for tick in range(2):
                u = .8 * state + weights @ previous
                fired = u >= .4
                raw = np.where(fired, 0., u)
                state = raw.copy()
                if compressed and w == 0 and tick == 0:
                    state[1] = -.48
                for name, value in {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                                    "effective_v_post": state, "voltage_injection": np.zeros(3)}.items():
                    rows.setdefault(name, []).append(value.copy())
                previous = fired.astype(float)
        result.append({**{k: np.asarray(v).reshape(2, 2, 3) for k, v in rows.items()}, "start_v": np.asarray(starts)})
    return result[0], result[1], weights


class RecurrenceReviewTests(unittest.TestCase):
    def test_projection_preserves_update_identity(self):
        p, t, w = synthetic_pair()
        d = difference_terms(p, t, w, np.zeros((2, 1)))
        self.assertLess(max(d["residuals"].values()), 1e-12)
        self.assertEqual(d["projection"][0, 1], -.48)

    def test_common_reset_can_be_lost_to_reference_projection(self):
        p, t, w = synthetic_pair()
        self.assertEqual(p["dense_spikes"][0, 0, 1], 1)
        self.assertEqual(t["dense_spikes"][0, 0, 1], 1)
        self.assertEqual(p["dense_v_post"][0, 0, 1], 0.)
        d = difference_terms(p, t, w, np.zeros((2, 1)))
        self.assertEqual(d["state_error"][0, 1], -.48)

    def test_previous_spikes_reset_at_window_boundary(self):
        p, t, w = synthetic_pair()
        d = difference_terms(p, t, w, np.zeros((2, 1)))
        np.testing.assert_array_equal(d["previous_spike_error"][2], 0.)

    def test_omitting_projection_is_detectable(self):
        p, t, w = synthetic_pair()
        d = difference_terms(p, t, w, np.zeros((2, 1)))
        omitted = d["state_error"] - d["pre_error"] - d["reset"]
        self.assertAlmostEqual(abs(omitted).max(), .48)

    def test_equal_initial_positions_different_velocities_after_actions(self):
        params = {"force_mag": 10., "polemass_length": .05, "total_mass": 1.1,
                  "gravity": 9.8, "length": .5, "masspole": .1, "tau": .02,
                  "kinematics_integrator": "euler"}
        a, b = physical_update(np.zeros(4), 0, params), physical_update(np.zeros(4), 1, params)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2], b[2])
        self.assertLess(a[1], b[1])
        self.assertGreater(a[3], b[3])


if __name__ == "__main__":
    unittest.main()
