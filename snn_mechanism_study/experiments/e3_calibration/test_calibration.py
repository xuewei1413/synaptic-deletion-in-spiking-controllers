"""Reference arithmetic, direction matching and fixed-input integrity tests."""

from copy import deepcopy
import unittest
from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from .design import operation, operations, cases, RAYS, MAGNITUDES
from .kernel import directed_window, simulate_fixed
from .reference import scalar
from .metrics import check_and_measure, CORE


class Encoder:
    def encode(self, observation):
        return np.array([3.0, 1.0, 0, 0, 0, 0, 0, 0])


def circuit(n=128):
    weights = np.zeros((n, n))
    weights[8, 0], weights[9, 8] = 0.6, -0.6
    weights[-2, 8], weights[-1, 8] = 0.6, -0.6
    return weights


def initial():
    return {"v": np.zeros(128), "filters": np.zeros((2, 128)),
            "previous_spikes": np.zeros(128), "window_counts": np.zeros(128)}


class CalibrationTests(unittest.TestCase):
    def test_inventory(self):
        ops = operations()
        self.assertEqual(len(ops), 66)
        self.assertEqual(len({o["id"] for o in ops}), 66)
        cs = cases([{"id": str(i), "network_seed": i} for i in range(4)])
        self.assertEqual(len(cs), 264)
        self.assertEqual(sum(c["is_sham"] for c in cs), 8)

    def test_eight_directions_equal_length(self):
        self.assertEqual(len(RAYS), 8)
        for vector in RAYS.values():
            self.assertAlmostEqual(np.linalg.norm(vector), 1.0, places=15)
        for o in operations():
            self.assertAlmostEqual(np.linalg.norm(o["delta_output"]), o["magnitude"], places=12)

    def test_exact_opposite_pairs(self):
        for name in ("common", "differential", "output0", "output1"):
            np.testing.assert_array_equal(RAYS[name + "_pos"],
                                          -np.array(RAYS[name + "_neg"]))

    def test_fourfold_grid(self):
        np.testing.assert_allclose(np.array(MAGNITUDES[1:]) / MAGNITUDES[:-1], 4, rtol=0, atol=0)

    def test_reject_unregistered_operation(self):
        for args in ((5,), (3, "bad", 0.2), (3, "common_pos", 1.0), (3, "sham", 0.2)):
            with self.assertRaises(ValueError):
                operation(*args)

    def test_scalar_all_operations(self):
        w, v, enc = circuit(12), np.linspace(-0.3, 0.2, 12), Encoder()
        for o in operations():
            actual = directed_window(w, enc, v, None, o)
            expected, count = scalar(w, v, enc.encode(None), o["phase"], o["delta_output"])
            for key in expected:
                np.testing.assert_allclose(actual[3][key], expected[key], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(actual[1], count)

    def test_sham_native_exact(self):
        w, v = circuit(), np.linspace(-0.3, 0.2, 128)
        for p in (3, 15):
            r1, r2 = np.zeros((2, 128)), np.zeros((2, 128))
            actual = directed_window(w, Encoder(), v, None, operation(p), r1)
            expected = window(w, Encoder(), v, None, True, r2)
            self.assertEqual(actual[0], expected[0])
            for j in (1, 2):
                np.testing.assert_array_equal(actual[j], expected[j])
            for key in expected[3]:
                np.testing.assert_array_equal(actual[3][key], expected[3][key])
            np.testing.assert_array_equal(r1, r2)

    def test_prefix_and_upstream_unchanged(self):
        baseline = directed_window(circuit(), Encoder(), np.zeros(128), None, operation(3))
        for o in operations()[2:]:
            actual = directed_window(circuit(), Encoder(), np.zeros(128), None, o)
            for key in baseline[3]:
                np.testing.assert_array_equal(actual[3][key][:, :-2], baseline[3][key][:, :-2])
                np.testing.assert_array_equal(actual[3][key][:o["phase"] - 1], baseline[3][key][:o["phase"] - 1])

    def test_source_not_mutated(self):
        w, v = circuit(), np.zeros(128)
        directed_window(w, Encoder(), v, None, operation(3, "output0_neg", 12.8))
        np.testing.assert_array_equal(w, circuit())
        np.testing.assert_array_equal(v, 0)

    def test_threshold_equality_fires_and_resets(self):
        v = np.zeros(128)
        v[-2:] = 0.5
        out = directed_window(np.zeros((128, 128)), Encoder(), v, None, operation(3))
        np.testing.assert_array_equal(out[3]["v_pre"][0, -2:], 0.4)
        np.testing.assert_array_equal(out[3]["spikes"][0, -2:], True)
        np.testing.assert_array_equal(out[3]["v_post"][0, -2:], 0)
        self.assertEqual(out[0], 0)

    def test_injection_is_preleak_and_once(self):
        out = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), operation(3, "output0_pos", 3.2))
        np.testing.assert_array_equal(out["injection_tick"], [3])
        self.assertEqual(out["injection_actual_delta"].shape, (1, 128))
        np.testing.assert_array_equal(out["injection_after_leak"], out["injection_after"] * 0.8)

    def test_full_quality_all_nonzero_operations(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), operation(3))
        for o in operations():
            out = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), o)
            self.assertTrue(check_and_measure(out, base, o)["passed"])

    def test_quality_rejects_wrong_injection(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), operation(3))
        changed = {k: v.copy() for k, v in base.items()}
        changed["injection_actual_delta"][0, -2] = 0.1
        with self.assertRaises((ValueError, AssertionError)):
            check_and_measure(changed, base, operation(3))

    def test_quality_rejects_wrong_readout(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), operation(3))
        changed = {k: v.copy() for k, v in base.items()}
        changed["actions"][0] = 1 - changed["actions"][0]
        with self.assertRaises(AssertionError):
            check_and_measure(changed, base, operation(3))

    def test_reject_output_feedback(self):
        w = circuit()
        w[8, -1] = 0.6
        with self.assertRaises(ValueError):
            simulate_fixed(w, Encoder(), initial(), np.zeros((6, 4)), operation(3))

    def test_reject_window_boundary_changes(self):
        start = initial()
        start["previous_spikes"][8] = 1
        with self.assertRaises(ValueError):
            simulate_fixed(circuit(), Encoder(), start, np.zeros((6, 4)), operation(3))

    def test_reject_bad_observation_shape(self):
        with self.assertRaises(ValueError):
            simulate_fixed(circuit(), Encoder(), initial(), np.zeros((5, 4)), operation(3))

    def test_reject_tampered_operation(self):
        op = operation(3, "common_neg", 3.2)
        op["delta_output"][0] += 1
        with self.assertRaises(ValueError):
            directed_window(circuit(), Encoder(), np.zeros(128), None, op)


if __name__ == "__main__":
    unittest.main()
