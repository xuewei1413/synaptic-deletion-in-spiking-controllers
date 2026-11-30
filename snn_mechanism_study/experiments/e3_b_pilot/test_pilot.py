"""Reference, selectivity, propagation, boundary and recording checks."""

from copy import deepcopy
from itertools import product
from pathlib import Path
import tempfile
import unittest

from snn_mechanism_study.experiments.e1_m1.common import PROJECT, np, new_unit, seal, complete_unit, run_lock
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import MAGNITUDES, PHASES, CORE, THETA, ETA, select_targets, cases_for, distances, validate_operation
from .kernel import directed_window, simulate_fixed
from .metrics import measure
from .reference import scalar


class Encoder:
    def encode(self, observation):
        return np.array([3., 1., 0., 0., 0., 0., 0., 0.])


class ZeroEncoder:
    def encode(self, observation):
        return np.zeros(8)


def circuit(n=128):
    w = np.zeros((n, n))
    w[8, 0], w[9, 8], w[-2, 9], w[-1, 8] = 0.6, -0.6, 0.6, -0.6
    return w


def initial():
    return {"v": np.zeros(128), "filters": np.zeros((2, 128)),
            "previous_spikes": np.zeros(128), "window_counts": np.zeros(128)}


def operation(phase=3, target=8, delta=0.8):
    return {"arm": "equal", "phase": phase, "target": target, "delta_v": delta}


def sham(phase=3):
    return {"arm": "sham", "phase": phase, "target": None, "delta_v": 0.0}


class PilotTests(unittest.TestCase):
    def test_scalar_grid(self):
        w, enc, v = circuit(12), Encoder(), np.linspace(-0.3, 0.2, 12)
        for phase, target, magnitude, sign in product(PHASES, (8, 9), MAGNITUDES, (-1, 1)):
            op = operation(phase, target, sign * magnitude)
            actual = directed_window(w, enc, v, None, op)
            ref, count = scalar(w, v, enc.encode(None), phase, target, op["delta_v"])
            for key in ref:
                np.testing.assert_allclose(actual[3][key], ref[key], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(actual[1], count)

    def test_zero_is_native(self):
        for phase in PHASES:
            v = np.linspace(-0.3, 0.2, 128)
            rates1, rates2 = np.zeros((2, 128)), np.zeros((2, 128))
            actual = directed_window(circuit(), Encoder(), v, None, sham(phase), rates1)
            expected = window(circuit(), Encoder(), v, None, True, rates2)
            self.assertEqual(actual[0], expected[0])
            for key in expected[3]:
                np.testing.assert_array_equal(actual[3][key], expected[3][key])
            np.testing.assert_array_equal(actual[2], expected[2])
            np.testing.assert_array_equal(rates1, rates2)

    def test_quality_grid(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), sham())
        for phase, target, mag, sign in product(PHASES, (8, 9), MAGNITUDES, (-1, 1)):
            op = operation(phase, target, mag * sign)
            data = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), op)
            self.assertTrue(measure(data, base, circuit(), op)["passed"])

    def test_aligned_promotes_and_suppresses(self):
        for firing in (False, True):
            start = initial()
            if firing:
                start["v"][8] = 1.
            w = np.zeros((128, 128))
            if firing:
                w[8, 0] = 0.6
            enc = Encoder() if firing else ZeroEncoder()
            base = simulate_fixed(w, enc, start, np.zeros((6, 4)), sham())
            pre = float(base["dense_v_pre"][0, 2, 8])
            desired = THETA - ETA if pre >= THETA else THETA + ETA
            op = {"arm": "aligned", "phase": 3, "target": 8, "baseline_pre": pre,
                  "target_pre": desired, "delta_v": (desired - pre) / 0.8}
            data = simulate_fixed(w, enc, start, np.zeros((6, 4)), op)
            m = measure(data, base, w, op)
            self.assertTrue(m["local_event_changed"])
            self.assertEqual(m["local_event_suppressed"], pre >= 0.4)
            ref, _ = scalar(w, start["v"], enc.encode(None), 3, 8, op["delta_v"])
            np.testing.assert_array_equal(data["dense_spikes"][0], ref["spikes"])

    def test_threshold_equality_fires(self):
        start = initial(); start["v"][8] = 0.5
        data = simulate_fixed(np.zeros((128, 128)), ZeroEncoder(), start, np.zeros((6, 4)), sham())
        self.assertEqual(data["dense_v_pre"][0, 0, 8], 0.4)
        self.assertTrue(data["dense_spikes"][0, 0, 8])
        self.assertEqual(data["dense_v_post"][0, 0, 8], 0)

    def test_feedback_propagates_after_injection(self):
        w = np.zeros((128, 128)); w[9, 8] = 0.6; w[8, 9] = 0.6; w[126, 9] = 0.6
        data = simulate_fixed(w, ZeroEncoder(), initial(), np.zeros((6, 4)), operation())
        self.assertTrue(data["dense_spikes"][0, 2, 8])
        self.assertTrue(data["dense_spikes"][0, 3, 9])
        self.assertTrue(data["dense_spikes"][0, 4, 8])
        self.assertTrue(data["dense_spikes"][0, 4, 126])
        np.testing.assert_array_equal(data["dense_synaptic"][:, 0], 0)
        self.assertFalse(data["dense_spikes"][1:].any())

    def test_signed_transmission(self):
        for sign in (-1, 1):
            w = np.zeros((128, 128)); w[9, 8] = sign * 0.6
            data = simulate_fixed(w, ZeroEncoder(), initial(), np.zeros((6, 4)), operation())
            self.assertEqual(data["dense_synaptic"][0, 3, 9], sign * 0.6)

    def test_prefix_and_direct_selectivity(self):
        w, enc = circuit(), Encoder()
        base = simulate_fixed(w, enc, initial(), np.zeros((6, 4)), sham())
        data = simulate_fixed(w, enc, initial(), np.zeros((6, 4)), operation())
        np.testing.assert_array_equal(data["dense_v_pre"][0, :2], base["dense_v_pre"][0, :2])
        self.assertEqual(np.count_nonzero(data["injection_actual_delta"]), 1)

    def test_source_arrays_not_mutated(self):
        start, w = initial(), circuit()
        copied = {k: v.copy() for k, v in start.items()}
        simulate_fixed(w, Encoder(), start, np.zeros((6, 4)), operation())
        for key in start:
            np.testing.assert_array_equal(start[key], copied[key])
        np.testing.assert_array_equal(w, circuit())

    def test_reject_targets_and_budget(self):
        for op in (operation(target=0), operation(target=126), operation(delta=20), operation(delta=1), operation(phase=5)):
            with self.assertRaises(ValueError):
                validate_operation(op)

    def test_reject_aligned_tamper(self):
        op = {"arm": "aligned", "phase": 3, "target": 8, "baseline_pre": 0., "target_pre": 0.45, "delta_v": 0.5}
        with self.assertRaises(ValueError):
            validate_operation(op)

    def test_reject_bad_boundary(self):
        for key in ("previous_spikes", "window_counts"):
            start = initial(); start[key][8] = 1
            with self.assertRaises(ValueError):
                simulate_fixed(circuit(), Encoder(), start, np.zeros((6, 4)), sham())

    def test_reject_topology_changes(self):
        for edge in ((8, 8), (8, 127)):
            w = circuit(); w[edge] = 0.6
            with self.assertRaises(ValueError):
                simulate_fixed(w, Encoder(), initial(), np.zeros((6, 4)), sham())

    def test_reject_bad_input_shape(self):
        with self.assertRaises(ValueError):
            simulate_fixed(circuit(), Encoder(), initial(), np.zeros((5, 4)), sham())

    def test_reject_wrong_readout(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), sham())
        data = deepcopy(base); data["actions"][0] = 1 - data["actions"][0]
        with self.assertRaises(AssertionError):
            measure(data, base, circuit(), sham())

    def test_reject_offtarget_write(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), sham())
        data = deepcopy(base); data["injection_actual_delta"][0, 9] = 0.01
        with self.assertRaises(AssertionError):
            measure(data, base, circuit(), sham())

    def test_reject_wrong_transmitted_current(self):
        base = simulate_fixed(circuit(), Encoder(), initial(), np.zeros((6, 4)), sham())
        data = deepcopy(base); data["dense_synaptic"][1, 0, 8] += 0.01
        with self.assertRaises(AssertionError):
            measure(data, base, circuit(), sham())

    def test_graph_orientation(self):
        w = np.zeros((128, 128)); w[9, 8] = 0.6; w[126, 9] = -0.6
        self.assertEqual(distances(w, 8)[126], 2)
        self.assertIsNone(distances(w, 126)[8])

    def test_grid_and_deterministic_selection(self):
        w = np.zeros((128, 128)); types = np.ones(128, dtype=int); types[:8] = 0; types[-2:] = 0
        types[8:12] = -1
        pre = np.zeros((6, 20, 128)); pre[0, 2, [10, 11, 14, 15]] = 0.6
        for target in (8, 10, 12, 14):
            w[126, target] = 0.6 * types[target]
        baseline = {"dense_v_pre": pre, "dense_spikes": pre >= 0.4}
        targets, pairs = select_targets(w, types, baseline)
        self.assertEqual([t["neuron"] for t in targets], list(range(8, 16)))
        self.assertTrue(all(p["margin_gap_p3"] == 0 for p in pairs))
        cases = cases_for({"id": "anchor", "network_seed": 1}, targets, baseline)
        self.assertEqual(len(cases), 146)
        self.assertEqual(sum(c["is_sham"] for c in cases), 2)

    def test_sealed_result_detects_tampering(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / "tmp", prefix="e3_b_test_") as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to((PROJECT / "tmp").resolve()))
            unit = new_unit(folder); write_json(unit / "case.json", {"id": 1}); seal(unit)
            self.assertEqual(complete_unit(folder), unit)
            write_json(unit / "case.json", {"id": 2})
            with self.assertRaises(ValueError):
                complete_unit(folder)

    def test_execution_lock(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / "tmp", prefix="e3_b_test_") as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to((PROJECT / "tmp").resolve()))
            with run_lock(Path(folder)):
                with self.assertRaises(RuntimeError):
                    with run_lock(Path(folder)):
                        pass


if __name__ == "__main__":
    unittest.main()
