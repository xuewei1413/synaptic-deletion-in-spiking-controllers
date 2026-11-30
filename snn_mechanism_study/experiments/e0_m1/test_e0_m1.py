"""Focused regression checks for the instrumentation and comparison rules."""

from dataclasses import replace
import unittest

import numpy as np

from .checks import build_cases, compare_results, evaluate_expectations, fixture, run_original
from .reference import run_reference
from .simulator import M1Config, run


class InstrumentationTests(unittest.TestCase):
    def test_all_analytic_expectations(self):
        for case in build_cases():
            with self.subTest(case=case.probe.name):
                result = run(case.probe)
                checks = evaluate_expectations(result, case.expectations)
                self.assertTrue(all(c["passed"] for c in checks), checks)

    def test_scalar_reference_all_fields(self):
        for case in build_cases():
            with self.subTest(case=case.probe.name):
                comparison = compare_results(run(case.probe), run_reference(case.probe))
                self.assertTrue(comparison["passed"], comparison)

    def test_recording_does_not_change_state_or_readout(self):
        for case in build_cases():
            with self.subTest(case=case.probe.name):
                recorded = run(case.probe)
                unrecorded = run(case.probe, record=False)
                recorded.trace = None
                self.assertTrue(compare_results(recorded, unrecorded, atol=0)["passed"])

    def test_original_native_entry(self):
        for case in build_cases():
            if not case.original_oracle:
                continue
            with self.subTest(case=case.probe.name):
                result = run(case.probe)
                original = run_original(case.probe)
                plain = run_original(case.probe, return_trace=False)
                for key in ("window_actions", "window_counts", "window_final_v"):
                    np.testing.assert_array_equal(getattr(result, key), original[key])
                np.testing.assert_array_equal(result.trace["spikes"], original["spikes"])
                np.testing.assert_array_equal(original["window_actions"], plain["window_actions"])
                np.testing.assert_array_equal(original["window_final_v"], plain["window_final_v"])

    def test_event_is_not_a_voltage_injection_or_same_step_propagation(self):
        p = fixture("timing", [("A", "E1")], events={1: (0,)})
        result = run(p)
        self.assertFalse(result.trace["natural_spikes"][0, 0])
        self.assertTrue(result.trace["spikes"][0, 0])
        self.assertEqual(result.trace["synaptic_total"][0, 8], 0)
        self.assertEqual(result.trace["synaptic_total"][1, 8], 0.6)
        self.assertFalse(result.trace["external_increment"].any())
        self.assertEqual(int(result.trace["spikes"][:, 8].sum()), 1)

    def test_events_cannot_force_hidden_or_output(self):
        for source in (8, 127, -1, True, 0.5):
            with self.subTest(source=source), self.assertRaises(ValueError):
                run(fixture("invalid_source", events={1: (source,)}))

    def test_invalid_event_steps_and_duplicates(self):
        for events in ({0: (0,)}, {101: (0,)}, {True: (0,)}, {1.5: (0,)}, {1: (0, 0)}):
            with self.subTest(events=events), self.assertRaises(ValueError):
                run(fixture("invalid_events", events=events))

    def test_native_and_event_input_cannot_mix(self):
        with self.assertRaises(ValueError):
            run(fixture("mixed_mode", mode="native", events={1: (0,)}))

    def test_forbidden_edges_and_nonbinary_adjacency(self):
        for row, col, value in [(0, 8, 1), (8, 8, 1), (8, 127, 1), (127, 0, 1), (9, 8, 0.5)]:
            p = fixture("invalid_graph")
            p.adjacency = p.adjacency.astype(float)
            p.adjacency[row, col] = value
            with self.subTest(row=row, col=col), self.assertRaises(ValueError):
                run(p)

    def test_invalid_voltages_and_partial_windows(self):
        for p in (replace(fixture("partial"), n_steps=21),
                  fixture("nonfinite", initial={"X": float("nan")}),
                  fixture("invalid_input_voltage", initial={"A": 0.2})):
            with self.subTest(name=p.name), self.assertRaises(ValueError):
                run(p)

    def test_config_change_requires_new_protocol(self):
        with self.assertRaises(ValueError):
            M1Config(threshold=0.8)

    def test_run_does_not_mutate_inputs(self):
        p = fixture("immutable", [("A", "E1")], events={1: (0,)})
        arrays = [p.adjacency.copy(), p.neuron_types.copy(), p.initial_v.copy()]
        first, second = run(p), run(p)
        for actual, expected in zip((p.adjacency, p.neuron_types, p.initial_v), arrays):
            np.testing.assert_array_equal(actual, expected)
        self.assertTrue(compare_results(first, second, atol=0)["passed"])

    def test_comparison_detects_state_error_and_nonfinite_values(self):
        p = fixture("comparison")
        good, changed = run(p), run(p)
        changed.trace["v_after_reset"][1, 10] = 0.01
        self.assertFalse(compare_results(good, changed)["passed"])
        changed.trace["v_after_reset"][1, 10] = np.nan
        self.assertFalse(compare_results(good, changed)["passed"])

    def test_boundary_control_is_not_legacy(self):
        p = fixture("boundary", [("A", "E1"), ("E1", "O1")], events={20: (0,)})
        legacy, continuous = run(p), run(replace(p, boundary="continuous"))
        self.assertEqual(int(legacy.trace["spikes"][:, 127].sum()), 0)
        self.assertEqual(int(continuous.trace["spikes"][:, 127].sum()), 1)
        self.assertFalse(compare_results(legacy, continuous)["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
