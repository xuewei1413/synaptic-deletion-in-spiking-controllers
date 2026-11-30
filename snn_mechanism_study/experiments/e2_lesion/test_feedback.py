"""Supplementary synthetic feedback checks; no numerical execution code changes."""

from functools import lru_cache
import unittest

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e2_m1.test_e2_sham import branch_fixture
from snn_mechanism_study.experiments.e2_m1.dynamics import simulate
from .edits import apply
from .reference import ConstantDrive
from .metrics import validate, measure


@lru_cache(maxsize=1)
def feedback_pair():
    sc, _, _, snapshot, initial = branch_fixture()
    first, second = np.flatnonzero(sc.excitatory_mask)[:2]
    adjacency = np.zeros((128, 128), dtype=np.uint8)
    adjacency[first, 0] = adjacency[second, first] = adjacency[127, second] = 1
    weights = adjacency * np.where(sc.neuron_types == -1, -0.6, 0.6)[None, :]
    _, edited, _ = apply(adjacency, weights, sc.neuron_types, np.array([[second, first]], dtype=np.int64))
    encoder = ConstantDrive()
    base, be = simulate(weights, encoder, sc, snapshot, initial, "closed_loop")
    data, ending = simulate(edited, encoder, sc, snapshot, initial, "closed_loop")
    return sc, snapshot, initial, weights, edited, base, be, data, ending


class FeedbackTests(unittest.TestCase):
    def test_actual_action_and_environment_divergence_is_allowed(self):
        _, _, initial, _, _, base, _, data, ending = feedback_pair()
        quality = validate(data, ending, base, initial, {"completed_environment_steps": 20}, "closed_loop")
        self.assertEqual(quality["first_action_difference_window_1based"], 1)
        np.testing.assert_array_equal(base["actions"], 1)
        np.testing.assert_array_equal(data["actions"], 0)
        np.testing.assert_array_equal(base["environment_states"][0], data["environment_states"][0])
        self.assertFalse(np.array_equal(base["environment_state_after"][0], data["environment_state_after"][0]))

    def test_native_endpoints_and_common_interval_are_preserved(self):
        _, _, initial, _, _, base, be, data, ending = feedback_pair()
        metrics, curves = measure(data, ending, base, be, initial, {"completed_environment_steps": 20}, "closed_loop")
        self.assertTrue(base["terminated"][-1])
        self.assertTrue(data["terminated"][-1])
        self.assertEqual(metrics["common_surviving_windows"], min(len(data["actions"]), len(base["actions"])))
        self.assertEqual(metrics["d100"], be["y100"] - ending["y100"])
        self.assertEqual(len(curves["output_count_delta_common"]), metrics["common_surviving_windows"])
        self.assertEqual(metrics["action_disagreement_fraction_common"], 1)

    def test_same_neural_edit_changes_fixed_input_readout(self):
        sc, snapshot, initial, weights, edited, _, _, _, _ = feedback_pair()
        base, be = simulate(weights, ConstantDrive(), sc, snapshot, initial, "fixed_input", np.zeros((6, 4)))
        data, ending = simulate(edited, ConstantDrive(), sc, snapshot, initial, "fixed_input", np.zeros((6, 4)))
        validate(data, ending, base, initial, {"completed_environment_steps": 20}, "fixed_input")
        metrics, _ = measure(data, ending, base, be, initial, {"completed_environment_steps": 20}, "fixed_input")
        self.assertEqual(metrics["first_action_difference_window_1based"], 1)
        self.assertEqual(metrics["output_first_spike_difference_internal_step_1based"], 4)
        self.assertEqual(metrics["input_spike_disagreement_mean"], 0)


if __name__ == "__main__":
    unittest.main()
