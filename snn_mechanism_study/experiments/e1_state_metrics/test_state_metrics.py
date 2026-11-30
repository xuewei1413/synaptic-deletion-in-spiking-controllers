"""Engineering checks for causal feature timing and episode-level prediction."""

from functools import lru_cache
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import (
    np, STUDY, UnifiedSNNController, new_unit, write_json, seal, sha256,
)
from snn_mechanism_study.experiments.e1_m1.test_e1 import fixture
from snn_mechanism_study.experiments.e1_m1.dynamics import window, features
from snn_mechanism_study.experiments.e1_m1.analysis import compare_episodes
from .features import PHASES, MODELS, COMPARISONS, schema, hidden_means, extract, validate_record, describe
from .analysis import compare, metrics, legacy_check
from .run import execute_case, request_pause, check_pause, Paused


@lru_cache(maxsize=1)
def source_fixture():
    cfg, sc, adjacency, encoder = fixture()
    w = UnifiedSNNController(sc, adjacency, encoder).W
    v, previous, filters = np.zeros(128), np.zeros(128), np.zeros((2, 128))
    rng = np.random.RandomState(718)
    arrays = {key: [] for key in ("start_v", "v_post", "spikes", "counts", "actions", "features", "observations")}
    for obs in rng.normal(size=(12, 4)):
        arrays["start_v"].append(v.copy())
        arrays["observations"].append(obs)
        arrays["features"].append(features(obs, encoder, v, previous, filters, sc))
        action, count, v, trace = window(w, encoder, v, obs, True, filters)
        for key in ("v_post", "spikes"):
            arrays[key].append(trace[key])
        arrays["counts"].append(count)
        arrays["actions"].append(action)
        previous = count
    return {key: np.asarray(value) for key, value in arrays.items()}, sc, encoder


def regression_fixture():
    rng = np.random.RandomState(990)
    episodes = []
    for _ in range(10):
        x = rng.normal(size=(15, 60))
        y = 4 + x[:, :2] + 0.5 * x[:, 34:36]
        prefix = np.zeros((15, 2))
        episodes.append({"features": x, "target": y, "prefix": prefix, "full_counts": y.copy(),
                         "actions": np.argmax(y, axis=1)})
    return episodes


class ExtractionTests(unittest.TestCase):
    def test_registered_dimensions(self):
        self.assertEqual(len(schema()), 60)
        self.assertEqual(len(set(schema())), 60)
        self.assertEqual(len(MODELS), 13)
        self.assertEqual(len(MODELS["joint_without_input_voltage"]), 52)
        for columns in MODELS.values():
            self.assertEqual(len(columns), len(set(columns)))
            self.assertTrue(all(0 <= i < 60 for i in columns))

    def test_original_record_reconstruction(self):
        arrays, sc, encoder = source_fixture()
        self.assertTrue(validate_record(arrays, sc, encoder)["passed"])

    def test_original_window_start_features_preserved(self):
        arrays, sc, _ = source_fixture()
        data = extract(arrays, sc, 1)
        np.testing.assert_allclose(data["features"][:, :34], arrays["features"], rtol=0, atol=1e-14)

    def test_input_and_output_voltage_separate(self):
        arrays, sc, _ = source_fixture()
        for phase in PHASES:
            data = extract(arrays, sc, phase)
            np.testing.assert_array_equal(data["features"][:, 34:42], data["voltage"][:, :8])
            np.testing.assert_array_equal(data["features"][:, 10:12], data["voltage"][:, -2:])

    def test_midwindow_voltage_uses_previous_tick(self):
        arrays, sc, _ = source_fixture()
        for phase in (5, 15):
            np.testing.assert_array_equal(extract(arrays, sc, phase)["voltage"], arrays["v_post"][:, phase - 2])

    def test_previous_spike_boundary_and_internal_timing(self):
        arrays, sc, _ = source_fixture()
        np.testing.assert_array_equal(extract(arrays, sc, 1)["previous_spikes"], 0)
        for phase in (5, 15):
            np.testing.assert_array_equal(extract(arrays, sc, phase)["previous_spikes"], arrays["spikes"][:, phase - 2])

    def test_prefix_and_remaining_target_are_disjoint(self):
        arrays, sc, _ = source_fixture()
        for phase in PHASES:
            data = extract(arrays, sc, phase)
            np.testing.assert_array_equal(data["prefix"], arrays["spikes"][:, :phase - 1, -2:].sum(1))
            np.testing.assert_array_equal(data["target"] + data["prefix"], data["full_counts"])
            self.assertTrue(np.all((data["target"] >= 0) & (data["target"] <= 21 - phase)))

    def test_future_activity_cannot_change_features(self):
        arrays, sc, _ = source_fixture()
        for phase in PHASES:
            changed = {key: value.copy() for key, value in arrays.items()}
            changed["spikes"][:, phase - 1:] = ~changed["spikes"][:, phase - 1:]
            changed["v_post"][:, phase - 1:] = 12345
            changed["counts"] = changed["spikes"].sum(1)
            changed["actions"] = np.argmax(changed["counts"][:, -2:], axis=1)
            before, after = extract(arrays, sc, phase), extract(changed, sc, phase)
            np.testing.assert_array_equal(before["features"], after["features"])
            self.assertFalse(np.array_equal(before["target"], after["target"]))

    def test_filter_prefix_matches_per_neuron_reconstruction(self):
        arrays, sc, _ = source_fixture()
        rates = np.zeros((2, 128))
        decay = np.exp(-1.0 / np.array([5.0, 20.0]))[:, None]
        extracted = {phase: extract(arrays, sc, phase) for phase in PHASES}
        for j in range(len(arrays["actions"])):
            for t in range(20):
                if t + 1 in PHASES:
                    value = extracted[t + 1]["features"][j]
                    for index, begin in enumerate((18, 26)):
                        expected = np.concatenate((rates[index, -2:], hidden_means(rates[index], sc)))
                        np.testing.assert_allclose(value[begin:begin + 8], expected, rtol=0, atol=1e-14)
                rates = decay * rates + (1 - decay) * arrays["spikes"][j, t]

    def test_bad_phase_rejected(self):
        arrays, sc, _ = source_fixture()
        with self.assertRaisesRegex(ValueError, "registered"):
            extract(arrays, sc, 20)

    def test_corrupt_source_counts_rejected(self):
        arrays, sc, encoder = source_fixture()
        changed = {key: value.copy() for key, value in arrays.items()}
        changed["counts"][0, 0] += 1
        with self.assertRaises(AssertionError):
            validate_record(changed, sc, encoder)

    def test_corrupt_filter_timing_rejected(self):
        arrays, sc, encoder = source_fixture()
        changed = {key: value.copy() for key, value in arrays.items()}
        changed["features"][0, 18] = 0.5
        with self.assertRaisesRegex(AssertionError, "filter"):
            validate_record(changed, sc, encoder)

    def test_zero_output_voltage_not_excluded(self):
        arrays, sc, _ = source_fixture()
        data = extract(arrays, sc, 1)
        data["voltage"][:, -2:] = 0
        row = next(r for r in describe(data) if r["quantity"] == "voltage" and r["group"] == "output")
        self.assertEqual(row["nonzero_window_fraction"], 0)
        self.assertEqual(row["n_windows"], len(arrays["actions"]))


class PredictionTests(unittest.TestCase):
    def test_evaluation_episodes_do_not_select_or_fit(self):
        episodes = regression_fixture()
        before, _, _, _ = compare(episodes, list(range(10)), 1, [0.01, 1.0])
        for e in episodes[6:]:
            e["features"] *= 200
            e["target"] += 300
        after, _, _, _ = compare(episodes, list(range(10)), 1, [0.01, 1.0])
        for name in MODELS:
            self.assertEqual(before[name]["alpha"], after[name]["alpha"])
            self.assertEqual(before[name]["model"], after[name]["model"])

    def test_episode_partitions_required(self):
        with self.assertRaisesRegex(ValueError, "whole-episode"):
            compare(regression_fixture()[:9], list(range(9)), 1, [1])

    def test_all_models_and_paired_results_retained(self):
        result, saved, rows, pairs = compare(regression_fixture(), list(range(10)), 1, [1])
        self.assertEqual(set(result), set(MODELS))
        self.assertEqual(len(rows), len(MODELS) * 4)
        self.assertEqual(len(saved), len(MODELS) * 4)
        self.assertEqual(len(pairs), len(COMPARISONS) * 4)

    def test_ties_select_action_zero(self):
        data = {"target": np.array([[1., 1.]]), "prefix": np.array([[2., 2.]]),
                "full_counts": np.array([[3., 3.]]), "actions": np.array([0])}
        result = metrics(data["target"], data, 6)
        self.assertEqual(result["action_error"], 0)
        self.assertEqual(result["true_tie_fraction"], 1)

    def test_action_uses_prefix_not_remaining_counts_alone(self):
        data = {"target": np.array([[0., 2.]]), "prefix": np.array([[4., 0.]]),
                "full_counts": np.array([[4., 2.]]), "actions": np.array([0])}
        self.assertEqual(metrics(data["target"], data, 6)["action_error"], 0)

    def test_continuous_prediction_not_clipped(self):
        data = {"target": np.array([[0., 6.]]), "prefix": np.zeros((1, 2)),
                "full_counts": np.array([[0., 6.]]), "actions": np.array([1])}
        result = metrics(np.array([[-2., 8.]]), data, 6)
        self.assertEqual(result["mae"], 2)
        self.assertEqual(result["outside_count_range_fraction"], 1)

    def test_original_analysis_reproduced(self):
        episodes = regression_fixture()
        old_episodes = []
        for e in episodes:
            counts = np.zeros((len(e["target"]), 128))
            counts[:, -2:] = e["target"]
            old_episodes.append({"features": e["features"][:, :34], "counts": counts})
        cfg = {"record_fit_episodes": 6, "record_audit_episodes": 4, "ridge_alphas": [0.01, 1.0]}
        old, _ = compare_episodes(old_episodes, cfg)
        new, _, _, _ = compare(episodes, list(range(10)), 1, cfg["ridge_alphas"])
        self.assertTrue(legacy_check(new, old)["passed"])


class RecoveryTests(unittest.TestCase):
    def temporary(self):
        parent = STUDY / "results/_test_state_metrics"
        parent.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(dir=parent)

    def test_complete_case_reused_without_extraction(self):
        case = {"id": "fixture", "network_seed": 1, "phase": 1}
        with self.temporary() as temp:
            root = Path(temp)
            folder = new_unit(root / "units" / case["id"])
            write_json(folder / "case.json", case)
            seal(folder)
            expected = sha256(folder / "completion.json")
            with patch("snn_mechanism_study.experiments.e1_state_metrics.run.load_episodes", side_effect=AssertionError("must not extract")):
                actual, reused = execute_case(root, {}, case)
            self.assertEqual(actual, folder)
            self.assertTrue(reused)
            self.assertEqual(sha256(folder / "completion.json"), expected)

    def test_complete_case_identity_mismatch_rejected(self):
        case = {"id": "fixture", "network_seed": 1, "phase": 1}
        with self.temporary() as temp:
            root = Path(temp)
            folder = new_unit(root / "units" / case["id"])
            write_json(folder / "case.json", {**case, "phase": 5})
            seal(folder)
            with self.assertRaisesRegex(ValueError, "identity"):
                execute_case(root, {}, case)

    def test_prior_quality_failure_blocks_silent_retry(self):
        case = {"id": "fixture", "network_seed": 1, "phase": 1}
        with self.temporary() as temp:
            root = Path(temp)
            folder = new_unit(root / "units" / case["id"])
            write_json(folder / "failure.json", {"error": "fixture"})
            with self.assertRaisesRegex(ValueError, "prior failed"):
                execute_case(root, {}, case)

    def test_pause_acknowledged_once(self):
        with self.temporary() as temp:
            root = Path(temp)
            (root / "control_requests").mkdir()
            write_json(root / "plan.json", {"development": True})
            request_pause(root, 1)
            state = {"completed_cases": 0, "acknowledged_requests": []}
            check_pause(root, state)
            state["completed_cases"] = 1
            with self.assertRaises(Paused):
                check_pause(root, state)
            check_pause(root, state)
            self.assertEqual(len(state["acknowledged_requests"]), 1)


if __name__ == "__main__":
    unittest.main()
