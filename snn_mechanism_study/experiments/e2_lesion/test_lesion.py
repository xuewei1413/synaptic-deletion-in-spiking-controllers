"""Synthetic fixtures and contract checks; no registered pilot is executed here."""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import (
    np, STUDY, new_unit, seal, write_json, read_json, sha256, complete_unit,
)
from snn_mechanism_study.experiments.e2_m1.test_e2_sham import branch_fixture
from snn_mechanism_study.experiments.e2_m1.dynamics import simulate
from .edits import hh_edges, sample_edges, apply
from .reference import check, circuits, scalar_window, ConstantDrive
from .metrics import validate, measure, first_true
from .storage import cases_for, execute_case
from .run import storage_required, ensure_space, status, run, Paused
from .reporting import aggregate


@lru_cache(maxsize=1)
def pairs():
    sc, encoder, w, snapshot, initial = branch_fixture()
    a = (w != 0).astype(np.uint8)
    selected = sample_edges(a, 15, 261027801)
    _, edited, _ = apply(a, w, sc.neuron_types, selected)
    anchor = {"completed_environment_steps": 20}
    result = {}
    for mode in ("fixed_input", "closed_loop"):
        replay = np.zeros((6, 4)) if mode == "fixed_input" else None
        base, base_ending = simulate(w, encoder, sc, snapshot, initial, mode, replay)
        data, ending = simulate(edited, encoder, sc, snapshot, initial, mode, replay)
        result[mode] = (data, ending, base, base_ending, initial, anchor)
    return result


class EditTests(unittest.TestCase):
    def circuit(self):
        return list(circuits())[0][1:]

    def test_independent_scalar_reference(self):
        result = check()
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["circuits"]), 3)

    def test_target_source_direction(self):
        a, w, types, selected = self.circuit()
        after, _, _ = apply(a, w, types, selected)
        self.assertEqual(after[9, 8], 0)
        self.assertEqual(after[8, 0], 1)

    def test_absent_reverse_edge_rejected(self):
        a, w, types, _ = self.circuit()
        with self.assertRaisesRegex(ValueError, "absent"):
            apply(a, w, types, np.array([[8, 9]]))

    def test_interface_deletion_rejected(self):
        a, w, types, _ = self.circuit()
        with self.assertRaisesRegex(ValueError, "outside HH"):
            apply(a, w, types, np.array([[8, 0]]))

    def test_duplicate_deletion_rejected(self):
        a, w, types, selected = self.circuit()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            apply(a, w, types, np.repeat(selected, 2, axis=0))

    def test_noninteger_pairs_rejected(self):
        a, w, types, selected = self.circuit()
        with self.assertRaisesRegex(ValueError, "integer"):
            apply(a, w, types, selected.astype(float))

    def test_illegal_topology_rejected(self):
        a, _, _, _ = self.circuit()
        a[8, 8] = 1
        with self.assertRaisesRegex(ValueError, "Illegal"):
            hh_edges(a)

    def test_wrong_weight_sign_rejected(self):
        a, w, types, selected = self.circuit()
        w[9, 8] *= -1
        with self.assertRaisesRegex(ValueError, "signed adjacency"):
            apply(a, w, types, selected)

    def test_zero_deletion_preserves_every_entry(self):
        a, w, types, _ = self.circuit()
        after, weights, quality = apply(a, w, types, np.empty((0, 2), dtype=np.int64))
        np.testing.assert_array_equal(a, after)
        np.testing.assert_array_equal(w, weights)
        self.assertEqual(quality["deletion_count"], 0)

    def test_inhibitory_deletion_is_removal_not_sign_flip(self):
        _, a, w, types, selected = list(circuits())[1]
        _, weights, quality = apply(a, w, types, selected)
        self.assertEqual(w[10, 9], -0.6)
        self.assertEqual(weights[10, 9], 0)
        self.assertEqual(quality["inhibitory_sources_removed"], 1)

    def test_row_major_sampling_matches_registered_rng(self):
        sc, _, w, _, _ = branch_fixture()
        a = (w != 0).astype(np.uint8)
        edges = hh_edges(a)
        expected = edges[np.sort(np.random.RandomState(41).choice(len(edges), 17, replace=False))]
        actual = sample_edges(a, 17, 41)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(set(map(tuple, actual.tolist()))), 17)

    def test_sampling_does_not_consume_global_rng(self):
        a, _, _, _ = self.circuit()
        np.random.seed(22)
        before = np.random.get_state()
        sample_edges(a, 1, 1)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_deletion_does_not_mutate_original(self):
        a, w, types, selected = self.circuit()
        copies = [x.copy() for x in (a, w, types, selected)]
        apply(a, w, types, selected)
        for actual, expected in zip((a, w, types, selected), copies):
            np.testing.assert_array_equal(actual, expected)


class MetricTests(unittest.TestCase):
    def test_fixed_input_invariants(self):
        d, e, b, _, initial, anchor = pairs()["fixed_input"]
        self.assertTrue(validate(d, e, b, initial, anchor, "fixed_input")["fixed_input_neurons_exact"])

    def test_input_corruption_rejected(self):
        d, e, b, _, initial, anchor = deepcopy(pairs()["fixed_input"])
        d["dense_v_pre"][0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            validate(d, e, b, initial, anchor, "fixed_input")

    def test_closed_environment_prefix(self):
        d, e, b, _, initial, anchor = pairs()["closed_loop"]
        self.assertTrue(validate(d, e, b, initial, anchor, "closed_loop")["environment_prefix_before_action_divergence_exact"])

    def test_environment_divergence_before_actions_rejected(self):
        d, e, b, _, initial, anchor = deepcopy(pairs()["closed_loop"])
        d["environment_states"][0, 0] += 1e-5
        with self.assertRaises(AssertionError):
            validate(d, e, b, initial, anchor, "closed_loop")

    def test_readout_not_replaced_with_continuous_prediction(self):
        d, e, b, _, initial, anchor = deepcopy(pairs()["fixed_input"])
        d["counts"][0, 126] += 0.01
        with self.assertRaisesRegex(AssertionError, "integers"):
            validate(d, e, b, initial, anchor, "fixed_input")

    def test_sham_metrics_zero_without_fake_first_event(self):
        _, _, b, be, initial, anchor = pairs()["fixed_input"]
        metrics, curves = measure(b, be, b, be, initial, anchor, "fixed_input")
        self.assertIsNone(metrics["first_action_difference_window_1based"])
        self.assertIsNone(metrics["hidden_first_voltage_pre_difference_internal_step_1based"])
        self.assertEqual(metrics["hidden_voltage_post_mean"], 0)
        self.assertEqual(len(curves["relative_internal_step_1based"]), 120)
        self.assertNotIn("d100", metrics)

    def test_damage_uses_actual_baseline(self):
        d, e, b, be, initial, anchor = deepcopy(pairs()["closed_loop"])
        e["y100"], be["y100"] = 0.25, 0.19
        metrics, _ = measure(d, e, b, be, initial, anchor, "closed_loop")
        self.assertAlmostEqual(metrics["d100"], -0.06)
        self.assertEqual(metrics["baseline_y100"], 0.19)

    def test_filtered_curves_keep_separate_time_scales(self):
        d, e, b, be, initial, anchor = pairs()["fixed_input"]
        metrics, curves = measure(d, e, b, be, initial, anchor, "fixed_input")
        self.assertIn("output_filter_tau5_rms", curves)
        self.assertIn("output_filter_tau20_rms", curves)
        self.assertEqual(metrics["input_spike_disagreement_mean"], 0)

    def test_first_event_is_one_based_and_absence_is_none(self):
        self.assertEqual(first_true([False, True]), 2)
        self.assertIsNone(first_true([False, False]))


class EntryTests(unittest.TestCase):
    def temporary(self):
        parent = STUDY / "results/_test_e2_lesion"
        parent.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(dir=parent)

    def test_full_inventory_and_sham_first_per_network(self):
        design = read_json(STUDY / "protocols/E2_M1_pilot_v1_20261023.json")
        anchors, cases = cases_for(design, False)
        self.assertEqual((len(anchors), len(cases)), (80, 3360))
        self.assertEqual(sum(c["deletion_count"] > 0 for c in cases), 3200)
        for seed in range(261022100, 261022104):
            selected = [c for c in cases if c["network_seed"] == seed]
            self.assertTrue(all(c["deletion_count"] == 0 for c in selected[:40]))
            self.assertTrue(all(c["deletion_count"] > 0 for c in selected[40:]))

    def test_engineering_conditions_fixed_before_results(self):
        design = read_json(STUDY / "protocols/E2_M1_pilot_v1_20261023.json")
        anchors, cases = cases_for(design, True)
        self.assertEqual((len(anchors), len(cases)), (2, 8))
        self.assertEqual({c["deletion_count"] for c in cases}, {0, 15})

    def test_unregistered_branch_rejected(self):
        with self.temporary() as tmp:
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                execute_case(Path(tmp), {"cases": []}, {"id": "unknown"})

    def test_complete_branch_reused_without_simulation(self):
        case = {"id": "fixture"}
        with self.temporary() as tmp:
            root = Path(tmp)
            unit = new_unit(root / "branches" / case["id"])
            write_json(unit / "case.json", case)
            seal(unit)
            before = sha256(unit / "completion.json")
            with patch("snn_mechanism_study.experiments.e2_lesion.storage.simulate", side_effect=AssertionError("must reuse")):
                found, reused = execute_case(root, {"cases": [case]}, case)
            self.assertEqual(found, unit)
            self.assertTrue(reused)
            self.assertEqual(before, sha256(unit / "completion.json"))

    def test_corrupt_completion_rejected(self):
        with self.temporary() as tmp:
            root = Path(tmp)
            unit = new_unit(root)
            write_json(unit / "case.json", {"id": "before"})
            seal(unit)
            write_json(unit / "case.json", {"id": "after"})
            with self.assertRaisesRegex(ValueError, "integrity"):
                complete_unit(root)

    def test_prior_failed_branch_not_automatically_retried(self):
        with self.temporary() as tmp:
            root, case = Path(tmp), {"id": "fixture"}
            unit = new_unit(root / "branches" / case["id"])
            write_json(unit / "failure.json", {"fixture": True})
            with self.assertRaisesRegex(ValueError, "Prior quality failure"):
                execute_case(root, {"cases": [case]}, case)

    def test_prepared_pilot_cannot_run_without_confirmation(self):
        with self.temporary() as tmp:
            root = Path(tmp)
            write_json(root / "progress.json", {"status": "prepared"})
            with patch("snn_mechanism_study.experiments.e2_lesion.run.verify_run", return_value={"engineering_acceptance_only": False}):
                with self.assertRaisesRegex(ValueError, "confirm-pilot"):
                    run(root)

    def test_disk_estimate_conservative_and_decreases(self):
        design = read_json(STUDY / "protocols/E2_M1_pilot_v1_20261023.json")
        anchors, cases = cases_for(design, False)
        plan = {"anchors": anchors, "cases": cases, "minimum_free_bytes": 5 * 1024 ** 3}
        initial = storage_required(plan, set())
        self.assertGreater(initial, 34656904800)
        self.assertLess(storage_required(plan, {c["id"] for c in cases[:840]}), initial)

    def test_insufficient_space_pauses(self):
        with patch("snn_mechanism_study.experiments.e2_lesion.run.shutil.disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaises(Paused):
                ensure_space(Path("."), {"cases": [], "minimum_free_bytes": 5}, set())

    def test_dead_process_is_not_running(self):
        with self.temporary() as tmp:
            root = Path(tmp)
            write_json(root / "progress.json", {"status": "running", "sessions": [{"process": {"pid": 0}}],
                       "completed_snapshots": 2, "planned_snapshots": 2, "completed_branches": 1,
                       "planned_branches": 8, "current": "fixture"})
            before = (root / "progress.json").read_bytes()
            with patch("snn_mechanism_study.experiments.e2_lesion.run.process_matches", return_value=False):
                result = status(root)
            self.assertEqual(result["status"], "interrupted")
            self.assertEqual(before, (root / "progress.json").read_bytes())

    def test_network_level_summary_not_branch_pseudoreplication(self):
        rows = []
        for network, value in ((1, 0.0), (2, 0.5)):
            for anchor in (20, 200):
                rows.append({"network_seed": network, "nominal_fraction": 0.01, "anchor": anchor,
                             "variant_id": "fixture", "episode_seed": 1, "d100": value,
                             "fixed_hidden_voltage_post_mean": 0.0, "fixed_output_count_abs_delta": 0.0})
        _, between = aggregate(rows)
        self.assertEqual(between[0]["mother_networks"], 2)
        self.assertEqual(between[0]["mean_of_network_mean_d100"], 0.25)


if __name__ == "__main__":
    unittest.main()
