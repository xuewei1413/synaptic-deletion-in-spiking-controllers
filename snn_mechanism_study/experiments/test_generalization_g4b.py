"""G4-B pure selection, schedule, accounting and gate checks; no model calls."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .generalization_g4b_selection import choose, groups
from .generalization_g4b_core import applied_action, baseline, rollout
from .generalization_g4b_budget import BranchBudget
from .generalization_g3_core import schedule, edits


def fixture(n=230, wi=100):
    w = np.zeros((128, 128))
    w[9, 8] = w[10, 8] = w[127, 9] = w[127, 10] = .6
    types = np.ones(128, np.int8)
    pre = np.zeros((n, 20, 128))
    pre[wi, [1, 2, 4, 5], 8] = .6
    pre[wi, 2, 9] = .6
    pre[wi, [3, 6], 127] = .6
    pre[wi, 6, 126] = .6
    s = pre >= .4
    counts = s.sum(axis=1).astype(np.uint8)
    a = dict(threshold_pre=pre, spikes_packed=np.packbits(s, axis=-1, bitorder="little"),
        counts=counts, actions=np.argmax(counts[:, -2:], axis=1).astype(np.uint8),
        environment_states=np.zeros((n, 4)))
    return w, types, a


def spec():
    return dict(absolute_window=100, anchor_window=0, tick=2, output=127,
                target=9, source=8, matched_target=10, late_tick=5)


class SelectionTests(unittest.TestCase):
    def test_late_static_action_candidate(self):
        w, types, a = fixture()
        r = choose(w, types, a, a, 100, 104)
        self.assertTrue(r["eligible"])
        s = r["spec"]
        self.assertEqual([s[k] for k in ("absolute_window", "anchor_window", "tick", "source", "target", "output")],
                         [100, 0, 2, 8, 9, 127])
        self.assertEqual(s["single_event_count_action"], 0)
        self.assertTrue(r["static_single_event_only"])
        self.assertEqual(r["full_window_searches"], 0)

    def test_matching_and_late_control(self):
        w, types, a = fixture()
        s = choose(w, types, a, a, 100, 104)["spec"]
        self.assertEqual(s["matched_target"], 10)
        self.assertEqual(s["late_tick"], 5)

    def test_no_match_does_not_change_target(self):
        w, types, a = fixture()
        w[10, 8] = 0.
        s = choose(w, types, a, a, 100, 104)["spec"]
        self.assertEqual(s["target"], 9)
        self.assertIsNone(s["matched_target"])

    def test_count_change_without_action_change_rejected(self):
        w, types, a = fixture()
        a["counts"][100, 127] = 4
        self.assertFalse(choose(w, types, a, a, 100, 104)["eligible"])

    def test_target_numeric_boundary_rejected(self):
        w, types, a = fixture()
        a["threshold_pre"][100, 2, 9] = 1.
        self.assertFalse(choose(w, types, a, a, 100, 104)["eligible"])

    def test_output_numeric_boundary_rejected(self):
        w, types, a = fixture()
        a["threshold_pre"][100, 3, 127] = 1.
        self.assertFalse(choose(w, types, a, a, 100, 104)["eligible"])

    def test_position_margin_gate(self):
        w, types, a = fixture()
        a["environment_states"][100, 0] = 2.35
        self.assertFalse(choose(w, types, a, a, 100, 104)["eligible"])

    def test_angle_margin_gate_on_either_side(self):
        w, types, a = fixture()
        b = deepcopy(a)
        b["environment_states"][100, 2] = 12*np.pi/180*.96
        self.assertFalse(choose(w, types, a, b, 100, 104)["eligible"])

    def test_thirty_two_step_reserve(self):
        w, types, a = fixture(131)
        self.assertFalse(choose(w, types, a, a, 100, 104)["eligible"])

    def test_no_early_fallback(self):
        w, types, a = fixture()
        r = choose(w, types, a, a, 180, 140)
        self.assertEqual(r["reason"], "no_late_live_window")

    def test_both_sides_must_have_active_source(self):
        w, types, a = fixture()
        b = deepcopy(a)
        b["spikes_packed"][100] = 0
        self.assertFalse(choose(w, types, a, b, 100, 104)["eligible"])

    def test_selection_does_not_mutate_saved_records(self):
        w, types, a = fixture()
        before = {k: v.copy() for k, v in a.items()}
        choose(w, types, a, a, 100, 104)
        for k in before:
            np.testing.assert_array_equal(before[k], a[k])

    def test_invalid_graph(self):
        w, types, a = fixture()
        with self.assertRaises(ValueError):
            choose(w[:127], types, a, a, 100, 104)

    def test_groups_include_early_failure_without_replacing(self):
        rows = [dict(network_seed=s, base_index=b, distribution=d, completed=True, steps=500)
                for s in range(261300100, 261300108) for b in range(16) for d in ("D0", "DC")]
        for r in rows:
            if r["network_seed"] == 261300100 and r["distribution"] == "DC" and r["base_index"] in (4, 12):
                r.update(completed=False, steps=17 if r["base_index"] == 4 else 461)
        g = groups(rows)
        self.assertEqual(len(g), 10)
        self.assertEqual(g[0]["base_index"], 0)
        self.assertEqual(g[0]["search_window"], [365, 429])
        self.assertEqual(g[1]["search_window"], [80, -15])
        self.assertEqual(g[3]["search_window"], [160, 224])


class ScheduleAndActionTests(unittest.TestCase):
    def test_baseline_keeps_original_elapsed_clock(self):
        from .generalization_g3_core import BASE_FIELDS
        from .generalization_g3_review import ENV
        source = {k: np.arange(230) for k in BASE_FIELDS+ENV}
        r = baseline(source, 100, "closed_loop")
        self.assertEqual(r["elapsed_steps"].tolist(), list(range(100, 230)))
        np.testing.assert_array_equal(r["executed_actions"], r["actions"])
        self.assertFalse(r["action_override"].any())

    def test_fixed_baseline_exactly_twenty_and_no_environment(self):
        from .generalization_g3_core import BASE_FIELDS
        source = {k: np.arange(230) for k in BASE_FIELDS}
        r = baseline(source, 100, "fixed_input")
        self.assertEqual(len(r["actions"]), 20)
        self.assertNotIn("environment_states", r)
        r["start_v"][0] = 999
        self.assertEqual(source["start_v"][100], 100)

    def test_three_ticks_and_partial_restore(self):
        w, _, _ = fixture()
        self.assertEqual(len(edits(w, spec(), "P")), 3)
        self.assertEqual(len(edits(w, spec(), "R")), 2)
        self.assertEqual(schedule(w, spec(), "R")[2, 9, 8], .6)
        self.assertEqual(schedule(w, spec(), "P")[2, 9, 8], 0.)

    def test_downstream_block_is_one_tick(self):
        w, _, _ = fixture()
        m = schedule(w, spec(), "RB")
        self.assertEqual(m[3, 127, 9], 0.)
        self.assertEqual(m[4, 127, 9], .6)

    def test_schedule_never_mutates_original_graph(self):
        w, _, _ = fixture()
        before = w.copy()
        schedule(w, spec(), "B")
        np.testing.assert_array_equal(w, before)

    def test_action_override_is_frozen_not_opposite_prediction(self):
        self.assertEqual(applied_action("A", 0, 0, 1), 1)
        self.assertEqual(applied_action("A", 0, 1, 1), 1)

    def test_action_override_stops_after_one_window(self):
        self.assertEqual(applied_action("A", 1, 0, 1), 0)
        self.assertEqual(applied_action("A", 2, 1, 0), 1)

    def test_path_never_forces_actions(self):
        self.assertEqual(applied_action("P", 0, 1, None), 1)
        with self.assertRaises(ValueError):
            applied_action("P", 0, 1, 0)

    def test_A_requires_absolute_binary_target(self):
        for value in (None, -1, 2):
            with self.assertRaises(ValueError):
                applied_action("A", 0, 1, value)

    def test_warm_adapter_rejects_zero_history_clock_before_kernel(self):
        w, _, _ = fixture()
        snapshot = dict(wrappers=[dict(fields=dict(_elapsed_steps=0, _max_episode_steps=500))])
        with patch("snn_mechanism_study.experiments.generalization_g4b_core._native") as fn:
            with self.assertRaises(ValueError):
                rollout(w, snapshot, np.zeros(128), None, spec(), "P", "closed_loop", False, None)
            fn.assert_not_called()

    def test_A_fixed_input_rejected_before_kernel(self):
        w, _, _ = fixture()
        with patch("snn_mechanism_study.experiments.generalization_g4b_core._native") as fn:
            with self.assertRaises(ValueError):
                rollout(w, {}, np.zeros(128), None, spec(), "A", "fixed_input", False, None, 1)
            fn.assert_not_called()

    def test_neural_and_applied_prediction_scores_separate(self):
        from .generalization_g4b_review import prediction_score
        _, _, a = fixture(131)
        a["executed_actions"] = a["actions"].copy()
        a["action_override"] = np.zeros(len(a["actions"]), bool)
        b = deepcopy(a)
        b["executed_actions"][0] = 1
        s = prediction_score(a, b, "fixed_input")
        self.assertTrue(s["whole_action_trajectory_exact"])
        self.assertFalse(s["whole_executed_actions_exact"])


class BudgetAndGateTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(__file__).resolve().parents[1]/"_test_scratch/generalization_g4b"
        self.parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.parent)
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve())
        self.temp.cleanup()

    def test_exact_attempt_caps(self):
        self.assertEqual(BranchBudget(self.root, "forecasts").counts()["cap"], 538)
        self.assertEqual(BranchBudget(self.root, "truth").counts()["cap"], 554)

    def test_formal_limit_not_old_g3_ceiling(self):
        b = BranchBudget(self.root, "truth")
        b.records = [(None, dict(key=str(i), phase="truth", category="primary", charge=1)) for i in range(514)]
        with self.assertRaises(ValueError):
            b.reserve("new", {}, "primary")

    def test_lost_attempt_is_charged_retry(self):
        b = BranchBudget(self.root, "forecasts")
        b.reserve("a", {"state": 1}, "primary")
        b.reserve("a", {"state": 1}, "primary")
        self.assertEqual(b.counts()["reserved"], 2)
        self.assertEqual(b.counts()["retry"], 1)

    def test_reserved_identity_cannot_change(self):
        b = BranchBudget(self.root, "truth")
        b.reserve("a", {"state": 1}, "primary")
        with self.assertRaises(ValueError):
            b.reserve("a", {"state": 2}, "primary")

    def test_forecast_has_no_engineering_allowance(self):
        with self.assertRaises(ValueError):
            BranchBudget(self.root, "forecasts").reserve("a", {}, "engineering")

    def test_invalid_phase(self):
        with self.assertRaises(ValueError):
            BranchBudget(self.root, "train")

    def test_truth_blocked_until_all_predictions_sealed(self):
        from .generalization_g4b_run import run_phase
        with patch("snn_mechanism_study.experiments.generalization_g4b_run.verify", return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_g4b_run.gate", side_effect=ValueError("not sealed")), \
             patch("snn_mechanism_study.experiments.generalization_g4b_run.payload") as fn:
            with self.assertRaises(ValueError):
                run_phase(self.root, "truth")
            fn.assert_not_called()

    def test_source_gate_cannot_pass_without_engineering(self):
        from .generalization_g4b_run import validate_sources
        with self.assertRaises((TypeError, AttributeError, FileNotFoundError)):
            validate_sources(self.root, {"engineering": [dict(id="missing")]})
        self.assertFalse((self.root/"source_validation_gate").exists())

    def test_frozen_verify_requires_gate(self):
        from .generalization_g4b_run import verify
        with self.assertRaises(ValueError):
            verify(self.root)

    def test_registered_inventory_size(self):
        from .generalization_g4b_run import EXPECTED
        self.assertEqual(len(EXPECTED), 21)
        self.assertNotIn((100, 4), EXPECTED)


if __name__ == "__main__":
    unittest.main()
