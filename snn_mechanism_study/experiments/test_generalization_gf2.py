"""Pure GF2 scoring, resampling, budget and ordering checks; no reset/step/forward."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .generalization_gf2_scores import (NETWORKS, DISTRIBUTIONS, outcome, tensor, score_summary,
    profiles, correlation, bounded_interval, sampled_bases, evaluation)
from .generalization_gf2_budget import BranchBudget


def rows():
    return [dict(block="A", network_seed=s, base_index=b, distribution=d,
                 steps=500, failed=False, completed=True)
            for s in NETWORKS for b in range(64) for d in DISTRIBUTIONS]


class CompletionTests(unittest.TestCase):
    def test_physical_failure_at_cap_is_failure(self):
        self.assertEqual(outcome(500, True), 0)

    def test_horizon_without_failure_is_success(self):
        self.assertEqual(outcome(500, False), 1)

    def test_early_failure(self):
        self.assertEqual(outcome(17, True), 0)

    def test_early_nonfailure_rejected(self):
        with self.assertRaises(ValueError):
            outcome(499, False)

    def test_invalid_types_or_horizon(self):
        for n, failed in ((0, True), (501, False), (500., False), (500, 0)):
            with self.assertRaises(ValueError):
                outcome(n, failed)

    def test_complete_score_tensor(self):
        y, lengths = tensor(rows(), "A")
        self.assertEqual(y.shape, (8, 64, 5))
        self.assertEqual(int(y.sum()), 2560)
        self.assertTrue((lengths == 500).all())

    def test_one_cap_failure_changes_only_one_cell(self):
        r = rows()
        r[4].update(failed=True, completed=False)
        y, _ = tensor(r, "A")
        self.assertEqual(int(y.sum()), 2559)
        self.assertEqual(y[0, 0, 4], 0)

    def test_missing_sample_rejected(self):
        with self.assertRaises(ValueError):
            tensor(rows()[:-1], "A")

    def test_duplicate_sample_rejected(self):
        r = rows()
        with self.assertRaises(ValueError):
            tensor(r+[r[0]], "A")

    def test_wrong_block_rejected(self):
        r = rows()
        r[0]["block"] = "B"
        with self.assertRaises(ValueError):
            tensor(r, "A")

    def test_bad_completion_flag_rejected(self):
        r = rows()
        r[0]["completed"] = False
        with self.assertRaises(ValueError):
            tensor(r, "A")

    def test_invalid_base_index_rejected(self):
        r = rows()
        r[0]["base_index"] = 64
        with self.assertRaises(ValueError):
            tensor(r, "A")


class ScoreAndRankTests(unittest.TestCase):
    def test_combined_excludes_original_distribution(self):
        p = np.ones((8, 5))
        p[:, 0] = 0
        r = profiles(p)
        self.assertTrue(all(x["shifted_combined"] == 1 for x in r))

    def test_worst_shift_excludes_original_distribution(self):
        p = np.ones((8, 5))
        p[:, 0] = 0
        self.assertTrue(all(x["worst_shift"] == 1 for x in profiles(p)))

    def test_average_ranks_preserve_ties(self):
        r = profiles(np.ones((8, 5)))
        self.assertTrue(all(x["DC_average_rank"] == 4.5 for x in r))

    def test_rank_monotonic_and_reverse(self):
        a = np.arange(8)
        self.assertAlmostEqual(correlation(a, a), 1)
        self.assertAlmostEqual(correlation(a, -a), -1)

    def test_constant_rank_is_undefined_not_perfect(self):
        self.assertIsNone(correlation(np.ones(8), np.arange(8)))
        self.assertIsNone(correlation(np.arange(8), np.ones(8)))

    def test_correlations_reject_nonfinite_or_wrong_panel(self):
        for a in (np.ones(7), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                correlation(a, np.ones(8))

    def test_scores_reject_invalid_probability(self):
        with self.assertRaises(ValueError):
            profiles(np.ones((8, 5))*1.1)

    def test_tensor_must_be_binary(self):
        with self.assertRaises(ValueError):
            score_summary(np.full((8, 64, 5), .5))

    def test_duration_does_not_replace_success(self):
        y = np.zeros((8, 64, 5), np.int8)
        r = score_summary(y, np.full_like(y, 500, dtype=np.int16))
        self.assertEqual(r["probabilities"][0][0], 0.)
        self.assertEqual(r["mean_normalized_duration"][0][0], 1.)

    def test_all_success_interval_not_zero_width(self):
        r = bounded_interval(np.ones(8))
        self.assertTrue(all(x < 1 for x in r["lower"]))
        self.assertEqual(r["upper"], [1.]*8)

    def test_combined_effective_sample_size_is_sixty_four(self):
        r = bounded_interval(np.ones(8), n=64)
        self.assertEqual(r["sample_count"], 64)
        self.assertAlmostEqual(r["radius"], float(np.sqrt(np.log(40)/128)))

    def test_stratified_draw_has_eight_samples_each_sign(self):
        indices = sampled_bases(np.random.default_rng(1))
        np.testing.assert_array_equal(np.bincount(indices % 8), np.full(8, 8))
        self.assertTrue(((indices >= 0) & (indices < 64)).all())

    def test_score_summary_counts(self):
        y = np.ones((8, 64, 5), np.int8)
        y[0, 0, 4] = 0
        r = score_summary(y)
        self.assertEqual(r["completion_counts"][0][4], 63)
        self.assertEqual(r["probabilities"][0][4], 63/64)


class IndependentBlockTests(unittest.TestCase):
    def test_byte_audit_preserves_dtype_shape_and_signed_zero(self):
        from .generalization_gf2_review import byte_equal
        a = {"x": np.array([0.], np.float64)}
        self.assertTrue(byte_equal(a, {"x": a["x"].copy()}))
        self.assertFalse(byte_equal(a, {"x": np.array([-0.], np.float64)}))
        self.assertFalse(byte_equal(a, {"x": np.array([0.], np.float32)}))

    def test_same_sample_zero_error_does_not_imply_B_score_exact(self):
        a = np.ones((8, 64, 5), np.int8)
        b = np.zeros_like(a)
        r = evaluation(a, b, np.zeros((8, 5)), replicates=4)
        self.assertEqual(r["metrics"]["A_formula"]["DC_mae"], 1.)
        self.assertEqual(r["metrics"]["old_same_distribution"]["DC_mae"], 0.)
        self.assertEqual(r["paired_baseline_comparisons"]["old_same_distribution"]["DC_mae_difference"], 1.)

    def test_constant_profiles_have_no_spearman_interval(self):
        a = np.ones((8, 64, 5), np.int8)
        r = evaluation(a, a, np.ones((8, 5)), replicates=4)
        self.assertIsNone(r["metrics"]["A_formula"]["DC_spearman"])
        self.assertIsNone(r["metrics"]["A_formula"]["bootstrap"]["DC_spearman"]["interval_95"])

    def test_seed_reproducible_and_preserves_fixed_panel(self):
        a = np.zeros((8, 64, 5), np.int8)
        b = a.copy()
        for i in range(8):
            a[i, :i+1] = 1
            b[i, :i+2] = 1
        r = evaluation(a, b, np.ones((8, 5))*.5, replicates=5, seed=9)
        self.assertEqual(r, evaluation(a, b, np.ones((8, 5))*.5, replicates=5, seed=9))
        self.assertFalse(r["sampling_uncertainty"]["resampled_network_identities"])
        self.assertTrue(r["sampling_uncertainty"]["independently_resampled_blocks"])
        self.assertEqual(len(r["pairwise_DC_order"]), 28)

    def test_inputs_not_mutated(self):
        a = np.ones((8, 64, 5), np.int8)
        b = np.zeros_like(a)
        old = np.full((8, 5), .5)
        before = [x.copy() for x in (a, b, old)]
        evaluation(a, b, old, replicates=3)
        for x, y in zip(before, (a, b, old)):
            np.testing.assert_array_equal(x, y)


class BudgetAndGateTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(__file__).resolve().parents[1]/"_test_scratch/generalization_gf2"
        self.parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.parent)
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve())
        self.temp.cleanup()

    def test_approved_caps(self):
        self.assertEqual(BranchBudget(self.root, "forecasts").counts()["cap"], 2656)
        self.assertEqual(BranchBudget(self.root, "truth").counts()["cap"], 5216)

    def test_no_extra_engineering_rollouts(self):
        for phase in ("forecasts", "truth"):
            with self.assertRaises(ValueError):
                BranchBudget(self.root, phase).reserve("x", {}, "engineering")

    def test_lost_attempt_charged(self):
        b = BranchBudget(self.root, "truth")
        b.reserve("x", {"sample": 1}, "primary")
        b.reserve("x", {"sample": 1}, "primary")
        self.assertEqual(b.counts()["retry"], 1)

    def test_input_identity_cannot_change(self):
        b = BranchBudget(self.root, "truth")
        b.reserve("x", {"sample": 1}, "primary")
        with self.assertRaises(ValueError):
            b.reserve("x", {"sample": 2}, "primary")

    def test_B_draw_blocked_before_A_score_seal(self):
        from .generalization_gf2_run import draw_block
        with patch("snn_mechanism_study.experiments.generalization_gf2_run.verify", return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_gf2_run.gate", side_effect=ValueError("not sealed")), \
             patch("snn_mechanism_study.experiments.generalization_gf2_run.gym.make") as fn:
            with self.assertRaises(ValueError):
                draw_block(self.root, "B")
            fn.assert_not_called()

    def test_truth_blocked_before_all_A_predictions(self):
        from .generalization_gf2_run import run_phase
        def gate(root, name):
            if name == "initial_gate_A":
                return {}
            raise ValueError("not sealed")
        with patch("snn_mechanism_study.experiments.generalization_gf2_run.verify", return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_gf2_run.gate", side_effect=gate), \
             patch("snn_mechanism_study.experiments.generalization_gf2_run.natural_run") as fn:
            with self.assertRaises(ValueError):
                run_phase(self.root, "truth")
            fn.assert_not_called()

    def test_interrupted_draw_never_silently_resets(self):
        from .generalization_gf2_run import draw_block, SEEDS
        from .e3c_formula_audit_v2.run import save_unit
        save_unit(self.root/"draw_reservations/A/b00", {"record.json": {"draws": 1}})
        with patch("snn_mechanism_study.experiments.generalization_gf2_run.verify", return_value={"sampling_seeds": SEEDS}), \
             patch("snn_mechanism_study.experiments.generalization_gf2_run.gate", return_value={"raw_state_hashes": [], "transformed_state_hashes": []}), \
             patch("snn_mechanism_study.experiments.generalization_gf2_run.gym.make") as fn:
            with self.assertRaises(ValueError):
                draw_block(self.root, "A")
            fn.assert_not_called()

    def test_A_seal_cannot_follow_truth(self):
        from .generalization_gf2_run import seal_prediction
        p = {"branches": {"A": []}, "forecast_repeats": []}
        with patch("snn_mechanism_study.experiments.generalization_gf2_run.count", return_value=1):
            with self.assertRaises(ValueError):
                seal_prediction(self.root, p)

    def test_unregistered_block_rejected_without_reset(self):
        from .generalization_gf2_run import draw_block
        with patch("snn_mechanism_study.experiments.generalization_gf2_run.gym.make") as fn:
            with self.assertRaises(ValueError):
                draw_block(self.root, "C")
            fn.assert_not_called()

    def test_freeze_cannot_follow_actual_draw_record(self):
        from .generalization_gf2_run import freeze_rules
        from .e3c_formula_audit_v2.run import save_unit
        save_unit(self.root/"initial_states/A/b00", {"record.json": {"fixture_metadata_only": True}})
        with self.assertRaises(ValueError):
            freeze_rules(self.root)

    def test_reserved_seeds_disjoint(self):
        from .generalization_gf2_run import SEEDS
        self.assertEqual(len(SEEDS["A"]), 64)
        self.assertEqual(len(SEEDS["B"]), 64)
        self.assertFalse(set(SEEDS["A"]) & set(SEEDS["B"]))


class FinerEvaluationTests(unittest.TestCase):
    def test_full_base_identity_preserves_old_sign_rule(self):
        from .generalization_gf2_run import initial_snapshot
        from .generalization_g4_core import initial_snapshot as old
        base = dict(state=[.01, -.02, .03, -.04], observation=[.01, -.02, .03, -.04],
                    untouched={"rng": [1, 2, 3]})
        before = deepcopy(base)
        for i in range(64):
            for d in DISTRIBUTIONS:
                self.assertEqual(initial_snapshot(base, i, d), old(base, i % 16, d))
        self.assertEqual(base, before)

    def test_invalid_extended_base_fails(self):
        from .generalization_gf2_run import initial_snapshot
        for i in (-1, 64, 1.):
            with self.assertRaises(ValueError):
                initial_snapshot({}, i, "DC")

    def test_three_single_success_does_not_require_D0_success(self):
        from .generalization_gf2_scores import combination_events
        y = np.ones((8, 64, 5), np.int8)
        y[0, 0, 0] = y[0, 0, 4] = 0
        events = combination_events(y)
        self.assertFalse(events[0, 0, 0])
        self.assertTrue(events[0, 0, 2])

    def test_combination_categories_overlap(self):
        from .generalization_gf2_scores import combination_events
        y = np.ones((8, 64, 5), np.int8)
        y[0, 0, 4] = 0
        events = combination_events(y)
        self.assertEqual(events[0, 0].tolist(), [True, False, True])

    def test_sign_denominator_and_prefixes(self):
        from .generalization_gf2_scores import detailed_profiles
        y = np.ones((8, 64, 5), np.int8)
        y[:, 1::8, 4] = 0
        r = detailed_profiles(y, np.full(y.shape, 500))
        self.assertEqual(r["sign_count_each"], 8)
        self.assertEqual(r["sign_completion_counts"][0][1][4], 0)
        self.assertEqual(r["sign_completion_counts"][0][0][4], 8)
        self.assertEqual(r["nested_prefixes"]["16"]["probabilities"][0][4], 7/8)
        self.assertEqual(r["count_each"], 64)

    def test_failure_at_horizon_and_previous_horizon(self):
        from .generalization_gf2_scores import detailed_profiles
        y = np.ones((8, 64, 5), np.int8)
        lengths = np.full(y.shape, 500)
        y[0, 0, 4], lengths[0, 0, 4] = 0, 100
        y[0, 1, 4] = 0
        r = detailed_profiles(y, lengths)
        self.assertEqual(r["horizons"]["100"]["counts"][0][4], 63)
        self.assertEqual(r["horizons"]["250"]["counts"][0][4], 63)
        self.assertEqual(r["horizons"]["500"]["counts"][0][4], 62)

    def test_durations_reject_early_success(self):
        y = np.ones((8, 64, 5), np.int8)
        for n in (499, 501, 0):
            with self.assertRaises(ValueError):
                score_summary(y, np.full(y.shape, n))

    def test_terminal_failure_categories(self):
        from .generalization_gf2_scores import failure_kind
        self.assertEqual(failure_kind([2.5, 0, 0, 0], True), "cart")
        self.assertEqual(failure_kind([0, 0, .3, 0], True), "pole")
        self.assertEqual(failure_kind([2.5, 0, .3, 0], True), "both")
        self.assertEqual(failure_kind([0, 0, 0, 0], False), "horizon")
        with self.assertRaises(ValueError):
            failure_kind([2.5, 0, 0, 0], False)

    def test_old_small_sample_baseline_is_fixed(self):
        a = np.ones((8, 64, 5), np.int8)
        b = np.zeros_like(a)
        prior = np.full((8, 5), .25)
        r = evaluation(a, b, np.full((8, 5), .5), prior=prior, replicates=3)
        self.assertEqual(r["metrics"]["GF1_A"]["DC_mae"], .25)
        self.assertEqual(r["paired_baseline_comparisons"]["GF1_A"]["DC_mae_difference"], .75)

    def test_simultaneous_family_counts_both_blocks(self):
        a = np.ones((8, 64, 5), np.int8)
        r = evaluation(a, a, np.ones((8, 5)), replicates=3)
        u = r["sampling_uncertainty"]
        self.assertEqual(u["simultaneous_DC_pair_family_size"], 56)
        self.assertAlmostEqual(u["simultaneous_DC_pair_radius"], np.sqrt(2*np.log(2240)/64))
        self.assertEqual(np.shape(u["A_sign_rate_bootstrap_95"]), (8, 8, 5, 2))
        self.assertEqual(np.shape(u["B_combination_bootstrap_95"]), (8, 3, 2))

    def test_unchanged_panel_pairing(self):
        a = np.zeros((8, 64, 5), np.int8)
        a[:, :32] = 1
        r = evaluation(a, a, np.full((8, 5), .5), replicates=5)
        for pair in r["pairwise_DC_order"]:
            self.assertEqual(pair["A_difference_95"], [0., 0.])
        self.assertGreater(r["sampling_uncertainty"]["simultaneous_DC_pair_radius"], 0)

    def test_opposite_precise_orders_not_called_replicated(self):
        a = np.zeros((8, 64, 5), np.int8)
        b = a.copy()
        a[0] = 1
        b[1] = 1
        r = evaluation(a, b, np.zeros((8, 5)), replicates=3)
        pair = r["pairwise_DC_order"][0]
        self.assertEqual(pair["A_difference_95"], [1., 1.])
        self.assertEqual(pair["B_difference_95"], [-1., -1.])
        self.assertFalse(pair["cross_block_direction_consistent"])
        self.assertTrue(pair["not_resolved_by_bootstrap"])


if __name__ == "__main__":
    unittest.main()

