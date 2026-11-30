"""Synthetic array tests only: no environment, controller, training or rollout."""

from copy import deepcopy
import json
import unittest

import numpy as np

from .final_mechanism_selection import select_route


def forecasts(windows=1, deleted_windows=None):
    def data(n):
        return {"actions": np.zeros(n, dtype=int),
                "dense_spikes": np.zeros((n, 20, 128), dtype=bool),
                "dense_v_pre": np.zeros((n, 20, 128)),
                "dense_v_post": np.zeros((n, 20, 128)),
                "effective_v_post": np.zeros((n, 20, 128)),
                "observations": np.zeros((n, 4)), "environment_states": np.zeros((n, 4))}
    return (data(windows), data(windows if deleted_windows is None else deleted_windows),
            np.zeros((128, 128)), np.zeros((128, 128)), np.ones(128, dtype=int))


def route(case, w=0, k=2, output=126, target=10, source=8, q=.6, deleted_pre=0.):
    a, b, w0, wd, types = case
    b["actions"][w] = 1
    w0[target, source] = q
    wd[target, source] = 0.
    w0[output, target] = wd[output, target] = .6
    a["dense_spikes"][w, k - 1, source] = True
    b["dense_spikes"][w, k - 1, source] = True
    a["dense_v_pre"][w, k, target] = deleted_pre + q
    b["dense_v_pre"][w, k, target] = deleted_pre
    a["dense_spikes"][w, k, target] = deleted_pre + q >= .4
    b["dense_spikes"][w, k, target] = deleted_pre >= .4
    a["dense_spikes"][w, k + 1, output] = deleted_pre + q >= .4
    b["dense_spikes"][w, k + 1, output] = deleted_pre >= .4
    types[source] = -1 if q < 0 else 1
    return case


def control(case, receiver=11, source=8, k=2, w=0, pre=0., distance=1):
    a, b, w0, wd, _ = case
    w0[receiver, source] = w0[10, 8]
    a["dense_spikes"][w, k - 1, source] = True
    b["dense_spikes"][w, k - 1, source] = True
    b["dense_v_pre"][w, k, receiver] = pre
    if distance == 1:
        w0[126, receiver] = wd[126, receiver] = .6
    elif distance == 2:
        w0[125, receiver] = wd[125, receiver] = .6
        w0[126, 125] = wd[126, 125] = .6
    return case


class SelectionTests(unittest.TestCase):
    def test_select_spec_and_local_predictions(self):
        result = select_route(*route(forecasts()))
        self.assertTrue(result["eligible"])
        self.assertEqual(result["reason"], "selected")
        self.assertEqual(result["spec"], {"anchor_window": 0, "tick": 2, "output": 126,
                         "output_tick": 3, "target": 10, "restore": [10, 8],
                         "matched": None, "late_tick": None})
        self.assertEqual(result["candidate_count"], 1)
        self.assertEqual(result["unselected_candidate_count"], 0)
        local = result["local_prediction"]
        self.assertEqual(local["restored_pre"], .6)
        self.assertTrue(local["restored_spike"])
        self.assertFalse(local["deleted_spike"])
        self.assertEqual(local["output_edge_weight"], .6)
        self.assertEqual(local["next_output_current_delta"], .6)
        self.assertTrue(result["selected_before_known_truth"])

    def test_no_action_difference_falls_back_to_first_output_window(self):
        case = route(forecasts(3), w=1)
        case[1]["actions"][:] = 0
        result = select_route(*case)
        self.assertEqual(result["selection_basis"], "first_output_spike_difference")
        self.assertEqual(result["spec"]["anchor_window"], 1)

    def test_action_anchor_has_priority_over_earlier_output_difference(self):
        case = route(route(forecasts(3), w=0), w=2)
        case[1]["actions"][0] = 0
        result = select_route(*case)
        self.assertEqual(result["selection_basis"], "first_action_difference")
        self.assertEqual(result["spec"]["anchor_window"], 2)

    def test_never_search_later_action_window_for_a_route(self):
        case = route(forecasts(3), w=2)
        case[1]["actions"][0] = 1
        result = select_route(*case)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["selection_window"], 0)
        self.assertEqual(result["reason"], "no_eligible_route_in_selection_window")

    def test_never_search_later_fallback_window(self):
        case = route(forecasts(3), w=2)
        case[1]["actions"][:] = 0
        case[1]["dense_spikes"][0, 0, 127] = True
        result = select_route(*case)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["selection_window"], 0)
        self.assertEqual(result["exclusions"], {"restoration_tick_out_of_range": 1})

    def test_no_difference_and_hidden_only_difference_are_ineligible(self):
        case = forecasts()
        case[1]["dense_spikes"][0, 2, 10] = True
        result = select_route(*case)
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["spec"])
        self.assertEqual(result["reason"], "no_action_or_output_difference")

    def test_empty_common_prefix(self):
        result = select_route(*forecasts(1, deleted_windows=0))
        self.assertEqual(result["reason"], "no_common_windows")

    def test_longer_branch_tail_is_not_searched(self):
        case = forecasts(3, deleted_windows=1)
        case[0]["actions"][2] = 1
        case[0]["dense_spikes"][2, 3, 126] = True
        result = select_route(*case)
        self.assertEqual(result["common_windows"], 1)
        self.assertEqual(result["reason"], "no_action_or_output_difference")

    def test_prefix_comparison_includes_anchor_and_prior_windows(self):
        for field in ("observations", "environment_states"):
            for window in (0, 1):
                with self.subTest(field=field, window=window):
                    case = route(forecasts(3), w=1)
                    case[1][field][window, 0] = 1e-15
                    result = select_route(*case)
                    self.assertFalse(result["eligible"])
                    self.assertEqual(result["reason"], "same_input_prefix_mismatch")

    def test_prefix_comparison_does_not_include_future(self):
        case = route(forecasts(3), w=1)
        case[1]["observations"][2, 0] = 9.
        case[1]["environment_states"][2, 0] = 9.
        self.assertTrue(select_route(*case)["eligible"])

    def test_absent_optional_prefix_fields_are_allowed_but_one_sided_is_not(self):
        case = route(forecasts())
        for data in case[:2]:
            del data["observations"], data["environment_states"]
        self.assertTrue(select_route(*case)["eligible"])
        case[0]["observations"] = np.zeros((1, 4))
        self.assertEqual(select_route(*case)["reason"], "same_input_prefix_mismatch")

    def test_short_optional_prefix_field_is_not_silently_accepted(self):
        case = route(forecasts(2), w=1)
        case[1]["environment_states"] = np.zeros((1, 4))
        self.assertFalse(select_route(*case)["eligible"])

    def test_parent_must_change_at_exact_previous_tick(self):
        case = route(forecasts())
        case[0]["dense_spikes"][0, 2, 10] = False
        case[0]["dense_spikes"][0, 1, 10] = True
        result = select_route(*case)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["exclusions"]["no_changed_hidden_parent"], 1)

    def test_output_edge_must_be_retained(self):
        case = route(forecasts())
        case[3][126, 10] = 0
        result = select_route(*case)
        self.assertEqual(result["exclusions"]["no_retained_output_edge"], 1)
        self.assertFalse(result["eligible"])

    def test_source_must_be_active_in_deleted_not_just_original(self):
        case = route(forecasts())
        case[1]["dense_spikes"][0, 1, 8] = False
        result = select_route(*case)
        self.assertEqual(result["exclusions"]["source_inactive"], 1)
        self.assertEqual(result["exclusion_details"][0]["source"], 8)

    def test_source_activity_at_other_ticks_is_not_enough(self):
        case = route(forecasts())
        case[1]["dense_spikes"][0, 1, 8] = False
        case[1]["dense_spikes"][0, 0, 8] = True
        self.assertFalse(select_route(*case)["eligible"])

    def test_restore_requires_actually_removed_hh_edge(self):
        for variant in ("input_source", "output_source", "absent_original", "still_present"):
            with self.subTest(variant=variant):
                case = route(forecasts())
                if variant.endswith("source"):
                    source = 0 if variant == "input_source" else 127
                    case[2][10, source], case[2][10, 8] = .6, 0
                    case[1]["dense_spikes"][0, 1, source] = True
                elif variant == "absent_original":
                    case[2][10, 8] = 0
                else:
                    case[3][10, 8] = .6
                self.assertFalse(select_route(*case)["eligible"])

    def test_ticks_one_and_eighteen_are_valid(self):
        for tick in (1, 18):
            with self.subTest(tick=tick):
                result = select_route(*route(forecasts(), k=tick))
                self.assertTrue(result["eligible"])
                self.assertEqual(result["spec"]["tick"], tick)

    def test_output_at_tick_zero_or_one_has_no_valid_restore(self):
        for output_tick in (0, 1):
            with self.subTest(output_tick=output_tick):
                case = forecasts()
                case[1]["dense_spikes"][0, output_tick, 126] = True
                result = select_route(*case)
                self.assertEqual(result["exclusions"], {"restoration_tick_out_of_range": 1})

    def test_exact_point_four_is_a_spike_without_epsilon(self):
        case = route(forecasts(), q=.4)
        result = select_route(*case)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["local_prediction"]["restored_pre"], .4)
        case[2][10, 8] = np.nextafter(.4, 0.)
        self.assertFalse(select_route(*case)["eligible"])

    def test_inhibitory_restore_can_remove_a_spike(self):
        case = route(forecasts(), q=-.6, deleted_pre=.8)
        case[4][10] = -1
        case[2][126, 10] = case[3][126, 10] = -.6
        result = select_route(*case)
        self.assertTrue(result["eligible"])
        self.assertFalse(result["local_prediction"]["restored_spike"])
        self.assertTrue(result["local_prediction"]["deleted_spike"])
        self.assertEqual(result["local_prediction"]["next_output_current_delta"], .6)
        self.assertEqual(result["target_ledger"]["term_signs"]["deletion"], 1)

    def test_inhibitory_restore_to_exact_threshold_does_not_suppress(self):
        case = route(forecasts(), q=-.4, deleted_pre=.8)
        case[0]["dense_spikes"][0, 2, 10] = False
        case[0]["dense_spikes"][0, 3, 126] = False
        self.assertFalse(select_route(*case)["eligible"])

    def test_subthreshold_single_edge_is_excluded(self):
        case = route(forecasts(), q=.1)
        case[0]["dense_spikes"][0, 2, 10] = True
        case[0]["dense_spikes"][0, 3, 126] = True
        result = select_route(*case)
        self.assertEqual(result["exclusions"]["single_edge_does_not_restore_original_spike"], 1)

    def test_lexicographic_tick_output_target_source_not_gain(self):
        case = forecasts()
        for tick, output, target, source in reversed([
                (2, 126, 10, 8), (2, 126, 10, 9), (2, 126, 11, 8),
                (2, 127, 10, 8), (3, 126, 12, 8)]):
            route(case, k=tick, output=output, target=target, source=source)
        case[2][10, 9] = 4.
        result = select_route(*case)
        self.assertEqual(result["spec"]["restore"], [10, 8])
        self.assertEqual(result["spec"]["output"], 126)
        keys = [[0, 2, 126, 10, 8]] + result["unselected_candidates"]
        self.assertEqual(keys, [[0, 2, 126, 10, 8], [0, 2, 126, 10, 9],
                                [0, 2, 126, 11, 8], [0, 2, 127, 10, 8],
                                [0, 2, 127, 10, 9], [0, 3, 126, 12, 8]])
        self.assertEqual(result["candidate_count"], 6)
        self.assertEqual(result["unselected_candidate_count"], 5)

    def test_both_outputs_are_candidates(self):
        result = select_route(*route(forecasts(), output=127))
        self.assertEqual(result["spec"]["output"], 127)

    def test_json_serializable_and_inputs_read_only(self):
        case = control(route(forecasts()))
        case[1]["dense_spikes"][0, 3, 8] = True
        before = deepcopy(case)
        for obj in case:
            for value in obj.values() if isinstance(obj, dict) else [obj]:
                value.setflags(write=False)
        first = select_route(*case)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        self.assertEqual(first, select_route(*case))
        for obj, expected in zip(case, before):
            if isinstance(obj, dict):
                for field in obj:
                    np.testing.assert_array_equal(obj[field], expected[field])
            else:
                np.testing.assert_array_equal(obj, expected)

    def test_future_outcomes_and_raw_post_are_never_read(self):
        class Unreadable:
            def __array__(self, *args, **kwargs):
                raise AssertionError("Must not read outcomes or raw post")
        case = route(forecasts())
        for obj in case[:2]:
            obj["dense_v_post"] = Unreadable()
            obj["intervention_outcomes"] = Unreadable()
            obj["rewards"] = Unreadable()
            obj["terminated"] = Unreadable()
        self.assertTrue(select_route(*case)["eligible"])

    def test_malformed_mandatory_inputs_fail_explicitly(self):
        for field, value in (("effective_v_post", None), ("dense_v_pre", np.zeros((1, 19, 128))),
                             ("actions", np.array([2])), ("dense_spikes", np.full((1, 20, 128), 2)),
                             ("dense_v_pre", np.full((1, 20, 128), np.nan))):
            with self.subTest(field=field):
                case = route(forecasts())
                if value is None:
                    del case[1][field]
                else:
                    case[1][field] = value
                with self.assertRaises(ValueError):
                    select_route(*case)


class MatchingTests(unittest.TestCase):
    def test_missing_controls_do_not_remove_or_replace_target(self):
        case = route(forecasts(), target=10)
        route(case, k=3, target=12, source=9)
        control(case, receiver=13, source=9, k=3)
        result = select_route(*case)
        self.assertEqual(result["spec"]["restore"], [10, 8])
        self.assertIsNone(result["spec"]["matched"])
        self.assertIsNone(result["spec"]["late_tick"])
        self.assertFalse(result["matching"]["available"])
        self.assertFalse(result["late_control"]["available"])

    def test_same_source_precedes_better_distance_and_margin(self):
        case = control(control(route(forecasts()), receiver=11, distance=129, pre=-3.),
                       receiver=12, source=9, distance=1, pre=0.)
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [11, 8])
        matched = result["matching"]["selected"]
        self.assertEqual(matched["distance"], 129)
        self.assertEqual(matched["distance_mismatch"], 128)
        self.assertTrue(matched["same_source"])
        self.assertTrue(all(matched["hard_matches"].values()))

    def test_distance_precedes_margin(self):
        case = control(control(route(forecasts()), receiver=11, distance=2),
                       receiver=12, distance=1, pre=-3.)
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [12, 8])
        other = next(x for x in result["matching"]["candidates"] if x["edge"] == [11, 8])
        self.assertEqual(other["distance"], 2)

    def test_signed_margin_not_absolute_distance_from_threshold(self):
        case = route(forecasts(), deleted_pre=.3)
        control(case, receiver=11, pre=.5)
        control(case, receiver=12, pre=.25)
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [12, 8])
        self.assertAlmostEqual(result["matching"]["selected"]["margin_difference"], -.05)

    def test_margin_precedes_degrees(self):
        case = control(control(route(forecasts()), receiver=11, pre=.01), receiver=12, pre=.1)
        case[2][11, 20] = case[3][11, 20] = .6
        self.assertEqual(select_route(*case)["spec"]["matched"], [11, 8])

    def test_degrees_precede_receiver_identifier(self):
        case = control(control(route(forecasts()), receiver=11), receiver=12)
        case[2][11, 20] = case[3][11, 20] = .6
        case[2][21, 11] = case[3][21, 11] = .6
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [12, 8])
        other = next(x for x in result["matching"]["candidates"] if x["edge"] == [11, 8])
        self.assertEqual(other["indegree_difference"], 1)
        self.assertEqual(other["outdegree_difference"], 1)
        self.assertEqual(other["degree_mismatch"], 2)

    def test_receiver_then_source_break_complete_ties(self):
        case = route(forecasts())
        for receiver, source in ((12, 9), (11, 14), (11, 9)):
            control(case, receiver=receiver, source=source)
        # Make the receivers' degrees equal without introducing a control edge.
        case[2][12, 20] = case[3][12, 20] = .6
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [11, 9])
        self.assertTrue(result["matching"]["selected"]["same_source_mismatch"])

    def test_hard_matches_disclose_each_rejected_constraint(self):
        case = control(control(control(route(forecasts()), receiver=11), receiver=12, source=9),
                       receiver=13, source=14)
        case[4][11] = -1
        case[4][9] = -1
        case[1]["dense_spikes"][0, 1, 14] = False
        result = select_route(*case)
        self.assertIsNone(result["spec"]["matched"])
        rejected = {tuple(x["edge"]): x for x in result["matching"]["exclusions"]}
        self.assertIn("different_receiver", rejected[(10, 8)]["reasons"])
        self.assertIn("other_deleted_hh_edge", rejected[(10, 8)]["reasons"])
        self.assertIn("same_receiver_type", rejected[(11, 8)]["reasons"])
        self.assertIn("same_source_sign", rejected[(12, 9)]["reasons"])
        self.assertIn("source_active", rejected[(13, 14)]["reasons"])

    def test_scaffold_zero_and_other_nonminusone_codes_are_excitatory(self):
        case = control(route(forecasts()), source=9)
        case[4][8], case[4][9], case[4][10], case[4][11] = 0, 2, 0, 1
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [11, 9])
        self.assertEqual(result["matching"]["selected"]["source_sign"], 1)

    def test_inhibitory_source_matching(self):
        case = control(route(forecasts(), q=-.6, deleted_pre=.8), source=9)
        case[4][9] = -1
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [11, 9])
        self.assertEqual(result["matching"]["selected"]["restored_current"], -.6)

    def test_matched_control_is_allowed_to_change_its_receivers_spike(self):
        case = control(route(forecasts()), pre=.1)
        result = select_route(*case)
        self.assertEqual(result["spec"]["matched"], [11, 8])
        self.assertLess(case[1]["dense_v_pre"][0, 2, 11], .4)
        self.assertGreaterEqual(case[1]["dense_v_pre"][0, 2, 11] + case[2][11, 8], .4)

    def test_distances_follow_forward_edges_not_reverse_edges(self):
        case = control(route(forecasts()), distance=129)
        case[2][11, 126] = case[3][11, 126] = .6
        matched = select_route(*case)["matching"]["selected"]
        self.assertEqual(matched["distance"], 129)

    def test_late_is_earliest_active_tick_in_next_four(self):
        case = route(forecasts(), k=2)
        case[1]["dense_spikes"][0, 3, 8] = True
        case[1]["dense_spikes"][0, 4, 8] = True
        result = select_route(*case)
        self.assertEqual(result["spec"]["late_tick"], 4)
        self.assertEqual(result["late_control"]["edge"], [10, 8])
        self.assertEqual(result["late_control"]["searched_ticks"], [3, 4, 5, 6])

    def test_late_budget_does_not_use_original_activity_or_search_further(self):
        case = route(forecasts(), k=2)
        case[0]["dense_spikes"][0, 2:6, 8] = True
        case[1]["dense_spikes"][0, 6, 8] = True
        self.assertIsNone(select_route(*case)["spec"]["late_tick"])

    def test_late_tick_eighteen_valid_but_nineteen_forbidden(self):
        case = route(forecasts(), k=17)
        case[1]["dense_spikes"][0, 17, 8] = True
        self.assertEqual(select_route(*case)["spec"]["late_tick"], 18)
        case[1]["dense_spikes"][0, 17, 8] = False
        case[1]["dense_spikes"][0, 18, 8] = True
        self.assertIsNone(select_route(*case)["spec"]["late_tick"])
        case = route(forecasts(), k=18)
        self.assertEqual(select_route(*case)["late_control"]["searched_ticks"], [])


class LedgerTests(unittest.TestCase):
    def test_effective_previous_not_raw_post_controls_history(self):
        case = route(forecasts(), deleted_pre=-.1)
        case[0]["dense_v_pre"][0, 2, 10] = .6
        case[1]["effective_v_post"][0, 1, 10] = -.125
        case[0]["dense_v_post"][0, 1, 10] = 999.
        case[1]["dense_v_post"][0, 1, 10] = -999.
        ledger = select_route(*case)["target_ledger"]
        self.assertEqual(ledger["h"], -.1)
        self.assertEqual(ledger["d"], -.6)
        self.assertAlmostEqual(ledger["residual"], 0.)
        self.assertEqual(ledger["previous_state_field"], "effective_v_post")

    def test_parent_terms_signs_and_three_way_dominant_tie(self):
        case = route(forecasts())
        case[1]["effective_v_post"][0, 1, 10] = -.75
        case[2][10, 14] = case[3][10, 14] = .6
        case[1]["dense_spikes"][0, 1, 14] = True
        ledger = select_route(*case)["target_ledger"]
        self.assertEqual(ledger["dominant_terms"], ["deletion", "history", "propagation"])
        self.assertEqual(ledger["term_signs"], {"history": -1, "deletion": -1, "propagation": 1})
        self.assertAlmostEqual(ledger["sum"], -.6)
        self.assertAlmostEqual(ledger["residual"], 0.)
        parents = {item["source"]: item for item in ledger["parent_terms"]}
        self.assertEqual(parents[8]["terms"], {"deletion": -.6, "propagation": 0.})
        self.assertEqual(parents[14]["term_signs"], {"deletion": 0, "propagation": 1})
        self.assertEqual(parents[14]["dominant_terms"], ["propagation"])

    def test_dominant_ties_use_one_e_minus_twelve_not_exact_equality(self):
        case = route(forecasts())
        case[1]["effective_v_post"][0, 1, 10] = (-.6 + .5e-12) / .8
        self.assertEqual(select_route(*case)["target_ledger"]["dominant_terms"], ["deletion", "history"])
        case[1]["effective_v_post"][0, 1, 10] = (-.6 + 2e-12) / .8
        self.assertEqual(select_route(*case)["target_ledger"]["dominant_terms"], ["deletion"])

    def test_parent_deletion_uses_original_spikes_propagation_uses_delta(self):
        case = route(forecasts())
        case[2][10, 14] = -.6
        case[0]["dense_spikes"][0, 1, 14] = True
        case[4][14] = -1
        case[2][10, 15] = case[3][10, 15] = -.6
        case[1]["dense_spikes"][0, 1, 15] = True
        ledger = select_route(*case)["target_ledger"]
        parents = {item["source"]: item for item in ledger["parent_terms"]}
        self.assertEqual(parents[14]["terms"]["deletion"], .6)
        self.assertEqual(parents[14]["source_sign"], -1)
        self.assertEqual(parents[15]["terms"]["propagation"], -.6)
        self.assertEqual(ledger["term_signs"]["deletion"], 0)


if __name__ == "__main__":
    unittest.main()
