"""Inventory, leakage, event tails, failure gates, and native arithmetic checks."""

from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
import numpy as np
from snn_mechanism_study.experiments.e6_prediction_pilot.test_pilot import network, Encoder
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from .storage import (STUDY, MODELS, EPISODES, anchor_step, signature, collect_seeds, validate_inventory,
                      save_unit, write_json, inputs, receipt, sha)
from .analysis import event_pair, trajectory_metrics, classify, decisions
from .review import recount, verify_values


def inventory():
    out = {"models": list(MODELS), "primary_model": "risk16", "cases": [], "anchors": [],
           "originals": [None] * 16, "variants": [None] * 68}
    for seed in range(261022100, 261022104):
        for episode in EPISODES:
            a = f"{seed}_{episode}"
            out["anchors"].append({"id": a})
            for v in range(17):
                for mode in ("fixed_input", "closed_loop"):
                    out["cases"].append({"id": a + str(v) + mode, "anchor_id": a, "network_seed": seed,
                        "episode_seed": episode, "mode": mode, "deletion_count": int(v > 0)})
    return out


def record(n):
    return {"actions": np.zeros(n, int), "observations": np.zeros((n, 4)), "counts": np.zeros((n, 128)),
        "dense_spikes": np.zeros((n, 20, 128), bool), "dense_v_pre": np.zeros((n, 20, 128)),
        "terminated": np.zeros(n, bool)}


@contextmanager
def scratch():
    base = STUDY / "results/_joint_holdout_checks"
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as name:
        path = Path(name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise AssertionError("Test temporary directory outside workspace")
        yield name


def decision_fixture():
    f = {"output_events": {"precision": 1., "recall": 1.}}
    c = {"whole_action_sequence_exact_fraction": 1., "loss_absolute_error": 0.,
         "physical_failure_misses": 0, "physical_failure_false_alarms": 0,
         "actual_physical_failures": 12, "actual_nonfailures": 244}
    summary = {"engineering_passed": True, "by_model": {m: {"fixed_input": deepcopy(f), "closed_loop": deepcopy(c)} for m in MODELS},
        "by_network": {str(s): {m: {"loss_absolute_error": 0.} for m in MODELS} for s in range(261022100, 261022104)}}
    rows = [{"model": m, "mode": "closed_loop", "network_seed": 261022100 + s, "true_physical_end": s < 2}
            for m in MODELS for s in range(4) for _ in range(6)]
    plan = {"gate": {"fixed_output_precision_recall_min": .9, "closed_whole_actions_min": .9,
        "closed_loss_mae_max": .05, "failure_misses_max": 0, "failure_false_alarms_max": 0,
        "actual_failures_min": 10, "failure_parent_networks_min": 2, "actual_nonfailures_min": 10,
        "nonfailure_parent_networks_min": 2}, "test_scope": "synthetic"}
    return summary, rows, plan


class JointTests(unittest.TestCase):
    def test_inventory(self):
        validate_inventory(inventory())

    def test_duplicate_case_blocked(self):
        p = inventory()
        p["cases"][0] = p["cases"][1]
        with self.assertRaises(AssertionError):
            validate_inventory(p)

    def test_primary_cannot_be_switched(self):
        p = inventory()
        p["primary_model"] = "magnitude32"
        with self.assertRaises(AssertionError):
            validate_inventory(p)

    def test_seed_collection(self):
        self.assertEqual(collect_seeds({"record_seeds": [10, 11], "x": {"episode_seed": 12}, "count": 20}), {10, 11, 12})

    def test_signature_ignores_edge_order(self):
        self.assertEqual(signature([[8, 9], [10, 11]]), signature([[10, 11], [8, 9]]))

    def test_duplicate_edge_blocked(self):
        with self.assertRaises(AssertionError):
            signature([[8, 9], [8, 9]])

    def test_anchor_reachable(self):
        self.assertEqual(anchor_step(320, 500), 320)

    def test_anchor_background_failure_preserved(self):
        self.assertEqual(anchor_step(320, 200), 180)
        self.assertEqual(anchor_step(320, 12), 0)
        with self.assertRaises(ValueError):
            anchor_step(20, 0)

    def test_no_events_not_full_credit(self):
        p = record(2)
        e = event_pair(p, p, p, "fixed_input", "output")
        self.assertIsNone(e["precision"])
        self.assertIsNone(e["recall"])

    def test_signed_deletion_and_extra_events(self):
        p, t, b = record(1), record(1), record(1)
        b["dense_spikes"][0, 0, 126] = True
        p["dense_spikes"][0, 1, 126] = True
        t["dense_spikes"][0, 0, 126] = True
        e = event_pair(p, t, b, "fixed_input", "output")
        self.assertEqual((e["tp"], e["fp"], e["fn"]), (0, 2, 0))
        t["dense_spikes"][0, 1, 126] = True
        e = event_pair(p, t, b, "fixed_input", "output")
        self.assertEqual((e["tp"], e["fp"], e["fn"]), (1, 1, 0))

    def test_closed_missing_tail_is_fn(self):
        p, t, b = record(1), record(3), record(3)
        t["dense_spikes"][2, 4, 126] = True
        e = event_pair(p, t, b, "closed_loop", "output")
        self.assertEqual((e["tp"], e["fp"], e["fn"]), (0, 0, 1))
        m = trajectory_metrics(p, t, b, "closed_loop")
        self.assertFalse(m["whole_action_sequence_exact"])
        self.assertEqual(m["missing_windows"], 2)
        self.assertAlmostEqual(m["union_action_error"], 2 / 3)

    def test_closed_extra_tail_is_fp(self):
        p, t, b = record(3), record(1), record(1)
        p["dense_spikes"][2, 4, 127] = True
        self.assertEqual(event_pair(p, t, b, "closed_loop", "output")["fp"], 1)

    def test_tie_and_input_divergence(self):
        p, t, b = record(3), record(3), record(3)
        p["actions"][1:] = 1
        p["observations"][2, 0] = .1
        m = trajectory_metrics(p, t, b, "closed_loop")
        self.assertEqual(m["first_action_error_window"], 2)
        self.assertEqual(m["first_input_difference_window"], 3)
        self.assertEqual(m["action_errors_before_input_difference"], 1)
        self.assertEqual(m["action_errors_after_input_difference"], 1)
        self.assertEqual(m["action_errors_on_true_ties"], 2)

    def test_independent_recount_both_modes_and_tails(self):
        for mode in ("fixed_input", "closed_loop"):
            p, t, b = record(3), record(3), record(3)
            rng = np.random.RandomState(91)
            for r in (p, t, b):
                r["dense_spikes"] = rng.uniform(size=(3, 20, 128)) < .1
            p["actions"][1] = 1
            m = trajectory_metrics(p, t, b, mode)
            other = recount(p, t, b, mode, 500)
            if mode == "closed_loop":
                for k in ("true_loss", "predicted_loss", "loss_absolute_error", "TD_absolute_error"):
                    other.pop(k)
            verify_values(m, other)

    def test_inconclusive_and_failure_distinguished(self):
        self.assertEqual(classify({"a": True, "b": None}), "inconclusive")
        self.assertEqual(classify({"a": False, "b": None}), "not_passed")
        self.assertEqual(classify({"a": True}), "passed")

    def test_failure_coverage_is_not_empty_success(self):
        s, rows, p = decision_fixture()
        self.assertEqual(decisions(s, rows, p)["primary_status"], "passed")
        s["by_model"]["risk16"]["closed_loop"]["actual_physical_failures"] = 0
        self.assertEqual(decisions(s, rows, p)["primary_status"], "inconclusive")

    def test_comparison_cannot_replace_failed_primary(self):
        s, rows, p = decision_fixture()
        s["by_model"]["risk16"]["closed_loop"]["physical_failure_misses"] = 1
        answer = decisions(s, rows, p)
        self.assertEqual(answer["primary_status"], "not_passed")
        self.assertEqual(answer["models"]["magnitude32"]["status"], "passed")
        self.assertEqual(answer["primary_model"], "risk16")

    def test_missing_event_denominator_blocks_gate(self):
        s, rows, p = decision_fixture()
        s["by_model"]["risk16"]["fixed_input"]["output_events"]["recall"] = None
        self.assertEqual(decisions(s, rows, p)["primary_status"], "inconclusive")

    def test_truth_blocked_before_predictions(self):
        from .run import truth
        with scratch() as d:
            with self.assertRaises(AssertionError):
                truth(Path(d), {"cases": []})

    def test_duplicate_gate_entries_blocked(self):
        from .run import gate
        with scratch() as d:
            root = Path(d)
            write_json(root / "plan.json", {})
            save_unit(root / "g", {"gate.json": {"entries": [{"id": "a"}, {"id": "a"}], "plan_sha256": sha(root / "plan.json")}})
            with self.assertRaises(AssertionError):
                gate(root, "g", "entries", {"a", "b"})

    def test_closed_reader_does_not_return_future_inputs(self):
        with scratch() as d:
            root = Path(d)
            sf = save_unit(root / "s", {}, {"w0": np.zeros((128, 128)), "wd": np.zeros((128, 128))})
            save_unit(root / "anchors/a", {"environment.json": {"current_only": True}},
                {"initial_v": np.zeros(128), "fixed_inputs": np.ones((20, 4)) * 12345})
            plan = {"variants": [{"id": "v", "reference": receipt(sf, root)}]}
            result = inputs(root, plan, {"variant_id": "v", "anchor_id": "a", "mode": "closed_loop"})
            self.assertIsNone(result[-1])

    def test_native_sham_all_three_interfaces(self):
        from .run import forecast
        w, _, _ = network()
        action, count, v, trace = window(w, Encoder(), np.zeros(128), np.zeros(4), True)
        for model in MODELS:
            data, _ = forecast({"w0": w, "wd": w}, np.zeros(128), Encoder(),
                {"wrappers": [{"fields": {"_elapsed_steps": 40}}]}, {"mode": "fixed_input"}, model, np.zeros((1, 4)))
            self.assertEqual(data["actions"][0], action)
            np.testing.assert_array_equal(data["counts"][0], count)
            np.testing.assert_array_equal(data["dense_v_pre"][0], trace["v_pre"])


if __name__ == "__main__":
    unittest.main()
