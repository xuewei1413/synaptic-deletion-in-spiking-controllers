"""Engineering fixtures only: budgets, selection isolation, and exact resume."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from snn_mechanism_study.experiments.e1_m1 import search
from snn_mechanism_study.experiments.e1_m1.common import ObservationEncoder
from snn_mechanism_study.experiments.e6_joint_holdout.test_joint import record
from snn_mechanism_study.experiments.e6_joint_holdout.analysis import trajectory_metrics
from snn_mechanism_study.experiments.e6_joint_holdout.review import recount, verify_values
from .storage import (STUDY, MODELS, configuration, check_configuration, write_json, read, complete,
    arrays, save_unit, sha, validate_inventory, prepare_validation, validation_plan, count, weight_signature)
from .training import train, max_generations, choose_candidate, checkpoint, accepted
from .analysis import decisions, binomial_interval


@contextmanager
def scratch():
    base = (STUDY / "results/_E6_2_new_network_tests").resolve()
    base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as name:
        root = Path(name).resolve()
        if not root.is_relative_to(base):
            raise AssertionError("Test folder escaped workspace")
        yield root


def fixture(root, target=8, attempts=12):
    cfg = configuration()
    cfg.update(pop_size=4, elite=1, training_budget_cap=16, target_networks=target,
               evolution_seeds=list(range(261099800, 261099800 + attempts)))
    write_json(root / "config.json", cfg)
    write_json(root / "manifest.json", {"old_parent_weights": []})
    (root / "normalization").mkdir()
    write_json(root / "normalization/encoder.json", {"fixture_only": True})
    return cfg


def evaluator(value=500., calls=None):
    def run(adjacency, seeds, sc=None, encoder=None):
        if calls is not None:
            calls.append(list(seeds))
        return [{"seed": int(s), "return": value, "steps": 1} for s in seeds]
    return run


def gate_fixture():
    cfg = configuration()
    seeds = list(range(261030100, 261030108))
    f = {"output_events": {"precision": 1., "recall": 1.}}
    c = {"whole_action_sequence_exact_fraction": 1., "loss_absolute_error": 0.,
         "physical_failure_misses": 0, "physical_failure_false_alarms": 0,
         "actual_physical_failures": 12, "actual_nonfailures": 244}
    summary = {"by_model": {m: {"fixed_input": deepcopy(f), "closed_loop": deepcopy(c)} for m in MODELS},
        "by_network": {str(s): {m: deepcopy(c) for m in MODELS} for s in seeds}}
    rows = [{"network_seed": seeds[i], "mode": "closed_loop", "model": m, "true_physical_end": i < 2}
            for m in MODELS for i in range(8) for _ in range(6)]
    plan = {"network_seeds": seeds, "gate": cfg["gate"], "test_scope": "fixture"}
    return summary, rows, plan


class NewNetworkTests(unittest.TestCase):
    def test_authorized_budget(self):
        cfg = configuration()
        check_configuration(cfg, set())
        self.assertEqual(max_generations(cfg), 166)
        self.assertEqual(max_generations(cfg) * 120, 19920)
        self.assertEqual(len(cfg["evolution_seeds"]), 12)
        self.assertEqual(cfg["target_networks"], 8)
        self.assertFalse(cfg["normalization_refit"] or cfg["prediction_refit"])

    def test_seen_seed_rejected(self):
        cfg = configuration()
        with self.assertRaises(AssertionError):
            check_configuration(cfg, {cfg["record_seeds"][0]})

    def test_seed_purposes_cannot_overlap(self):
        cfg = configuration()
        cfg["screen_seeds"][0] = cfg["train_seeds"][0]
        with self.assertRaises(AssertionError):
            check_configuration(cfg, set())

    def test_primary_or_budget_cannot_change(self):
        for key, value in (("primary_model", "magnitude32"), ("training_budget_cap", 40000), ("prediction_refit", True)):
            cfg = configuration()
            cfg[key] = value
            with self.assertRaises(AssertionError):
                check_configuration(cfg, set())

    def test_tie_uses_earliest_candidate(self):
        self.assertEqual(choose_candidate([400., 500., 500.]), 1)
        with self.assertRaises(AssertionError):
            choose_candidate([])

    def test_generation_resume_is_exact(self):
        cfg = configuration()
        cfg.update(pop_size=4, elite=1)
        initial = search.initialize(261099700, cfg)
        first, rows = search.generation(initial, cfg, evaluator())
        expected, erows = search.generation(first, cfg, evaluator())
        with scratch() as root:
            saved = checkpoint(root / "g1", first, rows, None, 261099700, cfg, 0.)
            resumed = search.load_checkpoint(saved, cfg)
            actual, arows = search.generation(resumed, cfg, evaluator())
        for key in ("population", "archive"):
            np.testing.assert_array_equal(actual[key], expected[key])
        for key in ("generation", "evaluations", "rng", "history"):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual(arows, erows)

    def test_earliest_eight_and_validation_budget(self):
        with scratch() as root:
            cfg = fixture(root)
            calls = []
            with patch("snn_mechanism_study.experiments.e6_new_networks.training.enc", return_value=ObservationEncoder.identity(4)), \
                 patch("snn_mechanism_study.experiments.e6_new_networks.training.search.evaluate", side_effect=evaluator(calls=calls)):
                train(root, cfg)
            gate = read(complete(root / "training_gate") / "gate.json")
            self.assertEqual(gate["status"], "eligible_networks_frozen")
            self.assertEqual([n["network_seed"] for n in gate["networks"]], cfg["evolution_seeds"][:8])
            self.assertEqual(gate["attempts_completed"], 8)
            self.assertEqual(count(root, "predictions"), 0)
            self.assertEqual(count(root, "truth"), 0)
            used = {s for group in calls for s in group}
            self.assertFalse(used & set(cfg["record_seeds"]))
            plan = prepare_validation(root, cfg)
            self.assertEqual(len(plan["cases"]), 576)
            self.assertEqual(len(plan["anchors"]), 32)
            self.assertEqual(len(plan["variants"]), 72)
            self.assertEqual(sum(not c["deletion_count"] for c in plan["cases"]), 64)
            self.assertEqual(plan, validation_plan(root))
            self.assertEqual(prepare_validation(root, cfg), plan)

    def test_twelve_failures_do_not_expand_training(self):
        with scratch() as root:
            cfg = fixture(root)
            with patch("snn_mechanism_study.experiments.e6_new_networks.training.enc", return_value=ObservationEncoder.identity(4)), \
                 patch("snn_mechanism_study.experiments.e6_new_networks.training.search.evaluate", side_effect=evaluator(0.)):
                train(root, cfg)
            gate = read(complete(root / "training_gate") / "gate.json")
            self.assertEqual(gate["status"], "insufficient_eligible_networks")
            self.assertEqual(gate["attempts_completed"], 12)
            self.assertEqual(len(gate["networks"]), 0)
            with self.assertRaises(AssertionError):
                prepare_validation(root, cfg)

    def test_partial_trial_receipt_recovers_without_retraining(self):
        with scratch() as root:
            cfg = fixture(root, 2, 3)
            real_save = save_unit
            def interrupt_once(parent, *args, **kwargs):
                if parent.name == "result":
                    raise RuntimeError("simulated interruption after network save")
                return real_save(parent, *args, **kwargs)
            with patch("snn_mechanism_study.experiments.e6_new_networks.training.enc", return_value=ObservationEncoder.identity(4)), \
                 patch("snn_mechanism_study.experiments.e6_new_networks.training.search.evaluate", side_effect=evaluator()):
                with patch("snn_mechanism_study.experiments.e6_new_networks.training.save_unit", side_effect=interrupt_once):
                    with self.assertRaises(RuntimeError):
                        train(root, cfg)
                first = accepted(root, cfg)[0]
                initial_hash = sha(root / first["reference"]["unit"] / "completion.json")
                train(root, cfg)
            self.assertEqual(len(accepted(root, cfg)), 2)
            self.assertEqual(initial_hash, sha(root / first["reference"]["unit"] / "completion.json"))

    def test_one_bad_parent_not_hidden_by_average(self):
        s, rows, p = gate_fixture()
        self.assertEqual(decisions(s, rows, p)["primary_status"], "passed")
        s["by_network"][str(p["network_seeds"][0])]["risk16"]["whole_action_sequence_exact_fraction"] = .5
        v = decisions(s, rows, p)
        self.assertEqual(v["primary_status"], "not_passed")
        self.assertEqual(v["models"]["risk16"]["networks_meeting_behavior_gate"], 7)

    def test_failure_coverage_and_null_event_gate(self):
        s, rows, p = gate_fixture()
        s["by_model"]["risk16"]["closed_loop"]["actual_physical_failures"] = 0
        self.assertEqual(decisions(s, rows, p)["primary_status"], "inconclusive")
        s, rows, p = gate_fixture()
        s["by_model"]["risk16"]["fixed_input"]["output_events"]["recall"] = None
        self.assertEqual(decisions(s, rows, p)["primary_status"], "inconclusive")

    def test_binomial_interval_not_zero_width_at_perfect_result(self):
        lo, hi = binomial_interval(8, 8)
        self.assertAlmostEqual(lo, .025 ** (1 / 8))
        self.assertEqual(hi, 1.)
        self.assertEqual(binomial_interval(0, 8)[0], 0.)

    def test_independent_metrics_include_missing_tail(self):
        p, t, b = record(1), record(3), record(3)
        t["dense_spikes"][2, 1, 126] = True
        m = trajectory_metrics(p, t, b, "closed_loop")
        v = recount(p, t, b, "closed_loop", 500)
        for k in ("true_loss", "predicted_loss", "loss_absolute_error", "TD_absolute_error"):
            v.pop(k)
        verify_values(m, v)
        self.assertEqual(m["output_events"]["fn"], 1)

    def test_truth_requires_complete_prediction_gate(self):
        from .run import truth
        with scratch() as root:
            with self.assertRaises(AssertionError):
                truth(root, {"cases": []})

    def test_signed_graph_signature_uses_weights(self):
        a = np.zeros((128, 128))
        b = a.copy()
        a[9, 8], b[9, 8] = .6, -.6
        self.assertNotEqual(weight_signature(a), weight_signature(b))


if __name__ == "__main__":
    unittest.main()
