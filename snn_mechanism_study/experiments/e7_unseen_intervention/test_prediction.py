"""Engineering checks use synthetic or already-recorded conditions only."""

import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .model import CommandMemory, MODELS, operation, command, rollout, native
from .checks import check_prediction, check_native, exact_neural
from .storage import (inventory, numerators, permit_truth, FINE, CROSS, read, complete, arrays,
                      full_context, receipt, sha)
from ..e6_long_memory.model import LongMemory


class Encoder:
    def encode(self, obs):
        return np.array([.35, .2, .1, .4, .2, .5, .3, .1]) * 5


class Checks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7901)
        self.w = rng.choice([-.6, 0., 0., 0., .6], (128, 128))
        np.fill_diagonal(self.w, 0)
        self.w[:, 126:] = 0
        self.wd = self.w.copy()
        self.wd[20:60:2, 30:50:3] = 0
        self.initial = rng.normal(0, .3, 128)

    def test_zero_port_all_variants(self):
        for v in MODELS:
            old, new = LongMemory(self.w, self.wd, self.initial, v), CommandMemory(self.w, self.wd, self.initial, v)
            for _ in range(3):
                ao, co, to = old.forward(Encoder().encode(None) / 5)
                an, cn, tn = new.forward(Encoder().encode(None) / 5, np.zeros((20, 2)))
                self.assertEqual(ao, an)
                np.testing.assert_array_equal(co, cn)
                for key in to:
                    np.testing.assert_array_equal(to[key], tn[key], err_msg=key)

    def test_q_precedes_threshold(self):
        m = CommandMemory(np.zeros((128, 128)), np.zeros((128, 128)), np.zeros(128), "full_reference")
        _, c, t = m.forward(np.zeros(8), command(operation(33, 1), 0))
        self.assertTrue(t["dense_spikes"][0, 127])
        self.assertEqual(t["dense_v_pre"][0, 127], 33 / 80)
        self.assertEqual(c[127], 3)
        self.assertEqual(t["reference_spikes"].sum(), 0)

    def test_hidden_ranking_invariant_under_q(self):
        a = CommandMemory(self.w, self.wd, self.initial, "memory_rebuild")
        b = CommandMemory(self.w, self.wd, self.initial, "memory_rebuild")
        for wi in range(3):
            _, _, x = a.forward(np.full(8, .2), command(operation(), wi))
            _, _, y = b.forward(np.full(8, .2), command(operation(33, 0), wi))
            for key in ("dense_spikes", "effective_v_post", "long_first_difference", "long_min_margin",
                        "base_correction_mask", "memory_mask"):
                np.testing.assert_array_equal(x[key][:, :126], y[key][:, :126])

    def test_feedback_rejected(self):
        bad = self.w.copy()
        bad[8, 126] = .6
        with self.assertRaises(ValueError):
            CommandMemory(bad, self.wd, self.initial, "memory_rebuild")

    def test_self_loop_rejected(self):
        bad = self.w.copy()
        bad[8, 8] = .6
        with self.assertRaises(ValueError):
            CommandMemory(self.w, bad, self.initial, "long36")

    def test_invalid_current_shapes(self):
        m = CommandMemory(self.w, self.wd, self.initial, "long36")
        for drive, q in ((np.zeros(9), np.zeros((20, 2))), (np.zeros(8), np.zeros(2)), (np.full(8, np.nan), np.zeros((20, 2)))):
            with self.assertRaises(ValueError):
                m.forward(drive, q)

    def test_schedule(self):
        op = operation(9, 0)
        self.assertEqual(np.count_nonzero(command(op, 0)), 6)
        self.assertEqual(np.count_nonzero(command(op, 1)), 6)
        self.assertFalse(command(op, 2).any())
        self.assertFalse(command(operation(), 0).any())

    def test_bad_schedule(self):
        for args in ((-1, 0), (1, None), (0, 0), (3, 2), (9, 0, 10)):
            with self.assertRaises(ValueError):
                operation(*args)

    def test_closed_future_inputs_rejected(self):
        with self.assertRaises(ValueError):
            rollout(self.w, self.wd, self.initial, Encoder(), {}, "long36", "closed_loop", operation(), np.zeros((2, 4)))

    def test_full_and_independent_reconstruction(self):
        replay, op = np.zeros((3, 4)), operation(33, 1)
        truth = native(self.wd, self.initial, Encoder(), {}, "fixed_input", op, replay)
        p, _ = rollout(self.w, self.wd, self.initial, Encoder(), {}, "full_reference", "fixed_input", op, replay)
        exact_neural(p, truth)
        self.assertTrue(check_native(truth, self.wd, self.initial, Encoder(), {}, "fixed_input", op)["passed"])
        for v in MODELS:
            d, _ = rollout(self.w, self.wd, self.initial, Encoder(), {}, v, "fixed_input", op, replay)
            self.assertTrue(check_prediction(d, self.w, self.wd, self.initial, Encoder(), {}, v, "fixed_input", op)["passed"])

    def test_saved_tamper_detected(self):
        op, replay = operation(9, 0), np.zeros((1, 4))
        d, _ = rollout(self.w, self.wd, self.initial, Encoder(), {}, "memory_rebuild", "fixed_input", op, replay)
        d["output_delta"][0, 0, 0] += .1
        with self.assertRaises(AssertionError):
            check_prediction(d, self.w, self.wd, self.initial, Encoder(), {}, "memory_rebuild", "fixed_input", op)

    def test_forecasts_required_before_truth(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(AssertionError):
                permit_truth(Path(d))

    def test_nonzero_truth_requires_zero_gate(self):
        from unittest.mock import patch
        with patch("snn_mechanism_study.experiments.e7_unseen_intervention.storage.validate_gate") as gate:
            permit_truth(Path("unused"), True)
            self.assertEqual([c.args[1:] for c in gate.call_args_list], [("prediction_gate", 1200), ("zero_gate", 80)])

    def test_off_grid_rule(self):
        self.assertEqual(numerators(7), [11, 15])
        self.assertEqual(numerators(None), [9, 33])

    def test_budget(self):
        aa, vv, bb = [], [], []
        for seed in range(4):
            for ai in range(2):
                a = {"id": f"a{seed}_{ai}", "network_seed": seed}
                aa.append(a)
                bb.extend({"anchor_id": a["id"], "dose": 0, "direction": d, "duration": 1,
                           "critical_index": 7 if d == 0 else None} for d in (0, 1))
            vv.extend({"id": f"n{seed}_{i}", "key": f"s{i}", "network_seed": seed, "dose": 0 if not i else .05} for i in range(5))
        cases, _ = inventory(aa, vv, bb)
        self.assertEqual(len(cases), 400)
        self.assertEqual(sum(c["mode"] == "closed_loop" and c["dose"] > 0 and c["operation"]["numerator"] > 0 for c in cases), 128)

    def test_terminal_match_is_not_process_match(self):
        from .analysis import score_one
        a = {"actions": np.array([0, 0, 1]), "observations": np.zeros((3, 4)),
             "counts": np.zeros((3, 2), int), "spikes": np.zeros((3, 20, 2), bool), "failure": False}
        b = {**a, "actions": np.array([0, 1, 1])}
        result = score_one(a, b)
        self.assertTrue(result["failure_class_exact"])
        self.assertFalse(result["whole_actions_exact"])
        self.assertEqual(result["shared_action_errors"], 1)

    def test_tail_error_not_discarded(self):
        from .analysis import score_one
        a = {"actions": np.zeros(3, int), "observations": np.zeros((3, 4)),
             "counts": np.zeros((3, 2), int), "spikes": np.zeros((3, 20, 2), bool), "failure": True}
        b = {"actions": np.zeros(4, int), "observations": np.zeros((4, 4)),
             "counts": np.zeros((4, 2), int), "spikes": np.zeros((4, 20, 2), bool), "failure": True}
        result = score_one(a, b)
        self.assertFalse(result["whole_actions_exact"])
        self.assertEqual(result["union_action_errors"], 1)

    def test_counterfactual_event_sign_matters(self):
        from .analysis import signed_events
        p = {"spikes": np.array([[[True, False]]])}
        p0 = {"spikes": np.array([[[False, False]]])}
        t = {"spikes": np.array([[[False, False]]])}
        t0 = {"spikes": np.array([[[True, False]]])}
        result = signed_events(p, p0, t, t0)
        self.assertEqual((result["signed_event_tp"], result["signed_event_fp"], result["signed_event_fn"]), (0, 1, 1))

    def test_background_agreement_not_event_evidence(self):
        from .analysis import signed_events
        a = {"spikes": np.zeros((20, 20, 2), bool)}
        result = signed_events(a, a, a, a)
        self.assertEqual(result["signed_event_tp"], 0)


def startup_checks():
    stream = io.StringIO()
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(Checks)])
    for module in ("snn_mechanism_study.experiments.e6_long_memory.test_model",
                   "snn_mechanism_study.experiments.e3d_fine_output.test_fine",
                   "snn_mechanism_study.experiments.formula_supplement_v2.test_supplement"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(module))
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    records, zero_windows = [], 0
    p = read(FINE / "scan/plan.json")
    variants = read(FINE / "structures.json")
    oldp = read(CROSS / "measurement/plan.json")
    # Existing states only; no proposed off-grid, duration-two intervention is simulated here.
    for seed in range(261022100, 261022104):
        a = next(a for a in p["anchors"] if a["network_seed"] == seed and a["id"].endswith(("01", "05", "09", "13")))
        zv = next(v for v in variants if v["network_seed"] == seed and not v["dose"])
        w0 = full_context(FINE, a["id"], zv["id"])[0]
        for v in (v for v in variants if v["network_seed"] == seed):
            wd, enc, initial, env, replay = full_context(FINE, a["id"], v["id"])
            for model in MODELS:
                old = LongMemory(w0, wd, initial, model)
                new = CommandMemory(w0, wd, initial, model)
                action, counts, trace = old.forward(enc.encode(replay[0]) / 5.)
                na, nc, nt = new.forward(enc.encode(replay[0]) / 5., command(operation(), 0))
                assert na == action
                np.testing.assert_array_equal(nc, counts)
                for key in trace:
                    np.testing.assert_array_equal(trace[key], nt[key], err_msg=key)
                zero_windows += 1
            if v["key"] != "s20r1":
                continue
            for direction, duration in ((0, 1), (1, 3)):
                c = next(c for c in oldp["cases"] if c["anchor_id"] == a["id"] and c["variant_id"] == v["id"]
                         and c["mode"] == "fixed_input" and c["operation"]["arm"] == "voltage"
                         and c["operation"]["direction"] == direction and c["operation"]["duration"] == duration)
                u = complete(CROSS / "measurement/branches" / c["id"])
                truth = arrays(u)
                op = operation(64, direction, duration)
                pred, _ = rollout(w0, wd, initial, enc, env, "full_reference", "fixed_input", op, replay)
                exact_neural(pred, truth)
                actual = native(wd, initial, enc, env, "fixed_input", op, replay)
                exact_neural(actual, truth)
                check_native(actual, wd, initial, enc, env, "fixed_input", op)
                check_prediction(pred, w0, wd, initial, enc, env, "full_reference", "fixed_input", op)
                records.append({"case": c["id"], **receipt(u, CROSS)})
    return {"passed": True, "tests": result.testsRun, "new_tests": 19, "known_zero_model_windows": zero_windows,
            "known_nonzero_fixed_records": records, "new_test_truth_generated": 0, "log": stream.getvalue()}
