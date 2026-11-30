"""Synthetic and no-edit compatibility tests; no new experimental truth."""

import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .model import GateMemory, ROLES, weights, rollout
from .checks import check, independent_matrices
from .storage import matched_edges
from ..e6_long_memory.model import LongMemory


class Encoder:
    def encode(self, obs):
        return np.full(8, 2.5)


class Tests(unittest.TestCase):
    def setUp(self):
        self.w0 = np.zeros((128, 128))
        for t, s, v in ((8, 0, .6), (10, 1, .6), (9, 8, .6), (11, 10, .6),
                        (126, 9, -.6), (126, 11, -.6), (126, 0, .6), (127, 1, .6)):
            self.w0[t, s] = v
        self.wd = self.w0.copy()
        self.wd[9, 8] = self.wd[11, 10] = 0.
        self.spec = {"target": 9, "restore": [[9, 8]], "matched": [[11, 10]], "downstream": [126, 9]}

    def test_gate_support_and_release(self):
        for role in ROLES:
            for wi in (0, 1):
                expected = independent_matrices(self.w0, self.wd, self.spec, role, wi)
                for k in range(20):
                    np.testing.assert_array_equal(weights(self.w0, self.wd, self.spec, role, wi, k), expected[k])
        self.assertEqual(weights(self.w0, self.wd, self.spec, "restore", 0, 2)[9, 8], .6)
        self.assertEqual(weights(self.w0, self.wd, self.spec, "restore", 0, 3)[9, 8], 0)
        self.assertEqual(weights(self.w0, self.wd, self.spec, "block_only", 0, 3)[126, 9], 0)
        self.assertEqual(weights(self.w0, self.wd, self.spec, "block_only", 0, 4)[126, 9], -.6)

    def test_no_gate_matches_old_model(self):
        rng = np.random.default_rng(4807)
        w0 = rng.choice([0., 0., 0., -.6, .6], (128, 128))
        np.fill_diagonal(w0, 0)
        w0[:, 126:] = 0
        wd = w0.copy()
        wd[8:32, 8:32] = 0
        initial = rng.normal(0, .2, 128)
        a, b = LongMemory(w0, wd, initial, "memory_rebuild"), GateMemory(w0, wd, initial)
        for _ in range(3):
            x, cx, tx = a.forward(np.full(8, .3))
            y, cy, ty = b.forward(np.full(8, .3), [wd] * 20)
            self.assertEqual(x, y)
            np.testing.assert_array_equal(cx, cy)
            for key in ty:
                if key in tx:
                    np.testing.assert_array_equal(tx[key], ty[key], err_msg=key)

    def test_full_native_and_independent_checks_all_gates(self):
        for role in ROLES:
            args = (self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, role, "fixed_input", np.zeros((3, 4)))
            t = rollout(*args, prediction=False)
            p = rollout(*args, prediction=True, variant="full_reference")
            for key in t:
                np.testing.assert_array_equal(p[key], t[key], err_msg=key)
            self.assertTrue(check(t, self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, role, "fixed_input", False)["passed"])
            self.assertTrue(check(p, self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, role, "fixed_input", True, True)["passed"])

    def test_restore_and_block_mediation(self):
        t = {}
        for role in ("baseline", "restore", "restore_block", "block_only"):
            t[role] = rollout(self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, role, "fixed_input", np.zeros((1, 4)), False)
        self.assertFalse(t["baseline"]["dense_spikes"][0, 2, 9])
        self.assertTrue(t["restore"]["dense_spikes"][0, 2, 9])
        self.assertEqual(t["restore"]["edit_current"][0, 2, 9], .6)
        self.assertEqual(t["restore_block"]["edit_current"][0, 3, 126], .6)
        self.assertEqual(t["restore_block"]["dense_synaptic"][0, 3, 126], t["baseline"]["dense_synaptic"][0, 3, 126])

    def test_restore_no_source_no_forced_spike(self):
        w = np.zeros((128, 128))
        w[9, 8] = .6
        data = rollout(w, np.zeros_like(w), np.zeros(128), Encoder(), {}, self.spec,
                       "restore", "fixed_input", np.zeros((1, 4)), False)
        self.assertFalse(data["edit_current"].any())
        self.assertFalse(data["dense_spikes"][0, :, 9].any())

    def test_invalid_edge_rejected(self):
        spec = {**self.spec, "restore": [[9, 9]]}
        with self.assertRaises(ValueError):
            weights(self.w0, self.wd, spec, "restore", 0, 2)

    def test_closed_replay_rejected(self):
        with self.assertRaises(ValueError):
            rollout(self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, "baseline", "closed_loop", np.zeros((1, 4)))

    def test_corrupt_edit_current_detected(self):
        p = rollout(self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec,
                    "restore", "fixed_input", np.zeros((1, 4)))
        p["edit_current"][0, 2, 9] += .1
        with self.assertRaises(AssertionError):
            check(p, self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, "restore", "fixed_input")

    def test_match_not_selected_on_outcome(self):
        prev = np.zeros(128, bool)
        prev[[8, 10]] = True
        pair, meta = matched_edges(self.w0, self.wd, prev, 9, [[9, 8]])
        self.assertEqual(pair, [[11, 10]])
        self.assertTrue(meta[0]["same_receiver_type"])

    def test_before_gate_identical(self):
        a = rollout(self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, "baseline", "fixed_input", np.zeros((1, 4)), False)
        for role in ROLES:
            b = rollout(self.w0, self.wd, np.zeros(128), Encoder(), {}, self.spec, role, "fixed_input", np.zeros((1, 4)), False)
            np.testing.assert_array_equal(a["dense_v_pre"][0, :2], b["dense_v_pre"][0, :2])

    def test_truth_is_gated(self):
        from .run import permit_truth
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(AssertionError):
                permit_truth(Path(directory))

    def test_nonzero_truth_requires_baseline_gate(self):
        from unittest.mock import patch
        from .run import permit_truth
        with patch("snn_mechanism_study.experiments.e4_pathway.run.validate_gate") as g:
            permit_truth(Path("unused"), True)
            self.assertEqual([c.args[1:] for c in g.call_args_list], [("prediction_gate", 48), ("baseline_gate", 8)])

    def test_mediation_formula(self):
        from .analysis import mediation
        def arm(spike, current):
            return {"dense_spikes": np.zeros((20, 128), bool), "dense_synaptic": np.zeros((20, 128)),
                    "dense_v_pre": np.zeros((20, 128)), "counts": np.zeros((1, 2), int)}
        a = {r: arm(False, 0) for r in ("baseline", "restore", "restore_block", "block_only")}
        a["restore"]["dense_spikes"][2, 9] = True
        a["restore_block"]["dense_spikes"][2, 9] = True
        a["restore"]["dense_synaptic"][3, 126] = -.6
        self.assertTrue(mediation(a, 9, -.6)["local_direct_path_supported"])

    def test_48_budget(self):
        self.assertEqual(4 * len(ROLES) * 2, 48)
        self.assertEqual(4 * (len(ROLES) - 1) * 2, 40)


def startup_checks():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    for name in ("snn_mechanism_study.experiments.e7_unseen_intervention.test_prediction",
                 "snn_mechanism_study.experiments.e6_long_memory.test_model"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    from .storage import CHOSEN, FINE, full_context, read, complete, arrays
    contrasts = read(complete(FINE / "boundary_audit") / "structure_contrasts.json")
    compatibility = []
    for label, aid, vid, duration in CHOSEN:
        c = next(c for c in contrasts if c["anchor_id"] == aid and c["variant_id"] == vid and c["duration"] == duration)
        h = c["first_output_event_ledger"]["contributors"][0]["hidden_ledger"]
        cid = aid + "__" + vid.split("_")[-1] + f"__j{c['index']:02d}d{c['direction']}w{duration}__c"
        data = arrays(complete(FINE / "closed/branches" / cid))
        wi = h["window"] - 1
        wd, enc, _, _, _ = full_context(FINE, aid, vid)
        w0 = full_context(FINE, aid, vid.split("_")[0] + "_s00")[0]
        a = LongMemory(w0, wd, data["start_v"][wi], "memory_rebuild")
        b = GateMemory(w0, wd, data["start_v"][wi])
        x, cx, tx = a.forward(enc.encode(data["observations"][wi]) / 5.)
        y, cy, ty = b.forward(enc.encode(data["observations"][wi]) / 5., [wd] * 20)
        assert x == y
        np.testing.assert_array_equal(cx, cy)
        for key in ty:
            if key in tx:
                np.testing.assert_array_equal(tx[key], ty[key])
        compatibility.append({"chain": label, "source": cid, "window": wi + 1, "no_edit_forecast_port_exact": True})
    return {"passed": True, "tests": result.testsRun, "new_tests": 14, "new_formal_truth_generated": 0,
            "known_no_edit_forecast_windows": compatibility, "log": stream.getvalue()}
