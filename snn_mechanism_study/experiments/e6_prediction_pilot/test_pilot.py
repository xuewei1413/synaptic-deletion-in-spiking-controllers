"""Numerical and information-boundary tests, not new scientific trajectories."""

from pathlib import Path
from contextlib import contextmanager
import shutil
import tempfile
import unittest
import numpy as np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from .model import retained_nodes, operators, training_rows, fit_models, Reduced
from .records import rollout, native_truth, check_truth, neural_metrics, signed_event_metrics
from .storage import STUDY, development_inventory, registered_deletion_count, static_features, save_unit
from .run import prediction_gate


class Encoder:
    def encode(self, obs):
        return np.full(8, .8 + float(obs[0]))


@contextmanager
def test_folder():
    root = (STUDY / "results/_E6_test_io").resolve()
    root.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=root)).resolve()
    if not folder.is_relative_to(root):
        raise AssertionError("Temporary test folder escaped workspace")
    try:
        yield folder
    finally:
        if not folder.resolve().is_relative_to(root) or folder == root:
            raise AssertionError("Refusing cleanup outside the allocated test folder")
        shutil.rmtree(folder)


def network():
    types = np.ones(128, dtype=int)
    types[:8] = 0
    types[-2:] = 0
    types[8:126:3] = -1
    modules = np.full(128, -1, dtype=int)
    modules[8:126] = np.arange(118) % 4
    rng = np.random.RandomState(7142)
    a = (rng.rand(128, 128) < .12).astype(float)
    a[:8] = 0
    a[:, -2:] = 0
    np.fill_diagonal(a, 0)
    return a * np.where(types == -1, -.6, .6)[None], modules, types


def fixture(n=6):
    w, modules, types = network()
    env = {"wrappers": [{"fields": {"_elapsed_steps": 20}}], "observation": [0., 0., 0., 0.]}
    obs = np.zeros((n, 4), dtype=np.float32)
    data, _ = native_truth(w, np.zeros(128), Encoder(), env, "fixed_input", obs)
    return data, w, modules, types


def fake_source():
    class Source:
        pass
    out = Source()
    out.variants, out.anchors = {}, {}
    cases = []
    seed = 261022100
    for episode in range(261026000, 261026010):
        for step in (20, 200):
            anchor = f"n{seed}_e{episode}_a{step:03d}"
            out.anchors[anchor] = {"completed_environment_steps": step}
            for dose in range(4):
                for rep in range(5):
                    variant = f"n{seed}_d{dose}_r{rep + 1}"
                    out.variants[variant] = {"replicate_index": rep, "dose_index": dose}
                    for mode in ("fixed_input", "closed_loop"):
                        cases.append({"id": anchor + "_" + variant + "_" + mode, "anchor_id": anchor,
                            "variant_id": variant, "network_seed": seed, "episode_seed": episode,
                            "mode": mode, "deletion_count": 1 + dose})
            for mode in ("fixed_input", "closed_loop"):
                cases.append({"id": anchor + "_sham_" + mode, "anchor_id": anchor, "network_seed": seed,
                    "episode_seed": episode, "mode": mode, "deletion_count": 0})
    out.plan = {"cases": cases}
    out.cases = {c["id"]: c for c in cases}
    return out


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.w, cls.modules, cls.types = fixture()

    def op(self, k=8):
        return operators(self.w, self.w, self.modules, self.types, k)

    def test_retained_sizes(self):
        for k in (8, 16, 32):
            self.assertEqual(len(self.op(k)["nodes"]), k + 10)

    def test_zero_variant_has_no_dose_index(self):
        variants = [{"network_seed": 1, "deletion_count": 0},
                    {"network_seed": 1, "dose_index": 0, "deletion_count": 15}]
        self.assertEqual(registered_deletion_count(variants, 1, 0), 0)
        self.assertEqual(registered_deletion_count(variants, 1, 1), 15)

    def test_retained_nested(self):
        self.assertTrue(set(self.op(8)["nodes"]) <= set(self.op(16)["nodes"]) <= set(self.op(32)["nodes"]))

    def test_interfaces_retained(self):
        self.assertTrue(set(range(8)) | {126, 127} <= set(self.op()["nodes"]))

    def test_group_counts(self):
        self.assertEqual(int(self.op()["group_size"].sum()), 110)

    def test_group_means(self):
        op = self.op()
        np.testing.assert_allclose(np.ones(128) @ op["project"].T, np.ones(8))

    def test_operator_orientation(self):
        op = self.op()
        np.testing.assert_array_equal(op["wss"], self.w[np.ix_(op["nodes"], op["nodes"])])

    def test_full_retention_matches_original_arithmetic(self):
        op = self.op(118)
        ctrl = Reduced(op, None, np.zeros(128))
        v = np.zeros(128)
        for obs in (np.zeros(4), np.ones(4) * .1, np.zeros(4)):
            action, counts, v, trace = window(self.w, Encoder(), v, obs, record=True)
            pa, pc, pt = ctrl.forward(Encoder().encode(obs) * 1.0 / 5.0)
            self.assertEqual(action, pa)
            np.testing.assert_array_equal(counts[-2:], pc)
            for key, tk in (("pre", "v_pre"), ("post", "v_post"), ("spikes", "spikes")):
                np.testing.assert_array_equal(pt[key], trace[tk])

    def test_training_shapes(self):
        x, y = training_rows(self.data, np.full((6, 1, 8), .16), self.op(), [0, 1, 5])
        self.assertEqual(x.shape, (57, 106))
        self.assertEqual(y.shape, (57, 26))

    def test_training_does_not_pad_missing_windows(self):
        x, _ = training_rows(self.data, np.full((6, 1, 8), .16), self.op(), [0, 99])
        self.assertEqual(len(x), 19)

    def test_teacher_omitted_target(self):
        op = self.op()
        _, y = training_rows(self.data, np.full((6, 1, 8), .16), op, [0])
        s = self.data["dense_spikes"][0, 0].astype(float)
        coarse = op["wsg"] @ (s @ op["project"].T)
        actual = self.data["dense_synaptic"][0, 1, op["nodes"]] - op["wss"] @ s[op["nodes"]]
        np.testing.assert_allclose(y[0, :10] + coarse[8:], actual[8:], atol=1e-12)

    def test_affine_matches_normalized_ridge(self):
        rng = np.random.RandomState(16)
        x, y = rng.randn(40, 7), rng.randn(40, 3)
        m = fit_models(x, y, [.1])[.1]
        np.testing.assert_allclose(x @ m["affine"] + m["bias"],
            ((x - m["mean"]) / m["scale"]) @ m["coefficient"] + m["target_mean"], atol=1e-12)

    def test_ridge_constant_columns(self):
        m = fit_models(np.ones((10, 4)), np.ones((10, 2)), [.1])[.1]
        self.assertTrue(np.isfinite(m["affine"]).all())

    def test_model_array_round_trip(self):
        m = fit_models(np.ones((10, 4)), np.ones((10, 2)), [.1])[.1]
        with test_folder() as td:
            p = Path(td) / "m.npz"
            np.savez_compressed(p, **m)
            with np.load(p) as z:
                np.testing.assert_array_equal(z["affine"], m["affine"])

    def test_current_first_tick_zero_and_group_reset(self):
        op = self.op()
        initial = np.full(128, -.2)
        model = {"affine": np.zeros((106, 26)), "bias": np.full(26, 1e6)}
        ctrl = Reduced(op, model, initial)
        _, count, trace = ctrl.forward(np.full(8, .16))
        np.testing.assert_allclose(trace["omitted_mean_v"][0], -.16)
        np.testing.assert_array_equal(trace["omitted_fraction"][0], np.zeros(8))
        self.assertTrue(np.all((count >= 0) & (count <= 20)))

    def test_group_predictions_bounded(self):
        op = self.op()
        model = {"affine": np.zeros((106, 26)), "bias": np.full(26, 1e6)}
        _, _, t = Reduced(op, model, np.zeros(128)).forward(np.full(8, .16))
        self.assertTrue(np.all((t["omitted_fraction"] >= 0) & (t["omitted_fraction"] <= 1)))
        self.assertTrue(np.all(t["omitted_mean_v"] < .4))

    def test_reduced_output_spikes_binary(self):
        x, y = training_rows(self.data, np.full((6, 1, 8), .16), self.op(), [0, 1])
        model = fit_models(x, y, [.1])[.1]
        _, counts, t = Reduced(self.op(), model, np.zeros(128)).forward(np.full(8, .16))
        self.assertEqual(t["spikes"].dtype, np.dtype(bool))
        np.testing.assert_array_equal(counts, t["spikes"][:, -2:].sum(axis=0))

    def test_closure_empty_groups_supported(self):
        op = self.op(118)
        self.assertFalse(op["project"].any())
        self.assertTrue(np.isfinite(op["wgg"]).all())

    def test_closed_loop_rejects_replay_before_environment_access(self):
        with self.assertRaisesRegex(ValueError, "forbids"):
            rollout(None, None, None, None, None, "closed_loop", np.zeros((2, 4)))

    def test_fixed_requires_stimuli(self):
        with self.assertRaises(ValueError):
            rollout(None, None, None, None, None, "fixed_input")

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            rollout(None, None, None, None, None, "other")

    def test_current_stimulus_shape_enforced(self):
        with self.assertRaises(ValueError):
            Reduced(self.op(), None, np.zeros(128)).forward(np.zeros((20, 8)))

    def test_native_saved_truth_valid(self):
        r = check_truth(self.data, self.w, np.zeros(128), Encoder(), "fixed_input")
        self.assertTrue(r["passed"])

    def test_native_threshold_corruption_detected(self):
        d = {k: a.copy() for k, a in self.data.items()}
        d["dense_spikes"][0, 0, 8] = not d["dense_spikes"][0, 0, 8]
        with self.assertRaises(AssertionError):
            check_truth(d, self.w, np.zeros(128), Encoder(), "fixed_input")

    def test_neural_metrics_allow_old_dense_prefix(self):
        truth = {k: v.copy() for k, v in self.data.items()}
        for k in list(truth):
            if k.startswith("dense_"):
                truth[k] = truth[k][:2]
        r = neural_metrics(self.data, truth)
        self.assertEqual(r["common_dense_windows"], 2)
        self.assertEqual(r["common_windows"], 6)
        self.assertEqual(r["count_mae"], 0)

    def test_native_tie_is_zero(self):
        self.assertEqual(int(np.argmax([17, 17])), 0)

    def test_signed_event_wrong_sign_not_true_positive(self):
        r = signed_event_metrics(np.array([-1, 0, 1]), np.array([1, 0, 1]))
        self.assertEqual((r["true_positive"], r["false_positive"], r["false_negative"]), (1, 1, 1))

    def test_no_positive_events_not_zero_precision(self):
        r = signed_event_metrics(np.zeros(3), np.zeros(3))
        self.assertIsNone(r["precision"])
        self.assertIsNone(r["recall"])

    def test_prediction_gate_blocks_truth(self):
        with test_folder() as td:
            with self.assertRaisesRegex(AssertionError, "Truth blocked"):
                prediction_gate(Path(td))

    def test_incomplete_prediction_gate_rejected(self):
        with test_folder() as td:
            root = Path(td)
            save_unit(root / "prediction_gate", {"gate.json": {"passed": False}})
            with self.assertRaises(AssertionError):
                prediction_gate(root)

    def test_development_split_counts(self):
        r = development_inventory(fake_source(), 261022100)
        self.assertEqual(len(r["train_closed_cases"]), 156)
        self.assertTrue(all(len(v) == 8 for v in r["validation"].values()))
        self.assertEqual(len(r["closed_diagnostics"]), 6)

    def test_double_holdout_not_in_training(self):
        r = development_inventory(fake_source(), 261022100)
        self.assertTrue(all("e261026006" not in c and "e261026007" not in c for c in r["train_closed_cases"]))
        self.assertTrue(all("_r4_" not in c and "_r5_" not in c for c in r["train_closed_cases"]))

    def test_static_baseline_state_independent_of_edit(self):
        env = {"observation": [0., 0., 0., 0.], "wrappers": [{"fields": {"_elapsed_steps": 20}}]}
        initial = np.zeros(128)
        state, full = static_features(initial, initial, env, self.w, self.w, self.modules, self.types)
        edited = self.w.copy()
        edited[8:20, 8:20] = 0
        state2, full2 = static_features(initial, initial, env, self.w, edited, self.modules, self.types)
        np.testing.assert_array_equal(state, state2)
        self.assertEqual((len(state), len(full)), (17, 23))
        self.assertFalse(np.array_equal(full, full2))


if __name__ == "__main__":
    unittest.main()
