"""Acceptance tests use engineering fixtures, not pilot networks."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .common import (
    np, config, scaffold, ObservationEncoder, UnifiedSNNController, ControllerProtocol,
    npz, read_json, write_json, new_unit, seal, complete_unit, verify_unit,
    rng_json, restore_rng,
    STUDY,
)
from . import search
from .dynamics import window, features, group_means, record_episode, history_probes, FEATURE_SETS
from .analysis import fit, predict, compare_episodes
from .campaign import normalization, unit, request_pause, check_pause, Paused
from snn_mechanism_study.experiments.e0_m1.simulator import Probe, run


def fixture():
    cfg = config(True)
    sc = scaffold(261027000)
    adjacency = search.initialize(261027000, cfg)["population"][0]
    encoder = ObservationEncoder.identity(4)
    return cfg, sc, adjacency, encoder


def fake_evaluator(adj, seeds):
    score = float(np.sum(np.nonzero(adj)[0] * 0.01 + np.nonzero(adj)[1] * 0.001))
    return [{"seed": s, "return": score + s % 7, "steps": 1} for s in seeds]


def temporary():
    parent = STUDY / "results/_test_e1"
    parent.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=parent)


class ConfigurationTests(unittest.TestCase):
    def test_budget_and_scope(self):
        cfg = config()
        self.assertEqual(cfg["target_networks"], 4)
        self.assertEqual(len(cfg["evolution_seeds"]), 8)
        self.assertEqual(cfg["training_budget_cap"] // 120 * 120, 19920)
        self.assertEqual(cfg["edge_count"], 1625)
        self.assertFalse(cfg["formal_confirmation"])

    def test_seed_roles_disjoint(self):
        cfg = config()
        sets = [set(cfg[k]) for k in ("evolution_seeds", "normalization_seeds", "train_seeds", "selection_seeds", "screen_seeds", "record_seeds")]
        for i, a in enumerate(sets):
            for b in sets[i+1:]: self.assertFalse(a & b)

    def test_development_is_explicit(self):
        cfg = config(True)
        self.assertTrue(cfg["development"])
        self.assertEqual(cfg["target_networks"], 1)
        self.assertEqual(cfg["training_budget_cap"], 240)


class RecordingTests(unittest.TestCase):
    def test_original_controller_exact(self):
        _, sc, adj, encoder = fixture()
        ctrl = UnifiedSNNController(sc, adj, encoder, ControllerProtocol())
        v = np.zeros(128)
        rng = np.random.RandomState(261027001)
        for obs in rng.normal(size=(12, 4)):
            a, count, v, trace = window(ctrl.W, encoder, v, obs, True)
            b, ref_count, ref_spikes = ctrl.forward(obs, True)
            self.assertEqual(a, b)
            np.testing.assert_array_equal(v, ctrl.v)
            np.testing.assert_array_equal(count, ref_count)
            np.testing.assert_array_equal(trace["spikes"], ref_spikes)

    def test_e0_native_kernel_exact(self):
        _, sc, adj, encoder = fixture()
        obs = np.array([[0.4, -0.7, 0.1, -0.2], [-0.2, 0.1, -0.8, 0.4]])
        probe = Probe("E1 acceptance", adj, sc.neuron_types, np.zeros(128), n_steps=40, mode="native", window_drives=np.array([encoder.encode(o) for o in obs]))
        reference = run(probe)
        ctrl = UnifiedSNNController(sc, adj, encoder)
        v, traces = np.zeros(128), []
        for o in obs:
            _, _, v, trace = window(ctrl.W, encoder, v, o, True)
            traces.append(trace)
        for own, ref in (("v_pre", "v_pre_threshold"), ("v_post", "v_after_reset"), ("synaptic", "synaptic_total"), ("spikes", "spikes")):
            np.testing.assert_array_equal(np.concatenate([t[own] for t in traces]), reference.trace[ref])

    def test_filter_does_not_change_dynamics(self):
        _, sc, adj, encoder = fixture()
        w = UnifiedSNNController(sc, adj, encoder).W
        first = window(w, encoder, np.zeros(128), np.ones(4), filters=np.zeros((2,128)))
        second = window(w, encoder, np.zeros(128), np.ones(4))
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        np.testing.assert_array_equal(first[2], second[2])

    def test_features_only_use_start_state(self):
        _, sc, _, encoder = fixture()
        v, previous, filters = np.zeros(128), np.zeros(128), np.zeros((2,128))
        value = features(np.zeros(4), encoder, v, previous, filters, sc)
        self.assertEqual(value.shape, (34,))
        np.testing.assert_array_equal(value, 0)
        v[-2:] = [0.1, -0.2]
        changed = features(np.zeros(4), encoder, v, previous, filters, sc)
        np.testing.assert_array_equal(changed[10:12], v[-2:])
        self.assertEqual(FEATURE_SETS["joint_state"], list(range(34)))

    def test_episode_and_probe_fidelity(self):
        _, sc, adj, encoder = fixture()
        arrays, meta = record_episode(adj, sc, encoder, 261027001)
        self.assertTrue(meta["original_controller_bit_identical"])
        self.assertEqual(arrays["features"].shape[1], 34)
        # The first window has neither previous count nor historical state.
        np.testing.assert_array_equal(arrays["features"][0, 8:], 0)
        response, probe = history_probes(adj, sc, encoder, arrays, index=0)
        self.assertTrue(probe["available"])
        np.testing.assert_array_equal(response["intact_counts"][0], arrays["counts"][0])
        np.testing.assert_array_equal(response["intact_counts"], response["reset_all_counts"])

    def test_history_reset_scope(self):
        _, sc, adj, encoder = fixture()
        v = np.linspace(-0.5, 0.2, 128)
        arrays = {"actions": np.zeros(1), "observations": np.ones((1,4)), "start_v": v[None,:]}
        result, _ = history_probes(adj, sc, encoder, arrays, index=0)
        np.testing.assert_array_equal(result["reset_hidden_initial_v"][:8], v[:8])
        np.testing.assert_array_equal(result["reset_hidden_initial_v"][-2:], v[-2:])
        np.testing.assert_array_equal(result["reset_hidden_initial_v"][8:-2], 0)
        np.testing.assert_array_equal(result["reset_output_initial_v"][:-2], v[:-2])
        np.testing.assert_array_equal(result["reset_output_initial_v"][-2:], 0)

    def test_missing_anchor_not_replaced(self):
        _, sc, adj, encoder = fixture()
        responses, meta = history_probes(adj, sc, encoder, {"actions": np.zeros(10)}, index=20)
        self.assertFalse(meta["available"])
        self.assertEqual(responses, {})


class RecoveryTests(unittest.TestCase):
    def test_original_ga_policy_equivalence(self):
        from experiments_v2.topology_search.ga import TopologyGA, GAConfig
        from experiments_v2.core.protocol import TASK_SPECS
        cfg, sc, _, encoder = fixture()
        state = search.initialize(261027000, cfg)
        for _ in range(2): state, _ = search.generation(state, cfg, fake_evaluator)
        class FakeGA(TopologyGA):
            def _evaluate_genome(self, adjacency, eval_seeds, env_factory):
                return float(np.mean([r['return'] for r in fake_evaluator(adjacency,eval_seeds)]))
        ga = FakeGA(sc, TASK_SPECS['CartPole'], encoder, ControllerProtocol(),
                    GAConfig(pop_size=30,n_elite=6,n_eval_episodes=4,total_eval_budget=240,selection_seeds=tuple(cfg['selection_seeds'])),cfg['train_seeds'])
        result = ga.run(261027000,lambda:None,verbose=False)
        np.testing.assert_array_equal(np.array(ga.candidate_archive),state['archive'])
        scores = [np.mean([r['return'] for r in fake_evaluator(a,cfg['selection_seeds'])]) for a in state['archive']]
        np.testing.assert_array_equal(result['best_adjacency'],state['archive'][np.argmax(scores)])

    def test_rng_roundtrip(self):
        rng = np.random.RandomState(5)
        rng.normal(size=3)
        other = restore_rng(rng_json(rng))
        np.testing.assert_array_equal(rng.normal(size=20), other.normal(size=20))

    def test_generation_checkpoint_exact_resume(self):
        cfg = config(True)
        state = search.initialize(261027000, cfg)
        first, rows = search.generation(state, cfg, fake_evaluator)
        expected, expected_rows = search.generation(first, cfg, fake_evaluator)
        with temporary() as tmp:
            folder = Path(tmp)
            search.save_checkpoint(folder, first, rows, None)
            resumed = search.load_checkpoint(folder, cfg)
            actual, actual_rows = search.generation(resumed, cfg, fake_evaluator)
        for key in ("population", "archive"):
            np.testing.assert_array_equal(actual[key], expected[key])
        for key in ("generation", "evaluations", "rng", "history"):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual(actual_rows, expected_rows)

    def test_budget_enforced(self):
        cfg = config(True)
        state = search.initialize(261027000, cfg)
        for _ in range(2): state, _ = search.generation(state, cfg, fake_evaluator)
        with self.assertRaisesRegex(ValueError, "cap exceeded"):
            search.generation(state, cfg, fake_evaluator)

    def test_incomplete_attempt_preserved(self):
        with temporary() as tmp:
            root = Path(tmp)
            old = new_unit(root / "unit")
            write_json(old / "partial.json", {"incomplete": True})
            self.assertIsNone(complete_unit(root / "unit"))
            fresh = new_unit(root / "unit")
            write_json(fresh / "value.json", {"complete": True})
            seal(fresh)
            self.assertEqual(complete_unit(root / "unit"), fresh)
            self.assertTrue((old / "partial.json").exists())

    def test_corruption_rejected(self):
        with temporary() as tmp:
            folder = new_unit(Path(tmp))
            npz(folder / "array.npz", values=np.arange(4))
            seal(folder)
            with (folder / "array.npz").open("ab") as stream: stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity failure"): verify_unit(folder)

    def test_saved_complete_unit_not_recomputed(self):
        cfg = config(True)
        with temporary() as tmp:
            root = Path(tmp)
            folder = new_unit(root / "unit")
            write_json(folder / "value.json", {"kept": 1})
            seal(folder)
            def fail(_): raise AssertionError("Should not execute again")
            self.assertEqual(unit(root, root / "unit", cfg, {}, fail), folder)

    def test_pause_acknowledged_once(self):
        with temporary() as tmp:
            root = Path(tmp)
            (root / "control_requests").mkdir()
            write_json(root / "config.json", config(True))
            request_pause(root, 1)
            state = {"acknowledged_pause": []}
            check_pause(root, state, 0)
            with self.assertRaises(Paused): check_pause(root, state, 1)
            check_pause(root, state, 1)
            self.assertEqual(len(state["acknowledged_pause"]), 1)


class AnalysisTests(unittest.TestCase):
    def test_ridge_handles_constant_and_collinear(self):
        x = np.column_stack((np.ones(30), np.arange(30), np.arange(30)))
        y = np.column_stack((np.arange(30), 2*np.arange(30)))
        model = fit(x, y, 0.01)
        self.assertLess(np.abs(predict(model,x) - y).mean(), 0.1)

    def test_audit_data_cannot_select_alpha_or_fit(self):
        rng = np.random.RandomState(10)
        episodes = []
        for _ in range(10):
            x = rng.normal(size=(12,34))
            y = np.zeros((12,128))
            y[:,-2:] = x[:,:2]
            episodes.append({"features":x,"counts":y})
        before, _ = compare_episodes(episodes, config(True))
        for ep in episodes[6:]: ep["counts"][:,-2:] += 1000
        after, _ = compare_episodes(episodes, config(True))
        for name in FEATURE_SETS:
            self.assertEqual(before[name]["alpha"], after[name]["alpha"])
            self.assertEqual(before[name]["model"], after[name]["model"])

    def test_normalization_raw_records_reproduce_stats(self):
        with temporary() as tmp:
            folder = Path(tmp)
            normalization(folder, config(True))
            saved = read_json(folder / "encoder.json")
            with np.load(folder / "random_policy.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["statistics_observations"].mean(0), saved["mu"])
                np.testing.assert_array_equal(data["statistics_observations"].std(0), saved["sigma"])


if __name__ == "__main__":
    unittest.main()
