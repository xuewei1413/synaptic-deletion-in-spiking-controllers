"""Engineering fixtures only; no new study treatments are sampled or executed."""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import (
    np, gym, STUDY, new_unit, seal, write_json, sha256,
)
from snn_mechanism_study.experiments.e1_m1.test_e1 import fixture
from snn_mechanism_study.experiments.e1_m1.dynamics import window, features
from snn_mechanism_study.experiments.e1_state_metrics.features import extract
from .environment import capture, clone, reconstruct
from .snapshots import build
from .dynamics import simulate, phase_states
from .validation import compare_sham
from .storage import execute_case, prior_failure
from .run import request_pause, check_pause, Paused
from .reporting import byte_model


@lru_cache(maxsize=1)
def neural_fixture():
    _, sc, adjacency, encoder = fixture()
    from snn_mechanism_study.experiments.e1_m1.common import UnifiedSNNController
    w = UnifiedSNNController(sc, adjacency, encoder).W
    observations = np.random.RandomState(261027550).normal(scale=0.2, size=(220, 4)).astype(np.float32)
    arrays = {key: [] for key in ("observations", "start_v", "features", "v_pre", "v_post", "synaptic", "spikes", "counts", "actions")}
    v, previous, rates = np.zeros(128), np.zeros(128), np.zeros((2, 128))
    for obs in observations:
        arrays["observations"].append(obs)
        arrays["start_v"].append(v.copy())
        arrays["features"].append(features(obs, encoder, v, previous, rates, sc))
        action, count, v, trace = window(w, encoder, v, obs, True, rates)
        arrays["counts"].append(count)
        arrays["actions"].append(action)
        for key, value in trace.items():
            arrays[key].append(value)
        previous = count
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    arrays["environment_states"] = np.zeros((220, 4))
    return sc, encoder, w, arrays


def physics_fixture():
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=261027551)
    arrays = {key: [] for key in ("observations", "environment_states", "elapsed_steps", "actions", "next_observations", "rewards", "terminated", "truncated")}
    rngs = []
    for _ in range(32):
        arrays["observations"].append(obs.copy())
        arrays["environment_states"].append(np.asarray(env.unwrapped.state).copy())
        arrays["elapsed_steps"].append(env._elapsed_steps)
        rngs.append(env.unwrapped.np_random.bit_generator.state)
        action = int(obs[2] + 0.5 * obs[3] + 0.05 * obs[0] + 0.1 * obs[1] > 0)
        arrays["actions"].append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        for key, value in (("next_observations", obs.copy()), ("rewards", reward), ("terminated", terminated), ("truncated", truncated)):
            arrays[key].append(value)
        if terminated or truncated:
            raise AssertionError("Engineering prefix unexpectedly ended")
    env.close()
    return {key: np.asarray(value) for key, value in arrays.items()}, {"episode_seed": 261027551, "environment_rng_before": rngs}


def branch_fixture():
    sc, encoder, w, _ = neural_fixture()
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=261027552)
    env._elapsed_steps = 20
    snapshot = capture(env, obs)
    env.close()
    initial = {"v": np.zeros(128), "previous_counts": np.zeros(128), "filters": np.zeros((2, 128)),
               "previous_spikes": np.zeros(128), "window_counts": np.zeros(128)}
    return sc, encoder, w, snapshot, initial


class EnvironmentTests(unittest.TestCase):
    def test_snapshot_clone_exact(self):
        arrays, meta = physics_fixture()
        snapshot = reconstruct(arrays, meta, 20)
        env, obs = clone(snapshot)
        try:
            self.assertEqual(capture(env, obs), snapshot)
        finally:
            env.close()

    def test_recovered_continuation_matches_source(self):
        arrays, meta = physics_fixture()
        env, obs = clone(reconstruct(arrays, meta, 20))
        try:
            for j in range(20, 32):
                np.testing.assert_array_equal(obs, arrays["observations"][j])
                obs, reward, terminated, truncated, _ = env.step(int(arrays["actions"][j]))
                np.testing.assert_array_equal(obs, arrays["next_observations"][j])
                self.assertEqual((reward, terminated, truncated), (arrays["rewards"][j], arrays["terminated"][j], arrays["truncated"][j]))
        finally:
            env.close()

    def test_same_reset_seed_is_not_mid_episode_copy(self):
        arrays, meta = physics_fixture()
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=meta["episode_seed"])
        try:
            self.assertFalse(np.array_equal(obs, arrays["observations"][20]))
        finally:
            env.close()

    def test_json_roundtrip_preserves_snapshot(self):
        arrays, meta = physics_fixture()
        snapshot = json.loads(json.dumps(reconstruct(arrays, meta, 20)))
        env, obs = clone(snapshot)
        try:
            self.assertEqual(capture(env, obs), snapshot)
        finally:
            env.close()

    def test_clones_do_not_share_state_arrays(self):
        _, _, _, snapshot, _ = branch_fixture()
        a, _ = clone(snapshot)
        b, _ = clone(snapshot)
        try:
            before = b.unwrapped.state.copy()
            a.step(0)
            np.testing.assert_array_equal(b.unwrapped.state, before)
            np.testing.assert_array_equal(snapshot["state"], before)
        finally:
            a.close()
            b.close()

    def test_space_rng_independence(self):
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=27)
        env.action_space.seed(28)
        snapshot = capture(env, obs)
        env.close()
        a, _ = clone(snapshot)
        b, obs_b = clone(snapshot)
        try:
            before = capture(b, obs_b)
            for _ in range(10):
                a.action_space.sample()
            self.assertEqual(capture(b, obs_b), before)
            self.assertIsNot(a.action_space.np_random, b.action_space.np_random)
        finally:
            a.close()
            b.close()

    def test_uninitialized_space_rng_is_not_initialized(self):
        _, _, _, snapshot, _ = branch_fixture()
        self.assertFalse(snapshot["action_space_rng"]["initialized"])
        env, obs = clone(snapshot)
        try:
            self.assertFalse(capture(env, obs)["action_space_rng"]["initialized"])
        finally:
            env.close()

    def test_time_limit_clock_preserved(self):
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=31)
        env._elapsed_steps = 499
        snapshot = capture(env, obs)
        env.close()
        env, _ = clone(snapshot)
        try:
            _, _, _, truncated, _ = env.step(0)
            self.assertTrue(truncated)
            self.assertEqual(env._elapsed_steps, 500)
        finally:
            env.close()

    def test_parameter_change_rejected(self):
        _, _, _, snapshot, _ = branch_fixture()
        snapshot["parameters"]["gravity"] += 1
        with self.assertRaisesRegex(ValueError, "parameter"):
            clone(snapshot)

    def test_unknown_wrapper_rejected(self):
        env = gym.Wrapper(gym.make("CartPole-v1"))
        obs, _ = env.reset(seed=1)
        try:
            with self.assertRaisesRegex(ValueError, "wrapper"):
                capture(env, obs)
        finally:
            env.close()

    def test_float64_observation_not_substituted(self):
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=1)
        try:
            with self.assertRaisesRegex(ValueError, "float32"):
                capture(env, obs.astype(float))
        finally:
            env.close()

    def test_ended_snapshot_rejected(self):
        _, _, _, snapshot, _ = branch_fixture()
        snapshot["steps_beyond_terminated"] = 0
        with self.assertRaisesRegex(ValueError, "Ended"):
            clone(snapshot)


class NeuralTests(unittest.TestCase):
    def snapshot(self, a=20):
        sc, encoder, weights, arrays = neural_fixture()
        anchor = {"completed_environment_steps": a, "decision_index_zero_based": a}
        with patch("snn_mechanism_study.experiments.e2_m1.snapshots.reconstruct", return_value={"state": [0., 0., 0., 0.], "wrappers": [{"fields": {"_elapsed_steps": a}}]}):
            initial, environment = build(arrays, {}, anchor, sc, encoder)
        return sc, encoder, weights, arrays, anchor, initial, environment

    def test_filters_reconstructed_from_full_past(self):
        sc, encoder, _, arrays, _, initial, _ = self.snapshot(200)
        value = features(arrays["observations"][200], encoder, initial["v"], initial["previous_counts"], initial["filters"], sc)
        np.testing.assert_array_equal(value, arrays["features"][200])

    def test_boundary_flags_clear_but_voltage_preserved(self):
        _, _, _, arrays, _, initial, _ = self.snapshot()
        np.testing.assert_array_equal(initial["previous_spikes"], 0)
        np.testing.assert_array_equal(initial["window_counts"], 0)
        np.testing.assert_array_equal(initial["v"], arrays["start_v"][20])
        np.testing.assert_array_equal(initial["source_previous_terminal_spikes"], arrays["spikes"][19, -1])

    def test_fixed_input_reproduces_native_neural_response(self):
        sc, encoder, w, arrays, anchor, initial, environment = self.snapshot()
        data, ending = simulate(w, encoder, sc, environment, initial, "fixed_input", arrays["observations"][20:26])
        self.assertTrue(compare_sham(data, ending, arrays, {}, anchor, "fixed_input", sc)["passed"])

    def test_midwindow_feature_timing_matches_frozen_extractor(self):
        sc, encoder, w, arrays, _, initial, environment = self.snapshot()
        data, _ = simulate(w, encoder, sc, environment, initial, "fixed_input", arrays["observations"][20:26])
        for i, phase in enumerate((1, 5, 15)):
            expected = extract(arrays, sc, phase)
            np.testing.assert_allclose(data["phase_features"][:, i], expected["features"][20:26], rtol=0, atol=1e-13)

    def test_fixed_input_never_advances_environment(self):
        sc, encoder, w, arrays, _, initial, environment = self.snapshot()
        with patch("snn_mechanism_study.experiments.e2_m1.dynamics.clone", side_effect=AssertionError("must not clone")):
            data, ending = simulate(w, encoder, sc, environment, initial, "fixed_input", arrays["observations"][20:26])
        self.assertNotIn("rewards", data)
        self.assertIsNone(ending["y100"])

    def test_closed_loop_rejects_future_replay_sequence(self):
        sc, encoder, w, snapshot, initial = branch_fixture()
        with self.assertRaisesRegex(ValueError, "cannot consume"):
            simulate(w, encoder, sc, snapshot, initial, "closed_loop", np.zeros((6, 4)))

    def test_recording_does_not_change_closed_loop(self):
        sc, encoder, w, snapshot, initial = branch_fixture()
        before = {key: value.copy() for key, value in initial.items()}
        first, a = simulate(w, encoder, sc, snapshot, initial, "closed_loop", record=True)
        second, b = simulate(w, encoder, sc, snapshot, initial, "closed_loop", record=False)
        for key in ("observations", "counts", "actions", "window_final_v", "environment_state_after", "rewards", "terminated", "truncated"):
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(a["environment_rng_before"], b["environment_rng_before"])
        for key in initial:
            np.testing.assert_array_equal(initial[key], before[key])

    def test_natural_termination_stops_without_padding(self):
        sc, encoder, w, snapshot, initial = branch_fixture()
        snapshot["state"] = [2.39, 2., 0., 0.]
        snapshot["observation"] = np.asarray(snapshot["state"], dtype=np.float32).tolist()
        data, ending = simulate(w, encoder, sc, snapshot, initial, "closed_loop")
        self.assertEqual(len(data["actions"]), 1)
        self.assertTrue(data["terminated"][0])
        self.assertEqual(ending["y100"], 0.01)

    def test_closed_loop_reaches_absolute_time_limit(self):
        sc, encoder, w, snapshot, initial = branch_fixture()
        snapshot["wrappers"][0]["fields"]["_elapsed_steps"] = 499
        data, ending = simulate(w, encoder, sc, snapshot, initial, "closed_loop")
        self.assertEqual(len(data["actions"]), 1)
        self.assertTrue(data["truncated"][0])
        self.assertEqual(ending["elapsed_steps_end"], 500)

    def test_bad_boundary_state_rejected(self):
        sc, encoder, w, snapshot, initial = branch_fixture()
        initial["previous_spikes"][8] = 1
        with self.assertRaisesRegex(ValueError, "boundary"):
            simulate(w, encoder, sc, snapshot, initial, "closed_loop")

    def test_wrong_stimulus_length_rejected(self):
        sc, encoder, w, snapshot, initial = branch_fixture()
        with self.assertRaisesRegex(ValueError, "six"):
            simulate(w, encoder, sc, snapshot, initial, "fixed_input", np.zeros((5, 4)))

    def test_raw_byte_model_matches_saved_arrays(self):
        sc, encoder, w, arrays, _, initial, environment = self.snapshot()
        data, _ = simulate(w, encoder, sc, environment, initial, "fixed_input", arrays["observations"][20:26])
        model = byte_model(data)
        self.assertEqual(sum(v.nbytes for v in data.values()), 6 * (model["per_window"] + model["per_dense_window"]))

    def test_sparse_tail_retains_phases_and_full_trace_fingerprints(self):
        sc, encoder, _, snapshot, initial = branch_fixture()
        snapshot["wrappers"][0]["fields"]["_elapsed_steps"] = 398
        class FixtureEnv:
            def __init__(self):
                self.unwrapped = self
                self.state = np.zeros(4)
                self.np_random = np.random.default_rng(42)
                self._elapsed_steps = 398
                self.steps_beyond_terminated = None
            def step(self, action):
                self._elapsed_steps += 1
                return np.zeros(4, dtype=np.float32), 1., False, self._elapsed_steps >= 500, {}
            def close(self):
                pass
        with patch("snn_mechanism_study.experiments.e2_m1.dynamics.clone", return_value=(FixtureEnv(), np.zeros(4, dtype=np.float32))):
            data, ending = simulate(np.zeros((128, 128)), encoder, sc, snapshot, initial, "closed_loop")
        self.assertEqual(len(data["actions"]), 102)
        self.assertEqual(len(data["dense_spikes"]), 100)
        self.assertEqual(data["phase_v"].shape, (102, 3, 128))
        self.assertEqual(data["trace_sha256"].shape, (102, 4))
        self.assertEqual(ending["y100"], 1)


class StorageTests(unittest.TestCase):
    def temporary(self):
        parent = STUDY / "results/_test_e2_sham"
        parent.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(dir=parent)

    def test_treatment_entry_rejected(self):
        case = {"id": "fixture", "variant": "deletion", "deletion_count": 1}
        with self.temporary() as tmp:
            with self.assertRaisesRegex(ValueError, "zero-deletion"):
                execute_case(Path(tmp), {"cases": [case]}, case)

    def test_unregistered_case_rejected(self):
        with self.temporary() as tmp:
            with self.assertRaisesRegex(ValueError, "registered"):
                execute_case(Path(tmp), {"cases": []}, {"id": "fixture"})

    def test_complete_branch_reused_without_execution(self):
        case = {"id": "fixture", "variant": "sham", "deletion_count": 0}
        with self.temporary() as tmp:
            root = Path(tmp)
            unit = new_unit(root / "branches" / case["id"])
            write_json(unit / "case.json", case)
            seal(unit)
            expected = sha256(unit / "completion.json")
            with patch("snn_mechanism_study.experiments.e2_m1.storage.simulate", side_effect=AssertionError("must reuse")):
                actual, reused = execute_case(root, {"cases": [case]}, case)
            self.assertEqual(actual, unit)
            self.assertTrue(reused)
            self.assertEqual(sha256(unit / "completion.json"), expected)

    def test_saved_identity_mismatch_rejected(self):
        case = {"id": "fixture", "variant": "sham", "deletion_count": 0}
        with self.temporary() as tmp:
            root = Path(tmp)
            unit = new_unit(root / "branches" / case["id"])
            write_json(unit / "case.json", {**case, "id": "different"})
            seal(unit)
            with self.assertRaisesRegex(ValueError, "identity"):
                execute_case(root, {"cases": [case]}, case)

    def test_prior_failure_blocks_automatic_retry(self):
        with self.temporary() as tmp:
            parent = Path(tmp)
            unit = new_unit(parent)
            write_json(unit / "failure.json", {"fixture": True})
            with self.assertRaisesRegex(ValueError, "Prior quality failure"):
                prior_failure(parent)

    def test_pause_acknowledged_once(self):
        with self.temporary() as tmp:
            root = Path(tmp)
            (root / "control_requests").mkdir()
            write_json(root / "plan.json", {"development": True})
            request_pause(root, 1)
            state = {"completed_branches": 0, "acknowledged_requests": []}
            check_pause(root, state)
            state["completed_branches"] = 1
            with self.assertRaises(Paused):
                check_pause(root, state)
            check_pause(root, state)
            self.assertEqual(len(state["acknowledged_requests"]), 1)


if __name__ == "__main__":
    unittest.main()
