"""Synthetic engineering checks; no new biological/native experimental truth."""

import io
import unittest
from pathlib import Path
import numpy as np
from .model import operation, restore, resume_window, continuation, TRACE
from .checks import check, path_ledger
from .policy import screen, shortlist
from ..e5_predictive_correction.model import rollout, operation as old_operation
from ..e2_m1.environment import capture
from ..e1_m1.common import gym


class Encoder:
    def encode(self, observation):
        return np.full(8, 2.5)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(17605)
        signs = np.ones(128)
        signs[88:] = -1
        cls.w0 = (rng.random((128, 128)) < .12) * (.6 * signs[None, :])
        np.fill_diagonal(cls.w0, 0)
        cls.w0[:, 126:] = 0
        cls.wd = cls.w0.copy()
        cls.wd[8:32, 8:32] = 0
        cls.initial = rng.normal(0, .2, 128)
        env = gym.make("CartPole-v1")
        try:
            obs, _ = env.reset(seed=0)
            env._elapsed_steps = 497
            cls.snapshot = capture(env, obs)
        finally:
            env.close()
        cls.enc = Encoder()
        cls.base = rollout(cls.w0, cls.wd, cls.initial, cls.enc, cls.snapshot, old_operation())

    def candidate(self, window=1, tick=10):
        for h in range(8, 126):
            if not self.wd[126:, h].any():
                continue
            for delta in (-1.8, -.6, .6, 1.8):
                if (self.base["dense_v_pre"][window, tick, h] + delta >= .4) != self.base["dense_spikes"][window, tick, h]:
                    return operation(window, h, delta, tick)
        raise AssertionError("Synthetic fixture has no eligible spike change")

    def test_operation_bounds(self):
        for args in ((None, None, .6, None), (20, 8, .6, 2), (1, 126, .6, 2),
                     (1, 8, .7, 2), (1, 8, .6, 19), (1, 8, float("nan"), 2)):
            with self.assertRaises(ValueError):
                operation(*args)

    def test_checkpoint_every_tick_and_boundary(self):
        for wi in range(len(self.base["actions"])):
            for tick in range(20):
                actor = restore(self.w0, self.wd, self.initial, self.base, wi, tick)
                expected = self.base["effective_v_post"][wi, tick-1] if tick else self.base["start_v"][wi]
                np.testing.assert_array_equal(actor.state(), expected)

    def test_no_op_window_replay_all_fields(self):
        for wi in range(len(self.base["actions"])):
            local, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, wi, operation())
            self.assertTrue(path_ledger(local, self.base, wi, operation(), self.wd)["no_op_bitwise_exact"])
            self.assertTrue(check(local, self.w0, self.wd, self.initial, self.enc, self.snapshot,
                                  operation(), self.base, wi)["passed"])

    def test_causal_prefix_and_direct_output_ledger(self):
        op = self.candidate()
        data, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, op["window"], op)
        self.assertTrue(path_ledger(data, self.base, op["window"], op, self.wd)["prefix_exact"])
        self.assertTrue(check(data, self.w0, self.wd, self.initial, self.enc, self.snapshot, op, self.base, op["window"])["passed"])

    def test_late_tick_keeps_counts_before_fork(self):
        op = self.candidate(1, 18)
        data, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, 1, op)
        np.testing.assert_array_equal(data["dense_spikes"][0, :18], self.base["dense_spikes"][1, :18])
        np.testing.assert_array_equal(data["counts"][0], data["dense_spikes"][0].sum(axis=0))
        self.assertTrue(path_ledger(data, self.base, 1, op, self.wd)["passed"])

    def test_missing_memory_is_detected(self):
        wi = 1
        broken = {k: v.copy() for k, v in self.base.items()}
        j = next(j for j in range(8, 126) if not broken["base_correction_mask"][0, 19, j])
        broken["memory_mask"][0, 19, j] = True
        broken["memory_after"][0, 19, j] = .125
        expected = broken["reference_post"][0, 19, j] + .125
        broken["effective_v_post"][0, 19, j] = expected
        broken["start_v"][1, j] = expected
        restore(self.w0, self.wd, self.initial, broken, wi)
        broken["memory_after"][wi-1, 19] = 0
        with self.assertRaises(AssertionError):
            restore(self.w0, self.wd, self.initial, broken, wi)

    def test_zero_continuation_matches_original_closed_forecast(self):
        local, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, 1, operation())
        data = continuation(self.w0, self.wd, self.initial, self.enc, self.snapshot, self.base,
                            local, operation(1, 8, .6, 18))
        for key in self.base:
            np.testing.assert_array_equal(data[key], self.base[key])

    def test_core_and_memory_overlap_rejected(self):
        broken = {k: v.copy() for k, v in self.base.items()}
        j = next(j for j in range(8, 126) if broken["base_correction_mask"][0, 19, j])
        broken["memory_mask"][0, 19, j] = True
        with self.assertRaises(AssertionError):
            restore(self.w0, self.wd, self.initial, broken, 1)

    def test_continuation_uses_own_environment_and_full_state(self):
        op = self.candidate(1, 2)
        local, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, 1, op)
        data = continuation(self.w0, self.wd, self.initial, self.enc, self.snapshot, self.base, local, op)
        self.assertTrue(check(data, self.w0, self.wd, self.initial, self.enc, self.snapshot, op)["passed"])
        for key in self.base:
            np.testing.assert_array_equal(data[key][:1], self.base[key][:1])

    def test_zero_suffix_restore_and_spike_flags_reset(self):
        # Use a no-op local window to test post-window continuation without extra search.
        local, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, 1, operation())
        actor = restore(self.w0, self.wd, self.initial, local, 1)
        action, counts, trace = actor.forward(self.enc.encode(self.base["observations"][2])/5., np.zeros((20, 128)))
        self.assertEqual(action, self.base["actions"][2])
        np.testing.assert_array_equal(counts, self.base["counts"][2])
        for key in TRACE:
            np.testing.assert_array_equal(trace[key], self.base[key][2])

    def test_corrupted_injection_is_detected(self):
        op = self.candidate()
        data, _ = resume_window(self.w0, self.wd, self.initial, self.enc, self.base, 1, op)
        data["voltage_injection"][0, op["tick"], op["target"]] += .1
        with self.assertRaises(AssertionError):
            check(data, self.w0, self.wd, self.initial, self.enc, self.snapshot, op, self.base, 1)

    def test_screen_is_deterministic_bounded_and_preserves_empty_strata(self):
        wd = np.zeros((128, 128))
        wd[126, 8], wd[127, 100] = .6, -.6
        pre = np.full((20, 20, 128), .39)
        pre[:, :, 126], pre[:, :, 127] = .1, .5
        base = {"actions": np.ones(20, int), "counts": np.zeros((20, 128), int),
            "dense_v_pre": pre, "dense_spikes": pre >= .4}
        base["counts"][:, 127] = 1
        group = {"targets": [{"node": 8}, {"node": 100}]}
        a = screen(group, wd, base)
        b = screen(group, wd, base)
        self.assertEqual(a, b)
        self.assertLessEqual(a["single_window_calls"], 64)
        self.assertEqual(a["single_window_calls"], len(a["candidates"]) + len(a["replay_windows"]))
        self.assertTrue(all(s["selected"] <= 4 for s in a["strata"]))
        self.assertTrue(any(s["surrogate_count"] == 0 for s in a["strata"]))
        self.assertEqual({c["type"] for c in a["candidates"]}, {"E", "I"})
        self.assertTrue(all(c["operation"]["window"] != 0 or c["operation"]["tick"] not in (2, 14) for c in a["candidates"]))

    def test_shortlist_cannot_refill_from_other_bands(self):
        candidates = [{"operation": operation(0, 8+i, .6, 18-i), "band": 0,
                       "type": "E" if i < 2 else "I", "action_changed": True} for i in range(4)]
        candidates.append({"operation": operation(5, 40, .6, 18), "band": 1, "type": "E", "action_changed": False})
        result = shortlist(candidates)
        self.assertEqual(len(result), 2)
        self.assertEqual([x["type"] for x in result], ["E", "I"])

    def test_no_native_truth_entry_point(self):
        here = Path(__file__).parent
        self.assertNotIn('"truth",', (here / "run.py").read_text(encoding="utf-8"))
        self.assertNotIn("prediction=False", (here / "model.py").read_text(encoding="utf-8"))


def startup_checks():
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": result.testsRun, "native_truth": 0, "log": stream.getvalue()}


if __name__ == "__main__":
    print(startup_checks())
