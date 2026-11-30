"""Synthetic native compatibility and closed-gate checks, no study truth generated."""

import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .native import commands, rollout, review
from .storage import sealed_request, after_seal
from .score import observed, summarize
from ..e5c_prospective.metrics import trajectory
from ..e5b_path_timing.model import operation
from ..e5_predictive_correction.model import rollout as legacy, operation as legacy_operation, VoltageMemory
from ..e2_m1.environment import capture, clone
from ..e1_m1.common import gym


class Encoder:
    def encode(self, obs):
        return np.full(8, 2.5)


def full_state_prediction(w0, wd, initial, encoder, snapshot, op):
    actor = VoltageMemory(w0, wd, initial, "full_reference")
    env, obs = clone(snapshot)
    rows = {}
    try:
        for wi in range(500-snapshot["wrappers"][0]["fields"]["_elapsed_steps"]):
            before, observation = actor.state(), obs.copy()
            action, counts, trace = actor.forward(encoder.encode(obs)/5., commands(op, wi))
            obs, _, terminated, truncated, _ = env.step(action)
            values = {"observations": observation, "start_v": before, "actions": action, "counts": counts,
                "terminated": terminated, "truncated": truncated, "environment_state_after": np.asarray(env.unwrapped.state), **trace}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if terminated or truncated:
                break
    finally:
        env.close()
    return {key: np.asarray(value) for key, value in rows.items()}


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

    def data(self, op):
        return rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)

    def test_legacy_native_bitwise_compatibility(self):
        for h, delta, tick in ((8, .6, 2), (100, -1.8, 14)):
            a = self.data(operation(0, h, delta, tick))
            b = legacy(self.w0, self.wd, self.initial, Encoder(), self.snapshot, legacy_operation(h, delta, tick), prediction=False)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_arbitrary_windows_and_ticks_full_state_reference(self):
        for wi, tick, delta in ((0, 0, .6), (0, 18, -1.8), (1, 2, .6), (1, 14, -.6), (2, 18, 1.8)):
            op = operation(wi, 100, delta, tick)
            a = self.data(op)
            b = full_state_prediction(self.w0, self.wd, self.initial, Encoder(), self.snapshot, op)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            self.assertTrue(review(a, self.wd, self.initial, Encoder(), self.snapshot, op)["passed"])

    def test_no_operation_independent_reconstruction(self):
        data = self.data(operation())
        quality = review(data, self.wd, self.initial, Encoder(), self.snapshot, operation())
        self.assertFalse(quality["operation_applicable"])
        self.assertEqual(quality["budget_delivered"], 0.)

    def test_schedule_is_single_site_and_released(self):
        op = operation(1, 8, .6, 18)
        self.assertFalse(commands(op, 0).any())
        self.assertEqual(np.count_nonzero(commands(op, 1)), 1)
        self.assertEqual(commands(op, 1)[18, 8], .6)
        self.assertFalse(commands(op, 2).any())

    def test_undelivered_future_operation_is_valid_record(self):
        env = gym.make("CartPole-v1")
        try:
            env.reset(seed=3)
            env.unwrapped.state = np.array([0., 0., .205, .5])
            snapshot = capture(env, np.asarray(env.unwrapped.state, np.float32))
        finally:
            env.close()
        z = np.zeros((128, 128))
        op = operation(19, 8, .6, 2)
        data = rollout(z, z, np.zeros(128), Encoder(), snapshot, op)
        result = review(data, z, np.zeros(128), Encoder(), snapshot, op)
        self.assertFalse(result["operation_delivered"])
        self.assertEqual(len(data["actions"]), 1)

    def test_membrane_state_crosses_windows(self):
        z, initial = np.zeros((128, 128)), np.zeros(128)
        initial[30] = .3
        data = rollout(z, z, initial, Encoder(), self.snapshot, operation())
        self.assertGreater(data["start_v"][1, 30], 0)
        self.assertEqual(data["start_v"][1, 30], data["dense_v_post"][0, -1, 30])

    def test_threshold_and_tie_readout(self):
        z, initial = np.zeros((128, 128)), np.zeros(128)
        initial[30] = .5
        data = rollout(z, z, initial, Encoder(), self.snapshot, operation())
        self.assertTrue(data["dense_spikes"][0, 0, 30])
        self.assertEqual(data["dense_v_post"][0, 0, 30], 0.)
        self.assertFalse(data["actions"].any())

    def test_corrupted_voltage_rejected(self):
        op = operation(1, 8, .6, 2)
        data = self.data(op)
        data["voltage_injection"][1, 2, 8] += .1
        with self.assertRaises(AssertionError):
            review(data, self.wd, self.initial, Encoder(), self.snapshot, op)

    def test_corrupted_action_rejected(self):
        data = self.data(operation())
        data["actions"][0] = 1-data["actions"][0]
        with self.assertRaises(AssertionError):
            review(data, self.wd, self.initial, Encoder(), self.snapshot, operation())

    def test_closed_prediction_gate_blocks_preparation(self):
        with tempfile.TemporaryDirectory() as name:
            assert Path(name).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
            with self.assertRaises(RuntimeError):
                sealed_request(Path(name))

    def test_failure_at_time_limit_remains_failure(self):
        env = gym.make("CartPole-v1")
        try:
            env.reset(seed=3)
            env.unwrapped.state = np.array([0., 0., .205, .5])
            env._elapsed_steps = 499
            snapshot = capture(env, np.asarray(env.unwrapped.state, np.float32))
        finally:
            env.close()
        z = np.zeros((128, 128))
        data = rollout(z, z, np.zeros(128), Encoder(), snapshot, operation())
        self.assertTrue(data["truncated"][-1] and data["terminated"][-1])
        self.assertTrue(observed(data)["failure"])
        self.assertTrue(review(data, z, np.zeros(128), Encoder(), snapshot, operation())["passed"])

    def test_score_summary_is_json_serializable(self):
        data = self.data(operation())
        row = {**trajectory(data["actions"], data["actions"], False, False, None),
            "whole_output_spikes_exact": np.array_equal(data["dense_spikes"], data["dense_spikes"]),
            "operation_applicable": False, "operation_delivered": False}
        self.assertEqual(summarize([row])["whole_actions_exact"], 1)
        json.dumps(summarize([row]))

    def test_start_must_follow_seal(self):
        plan = {"prediction_seal_utc": "2026-10-30T06:00:00+00:00"}
        after_seal(plan, "2026-10-30T06:00:01+00:00")
        with self.assertRaises(AssertionError):
            after_seal(plan, "2026-10-30T05:59:59+00:00")

    def test_true_future_input_cannot_be_supplied(self):
        with self.assertRaises(TypeError):
            rollout(self.w0, self.wd, self.initial, Encoder(), self.snapshot, operation(), replay=np.zeros((3, 4)))


def startup_checks():
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": result.testsRun, "study_truth_generated": 0, "log": stream.getvalue()}
