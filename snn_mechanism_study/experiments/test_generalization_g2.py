"""Logic-only tests; numerical windows are separately charged by preflight."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .generalization_g2_core import initial_state, recipient, checkpoint, natural_arrays, metrics, NEURAL_FIELDS
from .generalization_g2_budget import BranchBudget


class StateTests(unittest.TestCase):
    def setUp(self):
        self.a = np.arange(128, dtype=float)/100
        self.b = -self.a-.01

    def test_four_full_crosses(self):
        for role in ("E0_H0", "ED_H0"):
            np.testing.assert_array_equal(initial_state(self.a, self.b, role), self.a)
        for role in ("E0_HD", "ED_HD"):
            np.testing.assert_array_equal(initial_state(self.a, self.b, role), self.b)

    def test_layer_masks(self):
        for role, sl in (("input_only_donor", slice(0, 8)), ("hidden_only_donor", slice(8, 126)),
                         ("output_only_donor", slice(126, 128))):
            expected = self.b.copy()
            expected[sl] = self.a[sl]
            np.testing.assert_array_equal(initial_state(self.a, self.b, role), expected)

    def test_reverse_equal_magnitude(self):
        h = initial_state(self.a, self.b, "hidden_only_donor")-self.b
        n = initial_state(self.a, self.b, "negative_hidden_difference")-self.b
        np.testing.assert_allclose(h, -n, rtol=0, atol=1e-15)
        self.assertAlmostEqual(float(abs(h).sum()), float(abs(n).sum()))

    def test_no_clipping(self):
        result = initial_state(self.a*100, self.b, "negative_hidden_difference")
        self.assertLess(result.min(), -100)

    def test_no_alias(self):
        x = initial_state(self.a, self.b, "ED_H0")
        x[:] = 42
        self.assertNotEqual(self.a[0], 42)

    def test_bad_states(self):
        for a in (np.zeros(127), np.full(128, np.nan)):
            with self.assertRaises(ValueError): initial_state(a, self.b, "ED_H0")

    def test_unknown_roles(self):
        with self.assertRaises(ValueError): initial_state(self.a, self.b, "clear")
        with self.assertRaises(ValueError): recipient("unknown")

    def test_recipient(self):
        self.assertEqual(recipient("E0_HD"), "E0")
        self.assertEqual(recipient("input_only_donor"), "ED")


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(actions=np.zeros(90, dtype=np.uint8), elapsed_steps=np.arange(90),
            terminated=np.zeros(90, bool), truncated=np.zeros(90, bool),
            environment_states=np.arange(360).reshape(90, 4)/10000.)
        self.source["observations"] = self.source["environment_states"].astype(np.float32)
        self.base = dict(state=[0.]*4, observation=[0.]*4, environment_rng={"state": {"x": 123}},
            wrappers=[dict(class_="TimeLimit")])
        self.base["wrappers"] = [{"class": "TimeLimit", "fields": {"_elapsed_steps": 0, "_max_episode_steps": 500}},
            {"class": "PassiveEnvChecker", "fields": {"checked_step": False}}]

    def test_exact_clock_and_observation(self):
        cp = checkpoint(self.base, self.source, 80)
        self.assertEqual(cp["wrappers"][0]["fields"]["_elapsed_steps"], 80)
        self.assertEqual(cp["state"], self.source["environment_states"][80].tolist())
        self.assertTrue(cp["wrappers"][1]["fields"]["checked_step"])

    def test_no_rng_or_base_mutation(self):
        old = deepcopy(self.base)
        cp = checkpoint(self.base, self.source, 20)
        self.assertEqual(cp["environment_rng"], old["environment_rng"])
        self.assertEqual(self.base, old)

    def test_ended_donor(self):
        with self.assertRaises(ValueError): checkpoint(self.base, self.source, 90)
        self.source["terminated"][10] = True
        with self.assertRaises(ValueError): checkpoint(self.base, self.source, 20)

    def test_bad_clock(self):
        self.source["elapsed_steps"][20] = 0
        with self.assertRaises(AssertionError): checkpoint(self.base, self.source, 20)

    def test_observation_mismatch(self):
        self.source["observations"][20, 0] += 1
        with self.assertRaises(AssertionError): checkpoint(self.base, self.source, 20)

    def test_fixed_prefix_truncation(self):
        source = {k: np.arange(27) for k in NEURAL_FIELDS}
        source["terminated"] = np.zeros(27, bool)
        self.assertEqual(set(natural_arrays(source, 20, "fixed_input")), set(NEURAL_FIELDS))
        self.assertEqual(len(natural_arrays(source, 20, "fixed_input")["actions"]), 7)
        self.assertEqual(len(natural_arrays(source, 2, "fixed_input")["actions"]), 20)
        self.assertIn("terminated", natural_arrays(source, 20, "closed_loop"))

    def test_step500_physical_failure(self):
        data = dict(actions=np.zeros(480), terminated=np.r_[np.zeros(479, bool), True],
            truncated=np.r_[np.zeros(479, bool), True], environment_state_after=np.tile([2.5, 0, 0, 0], (480, 1)),
            cart_margin=np.zeros(480), pole_margin=np.ones(480))
        m = metrics(data, "closed_loop", 20)
        self.assertEqual(m["end_elapsed_steps"], 500)
        self.assertTrue(m["failed"])
        self.assertFalse(m["completed"])


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(__file__).resolve().parents[1]/"_test_scratch/generalization_g2"
        self.parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=self.parent)
        self.root = Path(self.temp.name).resolve()
        assert self.root.is_relative_to(self.parent.resolve())

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve())
        self.temp.cleanup()

    def test_native_limits_and_retry_charge(self):
        b = BranchBudget(self.root, "truth")
        b.reserve("x", {"a": 1}, "engineering")
        b.reserve("x", {"a": 1}, "engineering")
        self.assertEqual(b.counts()["engineering"], 1)
        self.assertEqual(b.counts()["retry"], 1)
        self.assertEqual(b.counts()["cap"], 408)
        self.assertEqual(BranchBudget(self.root, "truth").counts(), b.counts())

    def test_identity_immutable(self):
        b = BranchBudget(self.root, "forecasts")
        b.reserve("x", {"a": 1}, "primary")
        with self.assertRaises(ValueError): b.reserve("x", {"a": 2}, "primary")
        with self.assertRaises(ValueError): b.reserve("x", {"a": 1}, "repeat")

    def test_forecast_no_native_engineering(self):
        b = BranchBudget(self.root, "forecasts")
        self.assertEqual(b.counts()["cap"], 592)
        with self.assertRaises(ValueError): b.reserve("x", {}, "engineering")

    def test_repeat_limit(self):
        b = BranchBudget(self.root, "forecasts")
        for i in range(8): b.reserve(str(i), {}, "repeat")
        with self.assertRaises(ValueError): b.reserve("ninth", {}, "repeat")

    def test_truth_gate_precedes_rollout(self):
        from .generalization_g2_run import run_phase
        from unittest.mock import patch
        with patch("snn_mechanism_study.experiments.generalization_g2_run.verify", return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_g2_run.rollout") as forward:
            with self.assertRaises(ValueError): run_phase(self.root, "truth")
            forward.assert_not_called()


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(observations=np.zeros((1, 4), np.float32), encoded_drive=np.zeros((1, 8)),
            preclip_z=np.zeros((1, 4)), clipped_coordinate_mask=np.zeros((1, 4), bool),
            start_v=np.zeros((1, 128)), window_final_v=np.zeros((1, 128)),
            threshold_pre=np.zeros((1, 20, 128)), spikes_packed=np.zeros((1, 20, 16), np.uint8),
            counts=np.zeros((1, 128), np.uint8), actions=np.zeros(1, np.uint8))
        self.encoder = dict(mu=[0.]*4, sigma=[1.]*4, clip=3., input_gain=8.)

    def test_saved_equations_without_forward(self):
        from .generalization_g2_review import audit
        self.assertEqual(audit(self.data, np.zeros(128), np.zeros((128, 128)), self.encoder,
            dict(mode="fixed_input"), {}), (0., 0.))

    def test_saved_initial_identity_required(self):
        from .generalization_g2_review import audit
        with self.assertRaises(AssertionError):
            audit(self.data, np.ones(128), np.zeros((128, 128)), self.encoder, dict(mode="fixed_input"), {})


if __name__ == "__main__":
    unittest.main()
