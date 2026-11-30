"""Logic-only tests; numerical fixture calls are separately budgeted by preflight."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .generalization_g1_core import transformed_state, transformed_snapshot, equal_arrays, spikes, SIGNS
from .generalization_g1_budget import BranchBudget
from .generalization_g1_run import prediction_gate
from .generalization_g1_review import audit_native, env_after

SCRATCH = Path(__file__).resolve().parents[1] / "_test_scratch/generalization_g1"


class G1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
    @staticmethod
    def saved_zero_window():
        states = np.zeros((1, 4))
        actions = np.zeros(1, np.uint8)
        after = env_after(states, actions)
        return dict(threshold_pre=np.zeros((1,20,128)), spikes_packed=np.zeros((1,20,16),np.uint8),
            start_v=np.zeros((1,128)), window_final_v=np.zeros((1,128)), counts=np.zeros((1,128),np.uint8),
            actions=actions, observations=states.astype(np.float32), next_observations=after.astype(np.float32),
            environment_states=states, environment_state_after=after, preclip_z=np.zeros((1,4)),
            encoded_drive=np.zeros((1,8)), clipped_coordinate_mask=np.zeros((1,4),bool),
            elapsed_steps=np.zeros(1,int), rewards=np.ones(1), terminated=np.zeros(1,bool),truncated=np.zeros(1,bool))

    def test_read_only_audit_zero_case(self):
        result=audit_native(self.saved_zero_window(),np.zeros((128,128)),
            dict(mu=[0]*4,sigma=[1]*4,clip=3,input_gain=8),require_end=False)
        self.assertEqual(result["native_residual"],0)
        self.assertEqual(result["environment_residual"],0)

    def test_read_only_audit_rejects_spike_corruption(self):
        data=self.saved_zero_window()
        data["spikes_packed"][0,0,0]=1
        with self.assertRaises(AssertionError):
            audit_native(data,np.zeros((128,128)),dict(mu=[0]*4,sigma=[1]*4,clip=3,input_gain=8),require_end=False)

    def test_read_only_audit_rejects_counter_corruption(self):
        data=self.saved_zero_window()
        data["counts"][0,126]=1
        with self.assertRaises(AssertionError):
            audit_native(data,np.zeros((128,128)),dict(mu=[0]*4,sigma=[1]*4,clip=3,input_gain=8),require_end=False)

    def test_balanced_signs(self):
        signs = np.array([SIGNS[i % 8] for i in range(16)])
        np.testing.assert_array_equal((signs == 1).sum(axis=0), [8, 8, 8])

    def test_native_distribution_sign_stratified(self):
        raw = np.array([.01, -.02, .03, -.04])
        for i in range(16):
            v = transformed_state(raw, i, "D0")
            self.assertEqual(v[0], raw[0])
            np.testing.assert_array_equal(np.abs(v[1:]), np.abs(raw[1:]))
            np.testing.assert_array_equal(np.sign(v[1:]), SIGNS[i % 8])

    def test_single_factor_only(self):
        raw = np.array([.01, -.02, .03, -.04])
        baseline = transformed_state(raw, 4, "D0")
        for name, idx in (("Dtheta", 2), ("Domega", 3), ("Dv", 1)):
            v = transformed_state(raw, 4, name)
            self.assertTrue(.06 <= abs(v[idx]) <= .10)
            self.assertEqual(list(np.flatnonzero(v != baseline)), [idx])

    def test_holdout_rejected(self):
        with self.assertRaises(ValueError):
            transformed_state(np.zeros(4), 0, "DC")

    def test_non_native_base_rejected(self):
        with self.assertRaises(ValueError):
            transformed_state([0, 0, .051, 0], 0, "Dtheta")

    def test_invalid_base_indices(self):
        for i in (-1, 16, True, .0):
            with self.assertRaises(ValueError):
                transformed_state(np.zeros(4), i, "D0")

    def test_state_support_boundary(self):
        for val in (0., .05, -.05):
            v = transformed_state([0, val, val, val], 7, "Dtheta")
            self.assertGreater(abs(v[2]), .05)
            self.assertLess(abs(v[2]), 12 * np.pi / 180)

    def test_snapshot_preserves_rng_clock_and_source(self):
        base = {"state": [.01, -.02, .03, -.04], "observation": [.01, -.02, .03, -.04],
                "clock": 0, "rng": {"state": 123}}
        old = deepcopy(base)
        new = transformed_snapshot(base, 1, "Dv")
        self.assertEqual(base, old)
        self.assertEqual(new["rng"], base["rng"])
        self.assertEqual(new["clock"], 0)
        np.testing.assert_array_equal(np.asarray(new["observation"], np.float32), np.asarray(new["state"]).astype(np.float32))

    def test_packed_spikes_lossless(self):
        value = np.zeros((2, 20, 128), bool)
        value[:, 3, [0, 7, 64, 127]] = True
        packed = np.packbits(value, axis=-1, bitorder="little")
        np.testing.assert_array_equal(value, spikes({"spikes_packed": packed}))

    def test_bitwise_repeat_including_signed_zero(self):
        a, b = {"x": np.array([0.])}, {"x": np.array([-0.])}
        with self.assertRaises(AssertionError):
            equal_arrays(a, b)
        equal_arrays(a, b, bitwise=False)

    def test_numeric_difference_not_rounded_away(self):
        with self.assertRaises(AssertionError):
            equal_arrays({"x": np.array([.4])}, {"x": np.array([np.nextafter(.4, 1)])}, bitwise=False)

    def test_dtype_difference_rejected(self):
        with self.assertRaises(AssertionError):
            equal_arrays({"x": np.array([1], np.uint8)}, {"x": np.array([1], np.int64)})

    def test_truth_gate_rejects_before_forecasts(self):
        with tempfile.TemporaryDirectory(prefix="g1_logic_", dir=SCRATCH) as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to(SCRATCH.resolve()))
            with self.assertRaises(ValueError):
                prediction_gate(Path(folder))

    def test_lost_reservation_remains_charged(self):
        with tempfile.TemporaryDirectory(prefix="g1_logic_", dir=SCRATCH) as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to(SCRATCH.resolve()))
            b = BranchBudget(folder, "forecasts")
            b.reserve("case", {"id": 1})
            b = BranchBudget(folder, "forecasts")
            b.reserve("case", {"id": 1})
            self.assertEqual(b.counts()["primary"], 1)
            self.assertEqual(b.counts()["retry"], 1)

    def test_changed_retry_identity_rejected(self):
        with tempfile.TemporaryDirectory(prefix="g1_logic_", dir=SCRATCH) as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to(SCRATCH.resolve()))
            b = BranchBudget(folder, "truth")
            b.reserve("case", {"id": 1})
            with self.assertRaises(ValueError):
                b.reserve("case", {"id": 2})

    def test_repeat_uses_separate_category(self):
        with tempfile.TemporaryDirectory(prefix="g1_logic_", dir=SCRATCH) as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to(SCRATCH.resolve()))
            b = BranchBudget(folder, "truth")
            b.reserve("case__repeat", {"id": 1})
            self.assertEqual(b.counts()["repeat"], 1)
            self.assertEqual(b.counts()["primary"], 0)

    def test_retry_cap_enforced_without_execution(self):
        b = object.__new__(BranchBudget)
        b.mode = "truth"
        b.records = [(None, dict(category="retry", mode="truth", conservative_charge=1, key="old", identity={})) for _ in range(16)]
        with self.assertRaises(ValueError):
            b.reserve("old", {})


if __name__ == "__main__":
    unittest.main()
