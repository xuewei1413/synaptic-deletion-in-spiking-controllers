"""Focused E3 tests; actual source-trajectory acceptance is separately recorded."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import (
    STUDY, np, gym, scaffold, write_json, read_json, complete_unit, new_unit, seal, run_lock,
)
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e2_m1.environment import capture
from .design import operation, operations, ENGINEERING, cases_for
from .kernel import directed_window, simulate
from .reference import scalar
from .metrics import validate, measure, recovery


class Encoder:
    def encode(self, observation):
        return np.array([3.0, 0, 0, 0, 0, 0, 0, 0])


def circuit(n=128):
    w = np.zeros((n, n))
    w[8, 0] = 0.6
    w[9, 8] = -0.6
    w[-2, 8], w[-1, 8] = 0.6, -0.6
    return w


def initial():
    return {"v": np.zeros(128), "previous_spikes": np.zeros(128), "window_counts": np.zeros(128),
            "previous_counts": np.zeros(128), "filters": np.zeros((2, 128))}


def snapshot(clock=20, fail=False):
    env = gym.make("CartPole-v1")
    try:
        obs, _ = env.reset(seed=261026002)
        env._elapsed_steps = clock
        if fail:
            env.unwrapped.state = np.array([2.39, 10, 0, 0])
            obs = env.unwrapped.state.astype(np.float32)
        return capture(env, obs)
    finally:
        env.close()


class InventoryTests(unittest.TestCase):
    def test_inventory_unique(self):
        ops = operations()
        self.assertEqual(len(ops), 68)
        self.assertEqual(len({x["id"] for x in ops}), 68)
        self.assertEqual(sum(x["is_sham"] for x in ops), 4)

    def test_all_budgets_and_support(self):
        for op in operations():
            actual = op["length"] * np.sum(np.array(op["delta_output"])**2) / 0.4**2
            self.assertAlmostEqual(actual, op["budget"], places=12)
            self.assertLessEqual(max(op["injection_ticks_1based"]), 19)

    def test_equal_duration_budget(self):
        for a in (0.1, 0.4, 1, 2):
            one, five = operation(5, 1, "common", 1, a), operation(5, 5, "common", 1, a)
            self.assertEqual(one["budget"], five["budget"])
            np.testing.assert_allclose(np.array(one["delta_output"]), np.sqrt(5) * np.array(five["delta_output"]), rtol=0, atol=1e-15)

    def test_bad_operations(self):
        for args in ((1, 1), (5, 2), (5, 1, "sham", 1, 0), (5, 1, "random", 1, 1),
                     (5, 1, "common", 0, 1), (5, 1, "common", 1, 0.3)):
            with self.assertRaises(ValueError):
                operation(*args)

    def test_engineering_factor_coverage(self):
        self.assertEqual(len(ENGINEERING), 8)
        for index, expected in ((0, {5, 15}), (1, {1, 5}), (2, {"common", "differential"}),
                                (3, {-1, 1}), (4, {0.1, 0.4, 1, 2})):
            self.assertEqual({x[index] for x in ENGINEERING}, expected)

    def test_case_counts(self):
        anchors = [{"id": f"n{n}_e{e}_a{a}", "network_seed": n, "episode_seed": e}
                   for n in range(261022100, 261022104) for e in (261026002, 261026003) for a in (20, 200)]
        design = {"anchors": anchors, "operations": operations()}
        self.assertEqual(len(cases_for(design, True)), 160)
        self.assertEqual(len(cases_for(design, False)), 2176)


class KernelTests(unittest.TestCase):
    def test_sham_all_phases_native_exact(self):
        w, v = circuit(), np.linspace(-0.4, 0.3, 128)
        for p in (5, 15):
            for length in (1, 5):
                f1, f2 = np.zeros((2, 128)), np.zeros((2, 128))
                native = window(w, Encoder(), v, None, True, f1)
                actual = directed_window(w, Encoder(), v, None, operation(p, length), True, f2)
                self.assertEqual(actual[0], native[0])
                for i in (1, 2):
                    np.testing.assert_array_equal(actual[i], native[i])
                for key in native[3]:
                    np.testing.assert_array_equal(actual[3][key], native[3][key])
                np.testing.assert_array_equal(f1, f2)

    def test_scalar_all_nonzero_operations(self):
        w, v = circuit(12), np.zeros(12)
        for op in operations()[4:]:
            actual = directed_window(w, Encoder(), v, None, op)
            expected, counts = scalar(w, v, Encoder().encode(None), op["phase"], op["length"], op["direction"], op["sign"], op["amplitude"])
            for key in expected:
                np.testing.assert_allclose(actual[3][key], expected[key], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(actual[1], counts)

    def test_injection_before_leak_threshold(self):
        w, v = np.zeros((128, 128)), np.zeros(128)
        low = directed_window(w, Encoder(), v, None, operation(5, 1, "common", 1, 1))
        high = directed_window(w, Encoder(), v, None, operation(5, 1, "common", 1, 2))
        np.testing.assert_array_equal(low[3]["spikes"][4, -2:], False)
        np.testing.assert_array_equal(high[3]["spikes"][4, -2:], True)
        np.testing.assert_array_equal(high[3]["v_post"][4, -2:], 0)
        np.testing.assert_array_equal(low[4]["after_leak"][0, -2:], np.array([0.4, 0.4]) * 0.8)

    def test_prefix_counts_preserved(self):
        w, v = circuit(), np.zeros(128)
        base = directed_window(w, Encoder(), v, None, operation(15, 5))
        changed = directed_window(w, Encoder(), v, None, operation(15, 5, "differential", -1, 2))
        np.testing.assert_array_equal(changed[3]["spikes"][:14], base[3]["spikes"][:14])
        np.testing.assert_array_equal(changed[1], changed[3]["spikes"].sum(0))
        self.assertGreater(base[3]["spikes"][:14, -2].sum(), 0)

    def test_upstream_and_input_unchanged(self):
        w, v = circuit(), np.zeros(128)
        base = directed_window(w, Encoder(), v, None, operation(5, 5))
        for direction in ("common", "differential"):
            for sign in (-1, 1):
                changed = directed_window(w, Encoder(), v, None, operation(5, 5, direction, sign, 2))
                for key in base[3]:
                    np.testing.assert_array_equal(changed[3][key][:, :126], base[3][key][:, :126])

    def test_no_source_mutation(self):
        w, v, rates = circuit(), np.zeros(128), np.zeros((2, 128))
        saved_w, saved_v = w.copy(), v.copy()
        directed_window(w, Encoder(), v, None, operation(5, 5, "differential", 1, 2), filters=rates)
        np.testing.assert_array_equal(w, saved_w)
        np.testing.assert_array_equal(v, saved_v)

    def test_recording_does_not_change_computation(self):
        w, v = circuit(), np.zeros(128)
        op = operation(15, 5, "differential", -1, 1)
        on = directed_window(w, Encoder(), v, None, op, True)
        off = directed_window(w, Encoder(), v, None, op, False)
        self.assertEqual(on[0], off[0])
        np.testing.assert_array_equal(on[1], off[1])
        np.testing.assert_array_equal(on[2], off[2])
        self.assertIsNone(off[3])

    def test_tie_rule(self):
        out = directed_window(np.zeros((128, 128)), Encoder(), np.zeros(128), None, operation(5, 1, "common", 1, 2))
        self.assertEqual(out[1][-2], out[1][-1])
        self.assertEqual(out[0], 0)

    def test_reject_altered_operation(self):
        op = operation(5, 1, "common", 1, 1)
        op["delta_output"][0] += 1
        with self.assertRaises(ValueError):
            directed_window(circuit(), Encoder(), np.zeros(128), None, op)


class BranchTests(unittest.TestCase):
    def test_fixed_input_full_quality_and_injection_once(self):
        start, snap, sc, w = initial(), snapshot(), scaffold(261022100), circuit()
        inputs = np.zeros((6, 4))
        base, be = simulate(w, Encoder(), sc, snap, start, "fixed_input", operation(5, 5), inputs)
        op = operation(5, 5, "differential", -1, 2)
        data, ending = simulate(w, Encoder(), sc, snap, start, "fixed_input", op, inputs)
        q = validate(data, ending, base, start, {"completed_environment_steps": 20}, "fixed_input", op)
        self.assertTrue(q["passed"])
        self.assertEqual(len(data["injection_tick"]), 5)
        self.assertEqual(data["dense_spikes"].shape, (6, 20, 128))
        np.testing.assert_array_equal(data["phase_prefix_counts"][:, 0], 0)
        metrics, curves = measure(data, ending, base, be, start, {"completed_environment_steps": 20}, "fixed_input", op)
        self.assertIsNotNone(metrics["output_recovery"])
        self.assertEqual(curves["output_voltage_pre_delta_threshold_units"].shape, (120, 2))

    def test_closed_rejects_future_inputs(self):
        with self.assertRaises(ValueError):
            simulate(circuit(), Encoder(), scaffold(261022100), snapshot(), initial(), "closed_loop", operation(5, 1), np.zeros((6, 4)))

    def test_fixed_requires_six_inputs(self):
        with self.assertRaises(ValueError):
            simulate(circuit(), Encoder(), scaffold(261022100), snapshot(), initial(), "fixed_input", operation(5, 1), np.zeros((5, 4)))

    def test_no_output_feedback(self):
        w = circuit()
        w[8, 126] = 0.6
        with self.assertRaises(ValueError):
            simulate(w, Encoder(), scaffold(261022100), snapshot(), initial(), "fixed_input", operation(5, 1), np.zeros((6, 4)))

    def test_native_boundary_required(self):
        start = initial()
        start["previous_spikes"][126] = 1
        with self.assertRaises(ValueError):
            simulate(circuit(), Encoder(), scaffold(261022100), snapshot(), start, "fixed_input", operation(5, 1), np.zeros((6, 4)))

    def test_closed_preserves_time_limit_and_shortfall(self):
        snap, start, sc, w = snapshot(499), initial(), scaffold(261022100), circuit()
        base, be = simulate(w, Encoder(), sc, snap, start, "closed_loop", operation(15, 5))
        op = operation(15, 5, "common", 1, 2)
        data, end = simulate(w, Encoder(), sc, snap, start, "closed_loop", op)
        validate(data, end, base, start, {"completed_environment_steps": 499}, "closed_loop", op)
        self.assertEqual(len(data["actions"]), 1)
        self.assertTrue(data["truncated"][-1])
        self.assertEqual(end["y100"], 0.01)
        m, _ = measure(data, end, base, be, start, {"completed_environment_steps": 499}, "closed_loop", op)
        self.assertFalse(m["treated_completed100"])
        self.assertEqual(m["d100"], 0)

    def test_stops_at_natural_termination(self):
        data, ending = simulate(circuit(), Encoder(), scaffold(261022100), snapshot(20, True), initial(), "closed_loop", operation(5, 1))
        self.assertEqual(len(data["actions"]), 1)
        self.assertTrue(data["terminated"][-1])
        self.assertEqual(ending["y100"], 0.01)


class RecoveryTests(unittest.TestCase):
    def test_not_recovered_is_censored(self):
        value = recovery(np.ones(120), 9)
        self.assertTrue(value["right_censored"])
        self.assertIsNone(value["first_tick_1based"])

    def test_recovery_and_reseparation(self):
        curve = np.ones(120)
        curve[10:20] = 0
        value = recovery(curve, 9)
        self.assertEqual(value["first_tick_1based"], 11)
        self.assertEqual(value["ticks_since_last_injection"], 2)
        self.assertTrue(value["later_separated"])

    def test_needs_full_hold_after_injection(self):
        curve = np.ones(120)
        curve[:6] = 0
        curve[118:] = 0
        self.assertTrue(recovery(curve, 9)["right_censored"])


class PersistenceTests(unittest.TestCase):
    def test_progress_retries_transient_reader_lock(self):
        from . import io
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            path = Path(folder) / "progress.json"
            native = io.os.replace
            calls = []
            def transient(source, target):
                calls.append(1)
                if len(calls) < 3:
                    raise PermissionError("simulated sharing violation")
                return native(source, target)
            with patch.object(io.os, "replace", side_effect=transient), patch.object(io.time, "sleep"):
                io.write_json(path, {"completed": 5})
            self.assertEqual(read_json(path), {"completed": 5})
            self.assertEqual(len(calls), 3)
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_progress_permanent_lock_preserves_old_file(self):
        from . import io
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            path = Path(folder) / "progress.json"
            io.write_json(path, {"completed": 4})
            with patch.object(io.os, "replace", side_effect=PermissionError("locked")), patch.object(io.time, "sleep"):
                with self.assertRaises(PermissionError):
                    io.write_json(path, {"completed": 5})
            self.assertEqual(read_json(path), {"completed": 4})
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_resume_cannot_authorize_development(self):
        from .run import require_launch
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            root = Path(folder)
            write_json(root / "plan.json", {})
            write_json(root / "manifest.json", {})
            with self.assertRaises(ValueError):
                require_launch(root, {"engineering_acceptance_only": False})
            self.assertIsNone(complete_unit(root / "launch_authorization"))

    def test_explicit_authorization_is_bound_to_plan(self):
        from .run import require_launch
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            root = Path(folder)
            write_json(root / "plan.json", {})
            write_json(root / "manifest.json", {})
            require_launch(root, {"engineering_acceptance_only": False}, True)
            require_launch(root, {"engineering_acceptance_only": False})
            write_json(root / "plan.json", {"changed": True})
            with self.assertRaises(ValueError):
                require_launch(root, {"engineering_acceptance_only": False})

    def test_seal_detects_file_change(self):
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            parent = Path(folder)
            unit = new_unit(parent)
            write_json(unit / "value.json", {"a": 1})
            seal(unit)
            self.assertEqual(complete_unit(parent), unit)
            write_json(unit / "value.json", {"a": 2})
            with self.assertRaises(ValueError):
                complete_unit(parent)

    def test_pause_request_acknowledged_once(self):
        from .run import request_pause, check_pause, Paused
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            root = Path(folder)
            (root / "control_requests").mkdir()
            write_json(root / "plan.json", {"engineering_acceptance_only": True})
            request_pause(root, 5)
            state = {"completed_branches": 4, "acknowledged_requests": []}
            check_pause(root, state)
            state["completed_branches"] = 5
            with self.assertRaises(Paused):
                check_pause(root, state)
            check_pause(root, state)

    def test_single_writer_lock(self):
        with tempfile.TemporaryDirectory(dir=STUDY / "results") as folder:
            root = Path(folder)
            with run_lock(root):
                with self.assertRaises(RuntimeError):
                    with run_lock(root):
                        pass


if __name__ == "__main__":
    unittest.main()
