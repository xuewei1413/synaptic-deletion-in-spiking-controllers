"""Arithmetic and selection tests without adding experimental trajectories."""

from pathlib import Path
import unittest
from unittest.mock import patch
from .storage import np, make_plan, permit
from .kernel import operation, command, simulate, output_replay
from .checks import full_check, replay_check, compare_output, closed_prefix, OUTPUT_FIELDS
from .selection import neighborhood, build_selection
from ..e3c_output_cross.test_cross import Encoder, environment, weights
from ..e1_m1.dynamics import window


def inventory():
    seeds = list(range(261022100, 261022104))
    variants = [{"id": f"n{s}_{k}", "key": k, "network_seed": s, "dose": d, "replicate": r}
        for s in seeds for k, d, r in (("s00", 0., 0), ("s05r1", .05, 1), ("s05r2", .05, 2), ("s20r1", .2, 1), ("s20r2", .2, 2))]
    anchors = [{"id": f"a{i:02d}", "network_seed": s} for i, s in enumerate(s for s in seeds for _ in range(4))]
    return seeds, variants, anchors


class FineTests(unittest.TestCase):
    def test_operation_grid_and_canonical_zero(self):
        for j in range(1, 33):
            self.assertEqual(operation(j, 1, 3)["increment"], j / 40.)
        for args in ((0, 0, 1), (0, None, 3), (33, 1, 1), (1, 1, 10), (1.0, 1, 1)):
            with self.assertRaises(ValueError):
                operation(*args)

    def test_command_sign_time_and_release(self):
        for d in (0, 1):
            op = operation(7, d, 3)
            delta = command(op, 0, 0)
            self.assertEqual(delta[d], 7 / 40.)
            self.assertEqual(delta[1 - d], -7 / 40.)
            np.testing.assert_array_equal(command(op, 3, 0), [0., 0.])
            np.testing.assert_array_equal(command(op, 0, 3), [0., 0.])

    def test_native_zero_matches_existing_window(self):
        enc, w, env = Encoder(), weights(), environment()
        inputs, initial = np.zeros((20, 4)), np.zeros(128)
        data, _ = simulate(w, enc, initial, env, inputs, operation(), "fixed_input")
        full_check(data, w, enc, initial, env, operation(), "fixed_input")
        v = initial.copy()
        for i in range(20):
            a, c, v, trace = window(w, enc, v, inputs[i], True)
            self.assertEqual(a, data["actions"][i])
            np.testing.assert_array_equal(c, data["counts"][i])
            np.testing.assert_array_equal(trace["v_pre"], data["dense_v_pre"][i])

    def test_output_replay_matches_full_grid_samples(self):
        enc, w, env = Encoder(), weights(), environment()
        inputs, initial = np.zeros((20, 4)), np.zeros(128)
        base, _ = simulate(w, enc, initial, env, inputs, operation(), "fixed_input")
        for j in (1, 8, 15, 16, 32):
            for d in (0, 1):
                for t in (1, 3):
                    op = operation(j, d, t)
                    full, _ = simulate(w, enc, initial, env, inputs, op, "fixed_input")
                    light = output_replay(initial[-2:], base["dense_synaptic"][:, :, -2:], op)
                    full_check(full, w, enc, initial, env, op, "fixed_input")
                    replay_check(light, base["dense_synaptic"][:, :, -2:], initial[-2:], op)
                    compare_output(light, full)
                    np.testing.assert_array_equal(full["dense_v_pre"][:, :, :126], base["dense_v_pre"][:, :, :126])

    def test_threshold_equality_and_tie_readout(self):
        data = output_replay(np.zeros(2), np.zeros((20, 20, 2)), operation(16, 1, 1))
        self.assertEqual(float(data["dense_v_pre"][0, 0, 1]), .4)
        self.assertTrue(data["dense_spikes"][0, 0, 1])
        self.assertEqual(data["actions"][0], 1)
        zero = output_replay(np.zeros(2), np.zeros((20, 20, 2)), operation())
        np.testing.assert_array_equal(zero["actions"], np.zeros(20, int))

    def test_bad_arithmetic_is_detected(self):
        data = output_replay(np.zeros(2), np.zeros((20, 20, 2)), operation())
        data["dense_v_pre"][0, 1, 0] += .01
        with self.assertRaises(AssertionError):
            replay_check(data, np.zeros((20, 20, 2)), np.zeros(2), operation())

    def test_feedback_and_future_replay_rejected(self):
        w = weights()
        w[8, 126] = .6
        with self.assertRaises(ValueError):
            simulate(w, Encoder(), np.zeros(128), environment(), np.zeros((20, 4)), operation(), "fixed_input")
        with self.assertRaises(ValueError):
            simulate(weights(), Encoder(), np.zeros(128), environment(), np.zeros((20, 4)), operation(), "closed_loop")

    def test_nonmonotonic_selection(self):
        changed = [False] * 33
        changed[4], changed[6] = True, True
        q = neighborhood(changed)
        self.assertEqual(q["selected_indices"], [3, 4, 5])
        self.assertTrue(q["nonmonotonic_return"])
        self.assertEqual(q["all_changed_indices"], [4, 6])

    def test_selection_endpoints_and_no_transition(self):
        self.assertEqual(neighborhood([False] + [True] * 32)["selected_indices"], [1, 2])
        self.assertEqual(neighborhood([False] * 32 + [True])["selected_indices"], [31, 32])
        self.assertEqual(neighborhood([False] * 33)["selected_indices"], [8, 16, 32])
        self.assertIsNone(neighborhood([False] * 33)["critical_index"])

    def test_static_budgets(self):
        seeds, vs, anchors = inventory()
        self.assertEqual(len(make_plan("scan", anchors, vs)["cases"]), 10320)
        ca = [{"id": f"c{i:02d}", "network_seed": s} for i, s in enumerate(seeds)]
        self.assertEqual(len(make_plan("calibration", ca, vs)["cases"]), 80)

    def test_selection_does_not_use_lesion_results(self):
        _, vs, anchors = inventory()
        rows = [{"anchor_id": a["id"], "variant_id": v["id"], "index": j, "direction": d, "duration": t,
            "exposed_action_changed": j >= 16 if not v["dose"] else j % 2 == 0}
            for a in anchors for v in vs if v["network_seed"] == a["network_seed"]
            for j in range(1, 33) for d in (0, 1) for t in (1, 3)]
        def fake_read(path):
            return {"anchors": anchors} if path.name == "plan.json" else vs
        with patch("snn_mechanism_study.experiments.e3d_fine_output.selection.read", side_effect=fake_read):
            first, _ = build_selection(Path("."), rows)
            for r in rows:
                if "_s00" not in r["variant_id"]:
                    r["exposed_action_changed"] = not r["exposed_action_changed"]
            second, _ = build_selection(Path("."), rows)
        self.assertEqual(first["cases"], second["cases"])
        self.assertEqual(len(first["cases"]), 1040)

    def test_downstream_gates(self):
        with patch("snn_mechanism_study.experiments.e3d_fine_output.storage.complete", return_value=None):
            for phase in ("scan", "closed"):
                with self.assertRaises(AssertionError):
                    permit(Path("."), phase)

    def test_closed_prefix_stops_after_first_action_difference(self):
        light = output_replay(np.zeros(2), np.zeros((20, 20, 2)), operation())
        light["actions"][1] = 1
        full = {}
        for key in OUTPUT_FIELDS:
            if key == "actions":
                full[key] = light[key].copy()
            else:
                full[key] = np.zeros(light[key].shape[:-1] + (128,), dtype=light[key].dtype)
                full[key][..., -2:] = light[key]
        full["observations"] = np.zeros((20, 4))
        full["observations"][2:] = 1
        full["dense_synaptic"] = np.zeros((20, 20, 128))
        full["dense_synaptic"][2:] = 10
        original = {"actions": np.zeros(20, int), "observations": np.zeros((20, 4))}
        self.assertEqual(closed_prefix(full, original, light, np.zeros((20, 20, 2)))["common_original_input_prefix_windows"], 2)
        full["observations"][1] = 1
        with self.assertRaises(AssertionError):
            closed_prefix(full, original, light, np.zeros((20, 20, 2)))

    def test_failure_bracket_requires_adjacent_doses_and_successful_baseline(self):
        from .analysis import behavior_neighborhoods
        def row(j, failed):
            return {"anchor_id": "a", "variant_id": "v", "network_seed": 1, "dose": 0., "direction": None if not j else 1,
                "duration": 1, "index": j, "physical_failure": failed, "windows": 9 if failed else 100, "operation_loss": 0.}
        q = behavior_neighborhoods([row(0, False), row(7, False), row(8, True)])[0]
        self.assertEqual(q["adjacent_new_failure_brackets"], [[.175, .2]])
        q = behavior_neighborhoods([row(0, False), row(6, False), row(8, True)])[0]
        self.assertEqual(q["adjacent_new_failure_brackets"], [])
        q = behavior_neighborhoods([row(0, True), row(7, False), row(8, True)])[0]
        self.assertEqual(q["adjacent_new_failure_brackets"], [])


if __name__ == "__main__":
    unittest.main()
