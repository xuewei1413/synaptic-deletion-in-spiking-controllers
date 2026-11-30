"""Synthetic recorded arrays only; not scientific trajectories or new model trials."""

import copy
import unittest
import numpy as np
from .e6_new_parent_error_audit import ErrorTrace, first, location, retention


def records(pre, initial):
    spikes = pre >= .4
    counts = spikes.sum(axis=1)
    post = np.where(spikes, 0., pre)
    start = np.zeros((len(pre), 128))
    start[0] = initial
    start[1:] = post[:-1, -1]
    return {"dense_v_pre": pre, "dense_v_post": post, "dense_spikes": spikes,
        "counts": counts, "actions": np.argmax(counts[:, -2:], axis=1), "start_v": start}


def fixture():
    n, j = 24, 24
    initial = np.zeros(128)
    initial[8:24], initial[j] = .1, -.4
    true = np.zeros((1, 20, 128))
    true[0, :, 8:24] = .1 * .8 ** np.arange(1, 21)[:, None]
    true[0, :2, j] = [-.32, -.256]
    true[0, 2:, j] = (.6 - .4 * .8 ** 3) * .8 ** np.arange(18)
    true[0, 1, 26] = .6
    ppre = true.copy()
    ppre[0, 1:, j] = 0.
    ppre[0, 2, j], ppre[0, 3, 126] = .6, .6
    p, t = records(ppre, initial), records(true, initial)
    mask = np.zeros_like(ppre, bool)
    mask[:, :, 8:24] = True
    mask[:, :, 126] = True
    p.update(reference_post=np.zeros_like(ppre), correction_mask=mask,
        priority_score=np.zeros_like(ppre), flip_risk=np.zeros_like(ppre, bool),
        probe_available=np.ones((1, 20), bool), probe_keep=np.zeros_like(ppre), probe_drop=np.zeros_like(ppre))
    p["priority_score"][:, :, 8:24] = 1.
    w = np.zeros((128, 128))
    w[j, 26], w[126, j] = .6, .6
    return ErrorTrace(p, t, w, np.zeros((1, 128)))


class AuditTests(unittest.TestCase):
    def test_locations_and_no_event(self):
        self.assertIsNone(first([False, False]))
        self.assertEqual(first([False, True]), 1)
        self.assertEqual(location(20, 127), {"window": 2, "tick": 1, "neuron": 127})

    def test_recorded_decomposition(self):
        a = fixture()
        self.assertLess(a.residual, 1e-12)
        self.assertAlmostEqual(a.event(2, 24)["history_error"], .2048)

    def test_clean_projection_is_rank_17(self):
        a = fixture()
        r = retention(a.p, 0, 24)
        self.assertEqual(r["hidden_rank"], 17)
        self.assertFalse(r["kept"])
        root = a.nearest_clean_drop(3, 126)["root"]
        self.assertEqual((root["tick"], root["neuron"]), (1, 24))
        self.assertTrue(root["raw_exactly_matches_truth"])

    def test_delayed_history_budget(self):
        a = fixture()
        b = a.state_budget(2, 24)
        self.assertAlmostEqual(b["terms"]["projection"], .32 * .8 ** 2)
        self.assertAlmostEqual(b["history_error"], .2048)
        self.assertEqual(b["projection_count_above_tolerance"], 1)

    def test_source_event_graph(self):
        a = fixture()
        g = a.influence_graph(3, 126)
        self.assertEqual([(r["tick"], r["neuron"]) for r in g["nodes"]], [(3, 24), (4, 126)])
        self.assertTrue(g["nodes"][-1]["sources"][0]["correcting_only_this_current_restores_local_spike"])

    def test_order_corruption_rejected(self):
        a = fixture()
        a.p["correction_mask"][0, 0, 24] = True
        with self.assertRaisesRegex(AssertionError, "ordering"):
            retention(a.p, 0, 24)

    def test_current_error_corruption_rejected(self):
        a = fixture()
        bad = copy.deepcopy(a.p)
        bad["dense_v_pre"][0, 0, 1] = .1
        with self.assertRaisesRegex(AssertionError, "decomposition"):
            ErrorTrace(bad, a.t, a.w, np.zeros((1, 128)))

    def test_window_boundary_spike_memory_cleared(self):
        a = fixture()
        p = copy.deepcopy(a.p)
        t = copy.deepcopy(a.t)
        # Append an equal, zero-error window after equal retained end states.
        for data in (p, t):
            for key in list(data):
                value = data[key]
                if value.shape[0] == 1:
                    data[key] = np.concatenate([value, value * 0], axis=0)
        effective = np.where(p["correction_mask"][0, -1], p["dense_v_post"][0, -1], p["reference_post"][0, -1])
        end = t["dense_v_post"][0, -1]
        for data, state in ((p, effective), (t, end)):
            data["start_v"][1] = state
            pre = state[None, :] * .8 ** np.arange(1, 21)[:, None]
            data["dense_v_pre"][1] = pre
            data["dense_v_post"][1] = pre
        p["correction_mask"][1] = True
        b = ErrorTrace(p, t, a.w, np.zeros((2, 128)))
        self.assertFalse(b.prev_s[20].any())
        np.testing.assert_array_equal(b.prev_e[20], effective - end)


if __name__ == "__main__":
    unittest.main()
