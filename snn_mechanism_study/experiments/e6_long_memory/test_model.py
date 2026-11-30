import inspect
import unittest
import numpy as np
from .model import LongMemory, VARIANTS, long_probe, conditional_memory
from .checks import check, probe_check
from ..e6_two_step.test_model import fixture


class Encoder:
    def encode(self, observation):
        return np.asarray(observation)


def records(variant, deleted=True):
    w, wd, initial = fixture()
    wd = wd if deleted else w
    model, rows = LongMemory(w, wd, initial, variant), {}
    for drive in (np.arange(8) / 32., np.arange(8)[::-1] / 16., np.ones(8) / 8.):
        state = model.state()
        a, c, tr = model.forward(drive)
        for key, value in {"observations": drive * 5, "start_v": state, "actions": a, "counts": c, **tr}.items():
            rows.setdefault(key, []).append(np.array(value, copy=True))
    return {k: np.asarray(v) for k, v in rows.items()}, w, wd, initial


class Tests(unittest.TestCase):
    def test_first_event_probe_against_full_candidate_rollouts(self):
        w, _, post = fixture()
        np.fill_diagonal(w, .6)
        reference, fired, drive = post[::-1].copy(), post < -.3, np.arange(8) / 32.
        for tick in (0, 15, 18, 19):
            horizon, first, margin = long_probe(post, reference, fired, w, drive, tick)
            h2, f2, m2 = probe_check(post, reference, fired, w, drive, tick)
            self.assertEqual(horizon, h2)
            np.testing.assert_array_equal(first, f2)
            np.testing.assert_array_equal(margin, m2)
            for j in range(128):
                keep, drop = post.copy(), post.copy()
                drop[j] = reference[j]
                sp, sd, actual = fired.astype(float), fired.astype(float), 17
                for step in range(1, horizon + 1):
                    uk, ud = .8 * keep, .8 * drop
                    uk += w @ sp if sp.any() else np.zeros(128)
                    ud += w @ sd if sd.any() else np.zeros(128)
                    uk[:8] += drive
                    ud[:8] += drive
                    sk, ds = uk >= .4, ud >= .4
                    if np.any(sk != ds):
                        actual = step
                        break
                    keep, drop = np.where(sk, 0., uk), np.where(ds, 0., ud)
                    sp, sd = sk.astype(float), ds.astype(float)
                self.assertEqual(first[j], actual)

    def test_conditional_memory_sign_reset_and_invalidation(self):
        memory, pre = np.zeros(128), np.zeros(128)
        memory[20:24] = [.3, -.3, .3, -.3]
        pre[20:24] = [.1, .1, .5, .5]
        r, invalid = conditional_memory(memory, pre, pre >= .4)
        self.assertAlmostEqual(r[20], .24)
        self.assertAlmostEqual(r[21], -.24)
        self.assertEqual(r[22], 0)
        self.assertTrue(invalid[23])
        self.assertEqual(r[23], 0)

    def test_rank_memory_does_not_change_current_spike(self):
        w = np.zeros((128, 128))
        initial = np.zeros(128)
        initial[25] = .3
        for variant, expected in (("memory_rank", 0), ("memory_rebuild", 1)):
            model = LongMemory(w, w, initial, variant)
            model.mi, model.mv = np.asarray([25]), np.asarray([.3])
            _, _, trace = model.forward(np.zeros(8))
            self.assertEqual(int(trace["dense_spikes"][0, 25]), expected)

    def test_rebuild_memory_transfers_without_double_counting(self):
        w = np.zeros((128, 128))
        model = LongMemory(w, w, np.zeros(128), "memory_rebuild")
        model.mi, model.mv = np.asarray([25]), np.asarray([-.3])
        _, _, trace = model.forward(np.zeros(8))
        self.assertAlmostEqual(trace["dense_v_pre"][0, 25], -.24)
        self.assertTrue(trace["memory_transferred"][0, 25])
        self.assertEqual(trace["memory_after"][0, 25], 0)
        self.assertAlmostEqual(trace["dense_v_pre"][1, 25], -.192)

    def test_all_variants_saved_reconstruction_and_limits(self):
        for variant in VARIANTS:
            data, w, wd, initial = records(variant)
            result = check(data, w, wd, initial, Encoder(), variant)
            self.assertTrue(result["passed"])
            self.assertLessEqual(result["max_hidden_information_entries"], sum(VARIANTS[variant]))

    def test_zero_deletion_and_full_state_match_native(self):
        for variant in VARIANTS:
            data, w, wd, initial = records(variant, deleted=variant == "full_reference")
            state = initial.copy()
            for window, observation in enumerate(data["observations"]):
                previous, counts = np.zeros(128), np.zeros(128, int)
                drive = observation / 5.
                for tick in range(20):
                    u = .8 * state
                    u += wd @ previous if previous.any() else np.zeros(128)
                    u[:8] += drive
                    s = u >= .4
                    state, previous = np.where(s, 0., u), s.astype(float)
                    counts += s
                    np.testing.assert_array_equal(data["dense_v_pre"][window, tick], u)
                np.testing.assert_array_equal(counts, data["counts"][window])

    def test_bad_inputs_and_future_interface(self):
        w, wd, initial = fixture()
        m = LongMemory(w, wd, initial, "memory_rebuild")
        for value in (np.ones((2, 8)), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                m.forward(value)
        self.assertEqual(list(inspect.signature(LongMemory).parameters), ["w0", "wd", "initial", "variant"])

    def test_corrupted_saved_memory_is_rejected(self):
        data, w, wd, initial = records("memory_rebuild")
        data["memory_after"][0, 3, 80] += .1
        with self.assertRaises(AssertionError):
            check(data, w, wd, initial, Encoder(), "memory_rebuild")


if __name__ == "__main__":
    unittest.main()
