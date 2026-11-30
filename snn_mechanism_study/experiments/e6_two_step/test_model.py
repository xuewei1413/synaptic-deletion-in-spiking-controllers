import inspect
import unittest
import numpy as np
from .model import TwoStep, probes, protect, VARIANTS
from .checks import check
from ..e6_risk_retention.model import RiskRetention


def fixture():
    rng = np.random.default_rng(26102871)
    w = (rng.random((128, 128)) < .06) * .6
    w[:, 9::4] *= -1
    w[:, 126:] = 0
    np.fill_diagonal(w, 0)
    wd = w.copy()
    wd[8:126:3, 8:126:5] = 0
    return w, wd, rng.uniform(-.6, .35, 128)


class Encoder:
    def encode(self, observation):
        return np.asarray(observation)


class Tests(unittest.TestCase):
    def test_baseline_matches_old_three_windows(self):
        w, wd, initial = fixture()
        old, new = RiskRetention(w, wd, initial), TwoStep(w, wd, initial, "baseline")
        for drive in (np.ones(8) * .1, np.arange(8) / 20., np.ones(8) * .02):
            a, c, t = new.forward(drive)
            b, d, u = old.forward(drive)
            self.assertEqual(a, b)
            np.testing.assert_array_equal(c, d)
            for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "reference_post", "correction_mask", "priority_score", "flip_risk"):
                np.testing.assert_array_equal(t[key], u[key], err_msg=key)

    def test_delayed_inhibitory_residual(self):
        raw, ref, fired = np.zeros(128), np.zeros(128), np.zeros(128, bool)
        raw[120] = -.6
        w = np.zeros((128, 128))
        w[120, 22] = .6
        raw[22] = .6
        h, k, d, k2, d2, flip, rank = probes(raw, ref, fired, w, np.zeros(8), 2)
        self.assertEqual(h, 2)
        self.assertFalse(flip[120])
        self.assertEqual(rank[120], 1)
        self.assertAlmostEqual(k2[120], .216)
        self.assertEqual(d2[120], .6)

    def test_two_step_formula_against_per_candidate_rollout_with_self_loops(self):
        w, _, raw = fixture()
        np.fill_diagonal(w, .6)
        raw = np.minimum(raw, .39)
        ref, drive = raw[::-1].copy(), np.linspace(0, .2, 8)
        fired = raw < -.3
        _, k1, d1, k2, d2, f1, priority = probes(raw, ref, fired, w, drive, 7)
        for j in range(128):
            p, d = raw.copy(), raw.copy()
            d[j] = ref[j]
            events = []
            for tick in range(2):
                up, ud = .8 * p, .8 * d
                previous_p = fired if tick == 0 else sp
                previous_d = fired if tick == 0 else sd
                up += w @ previous_p.astype(float)
                ud += w @ previous_d.astype(float)
                up[:8] += drive
                ud[:8] += drive
                sp, sd = up >= .4, ud >= .4
                events.append(bool(np.any(sp != sd)))
                np.testing.assert_allclose([up[j], ud[j]], [k1[j], d1[j]] if tick == 0 else [k2[j], d2[j]], atol=1e-14, rtol=0)
                p, d = np.where(sp, 0., up), np.where(sd, 0., ud)
            self.assertEqual(int(priority[j]), 2 if events[0] else 1 if events[1] else 0)

    def test_horizon_does_not_cross_window(self):
        w, _, raw = fixture()
        for tick, expected in ((17, 2), (18, 1), (19, 0)):
            h, _, _, k2, d2, _, _ = probes(raw, raw.copy(), np.zeros(128, bool), w, np.ones(8), tick)
            self.assertEqual(h, expected)
            if expected < 2:
                self.assertFalse(k2.any() or d2.any())

    def test_release_requires_two_complete_clear_checks_and_retrigger(self):
        base, delta, priority, score = np.zeros(128, bool), np.zeros(128), np.zeros(128, int), np.zeros(128)
        delta[120], priority[120] = -.6, 1
        active, clear = np.zeros(128, bool), np.zeros(128, np.uint8)
        _, active, clear, start, _, _ = protect(base, delta, priority, score, active, clear, 2)
        self.assertTrue(start[120])
        priority[:] = 0
        for h in (0, 1):
            _, active, clear, _, released, _ = protect(base, delta, priority, score, active, clear, h)
            self.assertTrue(active[120])
            self.assertEqual(clear[120], 0)
        _, active, clear, _, released, _ = protect(base, delta, priority, score, active, clear, 2)
        self.assertTrue(active[120])
        _, active, clear, _, released, _ = protect(base, delta, priority, score, active, clear, 2)
        self.assertTrue(released[120])
        priority[120] = 1
        _, _, _, start, _, _ = protect(base, delta, priority, score, active, clear, 2)
        self.assertTrue(start[120])

    def test_capacity_overflow_not_silent_release(self):
        base, delta, risk = np.zeros(128, bool), np.ones(128), np.ones(128, int)
        mask, active, _, start, released, evicted = protect(base, delta, risk, np.ones(128), np.zeros(128, bool), np.zeros(128, np.uint8), 2)
        self.assertEqual(mask.sum(), 4)
        self.assertEqual(active.sum(), 4)
        self.assertEqual(evicted.sum(), 114)
        self.assertFalse(released.any())
        self.assertEqual(start.sum(), 118)

    def test_variants_saved_reconstruction_and_budget(self):
        w, wd, initial = fixture()
        for variant in VARIANTS + ("full_reference",):
            model, rows = TwoStep(w, wd, initial, variant), {}
            native = initial.copy()
            for _ in range(2):
                state = model.state()
                drive = np.arange(8) / 32.
                a, c, trace = model.forward(drive)
                for k, v in {"observations": drive * 5, "start_v": state, "actions": a, "counts": c, **trace}.items():
                    rows.setdefault(k, []).append(np.array(v, copy=True))
            # Binary-grid drives survive this artificial encoder's multiply/divide round trip.
            class Fixed:
                def encode(self, o):
                    return np.arange(8) / 32. * 5
            check({k: np.asarray(v) for k, v in rows.items()}, w, wd, initial, Fixed(), variant)

    def test_bad_input_and_no_oracle_interface(self):
        w, wd, initial = fixture()
        model = TwoStep(w, wd, initial, "two_step_protect")
        with self.assertRaises(ValueError):
            model.forward(np.ones((2, 8)))
        with self.assertRaises(ValueError):
            model.forward(np.full(8, np.nan))
        self.assertEqual(list(inspect.signature(TwoStep).parameters), ["w0", "wd", "initial", "variant"])

    def test_zero_deletion_matches_native_for_all_variants(self):
        w, _, initial = fixture()
        drive = np.arange(8) / 17
        for variant in VARIANTS:
            model, state, counts, previous = TwoStep(w, w, initial, variant), initial.copy(), np.zeros(128, int), np.zeros(128)
            action, c, trace = model.forward(drive)
            for tick in range(20):
                u = .8 * state
                u += w @ previous if previous.any() else np.zeros(128)
                u[:8] += drive
                sp = u >= .4
                state, previous = np.where(sp, 0., u), sp.astype(float)
                counts += sp
                np.testing.assert_array_equal(trace["dense_v_pre"][tick], u)
            np.testing.assert_array_equal(c, counts)


if __name__ == "__main__":
    unittest.main()
