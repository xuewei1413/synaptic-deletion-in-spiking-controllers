"""Selection and handoff tests; synthetic fixtures are not validation samples."""

from copy import copy
import unittest
import numpy as np

from .e5e_automatic_protection_model import AutomaticMemory, select_reset, select_extra
from .e5e_boundary_protection_model import BoundaryMemory


class AutomaticTests(unittest.TestCase):
    def inputs(self):
        raw, ref, reach = np.zeros(128), np.zeros(128), np.zeros(128)
        fired, core, cache = np.zeros(128, bool), np.zeros(128, bool), np.zeros(128, bool)
        return raw, ref, fired, core, cache, reach

    def test_uses_score_not_a_named_neuron(self):
        a = self.inputs()
        a[1][31], a[1][79] = -.48, -.6
        a[2][[31, 79]] = True
        a[5][31], a[5][79] = .5, .25
        self.assertEqual(select_reset(*a), 31)

    def test_filters_retained_nonfiring_unreachable_and_roundoff(self):
        a = self.inputs()
        a[1][8:13] = [-.5, -.5, -.5, -.5, -1e-15]
        a[2][[8, 9, 10, 12]] = True
        a[3][8], a[4][9] = True, True
        a[5][[8, 9, 11, 12]] = .5
        self.assertIsNone(select_reset(*a))

    def test_tie_is_deterministic(self):
        a = self.inputs()
        a[1][[22, 98]], a[2][[22, 98]], a[5][[22, 98]] = -.4, True, .5
        self.assertEqual(select_reset(*a), 22)

    def test_extra_keeps_original_cache_boost(self):
        raw, ref, _, core, cache, reach = self.inputs()
        raw[8:26], reach[8:26] = 1., 1.
        old = np.zeros(128, bool)
        old[25] = True
        cache[25], cache[8:23] = True, True
        self.assertEqual(select_extra(raw, ref, core, cache, reach, old), 23)

    def test_no_candidate_no_guard(self):
        w = np.zeros((128, 128))
        m = AutomaticMemory(w, w, np.zeros(128), "automatic")
        m.forward(np.zeros(8))
        self.assertIsNone(m.guard)

    def test_original_bitwise_boundary_model(self):
        w = np.zeros((128, 128))
        initial = np.linspace(-.5, .6, 128)
        a, b = AutomaticMemory(w, w, initial, "original"), BoundaryMemory(w, w, initial, "none")
        for _ in range(2):
            pa, pc, pt = a.forward(np.ones(8) * .11)
            pb, bc, bt = b.forward(np.ones(8) * .11)
            self.assertEqual(pa, pb)
            np.testing.assert_array_equal(pc, bc)
            for key in bt:
                np.testing.assert_array_equal(pt[key], bt[key])

    def test_copy_independent_metadata(self):
        w = np.zeros((128, 128))
        a = AutomaticMemory(w, w, np.zeros(128), "automatic")
        a.guard = (31, 0.)
        b = copy(a)
        b.forward(np.zeros(8))
        self.assertIsNotNone(a.guard)
        self.assertIsNone(b.guard)


if __name__ == "__main__":
    unittest.main()
