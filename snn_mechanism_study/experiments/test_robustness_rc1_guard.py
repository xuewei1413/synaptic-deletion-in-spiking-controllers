"""Supplemental saved-edge comparisons only; no neural or environment calls."""

import unittest
import numpy as np
from .robustness_rc1_guard import edge_signature, no_collision


class EdgeAuditTests(unittest.TestCase):
    def test_permutation_invariant(self):
        self.assertEqual(edge_signature([[2, 1], [1, 3]]), edge_signature([[1, 3], [2, 1]]))

    def test_direction_preserved(self):
        self.assertNotEqual(edge_signature([[2, 1]]), edge_signature([[1, 2]]))

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            edge_signature([[1, 2], [1, 2]])

    def test_historical_collision_rejected(self):
        known = {1: {edge_signature([[1, 2]])}}
        with self.assertRaises(ValueError):
            no_collision(known, 1, np.array([[1, 2]]))

    def test_current_collision_rejected_without_resampling(self):
        known = {1: set()}
        no_collision(known, 1, [[1, 2]])
        with self.assertRaises(ValueError):
            no_collision(known, 1, [[1, 2]])

    def test_mothers_separate(self):
        known = {1: set(), 2: set()}
        self.assertEqual(no_collision(known, 1, [[1, 2]]), no_collision(known, 2, [[1, 2]]))


if __name__ == "__main__":
    unittest.main()
