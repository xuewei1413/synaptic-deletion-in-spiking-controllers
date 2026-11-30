"""Engineering-only selector tests; not experimental or validation samples."""

import random
import unittest

from .e5e_feasible_neural_core import survival_score
from .e5e_portfolio_selection import select


def metrics(steps, failed=True, amplitude=0., count=0):
    return {"steps": steps, "failed": failed, "total_amplitude": amplitude, "pulse_count": count}


class PortfolioSelectionTests(unittest.TestCase):
    def test_complete_baseline_always_wins_ties(self):
        c = {"none": metrics(512, False), "legacy": metrics(512, False, .6, 1),
             "joint": metrics(512, False, 1.8, 1)}
        self.assertEqual(select(c)["choice"], "none")

    def test_better_legacy_is_not_discarded(self):
        c = {"none": metrics(254), "legacy": metrics(388, amplitude=43.8, count=73),
             "joint": metrics(313, amplitude=34.8, count=58)}
        self.assertEqual(select(c)["choice"], "legacy")

    def test_completion_precedes_equal_terminal_step_failure(self):
        c = {"none": metrics(512), "legacy": metrics(512, False, .6, 1),
             "joint": metrics(512, True, 0., 0)}
        self.assertEqual(select(c)["choice"], "legacy")

    def test_equal_gain_prefers_lower_amplitude(self):
        c = {"none": metrics(20), "legacy": metrics(100, amplitude=1.8, count=1),
             "joint": metrics(100, amplitude=.6, count=1)}
        self.assertEqual(select(c)["choice"], "joint")

    def test_equal_amplitude_prefers_fewer_pulses(self):
        c = {"none": metrics(20), "legacy": metrics(100, amplitude=1.8, count=3),
             "joint": metrics(100, amplitude=1.8, count=1)}
        self.assertEqual(select(c)["choice"], "joint")

    def test_float_tail_does_not_change_tie_break(self):
        c = {"none": metrics(20), "legacy": metrics(100, amplitude=.6000000000000001, count=1),
             "joint": metrics(100, amplitude=.6, count=1)}
        self.assertEqual(select(c)["choice"], "legacy")

    def test_survival_precedes_operation_cost(self):
        c = {"none": metrics(20), "legacy": metrics(101, amplitude=1.8, count=1),
             "joint": metrics(100, amplitude=.6, count=1)}
        self.assertEqual(select(c)["choice"], "legacy")

    def test_harmful_candidates_are_rejected(self):
        c = {"none": metrics(100), "legacy": metrics(99, amplitude=.6, count=1),
             "joint": metrics(20, amplitude=.6, count=1)}
        self.assertEqual(select(c)["choice"], "none")

    def test_truth_fields_cannot_influence_selection(self):
        c = {"none": metrics(254), "legacy": metrics(388, amplitude=43.8, count=73),
             "joint": metrics(313, amplitude=34.8, count=58)}
        c["legacy"]["truth"] = metrics(1)
        c["joint"]["truth"] = metrics(512, False)
        self.assertEqual(select(c)["choice"], "legacy")

    def test_unknown_candidate_set_is_rejected(self):
        with self.assertRaises(ValueError):
            select({"none": metrics(1), "joint": metrics(2)})

    def test_noncanonical_amplitude_is_rejected(self):
        c = {"none": metrics(20), "legacy": metrics(100, amplitude=.65, count=1),
             "joint": metrics(100, amplitude=.6, count=1)}
        with self.assertRaises(ValueError):
            select(c)

    def test_prediction_score_dominance_over_each_single_gate(self):
        rng = random.Random(20261104)
        for _ in range(500):
            c = {n: metrics(rng.randint(1, 512), True, .6 * (k := rng.randint(0, 40)), k)
                 for n in ("none", "legacy", "joint")}
            c["none"]["total_amplitude"], c["none"]["pulse_count"] = 0., 0
            selected = select(c)
            self.assertGreaterEqual(tuple(selected["score"]), max(survival_score(v) for v in c.values()))


if __name__ == "__main__":
    unittest.main()
