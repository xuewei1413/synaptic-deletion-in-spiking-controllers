"""Fake evaluators and workspace-temporary journals only; no environment calls."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import final_mechanism_budget as budget


class EvaluationBudgetTests(unittest.TestCase):
    def setUp(self):
        workspace_tmp = Path(__file__).resolve().parents[2] / "tmp"
        workspace_tmp.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=workspace_tmp, prefix="final_budget_test_", ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = {"training_budget_cap": 20000, "pop_size": 2, "episodes_per_candidate": 4,
                    "evolution_seeds": [100, 101], "train_seeds": list(range(1000, 1100)),
                    "selection_seeds": list(range(2000, 2010)), "screen_seeds": list(range(3000, 3020))}
        self.a = np.zeros((3, 3))
        self.b = np.eye(3)
        self.scaffold = SimpleNamespace()  # The actual scaffold has no seed.
        self.encoder = object()
        self.calls = []

    def fake(self, a, seeds, sc, encoder):
        self.calls.append((a, seeds, sc, encoder))
        return [{"seed": int(seed), "return": float(i + .125), "steps": i + 1}
                for i, seed in enumerate(seeds)]

    def wrapper(self, evaluator=None):
        return budget.EvaluationBudget(self.root, self.cfg, evaluator or self.fake)

    def train(self, wrapper, a=None):
        return wrapper(self.a if a is None else a, self.cfg["train_seeds"][:4], self.scaffold, self.encoder)

    def status(self, seed=100):
        return budget.read(self.root / "training" / f"n{seed}" / "budget_status.json")

    def seal_generation(self, generation=1, seed=100):
        return budget.save_unit(self.root / "training" / f"n{seed}" / "generations" / f"g{generation:04d}",
                                {"state.json": {"generation": generation}})

    def test_original_whole_four_seed_call_and_objects_are_preserved(self):
        seeds = self.cfg["train_seeds"][:4]
        self.wrapper()(self.a, seeds, self.scaffold, self.encoder)
        self.assertEqual(len(self.calls), 1)
        for actual, expected in zip(self.calls[0], (self.a, seeds, self.scaffold, self.encoder)):
            self.assertIs(actual, expected)
        self.assertEqual(self.status()["training_reserved"], 4)
        self.assertEqual(self.status()["completed_cached_training"], 4)

    def test_exact_reuse_after_restart_does_not_reserve_or_evaluate_again(self):
        first = self.train(self.wrapper())
        second = self.train(self.wrapper())
        self.assertEqual(first, second)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.status()["training_reserved"], 4)
        self.assertEqual(len(list((self.root / "training/n100/evaluation_budget/reservations").glob("*"))), 1)

    def test_resumed_population_cache_hits_advance_candidate_counter(self):
        self.train(self.wrapper())
        resumed = self.wrapper()
        self.train(resumed)
        self.train(resumed, self.b)
        self.assertEqual(len(self.calls), 2)
        cache = self.root / "training/n100/evaluation_budget/cache/train"
        self.assertIsNotNone(budget.complete(cache / "g0001_c000"))
        self.assertIsNotNone(budget.complete(cache / "g0001_c001"))
        self.assertEqual(self.status()["training_reserved"], 8)

    def test_result_before_generation_checkpoint_is_reused(self):
        first = self.wrapper()
        self.train(first)
        self.train(first, self.b)
        resumed = self.wrapper()
        self.train(resumed)
        self.train(resumed, self.b)
        self.assertEqual(len(self.calls), 2)
        self.seal_generation()
        self.train(resumed)
        self.assertEqual(len(self.calls), 3)
        unit = budget.complete(self.root / "training/n100/evaluation_budget/cache/train/g0002_c000")
        self.assertEqual(budget.read(unit / "record.json")["candidate_index"], 0)

    def test_restart_from_highest_completed_generation(self):
        worker = self.wrapper()
        self.train(worker)
        self.train(worker, self.b)
        self.seal_generation()
        self.train(self.wrapper())
        self.assertIsNotNone(budget.complete(self.root / "training/n100/evaluation_budget/cache/train/g0002_c000"))

    def test_different_adjacency_for_same_candidate_is_rejected(self):
        self.train(self.wrapper())
        with self.assertRaisesRegex(budget.BudgetError, "adjacency or seeds differ"):
            self.train(self.wrapper(), self.b)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.status()["training_reserved"], 4)

    def test_different_registered_seed_order_for_same_candidate_is_rejected(self):
        self.train(self.wrapper())
        with self.assertRaises(budget.BudgetError):
            self.wrapper()(self.a, self.cfg["train_seeds"][1:5], self.scaffold, self.encoder)
        self.assertEqual(len(self.calls), 1)

    def test_exact_array_dtype_and_shape_are_part_of_identity(self):
        self.train(self.wrapper())
        with self.assertRaises(budget.BudgetError):
            self.train(self.wrapper(), self.a.astype(np.float32))

    def test_reserved_before_evaluator_failure_and_survives_restart(self):
        def fail(a, seeds, sc, encoder):
            self.assertEqual(self.status()["training_reserved"], 4)
            marker = list((self.root / "training/n100/evaluation_budget/reservations").glob("*/attempt_*/completion.json"))
            self.assertEqual(len(marker), 1)
            raise RuntimeError("interrupted evaluation")
        worker = self.wrapper(fail)
        with self.assertRaisesRegex(RuntimeError, "interrupted evaluation"):
            self.train(worker)
        self.assertEqual(self.status()["completed_cached_training"], 0)
        with self.assertRaisesRegex(budget.BudgetError, "fresh budget wrapper"):
            self.train(worker)
        self.train(self.wrapper())
        self.assertEqual(self.status()["training_reserved"], 8)
        self.assertEqual(self.status()["completed_cached_training"], 4)

    def test_lost_reservation_also_pins_candidate_adjacency(self):
        def fail(*args):
            raise RuntimeError("failure")
        with self.assertRaises(RuntimeError):
            self.train(self.wrapper(fail))
        with self.assertRaises(budget.BudgetError):
            self.train(self.wrapper(), self.b)
        self.assertEqual(self.calls, [])

    def test_exhausted_cap_stops_before_evaluation(self):
        self.cfg.update(training_budget_cap=8, pop_size=1)
        def fail(*args):
            raise RuntimeError("failure")
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                self.train(self.wrapper(fail))
        with self.assertRaisesRegex(budget.BudgetError, "strict episode cap"):
            self.train(self.wrapper())
        self.assertEqual(self.calls, [])
        self.assertEqual(self.status()["training_reserved"], 8)

    def test_eighty_lost_charges_fit_but_eighty_four_cannot(self):
        self.cfg["pop_size"] = 1
        first = self.train(self.wrapper())
        # Seed memoized totals for the boundary check; durable reload is tested above.
        state = self.wrapper()
        state._load(100)
        state._networks[100]["reserved"]["train"] = 19920
        self.seal_generation()
        for i in range(20):
            worker = state if i == 0 else self.wrapper()
            if i:
                worker._load(100)
                worker._networks[100]["reserved"]["train"] = 19920 + 4 * i
            def fail(*args):
                raise RuntimeError("lost batch")
            worker.original_evaluate = fail
            with self.assertRaisesRegex(RuntimeError, "lost batch"):
                self.train(worker)
        worker = self.wrapper()
        worker._load(100)
        worker._networks[100]["reserved"]["train"] = 20000
        with self.assertRaisesRegex(budget.BudgetError, "strict episode cap"):
            self.train(worker)
        self.assertEqual(len(first), 4)
        self.assertEqual(len(self.calls), 1)

    def test_selection_and_screen_are_cached_and_excluded_from_training_cap(self):
        self.cfg.update(training_budget_cap=4, pop_size=1)
        worker = self.wrapper()
        self.train(worker)
        for mode in ("selection_seeds", "screen_seeds"):
            seeds = self.cfg[mode]
            first = worker(self.a, seeds, self.scaffold, self.encoder)
            cached = worker(self.a, seeds, self.scaffold, self.encoder)
            self.assertEqual(first, cached)
        status = self.status()
        self.assertEqual((status["training_reserved"], status["selection_reserved"], status["screen_reserved"]), (4, 10, 20))
        self.assertEqual(len(self.calls), 3)
        resumed = self.wrapper()
        resumed(self.a, self.cfg["selection_seeds"], self.scaffold, self.encoder)
        self.assertEqual(len(self.calls), 3)

    def test_cache_return_mutation_does_not_change_durable_results(self):
        result = self.train(self.wrapper())
        result[0]["return"] = -999
        replay = self.train(self.wrapper())
        replay[0]["return"] = -888
        self.assertEqual(self.train(self.wrapper())[0]["return"], .125)

    def test_mother_inference_ignores_accepted_network_until_result_recovered(self):
        budget.save_unit(self.root / "networks/n100", {"network.json": {"network_seed": 100}})
        worker = self.wrapper()
        self.train(worker)
        self.assertEqual(self.status(100)["training_reserved"], 4)
        budget.save_unit(self.root / "training/n100/result", {"result.json": {"network_seed": 100}})
        self.train(worker)
        self.assertEqual(self.status(101)["training_reserved"], 4)

    def test_mother_is_resolved_lazily_after_result_recovery(self):
        worker = self.wrapper()
        budget.save_unit(self.root / "training/n100/result", {"result.json": {"network_seed": 100}})
        self.train(worker)
        self.assertFalse((self.root / "training/n100/budget_status.json").exists())
        self.assertEqual(self.status(101)["training_reserved"], 4)

    def test_optional_scaffold_seed_if_available(self):
        self.wrapper()(self.a, self.cfg["train_seeds"][:4], SimpleNamespace(seed=101), self.encoder)
        self.assertEqual(self.status(101)["training_reserved"], 4)

    def test_reject_extra_scientific_samples_or_candidates(self):
        with self.assertRaises(budget.BudgetError):
            self.wrapper()(self.a, [9999] * 4, self.scaffold, self.encoder)
        worker = self.wrapper()
        self.train(worker)
        self.train(worker, self.b)
        with self.assertRaisesRegex(budget.BudgetError, "Extra candidate"):
            self.train(worker)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.root / "truth").exists())
        self.assertFalse((self.root / "forecasts").exists())

    def test_completed_cache_can_be_read_when_no_new_reservation_fits(self):
        self.cfg.update(training_budget_cap=4, pop_size=1)
        self.train(self.wrapper())
        self.train(self.wrapper())
        self.assertEqual(len(self.calls), 1)

    def test_unjournaled_completed_training_is_rejected(self):
        self.seal_generation()
        with self.assertRaisesRegex(budget.BudgetError, "cannot retrofit"):
            self.train(self.wrapper())
        self.assertEqual(self.calls, [])

    def test_journal_loaded_once_per_mother_and_status_is_not_authority(self):
        worker = self.wrapper()
        self.train(worker)
        with patch.object(budget, "read", wraps=budget.read) as reader:
            self.train(worker, self.b)
            # No old reservation or cache record is re-read on the next candidate.
            self.assertFalse(any(call.args[0].name == "record.json" for call in reader.call_args_list))
        budget.write_json(self.root / "training/n100/budget_status.json", {"training_reserved": 0})
        worker = self.wrapper()
        self.train(worker)
        self.assertEqual(self.status()["training_reserved"], 8)

    def test_wrong_result_batch_leaves_charge_but_no_cache(self):
        with self.assertRaises(budget.BudgetError):
            self.train(self.wrapper(lambda *args: [{"seed": 9999}]))
        self.assertEqual(self.status()["training_reserved"], 4)
        self.assertIsNone(budget.complete(self.root / "training/n100/evaluation_budget/cache/train/g0001_c000"))

    def test_config_cannot_raise_strict_cap_or_split_four_seed_calls(self):
        for changes in ({"training_budget_cap": 20001}, {"episodes_per_candidate": 1}):
            with self.subTest(changes=changes):
                cfg = deepcopy(self.cfg)
                cfg.update(changes)
                with self.assertRaises(ValueError):
                    budget.EvaluationBudget(self.root, cfg, self.fake)


if __name__ == "__main__":
    unittest.main()
