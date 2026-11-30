"""Durable whole-candidate evaluation caching and conservative episode budgets.

Use EvaluationBudget(root, cfg, original_evaluate) as the replacement for
training.search.evaluate while holding the existing run_lock(root). The frozen
NeuronScaffold has no seed attribute; inference is lazy so training.train's
accepted-network/result recovery runs before the first budgeted evaluation.

Only this new module's evaluation_budget/ journals and budget_status.json under
training/n<seed>/ are written. No generation, result, network, or formal branch
is created here. A failed evaluation must abort the worker: construct a fresh
wrapper on restart to replay candidate indices from the last sealed generation.
Unsealed reservations cannot have executed through this wrapper; sealed ones
remain charged even if there is no completed result. No refunds or extra seeds.
The caller must use this wrapper from the first evaluation, not retrofit it to
unjournaled completed training. The cap includes lost reservations, not just GA
logical evaluations, and never exceeds 20,000 per mother.
"""

from copy import deepcopy
import hashlib
import json
from numbers import Integral
from pathlib import Path
from uuid import uuid4

import numpy as np

from .e3c_formula_audit_v2.run import complete, read, save_unit, sha, write_json


class BudgetError(RuntimeError):
    """Budget exhausted or the persisted candidate identity is inconsistent."""


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(name + " must be an integer")
    return int(value)


def _adjacency_identity(adjacency):
    value = np.asarray(adjacency)
    if value.ndim != 2 or value.dtype.kind not in "biuf" or not np.isfinite(value).all():
        raise ValueError("adjacency must be a finite numeric matrix")
    return {"adjacency_sha": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
            "adjacency_shape": list(value.shape), "adjacency_dtype": value.dtype.str}


class EvaluationBudget:
    """Callable with exactly the original (a, seeds, sc, encoder) signature.

    Cache keys are train/gXXXX_cXXX and selection|screen/<adjacency SHA>.
    Each cache and reservation is a standard save_unit/complete unit containing
    record.json. Per-mother totals and cache records are loaded once per worker;
    status is a disposable mirror rebuilt from sealed journals, never authority.
    Selection/screen reservations are recorded but excluded from the train cap.
    """

    def __init__(self, root, cfg, original_evaluate):
        self.root = Path(root)
        self.cfg = deepcopy(cfg)
        self.original_evaluate = original_evaluate
        self.cap = _integer(cfg["training_budget_cap"], "training_budget_cap")
        self.population = _integer(cfg["pop_size"], "pop_size")
        self.batch_size = _integer(cfg["episodes_per_candidate"], "episodes_per_candidate")
        if not 0 < self.cap <= 20000 or self.population <= 0 or self.batch_size != 4:
            raise ValueError("Training requires whole four-seed batches and a cap in 1..20000")
        self.seeds = sorted(_integer(v, "evolution seed") for v in cfg["evolution_seeds"])
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("evolution seeds must be nonempty and unique")
        self.train_seeds = tuple(_integer(v, "train seed") for v in cfg["train_seeds"])
        self.selection_seeds = tuple(_integer(v, "selection seed") for v in cfg["selection_seeds"])
        self.screen_seeds = tuple(_integer(v, "screen seed") for v in cfg["screen_seeds"])
        if not self.train_seeds or len(self.selection_seeds) != 10 or len(self.screen_seeds) != 20:
            raise ValueError("Expected registered train, ten selection and twenty screen seeds")
        groups = [set(self.train_seeds), set(self.selection_seeds), set(self.screen_seeds)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Evaluation seed purposes must not overlap")
        self._networks = {}
        self._mother_index = 0
        self._failed = False

    def _mother(self, scaffold):
        supplied = getattr(scaffold, "seed", None)
        if supplied is not None:
            seed = _integer(supplied, "scaffold.seed")
            if seed not in self.seeds or complete(self.root / "training" / f"n{seed}" / "result"):
                raise BudgetError("Scaffold identifies an unregistered or completed mother")
            return seed
        while self._mother_index < len(self.seeds):
            seed = self.seeds[self._mother_index]
            if complete(self.root / "training" / f"n{seed}" / "result") is None:
                return seed
            self._mother_index += 1
        raise BudgetError("No registered unfinished mother; no replacement is allowed")

    def _mode(self, seeds):
        if seeds == self.selection_seeds:
            return "selection"
        if seeds == self.screen_seeds:
            return "screen"
        if len(seeds) == self.batch_size and all(seed in self.train_seeds for seed in seeds):
            return "train"
        raise BudgetError("Unregistered evaluation seed batch; no additional samples allowed")

    @staticmethod
    def _identity(record):
        return {name: record[name] for name in
                ("network_seed", "mode", "key", "adjacency_sha", "adjacency_shape", "adjacency_dtype", "seeds")}

    def _load(self, seed):
        if seed in self._networks:
            return self._networks[seed]
        mother = self.root / "training" / f"n{seed}"
        base = mother / "evaluation_budget"
        state = {"mother": mother, "base": base, "reserved": dict.fromkeys(("train", "selection", "screen"), 0),
                 "cached": dict.fromkeys(("train", "selection", "screen"), 0),
                 "identities": {}, "results": {}, "next_candidate": {}}
        completed = []
        for folder in sorted((mother / "generations").glob("g[0-9][0-9][0-9][0-9]")):
            if complete(folder):
                completed.append(int(folder.name[1:]))
        if completed != list(range(1, len(completed) + 1)):
            raise BudgetError("Generation checkpoint sequence is not contiguous")
        state["generation"] = len(completed) + 1
        reservations = {}
        for marker in sorted((base / "reservations").glob("*/attempt_*/completion.json")):
            unit = complete(marker.parent.parent)
            record = read(unit / "record.json")
            identity = self._identity(record)
            mode, key = record["mode"], record["key"]
            if record["network_seed"] != seed or mode not in state["reserved"]:
                raise BudgetError("Reservation belongs to the wrong mother or mode")
            charge = _integer(record["reserved_episodes"], "reserved_episodes")
            if charge != len(record["seeds"]) or charge <= 0 or self._mode(tuple(record["seeds"])) != mode:
                raise BudgetError("Reservation charge/seed identity differs")
            old = state["identities"].setdefault((mode, key), identity)
            if old != identity:
                raise BudgetError("Conflicting reservations for a candidate key")
            state["reserved"][mode] += charge
            reservations[str(unit.relative_to(self.root))] = (identity, sha(unit / "completion.json"))
        for marker in sorted((base / "cache").glob("*/*/attempt_*/completion.json")):
            unit = complete(marker.parent.parent)
            record = read(unit / "record.json")
            identity = self._identity(record)
            pair = (record["mode"], record["key"])
            reservation = reservations.get(record["reservation_path"])
            if (reservation != (identity, record["reservation_completion_sha256"]) or
                    unit.parent != base / "cache" / pair[0] / pair[1] or pair in state["results"]):
                raise BudgetError("Cache lacks a matching sealed reservation or has duplicate identity")
            self._check_episodes(record["episodes"], record["seeds"])
            state["results"][pair] = record
            state["cached"][pair[0]] += len(record["episodes"])
        for generation in completed:
            if any(("train", f"g{generation:04d}_c{candidate:03d}") not in state["results"]
                   for candidate in range(self.population)):
                raise BudgetError("Completed training lacks its budget caches; cannot retrofit a strict cap")
        if state["reserved"]["train"] > self.cap:
            raise BudgetError("Persisted conservative training reservations exceed the configured cap")
        self._networks[seed] = state
        self._status(seed, state)
        return state

    def _status(self, seed, state):
        state["mother"].mkdir(parents=True, exist_ok=True)
        write_json(state["mother"] / "budget_status.json", {
            "network_seed": seed, "training_budget_cap": self.cap,
            "training_reserved": state["reserved"]["train"],
            "completed_cached_training": state["cached"]["train"],
            "selection_reserved": state["reserved"]["selection"],
            "screen_reserved": state["reserved"]["screen"],
            "completed_cached_selection": state["cached"]["selection"],
            "completed_cached_screen": state["cached"]["screen"],
            "training_remaining_conservative": self.cap - state["reserved"]["train"],
            "counts_are_exact_physical_execution": False,
            "count_semantics": "Conservative sealed reservations; crashes may reserve before execution. "
                               "Cached episode counts are completed unique batches, not physical execution totals."})

    @staticmethod
    def _check_episodes(episodes, seeds):
        if (not isinstance(episodes, list) or len(episodes) != len(seeds) or
                any(not isinstance(row, dict) or row.get("seed") != seed for row, seed in zip(episodes, seeds))):
            raise BudgetError("Evaluator did not return the requested complete seed batch")
        json.dumps(episodes, allow_nan=False)

    def __call__(self, a, seeds, sc, encoder):
        if self._failed:
            raise BudgetError("Previous call failed; stop this worker and resume with a fresh budget wrapper")
        try:
            return self._evaluate(a, seeds, sc, encoder)
        except BaseException:
            self._failed = True
            raise

    def _evaluate(self, a, seeds, sc, encoder):
        requested = tuple(_integer(v, "episode seed") for v in seeds)
        mode = self._mode(requested)
        seed = self._mother(sc)
        state = self._load(seed)
        identity = _adjacency_identity(a)
        generation = candidate = None
        if mode == "train":
            generation = state["generation"]
            while complete(state["mother"] / "generations" / f"g{generation:04d}") is not None:
                generation += 1
            state["generation"] = generation
            candidate = state["next_candidate"].get(generation, 0)
            if candidate >= self.population:
                raise BudgetError("Extra candidate call before a completed generation checkpoint")
            if generation > self.cap // (self.population * self.batch_size):
                raise BudgetError("No additional scientific training generations allowed")
            state["next_candidate"][generation] = candidate + 1
            key = f"g{generation:04d}_c{candidate:03d}"
        else:
            key = identity["adjacency_sha"]
        record = {"network_seed": seed, "mode": mode, "key": key, **identity,
                  "seeds": list(requested), "generation": generation, "candidate_index": candidate}
        pair = (mode, key)
        old = state["identities"].get(pair)
        if old is not None and old != self._identity(record):
            raise BudgetError("Candidate cache/reservation adjacency or seeds differ; refusing replacement")
        if pair in state["results"]:
            return deepcopy(state["results"][pair]["episodes"])
        if mode == "train" and state["reserved"][mode] + len(requested) > self.cap:
            raise BudgetError("Conservative training reservation would exceed the strict episode cap")
        reservation = save_unit(state["base"] / "reservations" / ("r" + uuid4().hex),
                                {"record.json": {**record, "reserved_episodes": len(requested)}})
        state["identities"][pair] = self._identity(record)
        state["reserved"][mode] += len(requested)
        self._status(seed, state)
        # Keep the original whole-batch call and its argument objects unchanged.
        episodes = self.original_evaluate(a, seeds, sc, encoder)
        self._check_episodes(episodes, requested)
        result = {**record, "episodes": episodes, "reservation_path": str(reservation.relative_to(self.root)),
                  "reservation_completion_sha256": sha(reservation / "completion.json")}
        save_unit(state["base"] / "cache" / mode / key, {"record.json": result})
        state["results"][pair] = deepcopy(result)
        state["cached"][mode] += len(requested)
        self._status(seed, state)
        return episodes
