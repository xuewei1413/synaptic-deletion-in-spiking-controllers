"""Whole-branch G3 reservations; retries are conservatively charged, never refunded."""

from pathlib import Path
from .e3c_formula_audit_v2.run import complete, read, save_unit


class BranchBudget:
    def __init__(self, root, phase):
        if phase not in ("forecasts", "truth"):
            raise ValueError("Unknown G3 phase")
        self.root, self.phase = Path(root), phase
        self.limits = dict(primary=576, repeat=8, engineering=0 if phase == "forecasts" else 16, retry=16)
        self.records = []
        for parent in sorted((self.root/"budget"/phase).glob("r[0-9]*")):
            u = complete(parent)
            if u: self.records.append((u, read(u/"record.json")))
        if [r["sequence"] for _, r in self.records] != list(range(len(self.records))):
            raise ValueError("Non-contiguous G3 reservation journal")
        self.counts()

    def counts(self):
        counts = {k: sum(r["category"] == k for _, r in self.records) for k in self.limits}
        if sum(counts.values()) != len(self.records) or any(counts[k] > v for k, v in self.limits.items()):
            raise ValueError("G3 branch budget exhausted or corrupt")
        if any(r["phase"] != self.phase or r["charge"] != 1 for _, r in self.records):
            raise ValueError("Invalid G3 reservation")
        return dict(**counts, reserved=len(self.records), cap=sum(self.limits.values()))

    def reserve(self, key, identity, category):
        if category not in ("primary", "repeat", "engineering"):
            raise ValueError("Invalid requested category")
        prior = [r for _, r in self.records if r["key"] == key]
        if any(r["identity"] != identity or r["original_category"] != category for r in prior):
            raise ValueError("A reserved input identity cannot change")
        actual = "retry" if prior else category
        if self.counts()[actual] >= self.limits[actual]:
            raise ValueError("No remaining G3 " + actual + " reservations")
        r = dict(sequence=len(self.records), phase=self.phase, key=key, identity=identity,
                 category=actual, original_category=category, charge=1)
        u = save_unit(self.root/"budget"/self.phase/f"r{len(self.records):04d}", {"record.json": r})
        self.records.append((u, r))
        return u
