"""Approved GF2 whole-trajectory caps, including all failed attempts."""

from pathlib import Path
from .generalization_g3_budget import BranchBudget as PreviousBudget
from .e3c_formula_audit_v2.run import complete, read


class BranchBudget(PreviousBudget):
    def __init__(self, root, phase):
        if phase not in ("forecasts", "truth"):
            raise ValueError("Unknown GF2 phase")
        self.root, self.phase = Path(root), phase
        self.limits = dict(primary=2560 if phase == "forecasts" else 5120,
                           repeat=32, engineering=0, retry=64)
        self.records = []
        for parent in sorted((self.root/"budget"/phase).glob("r[0-9]*")):
            u = complete(parent)
            if u:
                self.records.append((u, read(u/"record.json")))
        if [r["sequence"] for _, r in self.records] != list(range(len(self.records))):
            raise ValueError("Non-contiguous GF2 reservations")
        self.counts()

