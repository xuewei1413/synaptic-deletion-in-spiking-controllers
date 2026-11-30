"""Sealed, conservative whole-branch reservations; callers hold the run lock."""

from pathlib import Path
from .e3c_formula_audit_v2.run import complete, read, save_unit


class BranchBudget:
    def __init__(self, root, mode):
        if mode not in ("forecasts", "truth"):
            raise ValueError("Unknown branch budget")
        self.root, self.mode = Path(root), mode
        self.records = []
        for parent in sorted((self.root / "budget" / mode).glob("r[0-9]*")):
            unit = complete(parent)
            if unit:
                self.records.append((unit, read(unit / "record.json")))
        if [r["sequence"] for _, r in self.records] != list(range(len(self.records))):
            raise ValueError("Reservation sequence is not contiguous")
        self._check()

    def _check(self):
        counts = {k: sum(r["category"] == k for _, r in self.records) for k in ("primary", "repeat", "retry")}
        if sum(counts.values()) != len(self.records) or any(r["mode"] != self.mode or r["conservative_charge"] != 1 for _, r in self.records):
            raise ValueError("Invalid reservation category, mode or charge")
        if counts["primary"] > 512 or counts["repeat"] > 16 or counts["retry"] > 16 or len(self.records) > 544:
            raise ValueError("G1 conservative branch budget exhausted")
        return counts

    def reserve(self, key, identity):
        prior = [r for _, r in self.records if r["key"] == key]
        if any(r["identity"] != identity for r in prior):
            raise ValueError("Changed input identity for an existing reservation")
        category = "retry" if prior else "repeat" if key.endswith("__repeat") else "primary"
        limits = dict(primary=512, repeat=16, retry=16)
        if self._check()[category] >= limits[category] or len(self.records) >= 544:
            raise ValueError("No remaining " + category + " reservation")
        sequence = len(self.records)
        record = dict(sequence=sequence, mode=self.mode, key=key, category=category,
                      identity=identity, conservative_charge=1)
        unit = save_unit(self.root / "budget" / self.mode / f"r{sequence:04d}", {"record.json": record})
        self.records.append((unit, record))
        return unit

    def counts(self):
        return {**self._check(), "reserved": len(self.records), "cap": 544}
