"""Conservative G2 reservations, including engineering, repeat, and retry costs."""

from pathlib import Path
from .e3c_formula_audit_v2.run import complete, read, save_unit


class BranchBudget:
    def __init__(self, root, mode):
        self.root, self.mode = Path(root), mode
        self.limits = dict(primary=576, engineering=0, repeat=8, retry=8) if mode == "forecasts" else dict(primary=384, engineering=8, repeat=8, retry=8)
        if mode not in ("forecasts", "truth"):
            raise ValueError("Unknown budget mode")
        self.records = []
        for parent in sorted((self.root/"budget"/mode).glob("r[0-9]*")):
            unit = complete(parent)
            if unit:
                self.records.append((unit, read(unit/"record.json")))
        if [r["sequence"] for _, r in self.records] != list(range(len(self.records))):
            raise ValueError("Non-contiguous reservation journal")
        self.counts()

    def counts(self):
        counts = {k: sum(r["category"] == k for _, r in self.records) for k in self.limits}
        if sum(counts.values()) != len(self.records) or any(counts[k]>v for k, v in self.limits.items()):
            raise ValueError("G2 budget exhausted or corrupt")
        if any(r["mode"] != self.mode or r["conservative_charge"] != 1 for _, r in self.records):
            raise ValueError("Invalid reservation mode/charge")
        return dict(**counts, reserved=len(self.records), cap=sum(self.limits.values()))

    def reserve(self, key, identity, category):
        if category not in ("primary", "engineering", "repeat"):
            raise ValueError("Caller cannot request retry directly")
        prior = [r for _, r in self.records if r["key"] == key]
        if any(r["identity"] != identity or r["original_category"] != category for r in prior):
            raise ValueError("Reservation input identity changed")
        actual = "retry" if prior else category
        if self.counts()[actual] >= self.limits[actual]:
            raise ValueError("No remaining " + actual + " reservations")
        record = dict(sequence=len(self.records), mode=self.mode, key=key, category=actual,
                      original_category=category, identity=identity, conservative_charge=1)
        unit = save_unit(self.root/"budget"/self.mode/f"r{len(self.records):04d}", {"record.json": record})
        self.records.append((unit, record))
        return unit
