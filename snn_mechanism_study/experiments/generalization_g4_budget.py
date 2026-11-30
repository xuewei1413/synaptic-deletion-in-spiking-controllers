"""G4 branch costs use the preregistered ceiling, including lost reservations."""

from .generalization_g3_budget import BranchBudget as PreviousBudget
from pathlib import Path
from .e3c_formula_audit_v2.run import complete,read


class BranchBudget(PreviousBudget):
    def __init__(self,root,phase):
        if phase not in ("forecasts","truth"):raise ValueError("Unknown G4 phase")
        self.root,self.phase=Path(root),phase
        self.limits=dict(primary=1152 if phase=="forecasts" else 1120,repeat=16,
            engineering=16 if phase=="truth" else 0,retry=16)
        self.records=[]
        for parent in sorted((self.root/"budget"/phase).glob("r[0-9]*")):
            u=complete(parent)
            if u:self.records.append((u,read(u/"record.json")))
        if [r["sequence"] for _,r in self.records]!=list(range(len(self.records))):raise ValueError("Non-contiguous G4 reservations")
        self.counts()
