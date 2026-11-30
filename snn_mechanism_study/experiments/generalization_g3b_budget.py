"""Approved supplementary caps, including repeats, engineering and lost work."""

from .generalization_g3_budget import BranchBudget as PreviousBudget


class BranchBudget(PreviousBudget):
    def __init__(self,root,phase):
        super().__init__(root,phase)
        self.limits=dict(primary=170,repeat=7,engineering=14 if phase=="truth" else 0,retry=8)
        self.counts()
