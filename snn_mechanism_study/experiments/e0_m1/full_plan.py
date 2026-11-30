"""Expand the approved E0 design without executing a simulation."""

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

from .simulator import Probe, describe, validate


ROLES = {"A": 0, "B": 1, "P": 2, "E1": 8, "E2": 9,
         "X": 10, "I": 11, "Y": 12, "O0": 126, "O1": 127}
EDGES = {
    "T1": (("A", "E1"), ("E1", "E2"), ("E2", "O1")),
    "T2": (("A", "X"), ("X", "O1"), ("P", "I"), ("I", "X")),
    "T3": (("A", "E1"), ("E1", "X"), ("X", "O1"), ("B", "E2"), ("E2", "X")),
    "T3-S": (("A", "E1"), ("E1", "X"), ("X", "O1"),
             ("B", "E2"), ("E2", "Y"), ("Y", "O0")),
    "T4": (("A", "E1"), ("E1", "X"), ("X", "O1"), ("B", "I"), ("I", "X")),
    "T5": (("A", "E1"), ("E1", "E2"), ("E2", "E1"), ("E1", "O1")),
}
CUTS = {"intact": None, "sham": None, "cut_forward": ("E1", "E2"),
        "cut_return": ("E2", "E1"), "cut_output": ("E1", "O1")}
GAPS = (1, 2, 5, 10, 20)
SCHEMA = "E0-M1-full-v1"


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def probe_spec(probe):
    value = describe(probe)
    value.pop("adjacency_target_source")
    value["adjacency_shape"] = [128, 128]
    value["adjacency_edges_target_source"] = np.argwhere(probe.adjacency != 0).tolist()
    return value


@dataclass(frozen=True)
class Group:
    experiment: str
    motif: str
    history: str = "R"
    phase: int = 1
    boundary: str = "legacy"
    gap: int = 0
    order: str = "single"
    operation: str = "intact"

    @property
    def key(self):
        return (f"{self.experiment.replace('.', '_')}_{self.motif}_{self.history}"
                f"_p{self.phase:02}_{self.boundary}_d{self.gap:02}_{self.order}_{self.operation}")

    @property
    def start(self):
        return {1: 21, 18: 38}[self.phase]

    @property
    def stop(self):
        return self.start + 99

    @property
    def n_steps(self):
        return ((self.stop + 19) // 20) * 20

    @property
    def hidden_roles(self):
        nodes = {n for edge in EDGES[self.motif] for n in edge}
        return tuple(n for n in ROLES if n in nodes and 8 <= ROLES[n] < 126)

    @property
    def branches(self):
        if self.experiment == "E0.2":
            return ("0", "F", "S", "FS")
        if self.experiment in ("E0.3", "E0.4"):
            return ("0", "A", "B", "AB")
        return ("0", "A")


def events_for(group, branch):
    if branch not in group.branches:
        raise ValueError("Branch is not part of this comparison")
    s, d = group.start, group.gap
    events = {}

    def add(step, role):
        events.setdefault(step, []).append(ROLES[role])

    if group.history == "P":
        if group.motif != "T2":
            raise ValueError("Only T2 has the declared preparation branch")
        add(s - 3, "P")
    if group.experiment == "E0.2":
        if branch in ("F", "FS"):
            add(s, "A")
        if branch in ("S", "FS"):
            add(s + d, "A")
    elif group.experiment in ("E0.3", "E0.4"):
        a, b = (s + d, s) if group.order == "BA" else (s, s + d)
        if branch in ("A", "AB"):
            add(a, "A")
        if branch in ("B", "AB"):
            add(b, "B")
    elif branch == "A":
        add(s, "A")
    return {k: tuple(sorted(v)) for k, v in sorted(events.items())}


def make_probe(group, branch):
    if group.phase not in (1, 18) or group.boundary not in ("legacy", "continuous"):
        raise ValueError("Unknown phase or boundary")
    if group.history not in ("R", "P") or group.operation not in CUTS:
        raise ValueError("Unknown history or operation")
    if group.operation != "intact" and group.motif != "T5":
        raise ValueError("Structural controls belong to T5")
    adjacency = np.zeros((128, 128), dtype=np.int8)
    for source, target in EDGES[group.motif]:
        if (source, target) != CUTS[group.operation]:
            adjacency[ROLES[target], ROLES[source]] = 1
    types = np.zeros(128, dtype=np.int8)
    types[8:126] = 1
    types[[11, *range(84, 118)]] = -1
    probe = Probe(group.key + "_" + branch, adjacency, types, np.zeros(128),
                  n_steps=group.n_steps, boundary=group.boundary,
                  input_events=events_for(group, branch))
    validate(probe)
    return probe


def all_groups():
    groups = []
    for phase in (1, 18):
        for boundary in ("legacy", "continuous"):
            for motif, history in [(f"T{i}", "R") for i in range(1, 6)] + [("T2", "P")]:
                groups.append(Group("E0.1", motif, history, phase, boundary))
            for history in ("R", "P"):
                for gap in GAPS:
                    groups.append(Group("E0.2", "T2", history, phase, boundary, gap, "repeat"))
            for motif in ("T3", "T3-S"):
                groups.append(Group("E0.3", motif, "R", phase, boundary, 0, "simultaneous"))
            for gap, order in [(0, "simultaneous")] + [(d, o) for d in GAPS for o in ("AB", "BA")]:
                groups.append(Group("E0.4", "T4", "R", phase, boundary, gap, order))
            for operation in CUTS:
                groups.append(Group("E0.loop", "T5", "R", phase, boundary, operation=operation))
    if len(groups) != 136 or sum(len(g.branches) for g in groups) != 456:
        raise ValueError("Approved condition counts changed")
    if len({g.key for g in groups}) != len(groups):
        raise ValueError("Duplicate group identifier")
    return groups


def smoke_groups():
    """Known examples for development, not the full response experiment."""
    return [
        Group("E0.1", "T1", phase=18, boundary=b) for b in ("legacy", "continuous")
    ] + [
        Group("E0.1", "T2", "P"),
        Group("E0.2", "T2", "P", gap=1, order="repeat"),
        Group("E0.3", "T3", order="simultaneous"),
        Group("E0.3", "T3-S", order="simultaneous"),
        Group("E0.4", "T4", gap=1, order="BA"),
        Group("E0.loop", "T5"),
        Group("E0.loop", "T5", boundary="continuous"),
        Group("E0.loop", "T5", boundary="continuous", operation="cut_output"),
    ]


def build_plan(groups=None):
    from .full_predictions import predictions

    groups = all_groups() if groups is None else groups
    trajectories, comparisons = {}, []
    for group in groups:
        branches = {}
        for branch in group.branches:
            probe = make_probe(group, branch)
            payload = describe(probe)
            payload.pop("name")
            content_hash = digest(payload)
            # Sham must execute independently even when its numerical input is identical.
            identity = digest({"content": content_hash, "execution_tag": group.operation == "sham"})
            tid = "tr_" + identity[:20]
            trajectories.setdefault(tid, {
                "id": tid, "content_sha256": content_hash,
                "representative_group": asdict(group), "branch": branch,
                "probe": probe_spec(probe), "prediction": predictions(group, branch),
                "sham_independent_execution": group.operation == "sham",
            })
            branches[branch] = tid
        comparisons.append({"id": group.key, "group": asdict(group), "branches": branches,
                            "analysis_start": group.start, "analysis_stop": group.stop,
                            "hidden_roles": list(group.hidden_roles)})
    return {"schema": SCHEMA, "roles": ROLES, "groups": comparisons,
            "trajectories": trajectories, "group_count": len(comparisons),
            "branch_record_count": sum(len(g["branches"]) for g in comparisons),
            "unique_trajectory_count": len(trajectories),
            "independent_network_sample_size": None,
            "prediction_provenance": "Analytic expectations from declared rules; known development cases, not independent mechanism confirmation."}
