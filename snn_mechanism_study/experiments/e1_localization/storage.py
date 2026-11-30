"""Source-linked plans and frozen input provenance for the localization supplement."""

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, read_json, write_json, sha256, complete_unit, verify_unit, now,
)
from .kernel import CONDITIONS

SOURCE = STUDY / "results/E1_M1_pilot_20261022T033243_0d8923"
PROTOCOL = STUDY / "protocols/E1_M1_localization_v1_20261022.md"


def register_unit(folder, registry):
    marker = folder / "completion.json"
    values = verify_unit(folder)
    for path in [marker, *[folder / name for name in values["files"]]]:
        registry[path.relative_to(PROJECT).as_posix()] = sha256(path)


def build_plan(development=False):
    old = common.verify_run(SOURCE)
    state = read_json(SOURCE / "progress.json")
    if state["status"] != "completed" or state["accepted"] != list(range(261022100, 261022104)):
        raise ValueError("Expected completed four-network pilot")
    registry = {}
    for path in (SOURCE / "config.json", SOURCE / "manifest.json"):
        registry[path.relative_to(PROJECT).as_posix()] = sha256(path)
    norm = complete_unit(SOURCE / "normalization")
    register_unit(norm, registry)
    networks = state["accepted"][:1] if development else state["accepted"]
    episodes = old["record_seeds"][:1] if development else old["record_seeds"]
    sources = {}
    for seed in networks:
        parent = SOURCE / "attempts" / str(seed)
        network = complete_unit(parent / "selected")
        register_unit(network, registry)
        for episode in episodes:
            record, probe = (complete_unit(parent / name / str(episode)) for name in ("records", "probes"))
            register_unit(record, registry)
            register_unit(probe, registry)
            sources[(seed, episode)] = {"network": network.relative_to(PROJECT).as_posix(),
                "record": record.relative_to(PROJECT).as_posix(), "old_probe": probe.relative_to(PROJECT).as_posix()}
    cases, batches = [], []
    for phase in (1, 5, 15):
        for mode in ("constant", "replay"):
            batch = f"p{phase:02d}_{mode}"
            ids = []
            for seed in networks:
                for episode in episodes:
                    case = {"id": f"n{seed}_e{episode}_{batch}", "batch": batch,
                            "network_seed": seed, "episode_seed": episode, "phase": phase,
                            "input_mode": mode, **sources[(seed, episode)]}
                    cases.append(case)
                    ids.append(case["id"])
            batches.append({"id": batch, "case_ids": ids})
    return {"schema": "E1-M1-localization-v1", "study_date": "2026-10-22", "development": development,
            "source_run": SOURCE.relative_to(PROJECT).as_posix(), "normalization": norm.relative_to(PROJECT).as_posix(),
            "decision_index": 20, "windows": 6, "conditions": CONDITIONS, "cases": cases, "batches": batches,
            "planned_cases": len(cases), "planned_branches": len(cases) * len(CONDITIONS),
            "source_networks": networks, "source_episodes": episodes, "formal_confirmation": False,
            "minimum_free_bytes": 5 * 1024**3}, registry


def create_run(development=False):
    plan, inputs = build_plan(development)
    tag = "acceptance" if development else "full"
    root = STUDY / "results" / ("E1_localization_" + tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir(parents=True)
    write_json(root / "plan.json", plan)
    hashes = {}
    files = common.source_files() + list(Path(__file__).parent.glob("*.py")) + [PROTOCOL]
    for file in sorted(set(files)):
        relative = file.relative_to(PROJECT)
        destination = root / "execution_sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, destination)
        hashes[relative.as_posix()] = sha256(file)
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version, "numpy": np.__version__,
        "gymnasium": gym.__version__, "plan_sha256": sha256(root / "plan.json"),
        "source_sha256": hashes, "input_sha256": inputs})
    for name in ("units", "control_requests", "startup_checks", "analysis"):
        (root / name).mkdir()
    write_json(root / "progress.json", {"status": "created", "completed_cases": 0, "missing_cases": 0,
        "planned_cases": len(plan["cases"]), "current_case": None, "current_batch": None,
        "batches": {b["id"]: "pending" for b in plan["batches"]}, "sessions": [], "acknowledged_requests": []})
    return root


def verify_run(root):
    manifest = read_json(root / "manifest.json")
    if (sys.version, np.__version__, gym.__version__) != (manifest["python"], manifest["numpy"], manifest["gymnasium"]):
        raise ValueError("Execution environment changed")
    if sha256(root / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Frozen plan changed")
    for relative, expected in manifest["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Execution source changed: " + relative)
    for relative, expected in manifest["input_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Source input changed: " + relative)
    plan = read_json(root / "plan.json")
    if plan["conditions"] != CONDITIONS:
        raise ValueError("Condition definitions changed")
    for case in plan["cases"]:
        folder = complete_unit(root / "units" / case["id"])
        if folder is not None and read_json(folder / "case.json") != case:
            raise ValueError("Saved case identity differs from the plan")
    return plan


@lru_cache(maxsize=40)
def load_anchor(record):
    folder = PROJECT / record
    with np.load(folder / "trajectory.npz", allow_pickle=False) as arrays:
        if len(arrays["actions"]) < 26:
            return None
        return {key: arrays[key][20:26].copy() for key in
                ("observations", "start_v", "counts", "actions", "v_pre", "v_post", "spikes", "synaptic")}


@lru_cache(maxsize=40)
def load_old_probe(relative):
    folder = PROJECT / relative
    if not read_json(folder / "probe.json")["available"]:
        return None
    with np.load(folder / "responses.npz", allow_pickle=False) as values:
        return {k: values[k].copy() for k in values.files}


@lru_cache(maxsize=4)
def load_network(relative):
    with np.load(PROJECT / relative / "network.npz", allow_pickle=False) as arrays:
        return arrays["adjacency"].astype(np.float64)
