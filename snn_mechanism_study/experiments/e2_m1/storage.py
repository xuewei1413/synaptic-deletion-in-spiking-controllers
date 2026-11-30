"""Frozen source links, prepared anchors and immutable sham branch units."""

from datetime import datetime, timezone
from functools import lru_cache
import importlib
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, read_json, write_json, sha256, complete_unit, verify_unit,
    new_unit, seal, npz, now, scaffold, load_encoder, UnifiedSNNController,
)
from .snapshots import build
from .dynamics import simulate
from .validation import compare_sham

DESIGN = STUDY / "protocols/E2_M1_pilot_v1_20261023.json"
FREEZE = STUDY / "protocols/E2_M1_pilot_v1_20261023.freeze.json"
PROTOCOL = STUDY / "protocols/E2_M1_sham_acceptance_v1_20261023.md"


def verify_design():
    freeze = read_json(FREEZE)
    for relative, expected in freeze["artifacts_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Frozen E2 design changed: " + relative)
    plan = read_json(DESIGN)
    for relative, expected in plan["sources"]["source_input_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Registered E1 source changed: " + relative)
    if len(plan["anchors"]) != 80 or plan["planned_counts"]["sham_branches"] != 160:
        raise ValueError("Unexpected design inventory")
    return plan


def source_files():
    files = common.source_files() + [DESIGN, FREEZE, DESIGN.with_suffix(".md"), PROTOCOL]
    for name in ("e1_localization", "e1_state_metrics", "e2_m1"):
        files += list((STUDY / "experiments" / name).glob("*.py"))
    return sorted(set(files))


def dependencies():
    names = ("gymnasium.core", "gymnasium.envs.classic_control.cartpole", "gymnasium.wrappers.common",
             "gymnasium.envs.registration", "gymnasium.utils.passive_env_checker")
    return {name: Path(importlib.import_module(name).__file__).resolve() for name in names}


def create_run(development=False):
    design = verify_design()
    common.verify_run(PROJECT / design["sources"]["source_run"])
    anchors = design["anchors"]
    if development:
        anchors = [a for a in anchors if a["network_seed"] == 261022100 and a["episode_seed"] == 261026000]
    cases = [{"id": a["id"] + "_sham_" + mode, "anchor_id": a["id"],
              "network_seed": a["network_seed"], "episode_seed": a["episode_seed"],
              "mode": mode, "variant": "sham", "deletion_count": 0}
             for a in anchors for mode in ("fixed_input", "closed_loop")]
    plan = {"schema": "E2-M1-sham-acceptance-v1", "study_date": "2026-10-23", "development": development,
            "engineering_acceptance_only": True, "formal_confirmation": False,
            "treatment_execution_authorized": False, "anchors": anchors, "cases": cases,
            "network_sources": design["sources"]["networks"],
            "normalization": design["sources"]["normalization_unit"],
            "source_input_sha256": design["sources"]["source_input_sha256"],
            "minimum_free_bytes": 5 * 1024 ** 3, "numeric_threads": 1}
    tag = "development" if development else "full"
    root = STUDY / "results" / ("E2_M1_sham_" + tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    write_json(root / "plan.json", plan)
    hashes, installed = {}, {}
    for file in source_files():
        relative = file.relative_to(PROJECT)
        destination = root / "execution_sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, destination)
        hashes[relative.as_posix()] = sha256(file)
    for name, file in dependencies().items():
        destination = root / "execution_dependencies" / (name + ".py")
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(file, destination)
        installed[name] = {"path": str(file), "archive": destination.relative_to(root).as_posix(), "sha256": sha256(file)}
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version, "numpy": np.__version__,
               "gymnasium": gym.__version__, "plan_sha256": sha256(root / "plan.json"),
               "source_sha256": hashes, "dependency_sources": installed})
    for name in ("snapshots", "branches", "startup_checks", "control_requests", "analysis", "audit"):
        (root / name).mkdir()
    write_json(root / "progress.json", {"status": "created", "completed_snapshots": 0, "completed_branches": 0,
               "planned_snapshots": len(anchors), "planned_branches": len(cases), "current": None,
               "sessions": [], "acknowledged_requests": []})
    return root


def verify_run(root):
    m = read_json(root / "manifest.json")
    if (m["python"], m["numpy"], m["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Execution environment changed")
    if sha256(root / "plan.json") != m["plan_sha256"]:
        raise ValueError("Acceptance plan changed")
    for relative, expected in m["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Acceptance source changed: " + relative)
    for item in m["dependency_sources"].values():
        if sha256(item["path"]) != item["sha256"] or sha256(root / item["archive"]) != item["sha256"]:
            raise ValueError("Installed dependency source changed")
    p = read_json(root / "plan.json")
    for relative, expected in p["source_input_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Source input changed: " + relative)
    if not p["engineering_acceptance_only"] or p["treatment_execution_authorized"]:
        raise ValueError("This entry is restricted to engineering sham acceptance")
    if any(c["variant"] != "sham" or c["deletion_count"] != 0 for c in p["cases"]):
        raise ValueError("Nonzero deletion is not enabled")
    if len({c["id"] for c in p["cases"]}) != len(p["cases"]):
        raise ValueError("Duplicate acceptance cases")
    for anchor in p["anchors"]:
        unit = complete_unit(root / "snapshots" / anchor["id"])
        if unit is not None and read_json(unit / "snapshot.json")["anchor"] != anchor:
            raise ValueError("Saved anchor identity changed")
    for case in p["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is not None and read_json(unit / "case.json") != case:
            raise ValueError("Saved branch identity changed")
    return p


@lru_cache(maxsize=1)
def load_record(relative):
    folder = PROJECT / relative
    verify_unit(folder)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    for value in arrays.values():
        value.flags.writeable = False
    return arrays, read_json(folder / "episode.json")


@lru_cache(maxsize=4)
def network(seed, selected_unit, normalization):
    sc, encoder = scaffold(seed), load_encoder(PROJECT / normalization)
    with np.load(PROJECT / selected_unit / "network.npz", allow_pickle=False) as stored:
        adjacency = stored["adjacency"].copy()
    weights = UnifiedSNNController(sc, adjacency, encoder).W
    weights.flags.writeable = False
    return sc, encoder, weights


def prior_failure(parent):
    failures = list(parent.glob("attempt_*/failure.json"))
    if failures:
        raise ValueError("Prior quality failure requires review: " + str(failures[0]))


def prepare_snapshot(root, plan, anchor):
    if anchor not in plan["anchors"]:
        raise ValueError("Unregistered anchor")
    parent = root / "snapshots" / anchor["id"]
    unit = complete_unit(parent)
    if unit is not None:
        if read_json(unit / "snapshot.json")["anchor"] != anchor:
            raise ValueError("Saved snapshot identity differs")
        return unit, True
    prior_failure(parent)
    unit, started = new_unit(parent), time.perf_counter()
    try:
        source = next(n for n in plan["network_sources"] if n["network_seed"] == anchor["network_seed"])
        sc, encoder, _ = network(anchor["network_seed"], source["selected_unit"], plan["normalization"])
        arrays, metadata = load_record(anchor["record_unit"])
        initial, environment = build(arrays, metadata, anchor, sc, encoder)
        npz(unit / "initial_state.npz", **initial)
        write_json(unit / "environment.json", environment)
        write_json(unit / "snapshot.json", {"anchor": anchor, "prepared": True,
                   "reconstructed_from_past_actions": True, "source_record": anchor["record_unit"],
                   "elapsed_seconds": time.perf_counter() - started})
        seal(unit)
    except Exception:
        write_json(unit / "failure.json", {"at_utc": now(), "traceback": traceback.format_exc()})
        raise
    return unit, False


def execute_case(root, plan, case):
    if case not in plan["cases"] or case["variant"] != "sham" or case["deletion_count"] != 0:
        raise ValueError("Only registered zero-deletion branches are enabled")
    parent = root / "branches" / case["id"]
    unit = complete_unit(parent)
    if unit is not None:
        if read_json(unit / "case.json") != case:
            raise ValueError("Saved branch identity differs")
        return unit, True
    prior_failure(parent)
    anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
    source = next(n for n in plan["network_sources"] if n["network_seed"] == case["network_seed"])
    saved, _ = prepare_snapshot(root, plan, anchor)
    unit, started = new_unit(parent), time.perf_counter()
    write_json(unit / "case.json", case)
    try:
        snapshot = read_json(saved / "environment.json")
        with np.load(saved / "initial_state.npz", allow_pickle=False) as stored:
            initial = {key: stored[key] for key in stored.files}
        sc, encoder, weights = network(case["network_seed"], source["selected_unit"], plan["normalization"])
        arrays, metadata = load_record(anchor["record_unit"])
        a = anchor["completed_environment_steps"]
        replay = arrays["observations"][a:a + 6].copy() if case["mode"] == "fixed_input" else None
        data, ending = simulate(weights, encoder, sc, snapshot, initial, case["mode"], replay)
        npz(unit / "trajectory.npz", **data)
        write_json(unit / "ending.json", ending)
        write_json(unit / "snapshot_reference.json", {"unit": saved.relative_to(root).as_posix(),
                   "completion_sha256": sha256(saved / "completion.json")})
        quality = compare_sham(data, ending, arrays, metadata, anchor, case["mode"], sc)
        write_json(unit / "quality.json", quality)
        write_json(unit / "runtime.json", {"elapsed_seconds": time.perf_counter() - started,
                   "raw_array_bytes": sum(value.nbytes for value in data.values()),
                   "compressed_trajectory_bytes": (unit / "trajectory.npz").stat().st_size})
        seal(unit)
    except Exception:
        write_json(unit / "failure.json", {"at_utc": now(), "traceback": traceback.format_exc()})
        raise
    return unit, False
