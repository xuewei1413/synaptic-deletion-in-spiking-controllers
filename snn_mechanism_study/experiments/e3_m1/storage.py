"""Immutable E3 inventories, snapshots and independently saved branches."""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, read_json, sha256, complete_unit, verify_unit,
    new_unit, seal, npz, now,
)
from snn_mechanism_study.experiments.e2_m1 import storage as legacy
from snn_mechanism_study.experiments.e2_m1.validation import compare_sham
from .design import PROTOCOL, DRAFT, DESIGN, FREEZE, verify_design, cases_for, operation
from .kernel import simulate
from .metrics import validate, measure
from .io import write_json


def source_files():
    files = legacy.source_files() + list(Path(__file__).parent.glob("*.py"))
    files += list((STUDY / "experiments/e2_lesion").glob("*.py"))
    return sorted(set(files + [PROTOCOL, DRAFT, DESIGN, FREEZE]))


def baseline_case(plan, case):
    op = next(o for o in plan["operations"] if o["id"] == case["operation_id"])
    zero = operation(op["phase"], op["length"])["id"]
    return next(c for c in plan["cases"] if c["anchor_id"] == case["anchor_id"] and
                c["mode"] == case["mode"] and c["operation_id"] == zero)


def load_branch(unit):
    with np.load(unit / "trajectory.npz", allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}, read_json(unit / "ending.json")


def create_run(engineering, engineering_run=None):
    design = verify_design()
    seen = None
    if not engineering:
        if engineering_run is None:
            raise ValueError("Completed engineering acceptance required")
        old_root = Path(engineering_run).resolve()
        old = verify_run(old_root)
        audited = complete_unit(old_root / "audit")
        state = read_json(old_root / "progress.json")
        if not old["engineering_acceptance_only"] or state["status"] != "acceptance_completed" or audited is None:
            raise ValueError("Engineering acceptance not complete")
        if not read_json(audited / "audit.json")["passed"]:
            raise ValueError("Engineering audit failed")
        seen = {"directory": old_root.relative_to(PROJECT).as_posix(),
                "audit_unit": audited.relative_to(old_root).as_posix(),
                "audit_completion_sha256": sha256(audited / "completion.json"),
                "case_ids": [c["id"] for c in old["cases"]], "import_engineering_trajectories": False}
    plan = {"schema": "E3-A-M1-entry-v1", "engineering_acceptance_only": engineering,
            "formal_confirmation": False, "anchors": design["anchors"], "operations": design["operations"],
            "cases": cases_for(design, engineering), "network_sources": design["sources"]["networks"],
            "normalization": design["sources"]["normalization_unit"],
            "source_input_sha256": design["sources"]["source_input_sha256"],
            "minimum_free_bytes": 5 * 1024**3, "numeric_threads": 1,
            "engineering_conditions_previously_seen": seen}
    tag = "acceptance" if engineering else "development_prepared"
    root = STUDY / "results" / ("E3_A_M1_" + tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    write_json(root / "plan.json", plan)
    hashes, installed = {}, {}
    for file in source_files():
        relative = file.relative_to(PROJECT)
        target = root / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[relative.as_posix()] = sha256(file)
    for name, file in legacy.dependencies().items():
        target = root / "execution_dependencies" / (name + ".py")
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(file, target)
        installed[name] = {"path": str(file), "archive": target.relative_to(root).as_posix(), "sha256": sha256(file)}
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version, "numpy": np.__version__,
               "gymnasium": gym.__version__, "plan_sha256": sha256(root / "plan.json"),
               "source_sha256": hashes, "dependency_sources": installed})
    for name in ("inventory", "networks", "snapshots", "branches", "startup_checks", "control_requests", "audit", "analysis", "launch_authorization"):
        (root / name).mkdir()
    entries = []
    for source in plan["network_sources"]:
        sc, encoder, weights = legacy.network(source["network_seed"], source["selected_unit"], plan["normalization"])
        if np.any(weights[:, -2:]):
            raise ValueError("Source has output feedback")
        unit = new_unit(root / "networks" / str(source["network_seed"]))
        with np.load(PROJECT / source["selected_unit"] / "network.npz", allow_pickle=False) as saved:
            adjacency = saved["adjacency"].copy()
        npz(unit / "network.npz", adjacency=adjacency, weights=weights, neuron_types=sc.neuron_types, module_labels=sc.module_labels)
        write_json(unit / "source.json", source)
        seal(unit)
        entries.append({"network_seed": source["network_seed"], "unit": unit.relative_to(root).as_posix(),
                        "completion_sha256": sha256(unit / "completion.json")})
    unit = new_unit(root / "inventory")
    write_json(unit / "inventory.json", {"operations": plan["operations"], "cases": plan["cases"], "networks": entries,
               "before_any_branch": True, "design_freeze_sha256": sha256(FREEZE)})
    seal(unit)
    manifest = read_json(root / "manifest.json")
    manifest["inventory_completion_sha256"] = sha256(unit / "completion.json")
    write_json(root / "manifest.json", manifest)
    write_json(root / "progress.json", {"status": "prepared", "completed_snapshots": 0, "completed_branches": 0,
               "planned_snapshots": 16, "planned_branches": len(plan["cases"]), "current": None,
               "sessions": [], "acknowledged_requests": [], "error": None})
    verify_run(root)
    return root


def verify_run(root):
    root = Path(root)
    m = read_json(root / "manifest.json")
    if (m["python"], m["numpy"], m["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Execution environment changed")
    if sha256(root / "plan.json") != m["plan_sha256"]:
        raise ValueError("Execution plan changed")
    for relative, expected in m["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Execution source changed: " + relative)
    for item in m["dependency_sources"].values():
        if sha256(item["path"]) != item["sha256"] or sha256(root / item["archive"]) != item["sha256"]:
            raise ValueError("Execution dependency changed")
    design, p = verify_design(), read_json(root / "plan.json")
    if p["anchors"] != design["anchors"] or p["operations"] != design["operations"] or p["cases"] != cases_for(design, p["engineering_acceptance_only"]):
        raise ValueError("Inventory differs from design")
    if p["network_sources"] != design["sources"]["networks"] or p["normalization"] != design["sources"]["normalization_unit"]:
        raise ValueError("Source identity differs")
    if p["source_input_sha256"] != design["sources"]["source_input_sha256"]:
        raise ValueError("Source hash inventory differs")
    for relative, expected in p["source_input_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Source input changed: " + relative)
    unit = complete_unit(root / "inventory")
    if unit is None or sha256(unit / "completion.json") != m["inventory_completion_sha256"]:
        raise ValueError("Missing or changed operation inventory")
    inventory = read_json(unit / "inventory.json")
    if inventory["operations"] != p["operations"] or inventory["cases"] != p["cases"] or inventory["design_freeze_sha256"] != sha256(FREEZE):
        raise ValueError("Saved operation inventory changed")
    if len(inventory["networks"]) != 4 or not inventory["before_any_branch"]:
        raise ValueError("Network inventory incomplete")
    for entry in inventory["networks"]:
        network = complete_unit(root / "networks" / str(entry["network_seed"]))
        if network is None or entry["unit"] != network.relative_to(root).as_posix() or sha256(network / "completion.json") != entry["completion_sha256"]:
            raise ValueError("Saved network changed")
        source = next(s for s in p["network_sources"] if s["network_seed"] == entry["network_seed"])
        if read_json(network / "source.json") != source:
            raise ValueError("Saved network source changed")
        sc, _, weights = legacy.network(source["network_seed"], source["selected_unit"], p["normalization"])
        with np.load(network / "network.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["weights"], weights)
            np.testing.assert_array_equal(saved["neuron_types"], sc.neuron_types)
            np.testing.assert_array_equal(saved["module_labels"], sc.module_labels)
            with np.load(PROJECT / source["selected_unit"] / "network.npz", allow_pickle=False) as native:
                np.testing.assert_array_equal(saved["adjacency"], native["adjacency"])
    seen = p["engineering_conditions_previously_seen"]
    if seen is not None:
        audit = PROJECT / seen["directory"] / seen["audit_unit"]
        verify_unit(audit)
        if sha256(audit / "completion.json") != seen["audit_completion_sha256"]:
            raise ValueError("Engineering receipt changed")
    for name, items in (("snapshots", p["anchors"]), ("branches", p["cases"])):
        for item in items:
            saved = complete_unit(root / name / item["id"])
            if saved is not None:
                info = read_json(saved / ("snapshot.json" if name == "snapshots" else "case.json"))
                if (info["anchor"] if name == "snapshots" else info) != item:
                    raise ValueError("Saved unit identity changed")
    return p


def execute_case(root, plan, case):
    if case not in plan["cases"]:
        raise ValueError("Unregistered branch")
    parent = root / "branches" / case["id"]
    existing = complete_unit(parent)
    if existing is not None:
        if read_json(existing / "case.json") != case:
            raise ValueError("Saved branch identity changed")
        return existing, True
    legacy.prior_failure(parent)
    anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
    source = next(s for s in plan["network_sources"] if s["network_seed"] == case["network_seed"])
    op = next(o for o in plan["operations"] if o["id"] == case["operation_id"])
    snapshot_unit, _ = legacy.prepare_snapshot(root, plan, anchor)
    base_unit = None if case["is_sham"] else complete_unit(root / "branches" / baseline_case(plan, case)["id"])
    if not case["is_sham"] and base_unit is None:
        raise ValueError("Matched phase/duration sham required first")
    unit, started = new_unit(parent), time.perf_counter()
    write_json(unit / "case.json", case)
    try:
        snapshot = read_json(snapshot_unit / "environment.json")
        with np.load(snapshot_unit / "initial_state.npz", allow_pickle=False) as saved:
            initial = {key: saved[key] for key in saved.files}
        sc, encoder, weights = legacy.network(case["network_seed"], source["selected_unit"], plan["normalization"])
        original, metadata = legacy.load_record(anchor["record_unit"])
        a = anchor["completed_environment_steps"]
        replay = original["observations"][a:a + 6].copy() if case["mode"] == "fixed_input" else None
        data, ending = simulate(weights, encoder, sc, snapshot, initial, case["mode"], op, replay)
        npz(unit / "trajectory.npz", **data)
        write_json(unit / "ending.json", ending)
        base, base_ending = (data, ending) if base_unit is None else load_branch(base_unit)
        quality = validate(data, ending, base, initial, anchor, case["mode"], op)
        quality["original_sham_check"] = compare_sham(data, ending, original, metadata, anchor, case["mode"], sc) if case["is_sham"] else None
        write_json(unit / "quality.json", quality)
        metrics, curves = measure(data, ending, base, base_ending, initial, anchor, case["mode"], op)
        write_json(unit / "metrics.json", metrics)
        npz(unit / "paired_curves.npz", **curves)
        refs = {"snapshot": snapshot_unit, "inventory": complete_unit(root / "inventory"),
                "network": complete_unit(root / "networks" / str(case["network_seed"]))}
        if base_unit is not None:
            refs["baseline"] = base_unit
        write_json(unit / "references.json", {key: {"unit": target.relative_to(root).as_posix(),
                   "completion_sha256": sha256(target / "completion.json")} for key, target in refs.items()})
        write_json(unit / "runtime.json", {"elapsed_seconds": time.perf_counter() - started,
                   "raw_array_bytes": sum(x.nbytes for x in data.values()),
                   "compressed_trajectory_bytes": (unit / "trajectory.npz").stat().st_size})
        seal(unit)
    except Exception:
        write_json(unit / "failure.json", {"at_utc": now(), "traceback": traceback.format_exc()})
        raise
    return unit, False
