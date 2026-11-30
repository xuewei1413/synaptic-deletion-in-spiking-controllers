"""Copy sealed inputs, freeze plans and save one immutable calibration branch."""

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, read_json, sha256, verify_unit, complete_unit,
    new_unit, npz, seal, now, load_encoder,
)
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import SEEDS, EPISODE, operations, cases
from .kernel import simulate_fixed
from .metrics import check_and_measure, CORE

SOURCE = STUDY / "results/E3_A_M1_development_prepared_20261023T065950_59bcad"
PROTOCOL = STUDY / "protocols/E3_A_M1_calibration_v1_20261023.md"
DESIGN, FREEZE = PROTOCOL.with_suffix(".json"), PROTOCOL.with_suffix(".freeze.json")


def prepare():
    if DESIGN.exists() or FREEZE.exists():
        raise FileExistsError("Calibration already prepared; use its saved run")
    prior = read_json(SOURCE / "plan.json")
    status = read_json(SOURCE / "progress.json")
    if status["status"] != "development_completed":
        raise ValueError("Source E3-A must be complete")
    audit_unit = SOURCE / status["audit"]
    verify_unit(audit_unit)
    audit = read_json(audit_unit / "audit.json")
    if not audit["passed"]:
        raise ValueError("Source audit failed")
    anchors = [a for a in prior["anchors"] if a["episode_seed"] == EPISODE and a["completed_environment_steps"] == 20]
    if [a["network_seed"] for a in anchors] != list(SEEDS):
        raise ValueError("Source anchors differ")
    root = STUDY / "results" / ("E3_A_M1_calibration_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    inputs = {}

    def archive_file(path):
        relative = path.relative_to(PROJECT)
        target = root / "execution_inputs" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) != sha256(path):
            raise ValueError("Input identity collision")
        shutil.copy2(path, target)
        inputs[relative.as_posix()] = sha256(path)
        return relative.as_posix()

    def archive_unit(unit, audited=True):
        value = verify_unit(unit)
        if audited and audit["completed_units_sha256"].get(unit.relative_to(SOURCE).as_posix()) != sha256(unit / "completion.json"):
            raise ValueError("Source unit not in sealed audit")
        for name in (*value["files"], "completion.json"):
            archive_file(unit / name)
        return unit.relative_to(PROJECT).as_posix()

    normalization = PROJECT / prior["normalization"]
    archive_unit(normalization, False)
    links = {}
    for anchor in anchors:
        snap = complete_unit(SOURCE / "snapshots" / anchor["id"])
        base = complete_unit(SOURCE / "branches" / (anchor["id"] + "_p05_l1_sham_fixed_input"))
        network = complete_unit(SOURCE / "networks" / str(anchor["network_seed"]))
        if None in (snap, base, network):
            raise ValueError("Missing source unit")
        links[anchor["id"]] = {"snapshot": archive_unit(snap), "baseline": archive_unit(base), "network": archive_unit(network)}
    for path in (SOURCE / "manifest.json", SOURCE / "plan.json", audit_unit / "completion.json", audit_unit / "audit.json"):
        archive_file(path)
    plan = {"schema": "E3-A-M1-calibration-v1", "created_at_utc": now(),
            "authorization": "User approved the specified 264 fixed-input branches with reply 可以",
            "independent_confirmation": False, "previous_development_results_seen": True,
            "source_run": SOURCE.relative_to(PROJECT).as_posix(), "anchors": anchors,
            "input_links": links, "normalization": prior["normalization"],
            "operations": operations(), "cases": cases(anchors), "source_input_sha256": inputs,
            "protocol_sha256": sha256(PROTOCOL), "planned_branches": 264,
            "closed_loop_branches": 0, "numeric_threads": 1, "minimum_free_bytes": 1024 ** 3}
    if len(plan["cases"]) != 264:
        raise ValueError("Wrong grid")
    write_json(DESIGN, plan)
    write_json(FREEZE, {"created_at_utc": now(), "artifacts_sha256": {
        p.relative_to(PROJECT).as_posix(): sha256(p) for p in (PROTOCOL, DESIGN)}})
    write_json(root / "plan.json", plan)
    source_files = common.source_files() + list(Path(__file__).parent.glob("*.py"))
    source_files += [PROTOCOL, DESIGN, FREEZE, STUDY / "experiments/e3_m1/io.py"]
    source_files += [Path(__file__).parent / "README.md"]
    hashes = {}
    for path in sorted(set(source_files)):
        relative = path.relative_to(PROJECT)
        target = root / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256(path)
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version,
        "numpy": np.__version__, "gymnasium": gym.__version__, "plan_sha256": sha256(root / "plan.json"),
        "source_sha256": hashes, "source_input_sha256": inputs, "freeze_sha256": sha256(FREEZE)})
    for name in ("branches", "startup_checks", "audit", "analysis", "control_requests", "logs"):
        (root / name).mkdir()
    write_json(root / "progress.json", {"status": "prepared", "planned_branches": 264, "completed_branches": 0,
               "sessions": [], "current": None, "error": None, "updated_at_utc": now()})
    verify_run(root)
    return root


def verify_run(root):
    root = Path(root).resolve()
    m, p = read_json(root / "manifest.json"), read_json(root / "plan.json")
    if (m["python"], m["numpy"], m["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Runtime changed")
    if sha256(root / "plan.json") != m["plan_sha256"] or sha256(FREEZE) != m["freeze_sha256"]:
        raise ValueError("Frozen plan changed")
    for relative, expected in m["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Source changed: " + relative)
    for relative, expected in m["source_input_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_inputs" / relative) != expected:
            raise ValueError("Input changed: " + relative)
    if p["operations"] != operations() or p["cases"] != cases(p["anchors"]) or len(p["cases"]) != 264:
        raise ValueError("Unregistered operations")
    for case in p["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is not None and read_json(unit / "case.json") != case:
            raise ValueError("Saved branch identity changed")
    return p


@lru_cache(maxsize=4)
def load_context(root, anchor_id):
    p = read_json(root / "plan.json")
    link = p["input_links"][anchor_id]
    inputs = root / "execution_inputs"
    with np.load(inputs / link["snapshot"] / "initial_state.npz", allow_pickle=False) as stored:
        initial = {k: stored[k].copy() for k in stored.files}
    with np.load(inputs / link["baseline"] / "trajectory.npz", allow_pickle=False) as stored:
        baseline = {k: stored[k].copy() for k in CORE}
    with np.load(inputs / link["network"] / "network.npz", allow_pickle=False) as stored:
        weights = stored["weights"].copy()
    encoder = load_encoder(inputs / p["normalization"])
    for value in (*initial.values(), *baseline.values(), weights):
        value.flags.writeable = False
    return weights, encoder, initial, baseline


def execute_case(root, plan, case):
    parent = root / "branches" / case["id"]
    prior = complete_unit(parent)
    if prior is not None:
        return prior, True
    if list(parent.glob("attempt_*/failure.json")):
        raise ValueError("Prior failed branch needs review")
    op = next(o for o in plan["operations"] if o["id"] == case["operation_id"])
    sham = next(c for c in plan["cases"] if c["anchor_id"] == case["anchor_id"] and
                c["operation_id"] == f"p{op['phase']:02d}_sham")
    base_unit = None if case["is_sham"] else complete_unit(root / "branches" / sham["id"])
    if not case["is_sham"] and base_unit is None:
        raise ValueError("Phase-matched sham must complete first")
    unit, started = new_unit(parent), time.perf_counter()
    write_json(unit / "case.json", case)
    try:
        weights, encoder, initial, original = load_context(root, case["anchor_id"])
        data = simulate_fixed(weights, encoder, initial, original["observations"], op)
        if base_unit is None:
            baseline = original
        else:
            with np.load(base_unit / "trajectory.npz", allow_pickle=False) as stored:
                baseline = {k: stored[k] for k in CORE}
        metrics = check_and_measure(data, baseline, op)
        npz(unit / "trajectory.npz", **data)
        write_json(unit / "metrics.json", metrics)
        write_json(unit / "references.json", {"input_link": plan["input_links"][case["anchor_id"]],
                   "matched_sham_unit": None if base_unit is None else base_unit.relative_to(root).as_posix(),
                   "matched_sham_completion_sha256": None if base_unit is None else sha256(base_unit / "completion.json"),
                   "environment_advanced": False, "first_window_only": True})
        write_json(unit / "runtime.json", {"elapsed_seconds": time.perf_counter() - started})
        seal(unit)
    except Exception:
        write_json(unit / "failure.json", {"at_utc": now(), "traceback": traceback.format_exc()})
        raise
    return unit, False
