"""Freeze independent sources and preserve each complete branch across sessions."""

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
    PROJECT, STUDY, np, gym, now, sha256, read_json, verify_unit,
    complete_unit, new_unit, npz, seal, load_encoder,
)
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import CORE, SEEDS, EXPECTED_TARGETS, select_targets, cases_for
from .kernel import simulate_fixed
from .metrics import measure

SOURCE = STUDY / "results/E3_A_M1_calibration_20261023T091004_7a9c3e"
PROTOCOL = STUDY / "protocols/E3_B_M1_pilot_v1_20261026.md"
DESIGN, FREEZE = PROTOCOL.with_suffix(".json"), PROTOCOL.with_suffix(".freeze.json")


def ordered_cases(anchors, selections, baselines):
    grid = [c for a in anchors for c in cases_for(a, selections[a["id"]]["targets"], baselines[a["id"]])]
    return sorted(grid, key=lambda c: not c["is_sham"])


def prepare():
    if DESIGN.exists() or FREEZE.exists():
        raise FileExistsError("Use the existing frozen run; do not prepare twice")
    if np.__version__ != "1.26.4":
        raise ValueError("Original numerical environment required")
    previous, source_manifest = read_json(SOURCE / "plan.json"), read_json(SOURCE / "manifest.json")
    if read_json(SOURCE / "progress.json")["status"] != "calibration_completed":
        raise ValueError("Source calibration must be complete")
    if sha256(SOURCE / "plan.json") != "e174ee0410003aa01106d81b4647822a9c4932348e3a7b09b9e348fbf917a0b0":
        raise ValueError("Coverage source plan changed")
    root = STUDY / "results" / ("E3_B_M1_pilot_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    archived = {}

    def copy_unit(original_relative, destination):
        source = SOURCE / "execution_inputs" / original_relative
        receipt = verify_unit(source)
        for filename in (*receipt["files"], "completion.json"):
            original_key = original_relative + "/" + filename
            digest = sha256(source / filename)
            if source_manifest["source_input_sha256"].get(original_key) != digest:
                raise ValueError("Source input is not in original manifest")
            target = root / "inputs" / destination / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / filename, target)
            archived[target.relative_to(root).as_posix()] = {
                "source": (source / filename).relative_to(PROJECT).as_posix(), "sha256": digest}
        return "inputs/" + destination

    anchors = previous["anchors"]
    if tuple(a["network_seed"] for a in anchors) != SEEDS or any(
            a["episode_seed"] != 261026003 or a["completed_environment_steps"] != 20 for a in anchors):
        raise ValueError("Approved anchor identities changed")
    normalization = copy_unit(previous["normalization"], "normalization")
    links, selections, baselines = {}, {}, {}
    for anchor in anchors:
        aid = anchor["id"]
        links[aid] = {key: copy_unit(value, aid + "/" + key) for key, value in previous["input_links"][aid].items()}
        with np.load(root / links[aid]["network"] / "network.npz", allow_pickle=False) as data:
            weights, types = data["weights"].copy(), data["neuron_types"].copy()
            np.testing.assert_array_equal(data["adjacency"] != 0, weights != 0)
        with np.load(root / links[aid]["baseline"] / "trajectory.npz", allow_pickle=False) as data:
            baseline = {k: data[k].copy() for k in CORE}
        targets, pairs = select_targets(weights, types, baseline)
        if [t["neuron"] for t in targets] != EXPECTED_TARGETS[anchor["network_seed"]]:
            raise ValueError("Targets differ from the approved proposal")
        selections[aid] = {"targets": targets, "pairs": pairs}
        baselines[aid] = baseline
    grid = ordered_cases(anchors, selections, baselines)
    if len(grid) != 584 or sum(c["is_sham"] for c in grid) != 8:
        raise ValueError("Wrong approved budget")
    expected_flips = {}
    for phase in (3, 15):
        equal = [c for c in grid if c["operation"]["arm"] == "equal" and c["operation"]["phase"] == phase]
        expected_flips[str(phase)] = sum(
            bool((baselines[c["anchor_id"]]["dense_v_pre"][0, phase - 1, c["operation"]["target"]] + 0.8 * c["operation"]["delta_v"] >= 0.4)
                 != baselines[c["anchor_id"]]["dense_spikes"][0, phase - 1, c["operation"]["target"]]) for c in equal)
    if expected_flips != {"3": 92, "15": 48}:
        raise ValueError("Analytical coverage changed")
    plan = {"schema": "E3-B-M1-pilot-v1", "created_at_utc": now(), "study_date": "2026-10-26",
            "authorization": "User confirmed: 按584条固定输入先导启动（推荐）",
            "scope": "fixed-input development pilot; no retraining, environment advance or path editing",
            "independent_confirmation": False, "previous_development_results_seen": True,
            "source_run": SOURCE.relative_to(PROJECT).as_posix(), "source_plan_sha256": sha256(SOURCE / "plan.json"),
            "anchors": anchors, "input_links": links, "normalization": normalization,
            "target_selection": selections, "cases": grid, "source_inputs": archived,
            "protocol_sha256": sha256(PROTOCOL), "planned_branches": 584, "sham_branches": 8,
            "equal_branches": 512, "aligned_branches": 64, "closed_loop_branches": 0,
            "numeric_threads": 1, "minimum_free_bytes": 1024**3,
            "analytical_first_tick_equal_changes": expected_flips,
            "threshold": 0.4, "leak": 0.8, "eta": 0.05, "maximum_absolute_increment": 12.8,
            "fixed_input_windows": 6, "first_window_phases": [3, 15],
            "equal_magnitudes": [0.2, 0.8, 3.2, 12.8], "injection_tolerance": 1e-12,
            "matching": "p3 exact type/event/threshold-margin pairs only; p15 states reported separately"}
    write_json(DESIGN, plan)
    write_json(FREEZE, {"created_at_utc": now(), "artifacts_sha256": {
        path.relative_to(PROJECT).as_posix(): sha256(path) for path in (PROTOCOL, DESIGN)}})
    write_json(root / "plan.json", plan)
    files = common.source_files() + list(Path(__file__).parent.glob("*.py"))
    files += [Path(__file__).parent / "README.md", PROTOCOL, DESIGN, FREEZE,
              STUDY / "experiments/e3_m1/io.py"]
    hashes = {}
    for source in sorted(set(files)):
        relative = source.relative_to(PROJECT)
        target = root / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative.as_posix()] = sha256(source)
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version,
        "numpy": np.__version__, "gymnasium": gym.__version__, "source_sha256": hashes,
        "plan_sha256": sha256(root / "plan.json"), "freeze_sha256": sha256(FREEZE)})
    for name in ("branches", "startup_checks", "audit", "analysis", "control_requests", "logs"):
        (root / name).mkdir()
    write_json(root / "progress.json", {"status": "prepared", "planned_branches": 584,
               "completed_branches": 0, "sessions": [], "current": None, "error": None, "updated_at_utc": now()})
    verify_run(root)
    return root


@lru_cache(maxsize=4)
def load_context(root, anchor_id):
    root = Path(root)
    plan = read_json(root / "plan.json")
    links = plan["input_links"][anchor_id]
    def arrays(path, names=None):
        with np.load(path, allow_pickle=False) as stored:
            return {k: stored[k].copy() for k in (stored.files if names is None else names)}
    initial = arrays(root / links["snapshot"] / "initial_state.npz")
    baseline = arrays(root / links["baseline"] / "trajectory.npz", CORE)
    network = arrays(root / links["network"] / "network.npz")
    encoder = load_encoder(root / plan["normalization"])
    for value in (*initial.values(), *baseline.values(), *network.values()):
        value.flags.writeable = False
    return network, encoder, initial, baseline


def verify_run(root):
    root = Path(root).resolve()
    manifest, plan = read_json(root / "manifest.json"), read_json(root / "plan.json")
    if (manifest["python"], manifest["numpy"], manifest["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Numerical runtime changed")
    if sha256(root / "plan.json") != manifest["plan_sha256"] or sha256(FREEZE) != manifest["freeze_sha256"]:
        raise ValueError("Frozen plan changed")
    for relative, expected in manifest["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Source changed: " + relative)
    for relative, entry in plan["source_inputs"].items():
        if sha256(root / relative) != entry["sha256"] or sha256(PROJECT / entry["source"]) != entry["sha256"]:
            raise ValueError("Input changed: " + relative)
    selections, baselines = {}, {}
    for anchor in plan["anchors"]:
        aid = anchor["id"]
        network, _, _, baseline = load_context(str(root), aid)
        targets, pairs = select_targets(network["weights"], network["neuron_types"], baseline)
        selections[aid], baselines[aid] = {"targets": targets, "pairs": pairs}, baseline
    if selections != plan["target_selection"] or ordered_cases(plan["anchors"], selections, baselines) != plan["cases"]:
        raise ValueError("Grid is not the approved deterministic selection")
    for case in plan["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is not None and read_json(unit / "case.json") != case:
            raise ValueError("Saved case identity changed")
    return plan


def execute_case(root, plan, case):
    parent = root / "branches" / case["id"]
    previous = complete_unit(parent)
    if previous is not None:
        return previous
    if list(parent.glob("attempt_*/failure.json")):
        raise ValueError("Failed branch requires review before resuming")
    sham = None if case["is_sham"] else complete_unit(root / "branches" / case["sham_id"])
    if not case["is_sham"] and sham is None:
        raise ValueError("Matched sham must complete first")
    if shutil.disk_usage(root).free < plan["minimum_free_bytes"]:
        raise RuntimeError("Less than 1 GiB free; stop at a branch boundary")
    unit, started = new_unit(parent), time.perf_counter()
    write_json(unit / "case.json", case)
    try:
        network, encoder, initial, baseline = load_context(str(root), case["anchor_id"])
        data = simulate_fixed(network["weights"], encoder, initial, baseline["observations"], case["operation"])
        metrics = measure(data, baseline, network["weights"], case["operation"])
        npz(unit / "trajectory.npz", **data)
        write_json(unit / "metrics.json", metrics)
        write_json(unit / "references.json", {
            "input_links": plan["input_links"][case["anchor_id"]], "environment_advanced": False,
            "matched_sham_unit": None if sham is None else sham.relative_to(root).as_posix(),
            "matched_sham_sha256": None if sham is None else sha256(sham / "completion.json")})
        write_json(unit / "runtime.json", {"elapsed_seconds": time.perf_counter() - started})
        seal(unit)
    except Exception:
        write_json(unit / "failure.json", {"at_utc": now(), "traceback": traceback.format_exc()})
        raise
    return unit
