"""Frozen inventories and complete, paired deletion-branch records."""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, read_json, write_json, sha256, complete_unit,
    new_unit, seal, npz, now, scaffold,
)
from snn_mechanism_study.experiments.e2_m1 import storage as sham
from snn_mechanism_study.experiments.e2_m1.dynamics import simulate
from snn_mechanism_study.experiments.e2_m1.validation import compare_sham
from .edits import apply, sample_edges
from .reference import check as reference_check
from .metrics import validate, measure

PROTOCOL = STUDY / "protocols/E2_M1_lesion_entry_v1_20261023.md"
SHAM_RUN = STUDY / "results/E2_M1_sham_full_20261023T012733_360275"


def cases_for(design, engineering):
    anchors = design["anchors"]
    if engineering:
        anchors = [a for a in anchors if a["network_seed"] == 261022100 and a["episode_seed"] == 261026000]
    cases = []
    for network in design["sources"]["networks"]:
        variants = [v for v in design["variants"] if v["network_seed"] == network["network_seed"]]
        if engineering:
            variants = variants[:2] if network["network_seed"] == 261022100 else []
        for variant in variants:
            for anchor in anchors:
                if anchor["network_seed"] != network["network_seed"]:
                    continue
                for mode in ("fixed_input", "closed_loop"):
                    cases.append({"id": anchor["id"] + "_" + variant["id"] + "_" + mode,
                                  "anchor_id": anchor["id"], "variant_id": variant["id"],
                                  "network_seed": anchor["network_seed"], "episode_seed": anchor["episode_seed"],
                                  "mode": mode, "deletion_count": variant["deletion_count"]})
    expected = 8 if engineering else 3360
    if len(cases) != expected:
        raise ValueError("Unexpected registered case inventory")
    return anchors, cases


def source_files():
    return sorted(set(sham.source_files() + list(Path(__file__).parent.glob("*.py")) + [PROTOCOL]))


def create_run(engineering=False, engineering_run=None):
    design = sham.verify_design()
    sham.verify_run(SHAM_RUN)
    seen = None
    if not engineering:
        if engineering_run is None:
            raise ValueError("A completed engineering acceptance is required")
        engineering_run = Path(engineering_run).resolve()
        previous = verify_run(engineering_run)
        audited = complete_unit(engineering_run / "audit")
        if not previous["engineering_acceptance_only"] or audited is None:
            raise ValueError("Engineering acceptance has not been audited")
        if not read_json(audited / "audit.json")["complete"]:
            raise ValueError("Engineering acceptance is incomplete")
        seen = {"directory": engineering_run.relative_to(PROJECT).as_posix(),
                "audit_unit": audited.relative_to(engineering_run).as_posix(),
                "audit_completion_sha256": sha256(audited / "completion.json"),
                "case_ids": [c["id"] for c in previous["cases"]],
                "import_engineering_trajectories": False}
    anchors, cases = cases_for(design, engineering)
    plan = {"schema": "E2-M1-lesion-entry-v1", "engineering_acceptance_only": engineering,
            "formal_confirmation": False, "treatment_entry_implemented": True,
            "anchors": anchors, "cases": cases, "variants": design["variants"],
            "network_sources": design["sources"]["networks"],
            "normalization": design["sources"]["normalization_unit"],
            "source_input_sha256": design["sources"]["source_input_sha256"],
            "minimum_free_bytes": 5 * 1024 ** 3, "numeric_threads": 1,
            "engineering_conditions_previously_seen": seen,
            "sham_engineering_manifest_sha256": sha256(SHAM_RUN / "manifest.json")}
    tag = "acceptance" if engineering else "pilot_prepared"
    root = STUDY / "results" / ("E2_M1_lesion_" + tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    write_json(root / "plan.json", plan)
    hashes, installed = {}, {}
    for source in source_files():
        relative = source.relative_to(PROJECT)
        target = root / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative.as_posix()] = sha256(source)
    for name, source in sham.dependencies().items():
        target = root / "execution_dependencies" / (name + ".py")
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
        installed[name] = {"path": str(source), "archive": target.relative_to(root).as_posix(), "sha256": sha256(source)}
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version,
               "numpy": np.__version__, "gymnasium": gym.__version__, "source_sha256": hashes,
               "dependency_sources": installed, "plan_sha256": sha256(root / "plan.json")})
    for name in ("variants", "reference", "inventory", "snapshots", "branches", "startup_checks",
                 "control_requests", "analysis", "audit", "launch_authorization"):
        (root / name).mkdir()
    reference = new_unit(root / "reference")
    write_json(reference / "checks.json", reference_check())
    seal(reference)
    duplicates, entries = {}, []
    # Seal every edge set before any treatment simulation may start.
    for variant in plan["variants"]:
        source = next(n for n in plan["network_sources"] if n["network_seed"] == variant["network_seed"])
        sc, _, weights = sham.network(source["network_seed"], source["selected_unit"], plan["normalization"])
        with np.load(PROJECT / source["selected_unit"] / "network.npz", allow_pickle=False) as saved:
            adjacency = saved["adjacency"].astype(np.uint8)
        selected = sample_edges(adjacency, variant["deletion_count"], variant["random_seed"])
        edited, edited_w, quality = apply(adjacency, weights, sc.neuron_types, selected)
        if quality["hh_denominator"] != source["hh_edges"] or quality["actual_fraction"] != variant["actual_fraction"]:
            raise AssertionError("Registered dose differs from actual adjacency")
        signature = (source["network_seed"], quality["selected_pairs_sha256"])
        duplicate_of = duplicates.get(signature)
        duplicates.setdefault(signature, variant["id"])
        unit = new_unit(root / "variants" / variant["id"])
        npz(unit / "structure.npz", original_adjacency=adjacency, edited_adjacency=edited,
            original_weights=weights, edited_weights=edited_w, selected_target_source=selected,
            neuron_types=sc.neuron_types, module_labels=sc.module_labels)
        edges = [{"target": int(target), "source": int(origin), "source_type": int(sc.neuron_types[origin]),
                  "adjacency_before": 1, "adjacency_after": 0,
                  "weight_before": float(weights[target, origin]), "weight_after": 0.0}
                 for target, origin in selected]
        write_json(unit / "edit.json", {"variant": variant, "quality": quality, "edges": edges,
                   "duplicate_of": duplicate_of, "generated_before_any_branch": True})
        seal(unit)
        entries.append({"variant_id": variant["id"], "unit": unit.relative_to(root).as_posix(),
                        "completion_sha256": sha256(unit / "completion.json"), "duplicate_of": duplicate_of})
    inventory = new_unit(root / "inventory")
    write_json(inventory / "inventory.json", {"variants": entries, "actual_deletion_sets": 80,
               "zero_deletion_structures": 4, "before_any_branch": True,
               "reference_completion_sha256": sha256(reference / "completion.json")})
    seal(inventory)
    manifest = read_json(root / "manifest.json")
    manifest["inventory_completion_sha256"] = sha256(inventory / "completion.json")
    write_json(root / "manifest.json", manifest)
    write_json(root / "progress.json", {"status": "prepared", "completed_snapshots": 0, "completed_branches": 0,
               "planned_snapshots": len(anchors), "planned_branches": len(cases), "current": None,
               "sessions": [], "acknowledged_requests": [], "error": None})
    verify_run(root)
    return root


def verify_run(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    if (manifest["python"], manifest["numpy"], manifest["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Execution environment changed")
    if sha256(root / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Execution plan changed")
    for relative, expected in manifest["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Execution source changed: " + relative)
    for item in manifest["dependency_sources"].values():
        if sha256(item["path"]) != item["sha256"] or sha256(root / item["archive"]) != item["sha256"]:
            raise ValueError("Installed dependency changed")
    plan = read_json(root / "plan.json")
    design = sham.verify_design()
    if plan["variants"] != design["variants"]:
        raise ValueError("Registered variants changed")
    anchors, cases = cases_for(design, plan["engineering_acceptance_only"])
    if plan["anchors"] != anchors or plan["cases"] != cases:
        raise ValueError("Registered branch inventory changed")
    for relative, expected in plan["source_input_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Source input changed: " + relative)
    inventory = complete_unit(root / "inventory")
    reference = complete_unit(root / "reference")
    if inventory is None or reference is None or not read_json(reference / "checks.json")["passed"]:
        raise ValueError("Missing sealed inventory or reference gate")
    if sha256(inventory / "completion.json") != manifest["inventory_completion_sha256"]:
        raise ValueError("Inventory receipt changed")
    registered = read_json(inventory / "inventory.json")
    if registered["reference_completion_sha256"] != sha256(reference / "completion.json"):
        raise ValueError("Reference receipt changed")
    if len(registered["variants"]) != 84:
        raise ValueError("Incomplete structure inventory")
    for entry, variant in zip(registered["variants"], plan["variants"]):
        unit = complete_unit(root / "variants" / variant["id"])
        if entry["variant_id"] != variant["id"] or unit is None or sha256(unit / "completion.json") != entry["completion_sha256"]:
            raise ValueError("Structure inventory changed")
        info = read_json(unit / "edit.json")
        if info["variant"] != variant:
            raise ValueError("Saved variant identity changed")
        source = next(n for n in plan["network_sources"] if n["network_seed"] == variant["network_seed"])
        sc, _, native_weights = sham.network(source["network_seed"], source["selected_unit"], plan["normalization"])
        with np.load(unit / "structure.npz", allow_pickle=False) as saved:
            with np.load(PROJECT / source["selected_unit"] / "network.npz", allow_pickle=False) as native:
                np.testing.assert_array_equal(saved["original_adjacency"], native["adjacency"])
            np.testing.assert_array_equal(saved["original_weights"], native_weights)
            np.testing.assert_array_equal(saved["neuron_types"], sc.neuron_types)
            np.testing.assert_array_equal(saved["module_labels"], sc.module_labels)
            selected = sample_edges(saved["original_adjacency"], variant["deletion_count"], variant["random_seed"])
            np.testing.assert_array_equal(selected, saved["selected_target_source"])
            a, w, quality = apply(saved["original_adjacency"], saved["original_weights"], saved["neuron_types"], selected)
            np.testing.assert_array_equal(a, saved["edited_adjacency"])
            np.testing.assert_array_equal(w, saved["edited_weights"])
        if quality != info["quality"]:
            raise ValueError("Saved edit quality differs")
    seen = plan["engineering_conditions_previously_seen"]
    if seen is not None:
        unit = PROJECT / seen["directory"] / seen["audit_unit"]
        if sha256(unit / "completion.json") != seen["audit_completion_sha256"]:
            raise ValueError("Engineering evidence changed")
        from snn_mechanism_study.experiments.e1_m1.common import verify_unit
        verify_unit(unit)
    for name, items, identity in (("snapshots", plan["anchors"], "anchor"), ("branches", plan["cases"], "case")):
        for item in items:
            unit = complete_unit(root / name / item["id"])
            if unit is not None:
                file = "snapshot.json" if name == "snapshots" else "case.json"
                actual = read_json(unit / file)
                if (actual[identity] if name == "snapshots" else actual) != item:
                    raise ValueError("Saved unit identity changed")
    return plan


def baseline_case(plan, case):
    return next(c for c in plan["cases"] if c["anchor_id"] == case["anchor_id"] and
                c["mode"] == case["mode"] and c["deletion_count"] == 0)


def load_branch(unit):
    with np.load(unit / "trajectory.npz", allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    return data, read_json(unit / "ending.json")


def execute_case(root, plan, case):
    if case not in plan["cases"]:
        raise ValueError("Unregistered branch")
    parent = root / "branches" / case["id"]
    existing = complete_unit(parent)
    if existing is not None:
        if read_json(existing / "case.json") != case:
            raise ValueError("Saved branch identity differs")
        return existing, True
    sham.prior_failure(parent)
    anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
    source = next(n for n in plan["network_sources"] if n["network_seed"] == case["network_seed"])
    saved, _ = sham.prepare_snapshot(root, plan, anchor)
    structure = complete_unit(root / "variants" / case["variant_id"])
    if structure is None:
        raise ValueError("Structure is not sealed")
    base_unit = None
    if case["deletion_count"]:
        base_unit = complete_unit(root / "branches" / baseline_case(plan, case)["id"])
        if base_unit is None:
            raise ValueError("Same-anchor same-mode sham must pass first")
    unit, started = new_unit(parent), time.perf_counter()
    write_json(unit / "case.json", case)
    try:
        snapshot = read_json(saved / "environment.json")
        with np.load(saved / "initial_state.npz", allow_pickle=False) as stored:
            initial = {key: stored[key] for key in stored.files}
        with np.load(structure / "structure.npz", allow_pickle=False) as stored:
            weights = stored["edited_weights"].copy()
        sc, encoder, _ = sham.network(case["network_seed"], source["selected_unit"], plan["normalization"])
        original, metadata = sham.load_record(anchor["record_unit"])
        a = anchor["completed_environment_steps"]
        replay = original["observations"][a:a + 6].copy() if case["mode"] == "fixed_input" else None
        data, ending = simulate(weights, encoder, sc, snapshot, initial, case["mode"], replay)
        npz(unit / "trajectory.npz", **data)
        write_json(unit / "ending.json", ending)
        references = {}
        for name, target in (("snapshot", saved), ("structure", structure), ("inventory", complete_unit(root / "inventory"))):
            references[name] = {"unit": target.relative_to(root).as_posix(), "completion_sha256": sha256(target / "completion.json")}
        if base_unit is None:
            source_check = compare_sham(data, ending, original, metadata, anchor, case["mode"], sc)
            base, base_ending = data, ending
        else:
            source_check = None
            base, base_ending = load_branch(base_unit)
            references["baseline"] = {"unit": base_unit.relative_to(root).as_posix(), "completion_sha256": sha256(base_unit / "completion.json")}
        write_json(unit / "references.json", references)
        quality = validate(data, ending, base, initial, anchor, case["mode"])
        quality["original_sham_check"] = source_check
        write_json(unit / "quality.json", quality)
        metrics, curves = measure(data, ending, base, base_ending, initial, anchor, case["mode"])
        write_json(unit / "metrics.json", metrics)
        npz(unit / "paired_curves.npz", **curves)
        write_json(unit / "runtime.json", {"elapsed_seconds": time.perf_counter() - started,
                   "raw_array_bytes": sum(v.nbytes for v in data.values()),
                   "compressed_trajectory_bytes": (unit / "trajectory.npz").stat().st_size})
        seal(unit)
    except Exception:
        write_json(unit / "failure.json", {"at_utc": now(), "traceback": traceback.format_exc()})
        raise
    return unit, False
