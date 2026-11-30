"""Frozen inventories, source receipts, and independently saved stage units."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import (
    PROJECT, STUDY, SOURCE, Sources, read, sha, save_unit, complete, verify_unit, write_json,
)
from snn_mechanism_study.experiments.e2_lesion.edits import sample_edges, apply
from .model import operators

PROTOCOL = STUDY / "protocols/E6_M1_reduced_prediction_pilot_v1_20261026.md"
KS = (8, 16, 32)
ALPHAS = (.01, .1, 1.)
WINDOWS = (0, 1, 2, 5, 9, 19, 49, 99)


def now():
    return datetime.now(timezone.utc).isoformat()


def arrays(folder, name="curves.npz"):
    with np.load(folder / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def receipt(folder, root):
    return {"unit": folder.relative_to(root).as_posix(), "completion_sha256": sha(folder / "completion.json")}


def check_ref(root, ref):
    folder = root / ref["unit"]
    if not folder.resolve().is_relative_to(root.resolve()) or sha(folder / "completion.json") != ref["completion_sha256"]:
        raise AssertionError("Stage receipt changed")
    verify_unit(folder)
    return folder


def structure_source(source, seed):
    folder = source.unit(f"variants/n{seed}_sham")
    return arrays(folder, "structure.npz")


def registered_deletion_count(variants, seed, dose):
    if dose == 0:
        return 0
    return next(v["deletion_count"] for v in variants if v["network_seed"] == seed and v.get("dose_index") == dose - 1)


def development_inventory(source, seed):
    cases = [c for c in source.plan["cases"] if c["network_seed"] == seed]
    train = [c["id"] for c in cases if c["mode"] == "closed_loop" and c["episode_seed"] <= 261026005 and
        (c["deletion_count"] == 0 or source.variants[c["variant_id"]]["replicate_index"] < 3)]
    validation = {}
    for name, episodes, anchor, replicate in (("episode", (261026006, 261026007), 20, 0),
        ("edge_set", (261026000, 261026001), 200, 3), ("both", (261026006, 261026007), 200, 4)):
        validation[name] = [c["id"] for c in cases if c["mode"] == "fixed_input" and c["deletion_count"] > 0 and
            c["episode_seed"] in episodes and source.anchors[c["anchor_id"]]["completed_environment_steps"] == anchor and
            source.variants[c["variant_id"]]["replicate_index"] == replicate]
        if len(validation[name]) != 8:
            raise AssertionError("Unexpected internal validation block")
    diagnostics = []
    for case_ids in validation.values():
        block = [source.cases[c] for c in case_ids]
        episode = min(c["episode_seed"] for c in block)
        for c in block:
            v = source.variants[c["variant_id"]]
            if c["episode_seed"] == episode and v["dose_index"] in (0, 3):
                diagnostics.append(c["id"].replace("_fixed_input", "_closed_loop"))
    if len(train) != 156 or len(diagnostics) != 6:
        raise AssertionError("Unexpected development inventory")
    return {"train_closed_cases": sorted(train), "validation": {k: sorted(v) for k, v in validation.items()},
            "closed_diagnostics": sorted(diagnostics)}


def prepare():
    source = Sources()
    seeds = sorted({n["network_seed"] for n in source.plan["network_sources"]})
    plan = {"schema": "E6-M1-reduced-pilot-v1", "created_utc": now(), "source": str(SOURCE),
        "hidden_sizes": KS, "primary_hidden": 16, "alphas": ALPHAS, "training_window_indices": WINDOWS,
        "new_snn_training": False, "new_mother_networks": 0, "new_truth_limit": 80,
        "test_type": "new edge sets on already-seen parent networks and states",
        "development": {}, "anchors": [], "variants": [], "cases": []}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = STUDY / "results" / ("E6_M1_reduced_prediction_pilot_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    for i, seed in enumerate(seeds):
        plan["development"][str(seed)] = development_inventory(source, seed)
        raw = structure_source(source, seed)
        a0, w0, types, modules = (raw[k] for k in ("original_adjacency", "original_weights", "neuron_types", "module_labels"))
        for k in KS:
            operators(w0, w0, modules, types, k)
        old_sets = {tuple(map(tuple, arrays(source.unit("variants/" + v["id"]), "structure.npz")["selected_target_source"].tolist()))
            for v in source.plan["variants"] if v["network_seed"] == seed}
        for dose, fraction in enumerate((0., .01, .05, .1, .2)):
            count = registered_deletion_count(source.plan["variants"], seed, dose)
            random_seed = None if dose == 0 else 261026600 + i * 100 + dose - 1
            retries = 0
            while True:
                selected = sample_edges(a0, count, random_seed)
                signature = tuple(map(tuple, selected.tolist()))
                if dose == 0 or signature not in old_sets:
                    break
                random_seed += 10000
                retries += 1
                if retries > 100:
                    raise AssertionError("Unable to generate unused edge set")
            old_sets.add(signature)
            ad, wd, quality = apply(a0, w0, types, selected)
            variant = {"id": f"n{seed}_new_d{dose}", "network_seed": seed, "nominal_fraction": fraction,
                "deletion_count": count, "actual_fraction": quality["actual_fraction"],
                "random_seed": random_seed, "duplicate_retries": retries, "source": "sham" if dose == 0 else "new edge set"}
            unit = save_unit(root / "structures" / variant["id"], {"variant.json": variant, "quality.json": quality},
                {"w0": w0, "wd": wd, "a0": a0, "ad": ad, "types": types, "modules": modules, "selected": selected})
            plan["variants"].append({**variant, "reference": receipt(unit, root)})
        for episode, step in ((261026008, 20), (261026009, 200)):
            anchor = next(a for a in source.plan["anchors"] if a["network_seed"] == seed and
                a["episode_seed"] == episode and a["completed_environment_steps"] == step)
            snap = source.unit("snapshots/" + anchor["id"])
            initial = arrays(snap, "initial_state.npz")
            env = read(snap / "environment.json")
            record_folder = PROJECT / anchor["record_unit"]
            with np.load(record_folder / "trajectory.npz", allow_pickle=False) as z:
                stimuli = z["observations"][step:step + 20].copy()
            item = {**anchor, "fixed_windows": len(stimuli), "old_snapshot": source.units["snapshots/" + anchor["id"]]}
            unit = save_unit(root / "anchors" / anchor["id"], {"anchor.json": item, "environment.json": env},
                {"initial_v": initial["v"], "previous_counts": initial["previous_counts"], "fixed_inputs": stimuli})
            plan["anchors"].append({**item, "reference": receipt(unit, root)})
            for v in [v for v in plan["variants"] if v["network_seed"] == seed]:
                for mode in ("fixed_input", "closed_loop"):
                    plan["cases"].append({"id": anchor["id"] + "_" + v["id"] + "_" + mode,
                        "anchor_id": anchor["id"], "variant_id": v["id"], "network_seed": seed,
                        "mode": mode, "deletion_count": v["deletion_count"]})
    if len(plan["cases"]) != 80:
        raise AssertionError("Truth budget must be exactly 80")
    write_json(root / "plan.json", plan)
    files = [PROJECT / rel for rel in read(SOURCE / "manifest.json")["source_sha256"]]
    files += list(Path(__file__).parent.glob("*.py")) + [PROTOCOL]
    files += list((STUDY / "experiments/e3c_formula_audit_v2").glob("*.py")) + [STUDY / "experiments/e3_m1/io.py"]
    hashes = {}
    for f in sorted(set(files)):
        rel = f.relative_to(PROJECT)
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        hashes[rel.as_posix()] = sha(f)
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__,
        "plan_sha256": sha(root / "plan.json"), "source_sha256": hashes, "created_utc": now()})
    save_unit(root / "source_inventory", {"checks.json": source.reverify()})
    write_json(root / "progress.json", {"status": "prepared", "truth_completed": 0, "prediction_completed": 0,
        "truth_planned": 80, "prediction_planned": 240, "new_mother_networks": 0})
    return root


def verify_run(root):
    m = read(root / "manifest.json")
    if (m["python"], m["numpy"], m["plan_sha256"]) != (sys.version, np.__version__, sha(root / "plan.json")):
        raise AssertionError("Frozen execution environment or plan changed")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen source changed: " + rel)
    plan = read(root / "plan.json")
    for item in plan["anchors"] + plan["variants"]:
        check_ref(root, item["reference"])
    return plan


def test_inputs(root, plan, case):
    anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
    variant = next(v for v in plan["variants"] if v["id"] == case["variant_id"])
    aunit, vunit = check_ref(root, anchor["reference"]), check_ref(root, variant["reference"])
    # No test future observations are returned on the closed-loop path.
    with np.load(aunit / "curves.npz", allow_pickle=False) as z:
        initial_v, previous = z["initial_v"], z["previous_counts"]
        replay = z["fixed_inputs"] if case["mode"] == "fixed_input" else None
    return anchor, arrays(vunit), initial_v, previous, read(aunit / "environment.json"), replay


def original_old_record(source, case_id):
    case = source.cases[case_id]
    raw = structure_source(source, case["network_seed"])
    w0, wd = source.structure(case["variant_id"])
    data, drive, initial_v = source.branch(case)
    snapshot = source.unit("snapshots/" + case["anchor_id"])
    env = read(snapshot / "environment.json")
    return case, raw, w0, wd, data, drive[:, :, :8], initial_v, env


def static_features(initial_v, previous_counts, environment, w0, wd, modules, types):
    mean = []
    for module in range(4):
        for sign in (1, -1):
            mean.append(float(initial_v[(modules == module) & (types == sign)].mean()))
    obs = environment["observation"]
    clock = environment["wrappers"][0]["fields"]["_elapsed_steps"] / 500.
    state = np.r_[obs, mean, initial_v[-2:], previous_counts[-2:], clock]
    removed = w0 - wd
    hh = np.count_nonzero(w0[8:126, 8:126])
    dose = [np.count_nonzero(removed > 0) / hh, np.count_nonzero(removed < 0) / hh]
    paths = w0[-2:] @ removed
    structural = np.r_[np.maximum(paths, 0).sum(axis=1), np.minimum(paths, 0).sum(axis=1)]
    return state, np.r_[state, dose, structural]
