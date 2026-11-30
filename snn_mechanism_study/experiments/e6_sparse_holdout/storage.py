"""Immutable held-out inputs, source receipts, and execution manifests."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import (
    PROJECT, STUDY, Sources, read, sha, save_unit, complete, verify_unit, write_json)
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import arrays, receipt, check_ref, static_features

DEV = STUDY / "results/E6_M1_sparse_increment_development_20261026T092558_fbe166"
PRIOR = STUDY / "results/E6_M1_reduced_prediction_pilot_20261026T084444_c9cbf3"
PROTOCOL = STUDY / "protocols/E6_M1_sparse_holdout_v1_20261027.md"
FORMULA = STUDY / "whitepaper/prediction_formula_v1_zh.md"
DEV_PLAN_SHA = "1bcfcf152fb6cd958d142cbcef25318357a9c56b689d2074179520fc0c2ed3e5"
DEV_DELIVERY_SHA = "93be7868bc6622c02f91017be5ef768a4b1ee6579ca1f6c8ec50789cc6abf33e"
PRIOR_PLAN_SHA = "d522fe97f9d885e81b9e0605f623960036b2edc1f00109410b96f8f77995d3d5"
MODELS = (("k8", 8), ("k16", 16))


def now():
    return datetime.now(timezone.utc).isoformat()


class Inputs:
    def __init__(self):
        self.source = Sources()
        self.files, self.units = {}, {}
        self.pin(DEV / "plan.json", DEV_PLAN_SHA)
        self.pin(PRIOR / "plan.json", PRIOR_PLAN_SHA)
        self.dev, self.prior = read(DEV / "plan.json"), read(PRIOR / "plan.json")
        delivery = self.unit(DEV, "delivery")
        self.pin(delivery / "completion.json", DEV_DELIVERY_SHA)
        if not read(delivery / "verification.json")["passed"]:
            raise AssertionError("Development delivery not verified")
        q = read(self.unit(DEV, "scores") / "qualification.json")
        if q["selected"] != "k8" or not all(q["candidates"][m]["qualified"] for m, _ in MODELS):
            raise AssertionError("Frozen candidate choice differs")

    def pin(self, path, expected=None):
        value = sha(path)
        if expected is not None and value != expected:
            raise AssertionError("Source digest differs: " + str(path))
        if self.files.setdefault(str(path.resolve()), value) != value:
            raise AssertionError("Source changed during this stage")

    def unit(self, root, parent, ref=None):
        folder = check_ref(root, ref) if ref is not None else complete(root / parent)
        if folder is None:
            raise AssertionError("Missing source unit: " + str(root / parent))
        if str(folder) not in self.units:
            self.pin(folder / "completion.json")
            for name, expected in read(folder / "completion.json")["files"].items():
                self.pin(folder / name, expected)
            self.units[str(folder)] = True
        return folder

    def old_zero(self, case):
        old = next(c for c in self.prior["cases"] if c["anchor_id"] == case["anchor_id"] and
            c["mode"] == case["mode"] and c["deletion_count"] == 0)
        return arrays(self.unit(PRIOR, "truth/" + old["id"]))

    def reverify(self):
        for path, expected in self.files.items():
            if sha(path) != expected:
                raise AssertionError("Source changed: " + path)
        return {"passed": True, "heldout_source_files": self.files,
            "source_units": len(self.units), "original_source": self.source.reverify()}


def validate_inventory(cases):
    if len(cases) != 80 or len({c["id"] for c in cases}) != 80:
        raise AssertionError("Exactly 80 distinct cases required")
    if sum(c["deletion_count"] == 0 for c in cases) != 16:
        raise AssertionError("Exactly 16 zero cases required")
    if len({c["network_seed"] for c in cases}) != 4 or len({c["anchor_id"] for c in cases}) != 8:
        raise AssertionError("Four parent networks and eight existing anchors required")
    if any(sum(c["mode"] == mode for c in cases) != 40 for mode in ("fixed_input", "closed_loop")):
        raise AssertionError("Two equal mode blocks required")


def prepare(tests):
    old = sorted((STUDY / "results").glob("E6_M1_sparse_holdout_*/plan.json"))
    if any(read(p).get("development_plan_sha256") == DEV_PLAN_SHA for p in old):
        raise AssertionError("A held-out run already exists; resume that root instead of duplicating")
    source = Inputs()
    cases = source.dev["reserved_cases"]
    validate_inventory(cases)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = STUDY / "results" / ("E6_M1_sparse_holdout_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    plan = {"schema": "E6-M1-sparse-holdout-v1", "created_utc": now(),
        "development_source": str(DEV), "development_plan_sha256": DEV_PLAN_SHA,
        "authorization": "User explicitly requested testing with new edge sets on 2026-10-27",
        "primary_model": "k8", "comparison_model": "k16", "models": list(MODELS),
        "cases": cases, "variants": [], "anchors": [], "baselines": [],
        "prediction_count": 160, "truth_count": 80, "new_mother_networks": 0, "new_training": 0,
        "test_scope": "new edge combinations on four seen parents and two seen anchors per parent",
        "development_gate": source.dev["qualification"],
        "stricter_behavior_gate": {"closed_action_error_max": .05, "closed_loss_mae_max": .05,
            "worst_network_loss_mae_max": .1, "physical_failure_misses_max": 0,
            "physical_failure_false_alarms_max": 0, "requires_actual_failure_examples": True}}
    for v in source.dev["reserved_variants"]:
        folder = source.unit(DEV, "reserved_structures/" + v["id"], v["reference"])
        item = {"id": v["id"], "network_seed": v["network_seed"], "dose": v["dose"],
            "deletion_count": v["deletion_count"], "actual_fraction": v["actual_fraction"],
            "random_seed": v["random_seed"], "source_reference": v["reference"],
            "sham": v["deletion_count"] == 0, "new_nonzero_combination": v["deletion_count"] > 0}
        dest = save_unit(root / "structures" / v["id"], {"variant.json": item}, arrays(folder))
        plan["variants"].append({**item, "reference": receipt(dest, root)})
    for a in source.prior["anchors"]:
        folder = source.unit(PRIOR, "anchors/" + a["id"], a["reference"])
        item = {k: a[k] for k in ("id", "network_seed", "episode_seed", "completed_environment_steps")}
        dest = save_unit(root / "anchors" / a["id"], {"anchor.json": item,
            "environment.json": read(folder / "environment.json")}, arrays(folder))
        plan["anchors"].append({**item, "reference": receipt(dest, root)})
    for seed in sorted({c["network_seed"] for c in cases}):
        folder = source.unit(PRIOR, "baselines/" + str(seed))
        dest = save_unit(root / "baselines" / str(seed), {"baseline.json": {
            "source": str(folder), "source_completion_sha256": sha(folder / "completion.json"),
            "refitted_on_test": False}}, arrays(folder))
        plan["baselines"].append({"network_seed": seed, "reference": receipt(dest, root)})
    first = next(c for c in cases if c["deletion_count"] and c["variant_id"].endswith("_d1"))
    plan["repeat_cases"] = [c["id"] for c in cases if c["anchor_id"] == first["anchor_id"] and c["variant_id"] == first["variant_id"]]
    if len(plan["repeat_cases"]) != 2:
        raise AssertionError("Predefined fixed/closed repeat pair missing")
    write_json(root / "plan.json", plan)
    dependencies = [PROJECT / rel for rel in read(DEV / "manifest.json")["source_sha256"]]
    files = sorted(set(dependencies + list(Path(__file__).parent.glob("*.py")) + [PROTOCOL, FORMULA]))
    hashes = {}
    for file in files:
        rel = file.relative_to(PROJECT).as_posix()
        dest = root / "execution_sources" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
        hashes[rel] = sha(file)
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__,
        "source_sha256": hashes, "plan_sha256": sha(root / "plan.json"), "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "sources.json": source.reverify()})
    write_json(root / "progress.json", {"status": "prepared", "predictions_complete": 0, "truth_complete": 0})
    return root


def verify_run(root):
    m = read(root / "manifest.json")
    if (m["python"], m["numpy"], m["plan_sha256"]) != (sys.version, np.__version__, sha(root / "plan.json")):
        raise AssertionError("Frozen plan or numerical environment changed")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen source changed: " + rel)
    plan = read(root / "plan.json")
    validate_inventory(plan["cases"])
    for v in plan["variants"] + plan["anchors"] + plan["baselines"]:
        check_ref(root, v["reference"])
    return plan


def inputs(root, plan, case):
    variant = next(v for v in plan["variants"] if v["id"] == case["variant_id"])
    anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
    af = check_ref(root, anchor["reference"])
    with np.load(af / "curves.npz", allow_pickle=False) as z:
        initial, previous = z["initial_v"], z["previous_counts"]
        replay = z["fixed_inputs"] if case["mode"] == "fixed_input" else None
    return arrays(check_ref(root, variant["reference"])), initial, previous, read(af / "environment.json"), replay


def static_prediction(root, plan, case, raw, initial, previous, env):
    ref = next(v["reference"] for v in plan["baselines"] if v["network_seed"] == case["network_seed"])
    baseline = arrays(check_ref(root, ref))
    state, full = static_features(initial, previous, env, raw["w0"], raw["wd"], raw["modules"], raw["types"])
    horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
    t0 = float(np.clip(state @ baseline["original__affine"] + baseline["original__bias"], 1 / horizon, 1).item())
    td = float(np.clip(full @ baseline["deleted__affine"] + baseline["deleted__bias"], 1 / horizon, 1).item())
    return {"T0_fraction": t0, "TD_fraction": td, "loss_fraction": t0 - td, "refitted": False}
