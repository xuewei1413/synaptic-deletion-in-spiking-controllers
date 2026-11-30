"""Separate seen development records from reserved, never-executed edge sets."""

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
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import arrays, receipt, check_ref
from snn_mechanism_study.experiments.e2_lesion.edits import sample_edges, apply

PRIOR = STUDY / "results/E6_M1_reduced_prediction_pilot_20261026T084444_c9cbf3"
PROTOCOL = STUDY / "protocols/E6_M1_sparse_increment_development_v1_20261026.md"
PRIOR_PLAN_SHA = "d522fe97f9d885e81b9e0605f623960036b2edc1f00109410b96f8f77995d3d5"
MODELS = [("k8", 8, True), ("k16", 16, True), ("k32", 32, True),
    ("full118", 118, True), ("k16_no_event_memory", 16, False)]


def now():
    return datetime.now(timezone.utc).isoformat()


class Archive:
    def __init__(self):
        self.source = Sources()
        self.files = {}
        self.unit_files = {}
        self.pin(PRIOR / "plan.json", PRIOR_PLAN_SHA)
        self.plan = read(PRIOR / "plan.json")
        self.cases = {c["id"]: c for c in self.plan["cases"]}
        self.anchors = {a["id"]: a for a in self.plan["anchors"]}
        self.variants = {v["id"]: v for v in self.plan["variants"]}
        self.truth_refs = {r["id"]: r for r in read(self.unit(PRIOR, "truth_gate") / "gate.json")["truth"]}
        if len(self.truth_refs) != 80:
            raise AssertionError("Seen development source must contain exactly 80 completed records")

    def pin(self, path, expected=None):
        value = sha(path)
        if expected is not None and value != expected:
            raise AssertionError("Pinned archive changed: " + str(path))
        old = self.files.setdefault(str(path.resolve()), value)
        if old != value:
            raise AssertionError("Source changed while reading")

    def unit(self, root, parent, ref=None):
        folder = complete(root / parent) if ref is None else check_ref(root, ref)
        if folder is None:
            raise AssertionError("Missing sealed source unit: " + parent)
        key = str(folder)
        if key not in self.unit_files:
            self.pin(folder / "completion.json")
            for name, expected in read(folder / "completion.json")["files"].items():
                self.pin(folder / name, expected)
            self.unit_files[key] = True
        return folder

    def inputs(self, case):
        anchor, variant = self.anchors[case["anchor_id"]], self.variants[case["variant_id"]]
        af = self.unit(PRIOR, "anchors/" + anchor["id"], anchor["reference"])
        vf = self.unit(PRIOR, "structures/" + variant["id"], variant["reference"])
        a = arrays(af)
        return arrays(vf), a["initial_v"], read(af / "environment.json"), a["fixed_inputs"] if case["mode"] == "fixed_input" else None

    def truth(self, case):
        ref = self.truth_refs[case["id"]]
        return arrays(self.unit(PRIOR, "truth/" + case["id"], ref))

    def static_loss(self, case):
        f = self.unit(PRIOR, "predictions/" + case["id"] + "_k16")
        return read(f / "prediction.json")["static_baseline"]["loss_fraction"]

    def reverify(self):
        for path, expected in self.files.items():
            if sha(path) != expected:
                raise AssertionError("Read archive file changed: " + path)
        return {"passed": True, "prior_files": self.files, "prior_units": len(self.unit_files),
            "original_source": self.source.reverify()}


def signature(edges):
    return tuple(sorted(map(tuple, np.asarray(edges, dtype=int).tolist())))


def prepare(tests):
    archive = Archive()
    plan = {"schema": "E6-M1-sparse-increment-development-v1", "created_utc": now(),
        "source_prior": str(PRIOR), "seen_development_cases": archive.plan["cases"],
        "models": [{"id": n, "hidden": k, "remember_events": m} for n, k, m in MODELS],
        "development_predictions": 400, "new_truth_authorized": False, "new_truth_limit": 0,
        "reserved_truth_count": 80, "reserved_variants": [], "reserved_cases": [],
        "qualification": {"event_precision_recall_min": .8, "fixed_action_error_max": .02,
            "closed_loss_mae_no_worse_than_both_baselines": True, "worst_network_loss_mae_max": .2},
        "data_status": "All source responses already seen; development, not independent validation"}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = STUDY / "results" / ("E6_M1_sparse_increment_development_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    seeds = sorted({c["network_seed"] for c in archive.plan["cases"]})
    for i, seed in enumerate(seeds):
        vzero = next(v for v in archive.plan["variants"] if v["network_seed"] == seed and not v["deletion_count"])
        raw = arrays(archive.unit(PRIOR, "structures/" + vzero["id"], vzero["reference"]))
        old = set()
        for v in archive.source.plan["variants"]:
            if v["network_seed"] == seed:
                z = arrays(archive.source.unit("variants/" + v["id"]), "structure.npz")
                old.add(signature(z["selected_target_source"]))
        for v in archive.plan["variants"]:
            if v["network_seed"] == seed:
                old.add(signature(arrays(archive.unit(PRIOR, "structures/" + v["id"], v["reference"]))["selected"]))
        if len(old) != 25:
            raise AssertionError("Expected 24 distinct previous nonzero edge sets plus sham")
        for dose in range(5):
            previous = next(v for v in archive.plan["variants"] if v["network_seed"] == seed and v["id"].endswith(f"_d{dose}"))
            count = previous["deletion_count"]
            random_seed, retries = (None if dose == 0 else 261026900 + i * 100 + dose - 1), 0
            while True:
                selected = sample_edges(raw["a0"], count, random_seed)
                if dose == 0 or signature(selected) not in old:
                    break
                random_seed += 10000
                retries += 1
                if retries > 100:
                    raise AssertionError("Unable to reserve a distinct edge set")
            old.add(signature(selected))
            ad, wd, quality = apply(raw["a0"], raw["w0"], raw["types"], selected)
            variant = {"id": f"n{seed}_reserved_d{dose}", "network_seed": seed, "dose": dose,
                "deletion_count": count, "random_seed": random_seed, "duplicate_retries": retries,
                "actual_fraction": quality["actual_fraction"], "tested": False,
                "distinct_from_all_previous_sets": True, "disjoint_individual_edges": False}
            folder = save_unit(root / "reserved_structures" / variant["id"],
                {"variant.json": variant, "quality.json": quality},
                {"w0": raw["w0"], "wd": wd, "a0": raw["a0"], "ad": ad,
                    "types": raw["types"], "modules": raw["modules"], "selected": selected})
            plan["reserved_variants"].append({**variant, "reference": receipt(folder, root)})
            for anchor in archive.plan["anchors"]:
                if anchor["network_seed"] == seed:
                    for mode in ("fixed_input", "closed_loop"):
                        plan["reserved_cases"].append({"id": anchor["id"] + "_" + variant["id"] + "_" + mode,
                            "anchor_id": anchor["id"], "variant_id": variant["id"], "network_seed": seed,
                            "mode": mode, "deletion_count": count})
    if len(plan["reserved_cases"]) != 80:
        raise AssertionError("Reserved budget changed")
    write_json(root / "plan.json", plan)
    dependencies = [PROJECT / rel for rel in read(PRIOR / "manifest.json")["source_sha256"]]
    files = sorted(set(dependencies + list(Path(__file__).parent.glob("*.py")) + [PROTOCOL]))
    hashes = {}
    for file in files:
        rel = file.relative_to(PROJECT).as_posix()
        dest = root / "execution_sources" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
        hashes[rel] = sha(file)
    write_json(root / "manifest.json", {"plan_sha256": sha(root / "plan.json"), "python": sys.version,
        "numpy": np.__version__, "source_sha256": hashes, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "sources.json": archive.reverify()})
    write_json(root / "progress.json", {"status": "prepared", "development_predictions_complete": 0,
        "development_predictions_planned": 400, "reserved_nonzero_edge_sets": 16,
        "new_truth_complete": 0, "new_test_predictions_complete": 0})
    return root


def verify_run(root):
    m = read(root / "manifest.json")
    if (m["python"], m["numpy"], m["plan_sha256"]) != (sys.version, np.__version__, sha(root / "plan.json")):
        raise AssertionError("Run environment or plan changed")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen execution source changed: " + rel)
    p = read(root / "plan.json")
    if p["new_truth_authorized"] or p["new_truth_limit"] != 0:
        raise AssertionError("This development entry cannot run new truth")
    for v in p["reserved_variants"]:
        check_ref(root, v["reference"])
    if list((root / "truth").glob("**/*")) or list((root / "reserved_predictions").glob("**/*")):
        raise AssertionError("Reserved test must remain unopened")
    return p
