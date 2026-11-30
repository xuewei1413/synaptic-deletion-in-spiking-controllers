"""Seen inputs and immutable branch-level development receipts."""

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
from snn_mechanism_study.experiments.e6_sparse_holdout.storage import verify_run as verify_old
from .model import MODELS

SOURCE = STUDY / "results/E6_M1_sparse_holdout_20261027T004918_1f7c0a"
PROTOCOL = STUDY / "protocols/E6_M1_risk_retention_development_v1_20261027.md"


def now():
    return datetime.now(timezone.utc).isoformat()


class Archive:
    def __init__(self):
        self.plan = verify_old(SOURCE)
        self.source = Sources()
        self.files = {}
        self.units = {}
        for p in (SOURCE / "plan.json", SOURCE / "manifest.json", PROTOCOL):
            self.pin(p)
        self.unit("delivery")

    def pin(self, path, expected=None):
        value = sha(path)
        if expected is not None and value != expected:
            raise AssertionError("Input digest differs: " + str(path))
        if self.files.setdefault(str(path), value) != value:
            raise AssertionError("Input changed while running")

    def unit(self, relative):
        if relative not in self.units:
            folder = complete(SOURCE / relative)
            if folder is None:
                raise AssertionError("Missing seen source: " + relative)
            self.pin(folder / "completion.json")
            for name, value in read(folder / "completion.json")["files"].items():
                self.pin(folder / name, value)
            self.units[relative] = folder
        return self.units[relative]

    def inputs(self, case):
        raw = arrays(self.unit("structures/" + case["variant_id"]))
        af = self.unit("anchors/" + case["anchor_id"])
        a = arrays(af)
        replay = a["fixed_inputs"] if case["mode"] == "fixed_input" else None
        return raw, a["initial_v"], read(af / "environment.json"), replay

    def truth(self, case):
        return arrays(self.unit("truth/" + case["id"]))

    def old_prediction(self, case):
        folder = self.unit("predictions/" + case["id"] + "__k16")
        return arrays(folder), read(folder / "prediction.json"), folder

    def reverify(self):
        verify_old(SOURCE)
        for path, value in self.files.items():
            if sha(Path(path)) != value:
                raise AssertionError("Source file changed: " + path)
        return {"passed": True, "files": self.files, "original_source": self.source.reverify()}


def prepare(tests):
    for p in (STUDY / "results").glob("E6_M1_risk_retention_*/plan.json"):
        if read(p).get("schema") == "E6-risk-retention-development-v1":
            raise AssertionError("This version already has a run; resume it instead")
    source = Archive()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = STUDY / "results" / ("E6_M1_risk_retention_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    plan = {"schema": "E6-risk-retention-development-v1", "created_utc": now(),
        "authorization": "User confirmed three-group 240-prediction development on existing 80 records",
        "source_root": str(SOURCE), "source_plan_sha256": sha(SOURCE / "plan.json"),
        "cases": sorted(source.plan["cases"], key=lambda c: (bool(c["deletion_count"]), c["id"])),
        "models": MODELS, "predictions_planned": 240, "old_k16_reused": 80,
        "new_truth_planned": 0, "new_networks": 0, "new_training": 0,
        "not_blind_validation": True, "baseline_predictions": [],
        "scope": "seen 16 nonzero edge combinations and seen anchors on four M1 parents",
        "development_gate": {"fixed_output_fp_max": 3, "fixed_output_fn_max": 0,
            "fixed_action_errors_max": 2, "fixed_hidden_precision_recall_min": .8,
            "closed_exact_sequences_min_exclusive": 30, "closed_action_errors_max_exclusive": 239,
            "no_regressions_on_old_exact_sequences": True, "closed_lifetime_error_max": 0,
            "failure_misses_max": 0, "failure_false_alarms_max": 0}}
    for case in plan["cases"]:
        folder = source.unit("predictions/" + case["id"] + "__k16")
        plan["baseline_predictions"].append({"id": case["id"], **receipt(folder, SOURCE)})
    write_json(root / "plan.json", plan)
    files = [PROJECT / p for p in read(SOURCE / "manifest.json")["source_sha256"]]
    files += list(Path(__file__).parent.glob("*.py")) + [PROTOCOL]
    hashes = {}
    for p in sorted(set(files)):
        rel = p.relative_to(PROJECT).as_posix()
        dest = root / "execution_sources" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        hashes[rel] = sha(p)
    write_json(root / "manifest.json", {"source_sha256": hashes, "plan_sha256": sha(root / "plan.json"),
        "python": sys.version, "numpy": np.__version__})
    save_unit(root / "startup", {"tests.json": tests, "sources.json": source.reverify()})
    write_json(root / "progress.json", {"status": "prepared", "predictions_complete": 0, "new_truth_complete": 0})
    return root


def verify_run(root):
    m = read(root / "manifest.json")
    if (m["python"], m["numpy"], m["plan_sha256"]) != (sys.version, np.__version__, sha(root / "plan.json")):
        raise AssertionError("Frozen runtime or plan changed")
    for rel, value in m["source_sha256"].items():
        if sha(PROJECT / rel) != value or sha(root / "execution_sources" / rel) != value:
            raise AssertionError("Frozen execution source changed: " + rel)
    plan = read(root / "plan.json")
    if sha(SOURCE / "plan.json") != plan["source_plan_sha256"] or len(plan["cases"]) != 80:
        raise AssertionError("Source plan differs")
    verify_old(SOURCE)
    for ref in plan["baseline_predictions"]:
        check_ref(SOURCE, ref)
    return plan
