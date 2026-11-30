"""Separate conditional authorization, sealed predictions and native-result inputs."""

import shutil
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import numpy as np
from ..e5c_prospective.storage import (PROJECT, STUDY, read, sha, write_json, complete, save_unit,
    arrays, receipt, check_ref, now, pin, count, space, load_encoder, gym, verify as verify_prediction)
from ..e5c_prospective.run import validate as validate_prediction_gate

PREDICTION = STUDY / "results/E5C_M1_prospective_20261030T060430_9a1cb2"
TOKEN = uuid4().hex
DOCS = ("protocols/E5C_M1_truth_validation_v1_20261030.md", "docs/plans/2026-10-30-e5c-truth-execution-plan.md")


def handoff(prediction):
    assert prediction.resolve() == PREDICTION.resolve(), "Authorization is bound to this E5-C run"
    directory = prediction / "truth_handoff"
    directory.mkdir(exist_ok=True)
    return directory


def arm(prediction, tests):
    directory = handoff(prediction)
    verify_prediction(prediction, historical=True)
    auth = complete(directory / "authorization")
    if auth is None:
        auth = save_unit(directory / "authorization", {"authorization.json": {
            "authorized": True, "human_message": "进展如何？完成后可以真值实验",
            "conditional_on_all_predictions_sealed": True, "case_upper_bound": 192,
            "no_new_training_or_search": True, "prediction_manifest_sha256": sha(prediction / "manifest.json"),
            "context_plan_sha256": sha(prediction / "context_plan.json"), "created_utc": now()}})
    setup = complete(directory / "setup")
    if setup is None:
        sources = {PROJECT / p for p in read(prediction / "manifest.json")["source_sha256"]}
        sources.update(Path(__file__).parent.glob("*.py"))
        sources.update(STUDY / p for p in DOCS)
        hashes = {}
        for path in sorted(sources):
            rel = path.relative_to(PROJECT).as_posix()
            target = directory / "execution_sources" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            hashes[rel] = sha(path)
        setup = save_unit(directory / "setup", {"setup.json": {"source_sha256": hashes,
            "authorization": receipt(auth, directory), "python": sys.version, "numpy": np.__version__,
            "gymnasium": gym.__version__, "tests": tests, "created_utc": now()}})
    verify_setup(prediction)
    return setup


def verify_setup(prediction):
    directory = handoff(prediction)
    unit = complete(directory / "setup")
    assert unit, "Conditional handoff has not been armed"
    setup = read(unit / "setup.json")
    assert (sys.version, np.__version__, gym.__version__) == (setup["python"], setup["numpy"], setup["gymnasium"])
    auth = read(check_ref(directory, setup["authorization"]) / "authorization.json")
    assert auth["authorized"] and auth["conditional_on_all_predictions_sealed"] and auth["case_upper_bound"] == 192
    assert auth["prediction_manifest_sha256"] == sha(prediction / "manifest.json")
    assert auth["context_plan_sha256"] == sha(prediction / "context_plan.json")
    for rel, digest in setup["source_sha256"].items():
        assert sha(PROJECT / rel) == sha(directory / "execution_sources" / rel) == digest, rel
    return setup


def ready(prediction):
    return all(complete(prediction / name) is not None for name in ("prediction_gate", "truth_request", "delivery"))


def sealed_request(prediction):
    if not ready(prediction):
        raise RuntimeError("All forecasts and decisions must be sealed before native validation")
    verify_setup(prediction)
    verify_prediction(prediction, historical=True)
    delivery_unit = complete(prediction / "delivery")
    delivery = read(delivery_unit / "delivery.json")
    gate = check_ref(prediction, delivery["prediction_gate"])
    request_unit = check_ref(prediction, delivery["truth_request"])
    request = read(request_unit / "request.json")
    assert 16 <= request["case_count"] == len(request["cases"]) <= 192
    assert len({c["id"] for c in request["cases"]}) == request["case_count"]
    assert request["source_plan_sha256"] == sha(prediction / "plan.json")
    assert request["source_context_sha256"] == sha(prediction / "context_plan.json")
    assert request["prediction_gate"] == receipt(gate, prediction)
    validate_prediction_gate(prediction, "prediction_gate", request["case_count"])
    assert sha(prediction / "prediction_package_zh.md") == delivery["report_sha256"]
    for case in request["cases"]:
        check_ref(prediction, case["record"])
    return request, delivery_unit, request_unit, gate


def prepare(prediction):
    request, delivery, request_unit, gate = sealed_request(prediction)
    directory = handoff(prediction)
    setup = verify_setup(prediction)
    setup_unit = complete(directory / "setup")
    existing = []
    for manifest in (STUDY / "results").glob("E5C_M1_truth_*/manifest.json"):
        m = read(manifest)
        if m["prediction_root"] == str(prediction):
            existing.append(manifest.parent)
    assert len(existing) <= 1, "Multiple native result roots require manual audit"
    if existing:
        verify(existing[0], historical=True)
        return existing[0]
    root = STUDY / "results" / ("E5C_M1_truth_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    for rel, digest in setup["source_sha256"].items():
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(directory / "execution_sources" / rel, target)
        assert sha(target) == digest
    historical = dict(read(prediction / "manifest.json")["historical_files"])
    for name in ("manifest.json", "context_plan.json", "plan.json", "prediction_package_zh.md"):
        historical[str(prediction / name)] = sha(prediction / name)
    for u in (delivery, request_unit, gate, setup_unit, check_ref(directory, setup["authorization"])):
        pin(u, historical)
    groups = []
    (root / "normalization").mkdir()
    shutil.copy2(prediction / "normalization/encoder.json", root / "normalization/encoder.json")
    for group in read(prediction / "context_plan.json")["groups"]:
        source = check_ref(prediction, group["input_reference"])
        pin(source, historical)
        copied = save_unit(root / "inputs" / group["id"], {"environment.json": read(source / "environment.json")}, arrays(source))
        groups.append({**group, "input_reference": receipt(copied, root)})
    for case in request["cases"]:
        pin(check_ref(prediction, case["record"]), historical)
    cases = sorted(request["cases"], key=lambda c: (c["operation"]["target"] is not None, c["id"]))
    assert sum(c["operation"]["target"] is None for c in cases) == 16
    plan = {"groups": groups, "cases": cases, "decisions": request["decisions"],
        "prediction_root": str(prediction), "prediction_delivery": receipt(delivery, prediction),
        "prediction_gate": receipt(gate, prediction), "truth_request": receipt(request_unit, prediction),
        "handoff_setup": receipt(setup_unit, directory), "prediction_seal_utc": read(gate / "gate.json")["created_utc"],
        "new_training": 0, "created_utc": now()}
    write_json(root / "plan.json", plan)
    write_json(root / "manifest.json", {"prediction_root": str(prediction), "source_sha256": setup["source_sha256"],
        "historical_files": historical, "handoff_setup": receipt(setup_unit, directory),
        "registered_files": {p: sha(root / p) for p in ("plan.json", "normalization/encoder.json")},
        "python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__, "created_utc": now()})
    save_unit(root / "startup", {"authorization.json": read(check_ref(directory, setup["authorization"]) / "authorization.json"),
        "tests.json": setup["tests"], "metadata.json": {"truth_before_prepare": 0, "predictions_sealed": True}})
    progress(root, "prepared_after_predictions_sealed")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    prediction = Path(m["prediction_root"])
    setup = verify_setup(prediction)
    assert setup["source_sha256"] == m["source_sha256"]
    assert m["handoff_setup"] == receipt(complete(handoff(prediction) / "setup"), handoff(prediction))
    for rel, digest in m["source_sha256"].items():
        assert sha(PROJECT / rel) == sha(root / "execution_sources" / rel) == digest
    for rel, digest in m["registered_files"].items():
        assert sha(root / rel) == digest
    if historical:
        for path, digest in m["historical_files"].items():
            assert sha(path) == digest, path
    p = read(root / "plan.json")
    for ref in (p["prediction_delivery"], p["prediction_gate"], p["truth_request"]):
        check_ref(prediction, ref)
    for g in p["groups"]:
        check_ref(root, g["input_reference"])
    return p


def context(root, plan, case):
    g = next(g for g in plan["groups"] if g["id"] == case["group_id"])
    unit = check_ref(root, g["input_reference"])
    return g, arrays(unit), load_encoder(root / "normalization"), read(unit / "environment.json")


def progress(root, status, **extra):
    write_json(root / "progress.json", {"status": status, "truth_complete": count(root, "truth"),
        "truth_reviews_complete": count(root, "reviews"), "truth_planned": len(read(root / "plan.json")["cases"]),
        "new_training": 0, "updated_utc": now(), **extra})


def after_seal(plan, created):
    assert datetime.fromisoformat(created) > datetime.fromisoformat(plan["prediction_seal_utc"])
