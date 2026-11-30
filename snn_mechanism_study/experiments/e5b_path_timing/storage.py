"""Versioned model-only development inputs and immutable receipts."""

from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from .policy import screen
from .model import operation
from ..e5_predictive_correction.storage import (PROJECT, STUDY, read, sha, write_json, complete,
    save_unit, arrays, receipt, check_ref, now, pin, count, space, load_encoder, gym, verify as verify_old)

OLD = STUDY / "results/E5_M1_predictive_correction_20261030T020807_f5168d"
TOKEN = uuid4().hex
DOCS = ("protocols/E5B_M1_path_timing_development_v1_20261030.md",
    "docs/plans/2026-10-30-e5b-path-timing-design.md", "docs/plans/2026-10-30-e5b-implementation-plan.md")


def prepare(tests):
    assert not list((STUDY / "results").glob("E5B_M1_path_timing_development_*/manifest.json")), "Resume existing E5-B"
    verify_old(OLD, historical=True)
    root = STUDY / "results" / ("E5B_M1_path_timing_development_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    old_manifest = read(OLD / "manifest.json")
    sources = {PROJECT / p for p in old_manifest["source_sha256"]}
    sources.update(Path(__file__).parent.glob("*.py"))
    sources.update(STUDY / p for p in DOCS)
    hashes = {}
    for p in sorted(sources):
        rel = p.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        hashes[rel] = sha(p)
    historical = dict(old_manifest["historical_files"])
    for name in ("manifest.json", "plan.json", "normalization/encoder.json"):
        historical[str(OLD / name)] = sha(OLD / name)
    pin(complete(OLD / "delivery"), historical)
    (root / "normalization").mkdir()
    shutil.copy2(OLD / "normalization/encoder.json", root / "normalization/encoder.json")
    groups, cases = [], []
    for source in read(OLD / "plan.json")["groups"]:
        iu = check_ref(OLD, source["input_reference"])
        bu = complete(OLD / "predictions" / (source["id"] + "__z"))
        assert bu and read(bu / "record.json")["prediction"]
        pin(iu, historical)
        pin(bu, historical)
        raw, base = arrays(iu), arrays(bu)
        assert not base["voltage_injection"].any()
        group = {k: source[k] for k in ("id", "index", "network_seed", "source_anchor_id", "elapsed_steps", "variant_id", "targets")}
        copied = save_unit(root / "inputs" / group["id"], {"environment.json": read(iu / "environment.json"),
            "context.json": group, "origin.json": {"old_input": receipt(iu, OLD), "native_future_read": False}}, raw)
        baseline = save_unit(root / "baselines" / group["id"], {"origin.json": {
            "model_prediction_only": True, "old_prediction": receipt(bu, OLD), "native_truth_read": False}}, base)
        result = screen(group, raw["wd"], base)
        candidates = result.pop("candidates")
        group.update(input_reference=receipt(copied, root), baseline_reference=receipt(baseline, root), screening=result)
        for wi in result["replay_windows"]:
            cases.append({"id": group["id"] + f"__replay_w{wi+1:02d}", "group_id": group["id"],
                "role": "checkpoint_replay", "window": wi, "operation": operation()})
        for c in candidates:
            cases.append({"id": group["id"] + "__" + c["operation"]["id"], "group_id": group["id"],
                "role": "probe", "window": c["operation"]["window"], **c})
        groups.append(group)
    cases.sort(key=lambda c: (c["role"] != "checkpoint_replay", c["id"]))
    assert len(cases) <= 512 and len({c["id"] for c in cases}) == len(cases)
    assert all(sum(c["group_id"] == g["id"] for c in cases) == g["screening"]["single_window_calls"] <= 64 for g in groups)
    plan = {"schema": "E5B-path-timing-development-v1", "groups": groups, "cases": cases,
        "single_window_calls": len(cases), "single_window_upper_bound": 512, "full_forecast_upper_bound": 64,
        "new_truth": 0, "new_training": 0, "causal_fork_at_injection_tick": True,
        "independent_reconstruction_not_search": True, "created_utc": now()}
    write_json(root / "plan.json", plan)
    assert all(sha(PROJECT / rel) == h for rel, h in hashes.items())
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
        "source_sha256": hashes, "historical_files": historical, "registered_files": {
            p: sha(root / p) for p in ("plan.json", "normalization/encoder.json")}, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": {"new_truth": 0, "training": 0,
        "single_window_upper_bound": 512, "full_forecast_upper_bound": 64}})
    progress(root, "prepared")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    for rel, h in m["registered_files"].items():
        assert sha(root / rel) == h, rel
    for rel, h in m["source_sha256"].items():
        assert sha(PROJECT / rel) == sha(root / "execution_sources" / rel) == h, rel
    if historical:
        for p, h in m["historical_files"].items():
            assert sha(p) == h, p
    p = read(root / "plan.json")
    for g in p["groups"]:
        check_ref(root, g["input_reference"])
        check_ref(root, g["baseline_reference"])
    assert not (root / "truth").exists()
    return p


def context(root, plan, group_id):
    g = next(g for g in plan["groups"] if g["id"] == group_id)
    iu = check_ref(root, g["input_reference"])
    return g, arrays(iu), arrays(check_ref(root, g["baseline_reference"])), load_encoder(root / "normalization"), read(iu / "environment.json")


def progress(root, status, **extra):
    selected = complete(root / "shortlist")
    n = len(read(selected / "shortlist.json")["cases"]) if selected else None
    write_json(root / "progress.json", {"status": status, "single_window_complete": count(root, "probes"),
        "single_window_reviews": count(root, "probe_reviews"), "single_window_planned": read(root / "plan.json")["single_window_calls"],
        "full_forecasts": count(root, "forecasts"), "full_forecast_reviews": count(root, "forecast_reviews"),
        "full_forecast_planned": n, "new_truth": 0, "new_training": 0, "updated_utc": now(), **extra})
