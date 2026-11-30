"""Prospective context reservation, prediction-only inputs and stage receipts."""

import shutil
import sys
from pathlib import Path
from uuid import uuid4
import numpy as np
from .policy import reserve
from ..e5b_path_timing.storage import (PROJECT, STUDY, read, sha, write_json, complete, save_unit,
    arrays, receipt, check_ref, now, pin, count, space, load_encoder, gym, verify as verify_previous)
from ..e3d_fine_output.storage import SOURCE as CROSS

PREVIOUS = STUDY / "results/E5B_M1_path_timing_development_20261030T032852_103eff"
FINE = STUDY / "results/E3D_M1_fine_output_20261029T063448_f5c2ab"
AUDIT = STUDY / "results/E5B_M1_failure_audit_20261030T055312_00e33b"
TOKEN = uuid4().hex
DOCS = ("protocols/E5C_M1_prospective_correction_v1_20261030.md",
    "docs/plans/2026-10-30-e5c-prospective-design.md", "docs/plans/2026-10-30-e5c-implementation-plan.md")


def prepare(tests):
    assert not list((STUDY / "results").glob("E5C_M1_prospective_*/manifest.json")), "Resume the existing E5-C root"
    verify_previous(PREVIOUS, historical=True)
    anchors = read(FINE / "scan/plan.json")["anchors"]
    previous = read(PREVIOUS / "plan.json")
    groups = reserve(anchors, previous["groups"])
    variants = read(CROSS / "structures.json")
    root = STUDY / "results" / ("E5C_M1_prospective_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    source_paths = {PROJECT / p for p in read(PREVIOUS / "manifest.json")["source_sha256"]}
    source_paths.update(Path(__file__).parent.glob("*.py"))
    source_paths.update(STUDY / p for p in DOCS)
    sources = {}
    for path in sorted(source_paths):
        rel = path.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        sources[rel] = sha(path)
    historical = dict(read(PREVIOUS / "manifest.json")["historical_files"])
    for path in (PREVIOUS / "manifest.json", PREVIOUS / "plan.json", FINE / "scan/plan.json", CROSS / "structures.json", AUDIT / "manifest.json"):
        historical[str(path)] = sha(path)
    pin(complete(PREVIOUS / "delivery"), historical)
    pin(complete(AUDIT / "delivery"), historical)
    norm = PREVIOUS / "normalization/encoder.json"
    assert sha(norm) == sha(CROSS / "normalization/encoder.json")
    (root / "normalization").mkdir()
    shutil.copy2(norm, root / "normalization/encoder.json")
    for group in groups:
        variant = next(v for v in variants if v["id"] == group["variant_id"])
        original = next(v for v in variants if v["network_seed"] == group["network_seed"] and not v["dose"])
        vu, ou = check_ref(CROSS, variant["reference"]), check_ref(CROSS, original["reference"])
        au = complete(CROSS / "anchors" / group["source_anchor_id"])
        assert au
        for unit in (vu, ou, au):
            pin(unit, historical)
        wd, w0 = arrays(vu)["wd"], arrays(ou)["wd"]
        with np.load(au / "curves.npz", allow_pickle=False) as z:
            initial = z["initial_v"].copy()
        snapshot = read(au / "environment.json")
        assert group["elapsed_steps"] == snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
        assert not np.array_equal(wd, w0)
        other_key = f"n{group['network_seed']}_s20r{1 if group['variant_id'].endswith('r2') else 2}"
        other = next(v for v in variants if v["id"] == other_key)
        other_unit = check_ref(CROSS, other["reference"])
        pin(other_unit, historical)
        assert not np.array_equal(wd, arrays(other_unit)["wd"])
        group["matrix_sha256"] = sha(vu / "curves.npz")
        unit = save_unit(root / "inputs" / group["id"], {"environment.json": snapshot,
            "origin.json": {"anchor": receipt(au, CROSS), "variant": variant["reference"],
                "true_future_observations_copied": False, "full_initial_state": True}},
            {"w0": w0, "wd": wd, "initial_v": initial})
        group["input_reference"] = receipt(unit, root)
    config = {"schema": "E5C-prospective-prediction-v1", "groups": groups,
        "single_window_upper_bound": 1024, "primary_forecast_upper_bound": 128,
        "all_full_forecast_upper_bound": 192, "baseline_forecasts": 16,
        "new_truth_authorized": False, "new_training": 0, "created_utc": now()}
    write_json(root / "context_plan.json", config)
    assert all(sha(PROJECT / rel) == h for rel, h in sources.items())
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
        "source_sha256": sources, "historical_files": historical,
        "registered_files": {p: sha(root / p) for p in ("context_plan.json", "normalization/encoder.json")}, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": {
        "prediction_only": True, "new_truth_authorized": False, "new_training": 0,
        "single_window_upper_bound": 1024, "full_forecast_upper_bound": 192}})
    progress(root, "prepared")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    for rel, digest in m["registered_files"].items():
        assert sha(root / rel) == digest
    for rel, digest in m["source_sha256"].items():
        assert sha(PROJECT / rel) == sha(root / "execution_sources" / rel) == digest, rel
    if historical:
        for p, digest in m["historical_files"].items():
            assert sha(p) == digest, p
    config = read(root / "context_plan.json")
    assert not config["new_truth_authorized"] and not (root / "truth").exists()
    for group in config["groups"]:
        check_ref(root, group["input_reference"])
    unit = complete(root / "screening")
    if unit and (root / "plan.json").exists():
        assert sha(root / "plan.json") == sha(unit / "plan.json")
    return config


def input_context(root, group):
    unit = check_ref(root, group["input_reference"])
    return arrays(unit), load_encoder(root / "normalization"), read(unit / "environment.json")


def probe_plan(root):
    unit = complete(root / "screening")
    assert unit
    assert sha(root / "plan.json") == sha(unit / "plan.json")
    return read(root / "plan.json")


def progress(root, status, **extra):
    selected = complete(root / "shortlist")
    final = complete(root / "choices")
    n = len(read(selected / "shortlist.json")["cases"]) if selected else None
    full = len(read(final / "final_plan.json")["cases"]) if final else None
    write_json(root / "progress.json", {"status": status, "baseline_predictions": count(root, "baselines"),
        "baseline_reviews": count(root, "baseline_reviews"), "baselines_planned": 16,
        "single_window_complete": count(root, "probes"), "single_window_reviews": count(root, "probe_reviews"),
        "single_window_planned": len(read(root / "plan.json")["cases"]) if (root / "plan.json").exists() else None,
        "primary_forecasts": count(root, "forecasts"), "primary_reviews": count(root, "forecast_reviews"),
        "primary_planned": n, "control_forecasts": count(root, "controls"), "control_reviews": count(root, "control_reviews"),
        "all_full_forecasts_planned": full, "new_truth": 0, "new_truth_authorized": False,
        "new_training": 0, "updated_utc": now(), **extra})
