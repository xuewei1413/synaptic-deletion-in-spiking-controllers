"""Immutable two-phase inventories, source receipts, and access gates."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

from copy import deepcopy
from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
import gymnasium as gym
from ..e3c_formula_audit_v2.run import PROJECT, STUDY, read, sha, write_json, save_unit, complete, verify_unit
from ..e6_prediction_pilot.storage import arrays, receipt, check_ref, now
from ..e6_joint_holdout.storage import collect_seeds, signature, inputs, zero_reference, anchor_step
from ..e1_m1.common import load_encoder
from ..e2_lesion.edits import hh_edges, sample_edges, apply

SOURCE = STUDY / "results/E6_2_M1_new_networks_20261027T113211_a8ad38"
DEVELOPMENT = STUDY / "results/E6_5_M1_long_memory_20261028T080332_24d149"
PROTOCOL = STUDY / "protocols/E6_6_M1_full_validation_v1_20261028.md"
DESIGN = STUDY / "docs/plans/2026-10-28-full-validation-design.md"
MODELS = ("memory_rebuild", "long20", "long36")
MODES = ("fixed_input", "closed_loop")
SCHEMA = "E6.6-M1-full-validation-v1"
TOKEN = uuid4().hex


def count(root, name):
    return len(list((root / name).glob("*/attempt_*/completion.json")))


def space(root):
    free = shutil.disk_usage(root).free
    if free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB free; historical data will not be deleted")
    return free


def progress(root, phase, status, **extra):
    stage = root / phase
    write_json(stage / "progress.json", {"phase": phase, "status": status,
        "predictions_complete": count(stage, "predictions"), "predictions_planned": 1728,
        "truth_complete": count(stage, "truth"), "new_truth_planned": 576 if phase == "holdout" else 0,
        "originals_complete": count(stage, "originals"), "reviews_complete": count(stage, "evaluations"),
        "updated_utc": now(), **extra})


def historical_inventory():
    results = STUDY / "results"
    paths = set(results.glob("*/plan.json")) | set(results.glob("*/config.json"))
    paths |= set(results.glob("*/validation_inventory/attempt_*/plan.json"))
    paths |= set(results.glob("*/regression/plan.json")) | set(results.glob("*/holdout/plan.json"))
    seeds, known, files = set(), {}, {}
    def visit(value, base):
        if isinstance(value, list):
            for item in value:
                visit(item, base)
        elif isinstance(value, dict):
            seed = value.get("network_seed")
            if seed is not None and value.get("deletion_count", 0) > 0:
                sig = value.get("combination_sha256")
                ref = value.get("reference")
                if sig is None and isinstance(ref, dict) and "unit" in ref:
                    unit = check_ref(base, ref)
                    name = "structure.npz" if (unit / "structure.npz").exists() else "curves.npz"
                    raw = arrays(unit, name)
                    selected = raw.get("selected", raw.get("selected_target_source"))
                    if selected is not None:
                        sig = signature(selected)
                        files[str(unit / name)] = sha(unit / name)
                if sig is not None:
                    known.setdefault(int(seed), set()).add(sig)
            for item in value.values():
                if isinstance(item, (list, dict)):
                    visit(item, base)
    for path in sorted(paths):
        value = read(path)
        if value.get("schema") == SCHEMA:
            raise AssertionError("E6.6 already exists; resume the registered root")
        seeds.update(collect_seeds(value))
        files[str(path)] = sha(path)
        base = path.parent.parent.parent if path.parent.parent.name == "validation_inventory" else path.parent
        visit(value, base)
    return seeds, known, files


def validate_inventory(plan):
    assert tuple(plan["models"]) == MODELS and plan["primary_model"] == MODELS[0]
    assert len(plan["network_seeds"]) == 8 and len(set(plan["network_seeds"])) == 8
    assert (len(plan["cases"]), len(plan["variants"]), len(plan["anchors"]), len(plan["originals"])) == (576, 72, 32, 32)
    assert len({c["id"] for c in plan["cases"]}) == 576
    assert sum(not c["deletion_count"] for c in plan["cases"]) == 64
    for seed in plan["network_seeds"]:
        for mode in MODES:
            rows = [c for c in plan["cases"] if c["network_seed"] == seed and c["mode"] == mode]
            assert len(rows) == 36 and sum(c["deletion_count"] > 0 for c in rows) == 32
    expected = {(a["id"], v["id"], m) for a in plan["anchors"] for v in plan["variants"]
                if a["network_seed"] == v["network_seed"] for m in MODES}
    assert {(c["anchor_id"], c["variant_id"], c["mode"]) for c in plan["cases"]} == expected


def pin_unit(unit, pins):
    verify_unit(unit)
    pins[str(unit / "completion.json")] = sha(unit / "completion.json")
    for name, expected in read(unit / "completion.json")["files"].items():
        pins[str(unit / name)] = expected


def prepare(tests):
    if list((STUDY / "results").glob("E6_6_M1_full_validation_*/manifest.json")):
        raise AssertionError("Resume the existing E6.6 root")
    historical_seeds, known, pins = historical_inventory()
    for base, expected in ((SOURCE, "3270c80eb7d8fe05e205ae7c7d3ff286eb7829687c7885be738631a122c322c5"),
                           (DEVELOPMENT, "f363e87e9fdce2d281198cabcd9aa798e9da32e0ca09f06851cef420af0c5a89")):
        unit = complete(base / "delivery")
        assert unit and sha(unit / "completion.json") == expected
        pin_unit(unit, pins)
    assert read(complete(DEVELOPMENT / "scores") / "summary.json")["primary_development_target_met"]
    old = read(complete(SOURCE / "validation_inventory") / "plan.json")
    assert old["network_seeds"] == list(range(261030100, 261030108))
    episodes = list(range(261050100, 261050104))
    proposed = {261060000 + 100 * i + 10 * d + r for i in range(8) for d in range(4) for r in range(2)}
    assert not (set(episodes) & historical_seeds or proposed & historical_seeds or proposed & set(episodes))
    stamp = now().replace("-", "").replace(":", "").split(".")[0]
    root = STUDY / "results" / ("E6_6_M1_full_validation_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    (root / "normalization").mkdir()
    shutil.copy2(DEVELOPMENT / "normalization/encoder.json", root / "normalization/encoder.json")
    reg = deepcopy(old)
    reg.update(schema=SCHEMA, phase="regression", models=list(MODELS), primary_model=MODELS[0],
               test_scope="all 256 seen nonzero pairs; original fixed-input protocol", source_root=str(SOURCE))
    reg["cases"].sort(key=lambda c: (bool(c["deletion_count"]), c["id"]))
    repairs = [c["source_case"]["id"] for c in read(DEVELOPMENT / "plan.json")["conditions"]]
    assert len(repairs) == 8 and set(repairs) <= {c["id"] for c in reg["cases"]}
    reg["required_repaired_closed_cases"] = repairs
    for kind, values in (("structures", old["variants"]), ("anchors", old["anchors"]),
                         ("originals", old["originals"]), ("truth", old["cases"])):
        for item in values:
            pin_unit(complete(SOURCE / kind / item["id"]), pins)
    hold = {"schema": SCHEMA, "phase": "holdout", "models": list(MODELS), "primary_model": MODELS[0],
        "network_seeds": old["network_seeds"], "gate": old["gate"], "networks": old["networks"],
        "test_scope": "new complete edge sets and new episode starts on eight seen M1 mothers",
        "variants": [], "anchors": [], "originals": [], "cases": [], "required_repaired_closed_cases": []}
    stage = root / "holdout"
    stage.mkdir()
    novelty = []
    for i, seed in enumerate(old["network_seeds"]):
        zero = next(v for v in old["variants"] if v["network_seed"] == seed and not v["deletion_count"])
        raw = arrays(check_ref(SOURCE, zero["reference"]))
        a0, w0, types, modules = (raw[k] for k in ("a0", "w0", "types", "modules"))
        used = set(known.get(seed, set()))
        prior = [v for v in old["variants"] if v["network_seed"] == seed and v["deletion_count"]]
        assert all(v["combination_sha256"] in used for v in prior)
        for d, fraction in enumerate((0., .01, .05, .1, .2)):
            n = int(len(hh_edges(a0)) * fraction)
            for rep in range(1 if d == 0 else 2):
                candidate = None if d == 0 else 261060000 + 100 * i + 10 * (d - 1) + rep
                retries = 0
                while True:
                    assert candidate is None or candidate not in historical_seeds | set(episodes)
                    selected = sample_edges(a0, n, candidate)
                    sig = signature(selected)
                    if d == 0 or sig not in used:
                        break
                    retries += 1
                    if retries > 100:
                        raise AssertionError("Cannot find unused complete edge combination")
                    candidate += 10000
                if candidate is not None:
                    assert candidate not in set(collect_seeds(hold["variants"]))
                used.add(sig)
                ad, wd, quality = apply(a0, w0, types, selected)
                v = {"id": f"n{seed}_unseen_d{d}_r{rep}", "network_seed": seed, "dose": fraction,
                    "replicate": rep, "deletion_count": n, "actual_fraction": quality["actual_fraction"],
                    "random_seed": candidate, "duplicate_retries": retries, "combination_sha256": sig}
                u = save_unit(stage / "structures" / v["id"], {"variant.json": v, "quality.json": quality},
                    {"a0": a0, "w0": w0, "types": types, "modules": modules, "ad": ad, "wd": wd, "selected": selected})
                hold["variants"].append({**v, "reference": receipt(u, stage)})
                if d:
                    novelty.append({"network_seed": seed, "variant_id": v["id"], "combination_sha256": sig,
                                    "historical_combinations_excluded": sorted(known.get(seed, set()))})
        for episode, step in zip(episodes, (40, 120, 240, 320)):
            o = {"id": f"n{seed}_e{episode}", "network_seed": seed, "episode_seed": episode}
            a = {**o, "id": o["id"] + f"_p{step:03d}", "original_id": o["id"], "requested_step": step}
            hold["originals"].append(o)
            hold["anchors"].append(a)
            for v in [v for v in hold["variants"] if v["network_seed"] == seed]:
                for mode in MODES:
                    hold["cases"].append({"id": a["id"] + "_" + v["id"] + "_" + mode,
                        "anchor_id": a["id"], "original_id": o["id"], "variant_id": v["id"],
                        "network_seed": seed, "episode_seed": episode, "dose": v["dose"],
                        "deletion_count": v["deletion_count"], "mode": mode})
    hold["cases"].sort(key=lambda c: (bool(c["deletion_count"]), c["id"]))
    first = next(c for c in hold["cases"] if c["deletion_count"])
    hold["repeat_cases"] = [c["id"] for c in hold["cases"] if c["anchor_id"] == first["anchor_id"]
                            and c["variant_id"] == first["variant_id"]]
    assert len(hold["repeat_cases"]) == 2
    for phase, plan in (("regression", reg), ("holdout", hold)):
        validate_inventory(plan)
        (root / phase).mkdir(exist_ok=True)
        write_json(root / phase / "plan.json", plan)
    cfg = {"schema": SCHEMA, "models": list(MODELS), "primary_model": MODELS[0], "new_training": 0,
        "formal_predictions": 3456, "repeat_predictions": 6, "new_truth": 576, "original_preparation_episodes": 32,
        "batch_size": 6, "regression_required_before_holdout": True, "created_utc": now()}
    write_json(root / "config.json", cfg)
    write_json(root / "novelty.json", {"historical_seed_count": len(historical_seeds), "episode_seeds": episodes,
        "new_edge_sets": novelty, "nested_validation_plans_included": True, "individual_edges_may_overlap": True})
    files = {PROJECT / rel for rel in read(DEVELOPMENT / "manifest.json")["source_sha256"]}
    files.update(Path(__file__).parent.glob("*.py"))
    files.update((PROTOCOL, DESIGN, STUDY / "experiments/e6_joint_holdout/analysis.py",
                  STUDY / "experiments/e6_joint_holdout/review.py", STUDY / "experiments/e6_joint_holdout/storage.py"))
    hashes = {}
    for file in sorted(files):
        rel = file.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel] = sha(file)
    write_json(root / "manifest.json", {"source_sha256": hashes, "historical_files": pins,
        "registered_files": {p.relative_to(root).as_posix(): sha(p) for p in
                             (root / "config.json", root / "novelty.json", root / "regression/plan.json", root / "holdout/plan.json", root / "normalization/encoder.json")},
        "python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": cfg})
    for phase in ("regression", "holdout"):
        progress(root, phase, "registered_not_started")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    for rel, expected in m["registered_files"].items():
        assert sha(root / rel) == expected, rel
    for rel, expected in m["source_sha256"].items():
        assert sha(PROJECT / rel) == expected and sha(root / "execution_sources" / rel) == expected, rel
    if historical:
        for file, expected in m["historical_files"].items():
            assert sha(file) == expected, file
    return read(root / "config.json")


def permit(root, phase, truth=False):
    if phase == "holdout":
        u = complete(root / "regression/delivery")
        if u is None or read(u / "verdicts.json")["primary_status"] != "passed" or not read(u / "verification.json")["passed"]:
            raise AssertionError("Unseen validation is blocked until independently passed regression")
        if truth:
            u = complete(root / "holdout/prediction_gate")
            if u is None or not read(u / "gate.json")["all_predictions_and_repeats_sealed"]:
                raise AssertionError("All unseen forecasts and repeats must be sealed before any truth")
    elif phase != "regression" or truth:
        raise ValueError("No new regression truth is authorized")


def case_inputs(root, phase, plan, case):
    return inputs(SOURCE if phase == "regression" else root / phase, plan, case)


def truth_unit(root, phase, case):
    return complete((SOURCE if phase == "regression" else root / phase) / "truth" / case["id"])


def encoder(root):
    return load_encoder(root / "normalization")
