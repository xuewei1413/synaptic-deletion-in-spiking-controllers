"""Frozen inputs, model-only targeting, candidate pools and selection receipts."""

from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from .model import VoltageMemory, operation, schedule
from .policy import targets, candidates
from .checks import check
from ..e4_pathway.storage import (PROJECT, STUDY, E7, read, sha, write_json, complete, save_unit, arrays,
    receipt, check_ref, now, pin, count, space, load_encoder, gym, verify as verify_e4)
from ..e7_unseen_intervention.storage import context as old_context

E4 = STUDY / "results/E4_M1_pathway_20261030T003932_84a6cb"
PROTOCOL = STUDY / "protocols/E5_M1_predictive_correction_v1_20261030.md"
DESIGN = STUDY / "docs/plans/2026-10-30-e5-predictive-correction-design.md"
IMPLEMENTATION = STUDY / "docs/plans/2026-10-30-e5-implementation-plan.md"
TOKEN = uuid4().hex


def make_case(group, op, role="candidate"):
    return {"id": group["id"] + "__" + op["id"], "group_id": group["id"],
            "network_seed": group["network_seed"], "role": role, "operation": op}


def prepare(tests):
    assert not list((STUDY / "results").glob("E5_M1_predictive_correction_*/manifest.json")), "Resume the registered E5 root"
    verify_e4(E4, historical=True)
    source_plan = read(E7 / "plan.json")
    anchors = source_plan["anchors"]
    assert len(anchors) == 8 and len({a["network_seed"] for a in anchors}) == 4
    root = STUDY / "results" / ("E5_M1_predictive_correction_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    sources = {PROJECT / p for p in read(E4 / "manifest.json")["source_sha256"]}
    sources.update(Path(__file__).parent.glob("*.py"))
    sources.update((PROTOCOL, DESIGN, IMPLEMENTATION))
    hashes = {}
    # Freeze execution text before model-only targeting.
    for p in sorted(sources):
        rel = p.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        hashes[rel] = sha(p)
    historical = dict(read(E4 / "manifest.json")["historical_files"])
    for old in (E4, E7):
        historical[str(old / "manifest.json")] = sha(old / "manifest.json")
        historical[str(old / "plan.json")] = sha(old / "plan.json")
        pin(complete(old / "delivery"), historical)
    (root / "normalization").mkdir()
    shutil.copy2(E7 / "normalization/encoder.json", root / "normalization/encoder.json")
    groups, cases = [], []
    old_specs = read(E4 / "plan.json")["specs"]
    for index, a in enumerate(anchors):
        vid = f"n{a['network_seed']}_s20r2"
        assert not any(s["network_seed"] == a["network_seed"] and s["variant_id"] == vid
            and s["elapsed_steps"] == a["completed_environment_steps"] for s in old_specs)
        item = next(i for i in source_plan["inputs"] if i["anchor_id"] == a["id"] and i["variant_id"] == vid)
        source_input = check_ref(E7, item["reference"])
        pin(source_input, historical)
        raw, enc, snapshot = old_context(str(E7), a["id"], vid, "closed_loop")
        assert raw["replay"] is None
        zero_case = next(c for c in source_plan["cases"] if c["anchor_id"] == a["id"] and c["variant_id"] == vid
                         and c["mode"] == "closed_loop" and not c["operation"]["numerator"])
        zero = complete(E7 / "truth" / zero_case["id"])
        pin(zero, historical)
        group = {"id": f"g{index:02d}", "index": index, "network_seed": a["network_seed"],
            "source_anchor_id": a["id"], "variant_id": vid, "elapsed_steps": a["completed_environment_steps"],
            "source_input_reference": item["reference"], "old_zero_reference": receipt(zero, E7),
            "control_seed": 261030500 + index}
        iu = save_unit(root / "inputs" / group["id"], {"environment.json": snapshot, "context.json": group},
                       {k: raw[k] for k in ("w0", "wd", "initial_v")})
        actor = VoltageMemory(raw["w0"], raw["wd"], raw["initial_v"])
        obs = np.asarray(snapshot["observation"], dtype=np.float32)
        action, counts, trace = actor.forward(enc.encode(obs) / 5., schedule(operation(), 0))
        data = {"observations": obs[None], "start_v": raw["initial_v"][None], "actions": np.array([action]),
                "counts": counts[None], **{k: v[None] for k, v in trace.items()}}
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, operation(), closed=False)
        chosen = targets(raw["w0"], raw["wd"], trace["dense_v_pre"])
        tu = save_unit(root / "targeting" / group["id"], {"targeting.json": {"targets": chosen,
            "current_window_model_only": True, "new_truth_generated": 0, "future_true_inputs_read": False},
            "review.json": quality}, data)
        group.update(input_reference=receipt(iu, root), targeting_reference=receipt(tu, root), targets=chosen)
        groups.append(group)
        cases.extend(make_case(group, op) for op in candidates(chosen))
    cases.sort(key=lambda c: (c["operation"]["target"] is not None, c["id"]))
    assert len(cases) == len({c["id"] for c in cases}) == 136
    plan = {"schema": "E5-M1-predictive-correction-v1", "groups": groups, "cases": cases,
        "candidate_count": 136, "truth_upper_bound": 176, "control_upper_bound": 40,
        "mother_networks": 4, "new_training": 0, "primary_model": "20_plus_16_known_voltage",
        "targeting_single_window_forecasts": 8, "created_utc": now()}
    write_json(root / "plan.json", plan)
    assert all(sha(PROJECT / rel) == h for rel, h in hashes.items())
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
        "source_sha256": hashes, "historical_files": historical,
        "registered_files": {p: sha(root / p) for p in ("plan.json", "normalization/encoder.json")}, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": {"truth_upper_bound": 176,
        "candidate_predictions": 136, "allow_no_operation": True, "new_training": 0, "new_truth_count": 0}})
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
    for group in p["groups"]:
        check_ref(root, group["input_reference"])
        check_ref(root, group["targeting_reference"])
    return p


def context(root, plan, case):
    group = next(g for g in plan["groups"] if g["id"] == case["group_id"])
    u = check_ref(root, group["input_reference"])
    with np.load(u / "curves.npz", allow_pickle=False) as z:
        raw = {k: z[k] for k in ("w0", "wd", "initial_v")}
    return group, raw, load_encoder(root / "normalization"), read(u / "environment.json")


def final_plan(root):
    u = complete(root / "selection")
    assert u is not None, "Selection has not been sealed"
    p = read(u / "final_plan.json")
    assert p["source_plan_sha256"] == sha(root / "plan.json") and 136 <= len(p["cases"]) <= 176
    return p


def progress(root, status, **extra):
    selected = complete(root / "selection")
    n = len(read(selected / "final_plan.json")["cases"]) if selected else None
    write_json(root / "progress.json", {"status": status, "predictions_complete": count(root, "predictions"),
        "prediction_reviews_complete": count(root, "prediction_reviews"), "candidate_predictions_planned": 136,
        "final_predictions_planned": n, "truth_complete": count(root, "truth"),
        "truth_reviews_complete": count(root, "truth_reviews"), "truth_planned": n, "truth_upper_bound": 176,
        "updated_utc": now(), **extra})
