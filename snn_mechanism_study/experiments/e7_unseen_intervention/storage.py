"""Frozen prospective inventory, immutable inputs and truth-release gates."""

from functools import lru_cache
from pathlib import Path
import shutil
import sys
from uuid import uuid4
from .model import MODELS, operation
from ..e3d_fine_output.storage import (PROJECT, STUDY, SOURCE as CROSS, read, sha, write_json,
    complete, save_unit, verify_unit, arrays, receipt, now, pin, count, space, full_context,
    verify as verify_fine, np, gym)
from ..e6_prediction_pilot.storage import check_ref
from ..e1_m1.common import load_encoder

FINE = STUDY / "results/E3D_M1_fine_output_20261029T063448_f5c2ab"
PRIOR = STUDY / "results/E6_6_M1_full_validation_20261028T091501_9d96d4"
PROTOCOL = STUDY / "protocols/E7_M1_unseen_intervention_v1_20261029.md"
DESIGN = STUDY / "docs/plans/2026-10-29-unseen-intervention-design.md"
TOKEN = uuid4().hex


def numerators(critical):
    values = [2 * critical - 3, 2 * critical + 1] if critical is not None else [9, 33]
    assert all(0 < n <= 64 and n % 2 == 1 for n in values)
    return values


def inventory(anchors, variants, boundaries):
    cases, choices = [], []
    for a in anchors:
        vs = [v for v in variants if v["network_seed"] == a["network_seed"]]
        assert len(vs) == 5
        ops = [operation()]
        for d in (0, 1):
            b = next(b for b in boundaries if b["anchor_id"] == a["id"] and not b["dose"]
                     and b["direction"] == d and b["duration"] == 1)
            ns = numerators(b["critical_index"])
            choices.append({"anchor_id": a["id"], "direction": d, "old_critical_index": b["critical_index"],
                            "selected_numerators": ns, "uses_original_fixed_scan_only": True})
            ops.extend(operation(n, d) for n in ns)
        for v in vs:
            for op in ops:
                tag = "z" if not op["numerator"] else f"p{op['numerator']:02d}d{op['direction']}w2"
                for mode in ("fixed_input", "closed_loop"):
                    cases.append({"id": a["id"] + "__" + v["key"] + "__" + tag + "__" + mode[0],
                        "anchor_id": a["id"], "variant_id": v["id"], "network_seed": a["network_seed"],
                        "dose": v["dose"], "mode": mode, "operation": op})
    cases.sort(key=lambda c: (bool(c["operation"]["numerator"]), c["id"]))
    assert len(cases) == len({c["id"] for c in cases}) == 400
    assert sum(not c["operation"]["numerator"] for c in cases) == 80
    return cases, choices


def prepare(tests):
    assert not list((STUDY / "results").glob("E7_M1_unseen_intervention_*/manifest.json")), "Resume registered E7 root"
    verify_fine(FINE, historical=True)
    delivery = complete(FINE / "delivery")
    assert sha(delivery / "completion.json") == "25b987602d302fe9e51b0a4dffd05534709eeac3e1a08dc6f87583d1e6de7c54"
    p = read(FINE / "scan/plan.json")
    anchors = [a for a in p["anchors"] if (a["band"], a["motion"]) in (("early", "returning"), ("late", "outward"))]
    assert len(anchors) == 8 and len({a["network_seed"] for a in anchors}) == 4
    variants = read(FINE / "structures.json")
    selection = complete(FINE / "selection")
    boundaries = read(selection / "boundaries.json")
    cases, choices = inventory(anchors, variants, boundaries)
    # Check tuple novelty against every registered nonzero condition of both preceding stages.
    for previous in (p, read(FINE / "calibration/plan.json"), read(selection / "plan.json"),
                     read(CROSS / "measurement/plan.json"), read(CROSS / "calibration/plan.json")):
        assert all(c["operation"]["duration"] != 2 for c in previous["cases"])
    root = STUDY / "results" / ("E7_M1_unseen_intervention_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    historical = dict(read(FINE / "manifest.json")["historical_files"])
    historical[str(FINE / "manifest.json")] = sha(FINE / "manifest.json")
    for rel, digest in read(FINE / "manifest.json")["registered_files"].items():
        historical[str(FINE / rel)] = digest
    pin(delivery, historical)
    pin(selection, historical)
    cp = read(CROSS / "measurement/plan.json")
    inputs, zeros = [], {}
    (root / "normalization").mkdir()
    norm = CROSS / "normalization/encoder.json"
    historical[str(norm)] = sha(norm)
    shutil.copy2(norm, root / "normalization/encoder.json")
    for a in anchors:
        au = complete(CROSS / "anchors" / a["id"])
        pin(au, historical)
        w0v = next(v for v in variants if v["network_seed"] == a["network_seed"] and not v["dose"])
        w0 = full_context(FINE, a["id"], w0v["id"])[0]
        for v in (v for v in variants if v["network_seed"] == a["network_seed"]):
            pin(CROSS / v["reference"]["unit"], historical)
            wd, _, initial, env, replay = full_context(FINE, a["id"], v["id"])
            identifier = a["id"] + "__" + v["id"]
            u = save_unit(root / "inputs" / identifier, {"environment.json": env, "source.json": {"anchor": a, "variant": v}},
                          {"w0": w0, "wd": wd, "initial_v": initial, "fixed_inputs": replay})
            inputs.append({"id": identifier, "anchor_id": a["id"], "variant_id": v["id"], "reference": receipt(u, root)})
            for mode in ("fixed_input", "closed_loop"):
                z = next(c for c in cp["cases"] if c["anchor_id"] == a["id"] and c["variant_id"] == v["id"]
                         and c["mode"] == mode and c["operation"]["arm"] == "sham")
                zu = complete(CROSS / "measurement/branches" / z["id"])
                pin(zu, historical)
                zeros[identifier + "__" + mode] = receipt(zu, CROSS)
    plan = {"schema": "E7-M1-unseen-command-v1", "anchors": anchors, "variants": variants,
        "cases": cases, "amplitude_selection": choices, "inputs": inputs, "old_zero_references": zeros,
        "models": list(MODELS), "primary": "memory_rebuild", "unseen_nonzero_truth": 320,
        "seen_zero_truth": 80, "truth_total": 400, "prediction_total": 1200,
        "new_training": 0, "new_parent_networks": 0, "new_edge_sets": 0,
        "criteria": {"primary_closed_nonzero_deleted_n": 128, "whole_actions_min": 122,
            "per_parent_whole_actions_min": 29, "failure_class_min": 122, "loss_mae_max": .02,
            "failure_recall_min": .9, "failure_recall_min_cases": 8,
            "fixed_signed_event_precision_min": .95, "fixed_signed_event_recall_min": .95},
        "created_utc": now()}
    write_json(root / "plan.json", plan)
    dependencies = set()
    for parent in (FINE, PRIOR):
        dependencies.update(PROJECT / f for f in read(parent / "manifest.json")["source_sha256"])
    dependencies.update(Path(__file__).parent.glob("*.py"))
    dependencies.update((PROTOCOL, DESIGN))
    sources = {}
    for path in sorted(dependencies):
        rel = path.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        sources[rel] = sha(path)
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
        "registered_files": {n: sha(root / n) for n in ("plan.json", "normalization/encoder.json")},
        "source_sha256": sources, "historical_files": historical, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "novelty.json": {"passed": True,
        "nonzero_duration_unseen_in_registered_preceding_stages": True, "all_amplitudes_off_old_grid": True,
        "only_new_intervention_combinations_not_new_networks_states_or_graphs": True}})
    progress(root, "prepared")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    for rel, digest in m["registered_files"].items():
        assert sha(root / rel) == digest, rel
    for rel, digest in m["source_sha256"].items():
        assert sha(PROJECT / rel) == digest and sha(root / "execution_sources" / rel) == digest, rel
    plan = read(root / "plan.json")
    for item in plan["inputs"]:
        check_ref(root, item["reference"])
    if historical:
        for path, digest in m["historical_files"].items():
            assert sha(path) == digest, path
    return plan


@lru_cache(maxsize=2)
def context(root_text, aid, vid, mode):
    root = Path(root_text)
    p = read(root / "plan.json")
    item = next(i for i in p["inputs"] if i["anchor_id"] == aid and i["variant_id"] == vid)
    unit = check_ref(root, item["reference"])
    # Closed-loop loading never opens the stored future observation sequence.
    with np.load(unit / "curves.npz", allow_pickle=False) as z:
        raw = {k: z[k] for k in ("w0", "wd", "initial_v")}
        raw["replay"] = z["fixed_inputs"] if mode == "fixed_input" else None
    return raw, load_encoder(root / "normalization"), read(unit / "environment.json")


def validate_gate(root, name, expected):
    u = complete(root / name)
    assert u is not None, name + " is missing"
    gate = read(u / "gate.json")
    assert gate["passed"] and gate["count"] == expected and gate["plan_sha256"] == sha(root / "plan.json")
    for r in gate["entries"]:
        assert sha(root / r["unit"] / "completion.json") == r["completion_sha256"]
        if "record" in r:
            record = r["record"]
            assert sha(root / record["unit"] / "completion.json") == record["completion_sha256"]
    return u


def permit_truth(root, nonzero=False):
    validate_gate(root, "prediction_gate", 1200)
    if nonzero:
        validate_gate(root, "zero_gate", 80)


def progress(root, status, **extra):
    write_json(root / "progress.json", {"status": status, "predictions_complete": count(root, "predictions"),
        "prediction_reviews_complete": count(root, "prediction_reviews"), "predictions_planned": 1200,
        "truth_complete": count(root, "truth"), "truth_reviews_complete": count(root, "truth_reviews"),
        "truth_planned": 400, "updated_utc": now(), **extra})
