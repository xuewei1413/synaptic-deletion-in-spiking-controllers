"""Frozen crossed inventories and copied untreated snapshots."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
from pathlib import Path
from uuid import uuid4
import shutil
import sys
from functools import lru_cache
import numpy as np
import gymnasium as gym
from ..e6_full_validation.storage import PROJECT, STUDY, read, sha, save_unit, complete, verify_unit, write_json, now
from ..e6_prediction_pilot.storage import arrays, receipt, check_ref
from ..e1_m1.common import load_encoder
from ..e3_a_boundary.storage import context as old_context
from ..e3_a_boundary.checks import reference as old_reference
from ..e2_lesion.edits import apply, hh_edges

MEASUREMENT = STUDY / "results/E3_A_M1_boundary_measurement_20261026T032924_6c267d"
CALIBRATION = STUDY / "results/E3_A_M1_boundary_calibration_20261026T032438_c14240"
LESIONS = STUDY / "results/E2_M1_lesion_pilot_prepared_20261023T015614_f020ad"
PRIOR = STUDY / "results/E6_6_M1_full_validation_20261028T091501_9d96d4"
PROTOCOL = STUDY / "protocols/E3C_M1_structure_output_cross_v1_20261029.md"
DESIGN = STUDY / "docs/plans/2026-10-29-structure-output-cross-design.md"
TOKEN = uuid4().hex
SEEDS = tuple(range(261022100, 261022104))
MODES = ("fixed_input", "closed_loop")


def operation(arm="sham", direction=None, duration=1):
    if arm not in ("sham", "voltage", "matched") or duration not in (1, 3, 10):
        raise ValueError("Unregistered operation")
    if (arm == "sham" and direction is not None) or (arm != "sham" and direction not in (0, 1)):
        raise ValueError("Operation direction differs")
    return {"arm": arm, "direction": direction, "duration": duration,
            "increment": .8, "cap": 12.8, "fire_target": .45, "silent_target": 0.}


def operations(calibration):
    return [operation()] + [operation(a, d, n) for a in ("voltage", "matched")
                             for n in ((3,) if calibration else (1, 3, 10)) for d in (0, 1)]


def count(stage, name):
    return len(list((stage / name).glob("*/attempt_*/completion.json")))


def existing(parent):
    paths = list(parent.glob("attempt_*/completion.json"))
    if len(paths) > 1:
        raise AssertionError("Multiple completed records")
    return paths[0].parent if paths else None


def space(root):
    free = shutil.disk_usage(root).free
    if free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB free; no historical data will be removed")
    return free


def progress(root, phase, status, **extra):
    stage = root / phase
    write_json(stage / "progress.json", {"phase": phase, "status": status,
        "branches_complete": count(stage, "branches"), "branches_planned": 80 if phase == "calibration" else 2080,
        "reviews_complete": count(stage, "reviews"), "updated_utc": now(), **extra})


def pin(unit, pins):
    verify_unit(unit)
    pins[str(unit / "completion.json")] = sha(unit / "completion.json")
    for name, value in read(unit / "completion.json")["files"].items():
        pins[str(unit / name)] = value


def make_plan(phase, anchors, variants):
    plan = {"phase": phase, "anchors": anchors, "cases": [], "independent_confirmation": False, "new_training": 0}
    for a in anchors:
        choices = [v for v in variants if v["network_seed"] == a["network_seed"] and
                   (phase != "calibration" or v["key"] in ("s00", "s20r1"))]
        for v in choices:
            for op in operations(phase == "calibration"):
                tag = "z" if op["arm"] == "sham" else op["arm"][0] + str(op["direction"]) + "w" + str(op["duration"])
                for mode in MODES:
                    plan["cases"].append({"id": a["id"] + "__" + v["key"] + "__" + tag + "__" + mode[0],
                        "anchor_id": a["id"], "variant_id": v["id"], "network_seed": a["network_seed"],
                        "mode": mode, "operation": op, "dose": v["dose"], "replicate": v["replicate"]})
    plan["cases"].sort(key=lambda c: (c["operation"]["arm"] != "sham", c["id"]))
    validate_plan(plan)
    return plan


def validate_plan(plan):
    calibration = plan["phase"] == "calibration"
    assert len(plan["anchors"]) == (4 if calibration else 16)
    cases = plan["cases"]
    assert len(cases) == (80 if calibration else 2080)
    assert len({c["id"] for c in cases}) == len(cases)
    for a in plan["anchors"]:
        block = [c for c in cases if c["anchor_id"] == a["id"]]
        assert len(block) == (20 if calibration else 130)
        for c in block:
            assert c["operation"] in operations(calibration)
            assert c["mode"] in MODES and c["network_seed"] == a["network_seed"]
    assert sum(c["operation"]["arm"] == "sham" for c in cases) == (16 if calibration else 160)


def prepare(tests):
    if list((STUDY / "results").glob("E3C_M1_structure_output_cross_*/manifest.json")):
        raise AssertionError("Resume the existing structure-output cross run")
    root = STUDY / "results" / ("E3C_M1_structure_output_cross_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    pins = {}
    mp, cp, lp = (read(b / "plan.json") for b in (MEASUREMENT, CALIBRATION, LESIONS))
    for b in (MEASUREMENT, CALIBRATION, LESIONS):
        for n in ("plan.json", "manifest.json"):
            pins[str(b / n)] = sha(b / n)
    (root / "normalization").mkdir()
    norm = MEASUREMENT / mp["normalization"] / "encoder.json"
    assert sha(norm) == sha(CALIBRATION / cp["normalization"] / "encoder.json")
    pins[str(norm)] = sha(norm)
    shutil.copy2(norm, root / "normalization/encoder.json")
    variants = []
    for seed in SEEDS:
        for key, dose, rep in (("s00", 0., 0), ("s05r1", .05, 1), ("s05r2", .05, 2), ("s20r1", .2, 1), ("s20r2", .2, 2)):
            name = f"n{seed}_sham" if not dose else f"n{seed}_d{int(dose * 100):02d}_r{rep}"
            v0 = next(v for v in lp["variants"] if v["id"] == name)
            unit = complete(LESIONS / "variants" / name)
            pin(unit, pins)
            raw = arrays(unit, "structure.npz")
            a0, w0, types, selected = (raw[k] for k in ("original_adjacency", "original_weights", "neuron_types", "selected_target_source"))
            ad, wd, quality = apply(a0, w0, types, selected)
            assert len(selected) == v0["deletion_count"] and not np.any(wd[:, -2:])
            np.testing.assert_array_equal(wd, raw["edited_weights"])
            v = {"id": f"n{seed}_{key}", "key": key, "network_seed": seed, "dose": dose, "replicate": rep,
                "deletion_count": len(selected), "actual_fraction": len(selected) / len(hh_edges(a0)),
                "source_variant_id": name, "not_selected_by_outcome": True, **quality}
            su = save_unit(root / "structures" / v["id"], {"variant.json": v},
                {"w0": w0, "wd": wd, "a0": a0, "ad": ad, "types": types,
                 "modules": raw["module_labels"], "selected": selected})
            variants.append({**v, "reference": receipt(su, root)})
    plans = {}
    for phase, source, old in (("calibration", CALIBRATION, cp), ("measurement", MEASUREMENT, mp)):
        chosen = old["anchors"] if phase == "calibration" else [a for a in old["anchors"] if a["extreme"] ==
            ("high" if (a["band"], a["motion"]) in (("early", "returning"), ("late", "outward")) else "low")]
        chosen = sorted(chosen, key=lambda a: (a["network_seed"], a.get("band", ""), a.get("motion", "")))
        anchors = []
        for i, original in enumerate(chosen):
            aid = ("c" if phase == "calibration" else "a") + f"{i:02d}"
            a = {**original, "id": aid, "source_anchor_id": original["id"], "source_root": str(source), "phase": phase}
            weights, enc, initial, snapshot, record, index = old_context(str(source), original["id"])
            zero = next(v for v in variants if v["network_seed"] == a["network_seed"] and not v["dose"])
            np.testing.assert_array_equal(weights, arrays(check_ref(root, zero["reference"]))["w0"])
            old_snapshot = next((source / "snapshots" / original["id"]).glob("attempt_*/completion.json")).parent
            pin(old_snapshot, pins)
            source_record = source / old["record_links"][original["record_unit"]]
            pin(source_record, pins)
            assert len(record["actions"]) - index >= 20
            save_unit(root / "anchors" / aid, {"anchor.json": a, "environment.json": snapshot},
                {"initial_v": initial["v"], "fixed_inputs": record["observations"][index:index + 20]})
            save_unit(root / "references" / aid, {"source.json": {"source_record": str(source_record), "index": index}},
                old_reference(record, index, "closed_loop"))
            anchors.append(a)
        plans[phase] = make_plan(phase, anchors, variants)
        (root / phase).mkdir()
        write_json(root / phase / "plan.json", plans[phase])
    write_json(root / "structures.json", variants)
    write_json(root / "config.json", {"formal_branches": 2080, "calibration_branches": 80, "total": 2160,
        "new_training": 0, "pilot_seen_networks": list(SEEDS), "calibration_required": True, "created_utc": now()})
    sources = {PROJECT / rel for rel in read(PRIOR / "manifest.json")["source_sha256"]}
    sources.update(PROJECT / rel for rel in read(MEASUREMENT / "manifest.json")["source_sha256"])
    sources.update(Path(__file__).parent.glob("*.py"))
    sources.update((PROTOCOL, DESIGN))
    hashes = {}
    for file in sorted(sources):
        rel = file.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel] = sha(file)
    registered = ("config.json", "structures.json", "calibration/plan.json", "measurement/plan.json", "normalization/encoder.json")
    write_json(root / "manifest.json", {"registered_files": {rel: sha(root / rel) for rel in registered},
        "source_sha256": hashes, "historical_files": pins, "python": sys.version, "numpy": np.__version__,
        "gymnasium": gym.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": read(root / "config.json")})
    for phase in plans:
        progress(root, phase, "prepared_not_started")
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
        for path, expected in m["historical_files"].items():
            assert sha(path) == expected, path


def permit(root, phase):
    if phase == "measurement":
        u = complete(root / "calibration/delivery")
        if u is None or not read(u / "verification.json")["calibration_passed"]:
            raise AssertionError("Measurement blocked until saved-record calibration passes")
    elif phase != "calibration":
        raise ValueError("Unknown phase")


@lru_cache(maxsize=2)
def context(root_text, anchor_id, variant_id):
    root = Path(root_text)
    v = next(v for v in read(root / "structures.json") if v["id"] == variant_id)
    w = arrays(check_ref(root, v["reference"]))["wd"]
    u = complete(root / "anchors" / anchor_id)
    a = arrays(u)
    return w, load_encoder(root / "normalization"), a["initial_v"], read(u / "environment.json"), a["fixed_inputs"]


def native_reference(root, aid, mode):
    data = arrays(complete(root / "references" / aid))
    if mode == "fixed_input":
        neural = ("observations", "start_v", "counts", "actions", "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after", "window_final_v")
        return {k: v[:20] for k, v in data.items() if k in neural}
    return data
