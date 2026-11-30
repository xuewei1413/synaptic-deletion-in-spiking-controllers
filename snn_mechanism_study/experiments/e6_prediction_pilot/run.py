"""Staged, resumable development -> prediction seal -> truth -> scoring."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import io
from pathlib import Path
import shutil
import time
import unittest
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from snn_mechanism_study.experiments.e3c_formula_audit_v2.core import pair_audit, input_drive
from .storage import (KS, PROJECT, STUDY, Sources, arrays, read, sha, write_json, save_unit, complete,
    receipt, check_ref, prepare, verify_run, test_inputs, static_features, now)
from .model import operators
from .develop import develop, selected_model
from .records import rollout, native_truth, check_truth


def startup(root):
    previous = complete(root / "startup_checks")
    if previous is not None:
        if not read(previous / "tests.json")["passed"]:
            raise AssertionError("Startup tests have not passed")
        return
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments.e6_prediction_pilot.test_pilot")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    save_unit(root / "startup_checks", {"tests.json": {"passed": result.wasSuccessful(),
        "tests": result.testsRun, "output": stream.getvalue()}})
    if not result.wasSuccessful():
        raise AssertionError("Startup tests failed")


def static_prediction(root, model_item, v, previous, env, structure):
    folder = check_ref(root, model_item["baseline"])
    z = arrays(folder)
    state, full = static_features(v, previous, env, structure["w0"], structure["wd"], structure["modules"], structure["types"])
    horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
    t0 = float(np.clip(state @ z["original__affine"] + z["original__bias"], 1 / horizon, 1).item())
    td = float(np.clip(full @ z["deleted__affine"] + z["deleted__bias"], 1 / horizon, 1).item())
    return {"T0_fraction": t0, "TD_fraction": td, "loss_fraction": t0 - td,
            "T0_windows": t0 * horizon, "TD_windows": td * horizon}


def predictions(root, plan, limit=None):
    if complete(root / "prediction_gate") is not None:
        prediction_gate(root)
        return
    source = Sources()
    produced, entries = 0, []
    for case in plan["cases"]:
        anchor, structure, initial, previous, env, replay = test_inputs(root, plan, case)
        for k in KS:
            name = case["id"] + f"_k{k}"
            parent = root / "predictions" / name
            done = complete(parent)
            if done is None:
                model, item = selected_model(root, case["network_seed"], k)
                init_start = time.perf_counter()
                op = operators(structure["w0"], structure["wd"], structure["modules"], structure["types"], k)
                init_seconds = time.perf_counter() - init_start
                pred, runtime = rollout(op, model, initial, source.encoder, env, case["mode"], replay)
                runtime["operator_preprocessing_seconds"] = init_seconds
                runtime["fitted_parameter_scalars"] = int(model["affine"].size + model["bias"].size)
                baseline = static_prediction(root, item, initial, previous, env, structure)
                done = save_unit(parent, {"prediction.json": {"case": case, "hidden": k, "model": item,
                    "runtime": runtime, "static_baseline": baseline, "test_truth_opened": False}}, pred)
                produced += 1
            entries.append({"id": name, **receipt(done, root)})
            write_json(root / "progress.json", {"status": "predicting", "prediction_completed": len(entries),
                "prediction_planned": 240, "truth_completed": 0, "truth_planned": 80, "updated_utc": now()})
            if len(entries) % 24 == 0:
                print(f"sealed predictions {len(entries)}/240", flush=True)
            if limit is not None and produced >= limit and len(entries) < 240:
                return
    if len(entries) != 240:
        raise AssertionError("Incomplete prediction block")
    if complete(root / "prediction_gate") is None:
        save_unit(root / "prediction_gate", {"gate.json": {"passed": True, "predictions": entries,
            "prediction_count": 240, "truth_count_at_sealing": len(list((root / "truth").glob("*/attempt_*/completion.json"))),
            "model_gate": receipt(complete(root / "model_gate"), root), "plan_sha256": sha(root / "plan.json"),
            "manifest_sha256": sha(root / "manifest.json"), "all_predictions_sealed_before_new_truth": True},
            "source_verification.json": source.reverify()})
    write_json(root / "progress.json", {"status": "predictions_frozen", "prediction_completed": 240,
        "truth_completed": 0, "truth_planned": 80, "updated_utc": now()})


def prediction_gate(root):
    unit = complete(root / "prediction_gate")
    if unit is None:
        raise AssertionError("Truth blocked: prediction gate not sealed")
    gate = read(unit / "gate.json")
    if not gate["passed"] or gate["truth_count_at_sealing"] != 0 or gate["plan_sha256"] != sha(root / "plan.json") or gate["manifest_sha256"] != sha(root / "manifest.json"):
        raise AssertionError("Invalid prediction-first gate")
    check_ref(root, gate["model_gate"])
    if len(gate["predictions"]) != 240:
        raise AssertionError("Incomplete sealed prediction inventory")
    for item in gate["predictions"]:
        check_ref(root, item)
    return unit


def check_zero_against_old(plan, source, case, data):
    anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
    folder = PROJECT / anchor["record_unit"]
    n, start = len(data["actions"]), anchor["completed_environment_steps"]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        for new, old in (("observations", "observations"), ("start_v", "start_v"), ("counts", "counts"),
            ("actions", "actions"), ("dense_v_pre", "v_pre"), ("dense_v_post", "v_post"),
            ("dense_synaptic", "synaptic"), ("dense_spikes", "spikes")):
            np.testing.assert_array_equal(data[new], z[old][start:start + n])
        if case["mode"] == "closed_loop":
            for key in ("environment_states", "environment_state_after", "next_observations", "rewards", "terminated", "truncated"):
                np.testing.assert_array_equal(data[key], z[key][start:start + n])
            if n != len(z["actions"]) - start:
                raise AssertionError("Zero deletion ended at different time")
    return {"passed": True, "compared_old_record": anchor["record_unit"], "core_and_environment_exact": True}


def truths(root, plan, limit=None):
    gate = prediction_gate(root)
    old = complete(root / "truth_gate")
    if old is not None:
        for ref in read(old / "gate.json")["truth"]:
            check_ref(root, ref)
        return
    source = Sources()
    produced, completed = 0, []
    cases = sorted(plan["cases"], key=lambda c: (c["deletion_count"] != 0, c["id"]))
    zero_count = 0
    for case in cases:
        if case["deletion_count"] and complete(root / "zero_gate") is None:
            if zero_count != 16:
                raise AssertionError("All 16 registered zeros must pass first")
            save_unit(root / "zero_gate", {"gate.json": {"passed": True, "zero_records": completed.copy(),
                "zero_count": 16, "prediction_gate": receipt(gate, root)}})
        parent = root / "truth" / case["id"]
        done = complete(parent)
        if done is None:
            if shutil.disk_usage(root).free < 5 * 1024 ** 3:
                raise RuntimeError("Less than 5 GiB free; stopped at complete branch")
            _, structure, initial, _, env, replay = test_inputs(root, plan, case)
            data, runtime = native_truth(structure["wd"], initial, source.encoder, env, case["mode"], replay)
            quality = check_truth(data, structure["wd"], initial, source.encoder, case["mode"])
            if case["deletion_count"] == 0:
                quality["old_zero_comparison"] = check_zero_against_old(plan, source, case, data)
            done = save_unit(parent, {"truth.json": {"case": case, "runtime": runtime,
                "prediction_gate": receipt(gate, root)}, "quality.json": quality}, data)
            produced += 1
        if case["deletion_count"] == 0:
            zero_count += 1
        completed.append({"id": case["id"], **receipt(done, root)})
        write_json(root / "progress.json", {"status": "generating_truth", "prediction_completed": 240,
            "truth_completed": len(completed), "truth_planned": 80, "updated_utc": now()})
        print(f"truth {len(completed)}/80 ({'zero' if not case['deletion_count'] else 'deletion'})", flush=True)
        if limit is not None and produced >= limit and len(completed) < 80:
            return
    if complete(root / "truth_gate") is None:
        save_unit(root / "truth_gate", {"gate.json": {"passed": True, "truth": completed,
            "records": 80, "prediction_gate": receipt(gate, root)}, "source_verification.json": source.reverify()})
    write_json(root / "progress.json", {"status": "truth_completed", "prediction_completed": 240,
        "truth_completed": 80, "updated_utc": now()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "develop", "predict", "truth", "score", "verify", "all"))
    p.add_argument("--root", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.limit is not None and (args.limit < 1 or args.stage == "all"):
        p.error("--limit must be positive and used with one stage")
    if args.stage == "prepare":
        root = prepare()
        startup(root)
        print(root, flush=True)
        return
    if args.root is None:
        p.error("--root required")
    root = args.root.resolve()
    with run_lock(root):
        try:
            plan = verify_run(root)
            startup(root)
            if args.stage in ("develop", "all"):
                develop(root, plan, args.limit)
            if args.stage in ("predict", "all"):
                predictions(root, plan, args.limit)
            if args.stage in ("truth", "all"):
                truths(root, plan, args.limit)
            if args.stage in ("score", "all"):
                from .score import score
                score(root, plan)
            if args.stage == "verify":
                for marker in root.glob("**/completion.json"):
                    if "execution_sources" not in marker.relative_to(root).parts:
                        from .storage import verify_unit
                        verify_unit(marker.parent)
                print("Frozen code, inputs, and completed units verified", flush=True)
        except Exception as exc:
            write_json(root / ("failure_" + uuid4().hex + ".json"), {"stage": args.stage, "error": repr(exc), "time_utc": now()})
            raise


if __name__ == "__main__":
    main()
