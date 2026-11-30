"""Prediction-first, branch-resumable validation of frozen K8 and K16."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import io
from pathlib import Path
import shutil
import sys
import unittest
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from snn_mechanism_study.experiments.e6_sparse_increment.records import rollout
from snn_mechanism_study.experiments.e6_prediction_pilot.records import native_truth, check_truth
from .storage import (STUDY, MODELS, Inputs, arrays, read, sha, receipt, check_ref, save_unit,
    complete, verify_unit, write_json, prepare, verify_run, inputs, static_prediction, now)


def tests():
    suite = unittest.TestSuite()
    for name in ("snn_mechanism_study.experiments.e6_sparse_increment.test_model",
                 "snn_mechanism_study.experiments.e6_sparse_holdout.test_holdout"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful():
        print(stream.getvalue(), flush=True)
        raise AssertionError("Startup checks failed")
    return {"passed": True, "tests": result.testsRun, "output": stream.getvalue()}


def expected_prediction_ids(plan):
    return {c["id"] + "__" + m for c in plan["cases"] for m, _ in MODELS}


def validate_gate(value, expected_ids, plan_sha, manifest_sha):
    if value.get("truth_count_at_seal") != 0 or value.get("plan_sha256") != plan_sha or value.get("manifest_sha256") != manifest_sha:
        raise AssertionError("Invalid prediction-first receipt")
    ids = [v["id"] for v in value.get("predictions", [])]
    if len(ids) != len(expected_ids) or set(ids) != expected_ids:
        raise AssertionError("Incomplete or duplicate prediction inventory")


def prediction_gate(root, plan):
    folder = complete(root / "prediction_gate")
    if folder is None:
        raise AssertionError("New truth blocked: all predictions must be sealed first")
    value = read(folder / "gate.json")
    validate_gate(value, expected_prediction_ids(plan), sha(root / "plan.json"), sha(root / "manifest.json"))
    for ref in value["predictions"]:
        check_ref(root, ref)
    repeat = check_ref(root, value["repeat_check"])
    if not read(repeat / "check.json")["passed"]:
        raise AssertionError("Repeatability check failed")
    return folder


def repeat_check(root, plan, source):
    previous = complete(root / "repeat_check")
    if previous:
        return previous
    if list((root / "truth").glob("*/attempt_*/completion.json")):
        raise AssertionError("Repeat check must precede new truth")
    rows = []
    for case in plan["cases"]:
        if case["id"] not in plan["repeat_cases"]:
            continue
        raw, initial, _, env, replay = inputs(root, plan, case)
        for name, k in MODELS:
            reference = complete(root / "predictions" / (case["id"] + "__" + name))
            saved = arrays(reference)
            repeated, _ = rollout(raw["w0"], raw["wd"], initial, source.source.encoder, env, case["mode"], k, True, replay)
            if set(saved) != set(repeated):
                raise AssertionError("Repeat array schema differs")
            for key in saved:
                np.testing.assert_array_equal(saved[key], repeated[key], err_msg="Repeat differs: " + key)
            rows.append({"case": case["id"], "model": name, "all_arrays_identical": True,
                "prediction": receipt(reference, root)})
    if len(rows) != 4:
        raise AssertionError("Exactly four repeat predictions required")
    return save_unit(root / "repeat_check", {"check.json": {"passed": True, "rows": rows,
        "new_truth_count": 0, "timing_not_compared": True}})


def predict(root, plan, limit=None):
    if complete(root / "prediction_gate"):
        prediction_gate(root, plan)
        return
    source, entries, produced = Inputs(), [], 0
    for case in plan["cases"]:
        loaded = None
        for name, k in MODELS:
            identifier = case["id"] + "__" + name
            folder = complete(root / "predictions" / identifier)
            if folder is None:
                if shutil.disk_usage(root).free < 5 * 1024 ** 3:
                    raise RuntimeError("Less than 5 GiB free")
                if loaded is None:
                    loaded = inputs(root, plan, case)
                raw, initial, previous, env, replay = loaded
                data, runtime = rollout(raw["w0"], raw["wd"], initial, source.source.encoder, env, case["mode"], k, True, replay)
                if runtime["formula_max_residual"] > 1e-12:
                    raise AssertionError("Difference residual exceeded engineering tolerance")
                folder = save_unit(root / "predictions" / identifier, {"prediction.json": {"case": case,
                    "model": name, "runtime": runtime, "truth_opened": False,
                    "static_baseline": static_prediction(root, plan, case, raw, initial, previous, env),
                    "plan_sha256": sha(root / "plan.json"), "created_utc": now()}}, data)
                produced += 1
            entries.append({"id": identifier, **receipt(folder, root)})
            write_json(root / "progress.json", {"status": "predicting", "predictions_complete": len(entries),
                "predictions_planned": 160, "truth_complete": 0, "updated_utc": now()})
            if len(entries) % 16 == 0:
                print(f"sealed predictions {len(entries)}/160", flush=True)
            if limit is not None and produced >= limit and len(entries) < 160:
                return
    repeated = repeat_check(root, plan, source)
    truth_count = len(list((root / "truth").glob("*/attempt_*/completion.json")))
    if truth_count != 0:
        raise AssertionError("New truth existed before all predictions were sealed")
    save_unit(root / "prediction_gate", {"gate.json": {"predictions": entries, "truth_count_at_seal": truth_count,
        "repeat_check": receipt(repeated, root), "plan_sha256": sha(root / "plan.json"),
        "manifest_sha256": sha(root / "manifest.json"), "created_utc": now()}, "sources.json": source.reverify()})
    write_json(root / "progress.json", {"status": "predictions_frozen", "predictions_complete": 160,
        "truth_complete": 0, "repeat_predictions_identical": 4, "updated_utc": now()})


def truth(root, plan, limit=None):
    gate = prediction_gate(root, plan)
    previous = complete(root / "truth_gate")
    if previous:
        for ref in read(previous / "gate.json")["truth"]:
            check_ref(root, ref)
        return
    source, entries, produced, zeros = Inputs(), [], 0, 0
    cases = sorted(plan["cases"], key=lambda c: (bool(c["deletion_count"]), c["id"]))
    for case in cases:
        if case["deletion_count"] and complete(root / "zero_gate") is None:
            if zeros != 16:
                raise AssertionError("All 16 zero truths must pass first")
            save_unit(root / "zero_gate", {"gate.json": {"passed": True, "zeros": entries.copy(),
                "count": 16, "prediction_gate": receipt(gate, root)}})
        folder = complete(root / "truth" / case["id"])
        if folder is None:
            if shutil.disk_usage(root).free < 5 * 1024 ** 3:
                raise RuntimeError("Less than 5 GiB free")
            raw, initial, _, env, replay = inputs(root, plan, case)
            data, runtime = native_truth(raw["wd"], initial, source.source.encoder, env, case["mode"], replay)
            quality = check_truth(data, raw["wd"], initial, source.source.encoder, case["mode"])
            if not case["deletion_count"]:
                old = source.old_zero(case)
                if set(data) != set(old):
                    raise AssertionError("Zero reference schema differs")
                for key in data:
                    np.testing.assert_array_equal(data[key], old[key], err_msg="Old zero differs: " + key)
                quality["old_zero_all_arrays_identical"] = True
            folder = save_unit(root / "truth" / case["id"], {"truth.json": {"case": case, "runtime": runtime,
                "prediction_gate": receipt(gate, root), "created_utc": now()}, "quality.json": quality}, data)
            produced += 1
        if not case["deletion_count"]:
            zeros += 1
        entries.append({"id": case["id"], **receipt(folder, root)})
        write_json(root / "progress.json", {"status": "generating_truth", "predictions_complete": 160,
            "truth_complete": len(entries), "truth_planned": 80, "zero_truth_complete": zeros, "updated_utc": now()})
        print(f"truth {len(entries)}/80", flush=True)
        if limit is not None and produced >= limit and len(entries) < 80:
            return
    save_unit(root / "truth_gate", {"gate.json": {"truth": entries, "count": 80, "prediction_gate": receipt(gate, root)},
        "sources.json": source.reverify()})
    write_json(root / "progress.json", {"status": "truth_completed", "predictions_complete": 160,
        "truth_complete": 80, "updated_utc": now()})


def checkpoint(root, kind):
    parent, expected = ("predictions", 8) if kind == "predictions" else ("truth", 4)
    markers = sorted((root / parent).glob("*/attempt_*/completion.json"))
    if len(markers) != expected:
        raise AssertionError("Checkpoint requires the predefined complete-unit count")
    save_unit(root / "resume_checkpoints" / parent, {"check.json": {"kind": parent, "count": expected,
        "completion_sha256": {p.relative_to(root).as_posix(): sha(p) for p in markers}, "created_utc": now()}})
    print(f"Saved {parent} checkpoint ({expected} complete units)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "predict", "truth", "score", "verify", "checkpoint"))
    p.add_argument("--root", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--kind", choices=("predictions", "truth"))
    args = p.parse_args()
    if args.stage == "prepare":
        print(prepare(tests()), flush=True)
        return
    if args.root is None or (args.limit is not None and (args.limit < 1 or args.stage not in ("predict", "truth"))):
        p.error("--root required; positive --limit only for predict/truth")
    root = args.root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Run outside study results")
    with run_lock(root):
        started, sid = now(), uuid4().hex
        try:
            plan = verify_run(root)
            if args.stage == "predict":
                predict(root, plan, args.limit)
            elif args.stage == "truth":
                truth(root, plan, args.limit)
            elif args.stage == "checkpoint":
                if args.kind is None:
                    p.error("--kind required for checkpoint")
                checkpoint(root, args.kind)
            elif args.stage == "score":
                from .analysis import score
                score(root, plan)
            else:
                for marker in root.glob("**/completion.json"):
                    if "execution_sources" not in marker.parts:
                        verify_unit(marker.parent)
                print("Frozen execution and complete units verified", flush=True)
            save_unit(root / "executions" / sid, {"execution.json": {"argv": sys.argv, "started_utc": started,
                "finished_utc": now(), "stage": args.stage, "completed_normally": True,
                "predictions_complete": len(list((root / "predictions").glob("*/attempt_*/completion.json"))),
                "truth_complete": len(list((root / "truth").glob("*/attempt_*/completion.json")))}})
        except Exception as exc:
            write_json(root / ("failure_" + uuid4().hex + ".json"), {"stage": args.stage, "error": repr(exc), "created_utc": now()})
            raise


if __name__ == "__main__":
    main()
