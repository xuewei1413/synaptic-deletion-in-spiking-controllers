"""Resumable prediction development only. There is no truth-generation stage."""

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
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from snn_mechanism_study.experiments.e6_sparse_increment.run import exact_record
from .model import MODELS
from .records import rollout
from .storage import (STUDY, Archive, arrays, read, sha, receipt, check_ref, save_unit, complete,
                      verify_unit, write_json, prepare, verify_run, now)


def tests():
    suite = unittest.TestSuite()
    for module in ("snn_mechanism_study.experiments.e6_sparse_increment.test_model",
                   "snn_mechanism_study.experiments.e6_risk_retention.test_model"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(module))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": result.testsRun, "output": stream.getvalue()}


def checkpoint(root):
    markers = sorted((root / "predictions").glob("*/attempt_*/completion.json"))
    if len(markers) != 6:
        raise AssertionError("Predefined resume check requires exactly six complete predictions")
    save_unit(root / "resume_checkpoint", {"check.json": {"complete_units": 6,
        "files": {p.relative_to(root).as_posix(): sha(p) for p in markers}}})


def verify_checkpoint(root):
    folder = complete(root / "resume_checkpoint")
    if folder:
        for rel, value in read(folder / "check.json")["files"].items():
            if sha(root / rel) != value:
                raise AssertionError("Resume changed a completed prediction")


def gate(root, plan):
    folder = complete(root / "prediction_gate")
    if folder is None:
        raise AssertionError("All predictions must be sealed before scoring")
    value = read(folder / "gate.json")
    expected = {c["id"] + "__" + m for c in plan["cases"] for m in MODELS}
    if len(value["entries"]) != 240 or {r["id"] for r in value["entries"]} != expected:
        raise AssertionError("Prediction inventory differs")
    for ref in value["entries"]:
        check_ref(root, ref)
    return folder


def predict(root, plan, limit):
    verify_checkpoint(root)
    if complete(root / "prediction_gate"):
        gate(root, plan)
        return
    source, entries, zero_entries, produced = Archive(), [], [], 0
    for case in plan["cases"]:
        if case["deletion_count"] and complete(root / "zero_gate") is None:
            if len(zero_entries) != 48:
                raise AssertionError("All 48 zero predictions must pass first")
            save_unit(root / "zero_gate", {"gate.json": {"passed": True, "entries": zero_entries,
                "count": 48, "comparison": "bitwise native saved records"}})
        loaded = None
        for name in MODELS:
            identifier = case["id"] + "__" + name
            folder = complete(root / "predictions" / identifier)
            if folder is None:
                if shutil.disk_usage(root).free < 5 * 1024 ** 3:
                    raise RuntimeError("Less than 5 GiB free")
                if loaded is None:
                    loaded = source.inputs(case)
                raw, initial, env, replay = loaded
                data, runtime = rollout(raw["w0"], raw["wd"], initial, source.source.encoder,
                                        env, case["mode"], name, replay)
                if runtime["formula_max_residual"] > 1e-12:
                    raise AssertionError("Native difference formula exceeded tolerance")
                is_zero = not case["deletion_count"]
                if is_zero:
                    exact_record(data, source.truth(case), case["mode"])
                folder = save_unit(root / "predictions" / identifier, {"prediction.json": {
                    "case": case, "model": name, "runtime": runtime, "created_utc": now(),
                    "seen_development": True, "perturbed_future_truth_read_by_predictor": False,
                    "zero_exact": is_zero, "plan_sha256": sha(root / "plan.json")}}, data)
                produced += 1
            ref = {"id": identifier, **receipt(folder, root)}
            entries.append(ref)
            if not case["deletion_count"]:
                if not read(folder / "prediction.json")["zero_exact"]:
                    raise AssertionError("Saved sham was not verified")
                zero_entries.append(ref)
            write_json(root / "progress.json", {"status": "predicting", "predictions_complete": len(entries),
                "predictions_planned": 240, "zero_predictions_complete": len(zero_entries),
                "new_truth_complete": 0, "updated_utc": now()})
            if len(entries) % 12 == 0:
                print(f"sealed development predictions {len(entries)}/240", flush=True)
            if limit is not None and produced >= limit and len(entries) < 240:
                return
    verify_checkpoint(root)
    save_unit(root / "prediction_gate", {"gate.json": {"entries": entries, "count": 240,
        "new_truth_complete": 0, "not_blind_validation": True}, "sources.json": source.reverify()})
    write_json(root / "progress.json", {"status": "predictions_sealed", "predictions_complete": 240,
        "new_truth_complete": 0, "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "predict", "checkpoint", "score", "verify"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "prepare":
        print(prepare(tests()), flush=True)
        return
    if args.root is None or (args.limit is not None and (args.limit < 1 or args.stage != "predict")):
        parser.error("--root required; positive --limit only for predict")
    root = args.root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Root outside study results")
    with run_lock(root):
        started, identifier = now(), uuid4().hex
        try:
            plan = verify_run(root)
            if args.stage == "predict":
                predict(root, plan, args.limit)
            elif args.stage == "checkpoint":
                checkpoint(root)
            elif args.stage == "score":
                from .analysis import score
                score(root, plan)
            else:
                verify_checkpoint(root)
                for p in root.glob("**/completion.json"):
                    if "execution_sources" not in p.parts:
                        verify_unit(p.parent)
                print("All completed units and frozen sources verified", flush=True)
            save_unit(root / "executions" / identifier, {"execution.json": {
                "argv": sys.argv, "started_utc": started, "finished_utc": now(),
                "completed_normally": True, "stage": args.stage}})
        except Exception as exc:
            write_json(root / ("failure_" + uuid4().hex + ".json"), {"stage": args.stage, "error": repr(exc)})
            raise


if __name__ == "__main__":
    main()
