"""Conditional authorized handoff -> baseline gate -> all native cases -> scoring."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from .storage import (PROJECT, TOKEN, read, sha, write_json, complete, save_unit, arrays, receipt,
    check_ref, now, count, space, handoff, arm, verify_setup, ready, prepare, verify, context, progress, after_seal)
from .native import rollout, review
from ..e0_m1.full_io import run_lock


def entries(root, cases):
    result = []
    for case in cases:
        unit = complete(root / "reviews" / case["id"])
        assert unit
        data = read(unit / "review.json")
        assert data["passed"] and data["quality"]["passed"]
        check_ref(root, data["record"])
        result.append({"id": case["id"], **receipt(unit, root), "record": data["record"]})
    return result


def gate(root, name, records):
    if not complete(root / name):
        save_unit(root / name, {"gate.json": {"passed": True, "entries": records,
            "source_plan_sha256": sha(root / "plan.json"), "created_utc": now()}})


def validate_gate(root, name, expected):
    unit = complete(root / name)
    assert unit
    data = read(unit / "gate.json")
    assert data["passed"] and len(data["entries"]) == expected and data["source_plan_sha256"] == sha(root / "plan.json")
    for e in data["entries"]:
        check_ref(root, e)
        check_ref(root, e["record"])
    return unit


def work(root, plan, limit):
    if complete(root / "truth_gate"):
        return
    cp_unit = complete(root / "resume_checkpoint")
    if cp_unit:
        cp = read(cp_unit / "checkpoint.json")
        assert cp["worker_token"] != TOKEN, "Continue in a fresh worker process"
        assert all(sha(root / path) == digest for path, digest in cp["files"].items())
    made = 0
    for case in plan["cases"]:
        if complete(root / "reviews" / case["id"]):
            continue
        nonzero = case["operation"]["target"] is not None
        if nonzero:
            if not complete(root / "baseline_gate"):
                base = [c for c in plan["cases"] if c["operation"]["target"] is None]
                gate(root, "baseline_gate", entries(root, base))
            validate_gate(root, "baseline_gate", 16)
        space(root)
        _, raw, enc, snap = context(root, plan, case)
        unit = complete(root / "truth" / case["id"])
        if unit is None:
            started = now()
            after_seal(plan, started)
            data = rollout(raw["w0"], raw["wd"], raw["initial_v"], enc, snap, case["operation"])
            unit = save_unit(root / "truth" / case["id"], {"record.json": {"case": case,
                "native_full_state": True, "teacher_forced": False, "prediction_state_loaded": False,
                "worker_token": TOKEN, "pid": os.getpid(), "started_utc": started, "created_utc": now()}}, data)
        data = arrays(unit)
        quality = review(data, raw["wd"], raw["initial_v"], enc, snap, case["operation"])
        after_seal(plan, read(unit / "record.json")["started_utc"])
        save_unit(root / "reviews" / case["id"], {"review.json": {"passed": True, "quality": quality,
            "record": receipt(unit, root), "created_utc": now()}})
        made += 1
        if count(root, "truth") == 4 and not complete(root / "resume_checkpoint"):
            files = sorted((root / "truth").glob("*/attempt_*/completion.json"))
            save_unit(root / "resume_checkpoint", {"checkpoint.json": {"worker_token": TOKEN,
                "files": {p.relative_to(root).as_posix(): sha(p) for p in files}, "created_utc": now()}})
        progress(root, "running_native_truth", last_completed=case["id"])
        print("native reviews", count(root, "reviews"), "/", len(plan["cases"]), case["id"], flush=True)
        if made >= limit:
            return
    assert count(root, "truth") == count(root, "reviews") == len(plan["cases"])
    gate(root, "truth_gate", entries(root, plan["cases"]))
    progress(root, "native_complete_scoring_pending")


def drive(prediction):
    directory = handoff(prediction)
    (directory / "driver_lock").mkdir(exist_ok=True)
    with run_lock(directory / "driver_lock"):
        verify_setup(prediction)
        while not ready(prediction):
            if (directory / "STOP").exists():
                write_json(directory / "status.json", {"status": "stopped_before_native", "updated_utc": now()})
                return
            if list(prediction.glob("failure_*.json")):
                raise RuntimeError("Prediction pipeline has a failure; native validation will not start")
            write_json(directory / "status.json", {"status": "waiting_for_all_predictions_sealed",
                "pid": os.getpid(), "new_truth": 0, "updated_utc": now()})
            time.sleep(30)
        root = prepare(prediction)
        write_json(directory / "status.json", {"status": "native_validation_running", "truth_root": str(root),
            "pid": os.getpid(), "updated_utc": now()})
        (root / "driver_lock").mkdir(exist_ok=True)
        with run_lock(root / "driver_lock"):
            while not complete(root / "delivery"):
                if (root / "STOP").exists() or (directory / "STOP").exists():
                    progress(root, "stopped_at_batch_boundary")
                    return
                space(root)
                phase = "work" if not complete(root / "truth_gate") else "score"
                write_json(root / "driver.json", {"status": "running", "phase": phase, "pid": os.getpid(), "updated_utc": now()})
                result = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.e5c_truth.run",
                    phase, "--root", str(root), "--limit", "4"], cwd=PROJECT, check=False)
                if result.returncode:
                    raise RuntimeError("Native worker failed; preserving records without retuning or replacement")
            verify(root, historical=True)
            write_json(root / "driver.json", {"status": "completed", "pid": os.getpid(), "updated_utc": now()})
        write_json(directory / "status.json", {"status": "completed", "truth_root": str(root),
            "pid": os.getpid(), "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "arm", "drive", "work", "score", "status"))
    parser.add_argument("--prediction-root", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if args.command in ("check", "arm"):
        from .test_native import startup_checks
        tests = startup_checks()
        if args.command == "arm":
            assert args.prediction_root
            p = args.prediction_root.resolve()
            directory = handoff(p)
            with run_lock(directory):
                unit = arm(p, tests)
            print({"setup": receipt(unit, directory), "tests": tests}, flush=True)
        else:
            print(tests, flush=True)
        return
    if args.limit < 1:
        parser.error("Positive batch size required")
    root = args.root.resolve() if args.root else None
    prediction = args.prediction_root.resolve() if args.prediction_root else None
    try:
        if args.command == "drive":
            assert prediction
            drive(prediction)
        elif args.command == "status":
            print(read((root / "progress.json") if root else handoff(prediction) / "status.json"))
        else:
            assert root
            with run_lock(root):
                plan = verify(root)
                if args.command == "work":
                    work(root, plan, args.limit)
                else:
                    from .score import finalize
                    finalize(root, plan)
    except BaseException:
        target = root if root else handoff(prediction)
        write_json(target / ("failure_" + TOKEN + ".json"), {"command": args.command,
            "created_utc": now(), "traceback": traceback.format_exc()})
        if root:
            progress(root, "failed_preserving_records")
        else:
            write_json(target / "status.json", {"status": "failed_no_automatic_retry", "updated_utc": now()})
        raise


if __name__ == "__main__":
    main()
