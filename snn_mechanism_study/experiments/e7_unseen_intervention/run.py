"""Prediction-first bounded workers and a restartable single-worker driver."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
from .storage import (PROJECT, STUDY, CROSS, TOKEN, MODELS, read, sha, write_json, complete, save_unit,
    verify_unit, arrays, receipt, check_ref, now, count, space, prepare, verify, context,
    progress, permit_truth, validate_gate)
from .model import rollout, native
from .checks import check_prediction, check_native, exact_neural
from ..e0_m1.full_io import run_lock


def gate(root, name, entries, **extra):
    if complete(root / name):
        return
    save_unit(root / name, {"gate.json": {"passed": True, "entries": entries, "count": len(entries),
        "plan_sha256": sha(root / "plan.json"), "created_utc": now(), **extra}})


def checkpoint(root, kind, expected):
    parent = root / "checkpoints" / kind
    if complete(parent) or count(root, kind) != expected:
        return
    markers = sorted((root / kind).glob("*/attempt_*/completion.json"))
    save_unit(parent, {"checkpoint.json": {"worker_tokens": [TOKEN], "created_utc": now(),
        "files": {str(p.relative_to(root)): sha(p) for p in markers}}})


def verify_checkpoint(root, kind):
    u = complete(root / "checkpoints" / kind)
    if not u:
        return
    cp = read(u / "checkpoint.json")
    assert TOKEN not in cp["worker_tokens"], "Resume must use a different process"
    for rel, digest in cp["files"].items():
        assert sha(root / rel) == digest, "Checkpoint record changed"


def predictions(root, plan, limit):
    if complete(root / "prediction_gate"):
        return
    assert count(root, "truth") == 0, "Cannot add forecasts after new truth"
    verify_checkpoint(root, "predictions")
    made = 0
    for c in plan["cases"]:
        for model in MODELS:
            cid = c["id"] + "__" + model
            target = root / "predictions" / cid
            review_parent = root / "prediction_reviews" / cid
            if complete(review_parent):
                continue
            space(root)
            raw, enc, env = context(str(root), c["anchor_id"], c["variant_id"], c["mode"])
            u = complete(target)
            if u is None:
                data, runtime = rollout(raw["w0"], raw["wd"], raw["initial_v"], enc, env, model,
                                        c["mode"], c["operation"], raw["replay"])
                assert not runtime["oracle_neural_state"]
                u = save_unit(target, {"prediction.json": {"case": c, "model": model, "runtime": runtime,
                    "worker_token": TOKEN, "pid": os.getpid(), "new_truth_count_when_saved": 0,
                    "source_test_truth_loaded": False, "created_utc": now()}}, data)
                del data
            data = arrays(u)
            if c["mode"] == "fixed_input":
                import numpy as np
                np.testing.assert_array_equal(data["observations"], raw["replay"])
            quality = check_prediction(data, raw["w0"], raw["wd"], raw["initial_v"], enc, env,
                                       model, c["mode"], c["operation"])
            save_unit(review_parent, {"review.json": {"passed": True, "record": receipt(u, root),
                "quality": quality, "independent_equations_and_allocator": True, "created_utc": now()}})
            del data
            made += 1
            checkpoint(root, "predictions", 6)
            progress(root, "predicting", last_completed=cid)
            print("predictions", count(root, "prediction_reviews"), "/1200", cid, flush=True)
            if made >= limit:
                return
    assert count(root, "predictions") == count(root, "prediction_reviews") == 1200
    assert count(root, "truth") == 0
    entries = []
    for c in plan["cases"]:
        for model in MODELS:
            cid = c["id"] + "__" + model
            r = complete(root / "prediction_reviews" / cid)
            data = read(r / "review.json")
            assert data["passed"] and data["quality"]["passed"]
            check_ref(root, data["record"])
            entries.append({"id": cid, **receipt(r, root), "record": data["record"]})
    gate(root, "prediction_gate", entries, truth_count_when_sealed=0)
    progress(root, "predictions_sealed_truth_not_started")


def truths(root, plan, limit):
    if complete(root / "truth_gate"):
        return
    permit_truth(root)
    verify_checkpoint(root, "truth")
    made = 0
    for c in plan["cases"]:
        target, rp = root / "truth" / c["id"], root / "truth_reviews" / c["id"]
        if complete(rp):
            continue
        nonzero = bool(c["operation"]["numerator"])
        if nonzero and complete(root / "zero_gate") is None:
            zeros = [z for z in plan["cases"] if not z["operation"]["numerator"]]
            entries = []
            for z in zeros:
                review = complete(root / "truth_reviews" / z["id"])
                assert review is not None
                r = read(review / "review.json")
                assert r["passed"] and r["old_zero_reproduced"] and r["full_reference_exact"]
                entries.append({"id": z["id"], **receipt(review, root), "record": r["record"]})
            gate(root, "zero_gate", entries)
        permit_truth(root, nonzero)
        space(root)
        raw, enc, env = context(str(root), c["anchor_id"], c["variant_id"], c["mode"])
        u = complete(target)
        if u is None:
            data = native(raw["wd"], raw["initial_v"], enc, env, c["mode"], c["operation"], raw["replay"])
            u = save_unit(target, {"truth.json": {"case": c, "worker_token": TOKEN, "pid": os.getpid(),
                "prediction_gate": receipt(complete(root / "prediction_gate"), root), "created_utc": now()}}, data)
            del data
        data = arrays(u)
        quality = check_native(data, raw["wd"], raw["initial_v"], enc, env, c["mode"], c["operation"])
        ref = arrays(complete(root / "predictions" / (c["id"] + "__full_reference")))
        exact_neural(data, ref, c["mode"] == "closed_loop")
        if not nonzero:
            key = c["anchor_id"] + "__" + c["variant_id"] + "__" + c["mode"]
            old = arrays(check_ref(CROSS, plan["old_zero_references"][key]))
            exact_neural(data, old, c["mode"] == "closed_loop")
        save_unit(rp, {"review.json": {"passed": True, "quality": quality, "record": receipt(u, root),
            "old_zero_reproduced": not nonzero, "full_reference_exact": True, "created_utc": now()}})
        del data, ref
        made += 1
        checkpoint(root, "truth", 4)
        progress(root, "measuring_truth", last_completed=c["id"])
        print("truth", count(root, "truth_reviews"), "/400", c["id"], flush=True)
        if made >= limit:
            return
    assert count(root, "truth") == count(root, "truth_reviews") == 400
    entries = []
    for c in plan["cases"]:
        r = complete(root / "truth_reviews" / c["id"])
        entries.append({"id": c["id"], **receipt(r, root), "record": read(r / "review.json")["record"]})
    gate(root, "truth_gate", entries)
    progress(root, "all_truth_reviewed_scoring_pending")


def driver(root):
    from .analysis import finalize
    with run_lock(root / "driver_lock"):
        verify(root, historical=True)
        while not complete(root / "delivery"):
            if (root / "STOP").exists():
                progress(root, "stopped_at_batch_boundary")
                return
            space(root)
            if not complete(root / "prediction_gate"):
                phase, limit = "predict", 6
            elif not complete(root / "truth_gate"):
                phase = "truth"
                limit = 4 if count(root, "truth") == 0 else 6
            else:
                phase, limit = "score", 1
            write_json(root / "driver.json", {"status": "running", "pid": os.getpid(),
                "phase": phase, "updated_utc": now(), "single_worker": True})
            command = [sys.executable, "-m", "snn_mechanism_study.experiments.e7_unseen_intervention.run",
                       phase, "--root", str(root), "--limit", str(limit)]
            result = subprocess.run(command, cwd=PROJECT, check=False)
            if result.returncode:
                raise RuntimeError("Worker failed; preserved saved records, no automatic retry")
        verify(root, historical=True)
        write_json(root / "driver.json", {"status": "completed", "pid": os.getpid(), "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "prepare", "predict", "truth", "score", "drive", "status"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    if args.command in ("check", "prepare"):
        from .test_prediction import startup_checks
        tests = startup_checks()
        if args.command == "prepare":
            print(prepare(tests), flush=True)
        else:
            print(tests, flush=True)
        return
    root = args.root.resolve()
    try:
        if args.command == "status":
            print(read(root / "progress.json"), flush=True)
        elif args.command == "drive":
            (root / "driver_lock").mkdir(exist_ok=True)
            driver(root)
        else:
            with run_lock(root):
                plan = verify(root)
                if args.command == "predict":
                    predictions(root, plan, args.limit)
                elif args.command == "truth":
                    truths(root, plan, args.limit)
                else:
                    from .analysis import finalize
                    finalize(root, plan)
    except BaseException:
        write_json(root / ("failure_" + TOKEN + ".json"), {"command": args.command, "created_utc": now(), "traceback": traceback.format_exc()})
        progress(root, "failed_preserving_records")
        raise


if __name__ == "__main__":
    main()
