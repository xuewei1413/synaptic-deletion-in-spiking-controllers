"""Bounded prediction-first execution and restart gates for 48 pathway branches."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
from .storage import (PROJECT, FINE, TOKEN, read, sha, write_json, save_unit, complete, arrays,
    receipt, check_ref, now, count, space, prepare, verify, context, progress, np)
from .model import rollout
from .checks import check, compare_baseline
from ..e0_m1.full_io import run_lock


def gate(root, name, entries, **extra):
    if complete(root / name):
        return
    save_unit(root / name, {"gate.json": {"passed": True, "count": len(entries), "entries": entries,
        "plan_sha256": sha(root / "plan.json"), "created_utc": now(), **extra}})


def validate_gate(root, name, expected):
    u = complete(root / name)
    assert u is not None, name + " not sealed"
    g = read(u / "gate.json")
    assert g["passed"] and g["count"] == expected and g["plan_sha256"] == sha(root / "plan.json")
    for entry in g["entries"]:
        for r in (entry, entry["record"]):
            assert sha(root / r["unit"] / "completion.json") == r["completion_sha256"]
    return u


def permit_truth(root, nonzero=False):
    validate_gate(root, "prediction_gate", 48)
    if nonzero:
        validate_gate(root, "baseline_gate", 8)


def checkpoint(root, kind):
    if complete(root / "checkpoints" / kind) or count(root, kind) != 4:
        return
    markers = sorted((root / kind).glob("*/attempt_*/completion.json"))
    save_unit(root / "checkpoints" / kind, {"checkpoint.json": {"worker_token": TOKEN,
        "files": {p.relative_to(root).as_posix(): sha(p) for p in markers}, "created_utc": now()}})


def verify_checkpoint(root, kind):
    cp = complete(root / "checkpoints" / kind)
    if cp:
        c = read(cp / "checkpoint.json")
        assert c["worker_token"] != TOKEN, "Continue in a fresh process"
        for f, h in c["files"].items():
            assert sha(root / f) == h


def work(root, plan, prediction, limit):
    kind = "predictions" if prediction else "truth"
    reviews = "prediction_reviews" if prediction else "truth_reviews"
    final_gate = "prediction_gate" if prediction else "truth_gate"
    if complete(root / final_gate):
        return
    if prediction:
        assert count(root, "truth") == 0, "Forecasts cannot change after truth"
    else:
        permit_truth(root)
    verify_checkpoint(root, kind)
    made = 0
    for case in plan["cases"]:
        cid = case["id"]
        if complete(root / reviews / cid):
            continue
        if not prediction and case["role"] != "baseline" and not complete(root / "baseline_gate"):
            entries = []
            for c in (c for c in plan["cases"] if c["role"] == "baseline"):
                u = complete(root / reviews / c["id"])
                assert u is not None
                r = read(u / "review.json")
                assert r["passed"] and r["baseline_exact"]
                entries.append({"id": c["id"], **receipt(u, root), "record": r["record"]})
            gate(root, "baseline_gate", entries)
        if not prediction:
            permit_truth(root, case["role"] != "baseline")
        space(root)
        spec, raw, encoder, snapshot = context(root, plan, case)
        u = complete(root / kind / cid)
        if u is None:
            data = rollout(raw["w0"], raw["wd"], raw["initial_v"], encoder, snapshot, spec,
                           case["role"], case["mode"], raw["replay"], prediction)
            u = save_unit(root / kind / cid, {"record.json": {"case": case, "prediction": prediction,
                "new_truth_when_forecast_saved": 0 if prediction else None, "future_true_inputs": case["mode"] == "fixed_input",
                "oracle_neural_state": False, "worker_token": TOKEN, "pid": os.getpid(), "created_utc": now()}}, data)
            del data
        data = arrays(u)
        if case["mode"] == "fixed_input":
            np.testing.assert_array_equal(data["observations"], raw["replay"])
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], encoder, snapshot,
                        spec, case["role"], case["mode"], prediction)
        baseline_exact = False
        if not prediction:
            old = arrays(check_ref(FINE, spec["source_reference"]))
            # No intervention affects the first two ticks; check complete shared prefix.
            off = spec["source_offset"]
            for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"):
                np.testing.assert_array_equal(data[key][0, :2], old[key][off, :2])
            if case["role"] == "baseline":
                compare_baseline(data, old, off, case["mode"])
                baseline_exact = True
            del old
        save_unit(root / reviews / cid, {"review.json": {"passed": True, "quality": quality,
            "baseline_exact": baseline_exact, "record": receipt(u, root), "created_utc": now()}})
        del data
        made += 1
        checkpoint(root, kind)
        progress(root, kind, last_completed=cid)
        print(kind, count(root, reviews), "/48", cid, flush=True)
        if made >= limit:
            return
    assert count(root, kind) == count(root, reviews) == 48
    entries = []
    for c in plan["cases"]:
        u = complete(root / reviews / c["id"])
        r = read(u / "review.json")
        check_ref(root, r["record"])
        entries.append({"id": c["id"], **receipt(u, root), "record": r["record"]})
    if prediction:
        assert count(root, "truth") == 0
    gate(root, final_gate, entries, truth_when_sealed=count(root, "truth"))
    progress(root, final_gate + "_sealed")


def driver(root):
    (root / "driver_lock").mkdir(exist_ok=True)
    with run_lock(root / "driver_lock"):
        verify(root, historical=True)
        while not complete(root / "delivery"):
            if (root / "STOP").exists():
                progress(root, "stopped_at_batch_boundary")
                return
            space(root)
            phase = "predict" if not complete(root / "prediction_gate") else "truth" if not complete(root / "truth_gate") else "score"
            write_json(root / "driver.json", {"status": "running", "phase": phase, "pid": os.getpid(), "updated_utc": now()})
            r = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.e4_pathway.run", phase,
                "--root", str(root), "--limit", "4"], cwd=PROJECT, check=False)
            if r.returncode:
                raise RuntimeError("Worker failed; no automatic retry or retuning")
        verify(root, historical=True)
        write_json(root / "driver.json", {"status": "completed", "pid": os.getpid(), "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "prepare", "predict", "truth", "score", "drive", "status"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if args.command in ("check", "prepare"):
        from .test_pathway import startup_checks
        tests = startup_checks()
        print(prepare(tests) if args.command == "prepare" else tests, flush=True)
        return
    root = args.root.resolve()
    try:
        if args.command == "drive":
            driver(root)
        elif args.command == "status":
            print(read(root / "progress.json"), flush=True)
        else:
            with run_lock(root):
                plan = verify(root)
                if args.command in ("predict", "truth"):
                    work(root, plan, args.command == "predict", args.limit)
                else:
                    from .analysis import finalize
                    finalize(root, plan)
    except BaseException:
        write_json(root / ("failure_" + TOKEN + ".json"), {"command": args.command, "created_utc": now(), "traceback": traceback.format_exc()})
        progress(root, "failed_preserving_records")
        raise


if __name__ == "__main__":
    main()
