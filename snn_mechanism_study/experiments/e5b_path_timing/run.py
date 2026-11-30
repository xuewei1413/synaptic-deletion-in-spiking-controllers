"""Bounded local probes -> frozen shortlist -> closed-loop forecasts, no truth command."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
from .storage import (PROJECT, TOKEN, read, sha, write_json, complete, save_unit, arrays, receipt,
    check_ref, now, count, space, prepare, verify, context, progress)
from .model import resume_window, continuation
from .checks import check, path_ledger
from .policy import shortlist
from ..e0_m1.full_io import run_lock


def checkpoint(root):
    if complete(root / "resume_checkpoint") or count(root, "probes") != 4:
        return
    files = sorted((root / "probes").glob("*/attempt_*/completion.json"))
    save_unit(root / "resume_checkpoint", {"checkpoint.json": {"worker_token": TOKEN,
        "files": {p.relative_to(root).as_posix(): sha(p) for p in files}, "created_utc": now()}})


def verify_checkpoint(root):
    u = complete(root / "resume_checkpoint")
    if u:
        cp = read(u / "checkpoint.json")
        assert cp["worker_token"] != TOKEN, "Continue in a fresh process"
        assert all(sha(root / rel) == h for rel, h in cp["files"].items())


def review_entries(root, cases, name):
    entries = []
    for c in cases:
        u = complete(root / name / c["id"])
        assert u
        review = read(u / "review.json")
        assert review["passed"] and review["quality"]["passed"]
        check_ref(root, review["record"])
        entries.append({"id": c["id"], **receipt(u, root), "record": review["record"]})
    return entries


def gate(root, name, entries):
    if not complete(root / name):
        save_unit(root / name, {"gate.json": {"passed": True, "entries": entries,
            "source_plan_sha256": sha(root / "plan.json"), "new_truth": 0, "created_utc": now()}})


def validate_gate(root, name, expected):
    u = complete(root / name)
    assert u
    g = read(u / "gate.json")
    assert g["passed"] and len(g["entries"]) == expected and g["source_plan_sha256"] == sha(root / "plan.json")
    for item in g["entries"]:
        check_ref(root, item)
        check_ref(root, item["record"])
    return u


def probes(root, plan, limit):
    if complete(root / "probe_gate"):
        return
    verify_checkpoint(root)
    made = 0
    for c in plan["cases"]:
        if complete(root / "probe_reviews" / c["id"]):
            continue
        space(root)
        group, raw, base, enc, snap = context(root, plan, c["group_id"])
        if c["role"] == "probe":
            replay_id = c["group_id"] + f"__replay_w{c['window']+1:02d}"
            assert complete(root / "probe_reviews" / replay_id), "Checkpoint replay must pass before perturbation"
        u = complete(root / "probes" / c["id"])
        if u is None:
            data, _ = resume_window(raw["w0"], raw["wd"], raw["initial_v"], enc, base, c["window"], c["operation"])
            u = save_unit(root / "probes" / c["id"], {"record.json": {"case": c, "prediction_only": True,
                "worker_token": TOKEN, "pid": os.getpid(), "new_truth": 0, "future_true_inputs": False,
                "causal_checkpoint": True, "created_utc": now()}}, data)
        data = arrays(u)
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], enc, snap, c["operation"], base, c["window"])
        effect = path_ledger(data, base, c["window"], c["operation"], raw["wd"])
        save_unit(root / "probe_reviews" / c["id"], {"review.json": {"passed": True, "quality": quality,
            "effect": effect, "record": receipt(u, root), "created_utc": now()}})
        made += 1
        checkpoint(root)
        progress(root, "probing", last_completed=c["id"])
        print("single-window reviews", count(root, "probe_reviews"), "/", len(plan["cases"]), c["id"], flush=True)
        if made >= limit:
            return
    assert count(root, "probes") == count(root, "probe_reviews") == len(plan["cases"])
    gate(root, "probe_gate", review_entries(root, plan["cases"], "probe_reviews"))
    progress(root, "probes_complete_shortlist_pending")


def select(root, plan):
    if complete(root / "shortlist"):
        return
    validate_gate(root, "probe_gate", len(plan["cases"]))
    assert count(root, "forecasts") == 0, "Shortlist must precede all closed-loop outcomes"
    selected, groups = [], []
    for group in plan["groups"]:
        candidates = []
        for c in plan["cases"]:
            if c["group_id"] == group["id"] and c["role"] == "probe":
                u = complete(root / "probe_reviews" / c["id"])
                candidates.append({**c, "action_changed": read(u / "review.json")["effect"]["action_changed"]})
        chosen = shortlist(candidates)
        assert all(c["action_changed"] for c in chosen)
        selected.extend(chosen)
        groups.append({"id": group["id"], "probes": len(candidates),
            "action_changing_probes": sum(c["action_changed"] for c in candidates),
            "selected_ids": [c["id"] for c in chosen]})
    assert len(selected) <= 64
    save_unit(root / "shortlist", {"shortlist.json": {"cases": selected, "groups": groups,
        "source_plan_sha256": sha(root / "plan.json"), "probe_gate": receipt(complete(root / "probe_gate"), root),
        "full_forecast_count_at_selection": 0, "new_truth": 0, "created_utc": now()}})
    progress(root, "shortlist_frozen")


def forecasts(root, plan, limit):
    if complete(root / "forecast_gate"):
        return
    validate_gate(root, "probe_gate", len(plan["cases"]))
    su = complete(root / "shortlist")
    assert su
    selection = read(su / "shortlist.json")
    assert selection["source_plan_sha256"] == sha(root / "plan.json")
    made = 0
    for c in selection["cases"]:
        if complete(root / "forecast_reviews" / c["id"]):
            continue
        space(root)
        group, raw, base, enc, snap = context(root, plan, c["group_id"])
        local_unit = complete(root / "probes" / c["id"])
        u = complete(root / "forecasts" / c["id"])
        if u is None:
            data = continuation(raw["w0"], raw["wd"], raw["initial_v"], enc, snap, base, arrays(local_unit), c["operation"])
            u = save_unit(root / "forecasts" / c["id"], {"record.json": {"case": c,
                "prediction_only": True, "shortlist": receipt(su, root), "local_probe": receipt(local_unit, root),
                "worker_token": TOKEN, "pid": os.getpid(), "new_truth": 0, "future_true_inputs": False,
                "created_utc": now()}}, data)
        data = arrays(u)
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], enc, snap, c["operation"])
        for key in base:
            np.testing.assert_array_equal(data[key][:c["window"]], base[key][:c["window"]], err_msg=key)
        save_unit(root / "forecast_reviews" / c["id"], {"review.json": {"passed": True, "quality": quality,
            "record": receipt(u, root), "created_utc": now()}})
        made += 1
        progress(root, "forecasting", last_completed=c["id"])
        print("full forecast reviews", count(root, "forecast_reviews"), "/", len(selection["cases"]), c["id"], flush=True)
        if made >= limit:
            return
    assert count(root, "forecasts") == count(root, "forecast_reviews") == len(selection["cases"])
    gate(root, "forecast_gate", review_entries(root, selection["cases"], "forecast_reviews"))
    progress(root, "forecasts_complete_analysis_pending")


def driver(root):
    (root / "driver_lock").mkdir(exist_ok=True)
    with run_lock(root / "driver_lock"):
        verify(root, historical=True)
        while not complete(root / "delivery"):
            if (root / "STOP").exists():
                progress(root, "stopped_at_batch_boundary")
                return
            space(root)
            phase = "probes" if not complete(root / "probe_gate") else "select" if not complete(root / "shortlist") else "forecasts" if not complete(root / "forecast_gate") else "analyze"
            write_json(root / "driver.json", {"status": "running", "phase": phase, "pid": os.getpid(), "updated_utc": now()})
            result = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.e5b_path_timing.run",
                phase, "--root", str(root), "--limit", "4"], cwd=PROJECT, check=False)
            if result.returncode:
                raise RuntimeError("Worker stopped; preserve all records, no automatic retuning or refill")
        verify(root, historical=True)
        write_json(root / "driver.json", {"status": "completed", "pid": os.getpid(), "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "prepare", "probes", "select", "forecasts", "analyze", "drive", "status"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if args.command in ("check", "prepare"):
        from .test_path_timing import startup_checks
        tests = startup_checks()
        print(prepare(tests) if args.command == "prepare" else tests, flush=True)
        return
    if args.limit < 1 or args.root is None:
        parser.error("Positive batch size and existing root required")
    root = args.root.resolve()
    try:
        if args.command == "drive":
            driver(root)
        elif args.command == "status":
            print(read(root / "progress.json"), flush=True)
        else:
            with run_lock(root):
                p = verify(root)
                if args.command == "probes":
                    probes(root, p, args.limit)
                elif args.command == "select":
                    select(root, p)
                elif args.command == "forecasts":
                    forecasts(root, p, args.limit)
                else:
                    from .analysis import finalize
                    finalize(root, p)
    except BaseException:
        write_json(root / ("failure_" + TOKEN + ".json"), {"command": args.command,
            "created_utc": now(), "traceback": traceback.format_exc()})
        progress(root, "failed_preserving_records")
        raise


if __name__ == "__main__":
    main()
