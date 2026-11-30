"""Resumable candidates -> sealed decisions -> controls -> truth -> scoring."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
from .storage import (PROJECT, E7, TOKEN, read, sha, write_json, complete, save_unit, arrays, receipt,
    check_ref, now, count, space, prepare, verify, context, final_plan, progress, make_case)
from .model import rollout, operation
from .policy import choose, controls, utility, types
from .checks import check, baseline_exact, intervention_check
from ..e0_m1.full_io import run_lock


def gate(root, name, entries, **extra):
    if complete(root / name):
        return
    save_unit(root / name, {"gate.json": {"passed": True, "count": len(entries), "entries": entries,
        "source_plan_sha256": sha(root / "plan.json"), "created_utc": now(), **extra}})


def validate_gate(root, name, expected):
    u = complete(root / name)
    assert u is not None, name + " missing"
    g = read(u / "gate.json")
    assert g["passed"] and g["count"] == expected and g["source_plan_sha256"] == sha(root / "plan.json")
    for entry in g["entries"]:
        for r in (entry, entry["record"]):
            assert sha(root / r["unit"] / "completion.json") == r["completion_sha256"]
    return u


def entries(root, cases, prediction):
    name = "prediction_reviews" if prediction else "truth_reviews"
    output = []
    for c in cases:
        u = complete(root / name / c["id"])
        assert u is not None
        r = read(u / "review.json")
        assert r["passed"] and r["quality"]["passed"]
        check_ref(root, r["record"])
        output.append({"id": c["id"], **receipt(u, root), "record": r["record"]})
    return output


def checkpoint(root, kind):
    if complete(root / "checkpoints" / kind) or count(root, kind) != 4:
        return
    files = sorted((root / kind).glob("*/attempt_*/completion.json"))
    save_unit(root / "checkpoints" / kind, {"checkpoint.json": {"worker_token": TOKEN,
        "files": {f.relative_to(root).as_posix(): sha(f) for f in files}, "created_utc": now()}})


def verify_checkpoint(root, kind):
    u = complete(root / "checkpoints" / kind)
    if u:
        cp = read(u / "checkpoint.json")
        assert cp["worker_token"] != TOKEN, "Resume in a fresh worker process"
        assert all(sha(root / rel) == h for rel, h in cp["files"].items())


def predict(root, plan, stage, limit):
    assert count(root, "truth") == 0, "No forecasts or decisions may change after truth"
    gate_name = "candidate_gate" if stage == "candidates" else "prediction_gate"
    if complete(root / gate_name):
        return
    if stage == "candidates":
        cases = plan["cases"]
    else:
        validate_gate(root, "candidate_gate", 136)
        cases = [c for c in final_plan(root)["cases"] if c["role"] == "random_position"]
    verify_checkpoint(root, "predictions")
    made = 0
    for c in cases:
        cid = c["id"]
        if complete(root / "prediction_reviews" / cid):
            continue
        space(root)
        group, raw, enc, snapshot = context(root, plan, c)
        u = complete(root / "predictions" / cid)
        if u is None:
            data = rollout(raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, c["operation"])
            u = save_unit(root / "predictions" / cid, {"record.json": {"case": c, "worker_token": TOKEN,
                "pid": os.getpid(), "prediction": True, "new_truth_when_saved": 0, "future_true_inputs": False,
                "oracle_neural_state": False, "created_utc": now()}}, data)
            del data
        data = arrays(u)
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, c["operation"])
        save_unit(root / "prediction_reviews" / cid, {"review.json": {"passed": True, "quality": quality,
            "record": receipt(u, root), "created_utc": now()}})
        del data
        made += 1
        checkpoint(root, "predictions")
        progress(root, "predicting_" + stage, last_completed=cid)
        print(stage, "forecast reviews", count(root, "prediction_reviews"), cid, flush=True)
        if made >= limit:
            return
    full = plan["cases"] if stage == "candidates" else final_plan(root)["cases"]
    assert count(root, "truth") == 0 and count(root, "predictions") == count(root, "prediction_reviews") == len(full)
    extra = {"new_truth_when_sealed": 0}
    if stage == "controls":
        extra["selection"] = receipt(complete(root / "selection"), root)
    gate(root, gate_name, entries(root, full, True), **extra)
    progress(root, gate_name + "_sealed")


def predicted_outcomes(root, cases):
    result = []
    for c in cases:
        u = complete(root / "predictions" / c["id"])
        with np.load(u / "curves.npz", allow_pickle=False) as z:
            result.append({"case_id": c["id"], "windows": len(z["actions"]),
                           "failure": bool(z["terminated"].any()), "cost": c["operation"]["cost"]})
    return result


def independently_best(outcomes, baseline_id):
    values = {o["case_id"]: (int(not o["failure"]), int(o["windows"])) for o in outcomes}
    maximum = max(values.values())
    if maximum <= values[baseline_id]:
        return baseline_id
    tied = [o for o in outcomes if values[o["case_id"]] == maximum]
    minimum_cost = min(o["cost"] for o in tied)
    return min(o["case_id"] for o in tied if o["cost"] == minimum_cost)


def select(root, plan):
    if complete(root / "selection"):
        return
    assert count(root, "truth") == 0
    validate_gate(root, "candidate_gate", 136)
    choices, extras = [], []
    for group in plan["groups"]:
        cases = [c for c in plan["cases"] if c["group_id"] == group["id"]]
        outcomes = predicted_outcomes(root, cases)
        baseline_id = group["id"] + "__z"
        decision = choose(outcomes, baseline_id)
        assert decision["selected_case_id"] == independently_best(outcomes, baseline_id)
        selected = next(c for c in cases if c["id"] == decision["selected_case_id"])
        _, raw, _, _ = context(root, plan, selected)
        ops, matching = controls(raw["w0"], raw["wd"], group["targets"], selected["operation"], group["control_seed"])
        random_cases = [make_case(group, op, "random_position") for op in ops]
        extras.extend(random_cases)
        op = selected["operation"]
        reverse = group["id"] + "__" + operation(op["target"], -op["delta"], op["tick"])["id"] if op["target"] is not None else None
        shifted = group["id"] + "__" + operation(op["target"], op["delta"], 14 if op["tick"] == 2 else 2)["id"] if op["target"] is not None else None
        assert reverse is None or any(c["id"] == reverse for c in cases)
        assert shifted is None or any(c["id"] == shifted for c in cases)
        choices.append({"group_id": group["id"], **decision, "selected_operation": op,
            "candidate_forecast_outcomes": outcomes, "reverse_case_id": reverse, "shifted_case_id": shifted,
            "random_case_ids": [c["id"] for c in random_cases], "random_matching": matching})
    final = plan["cases"] + extras
    final.sort(key=lambda c: (c["operation"]["target"] is not None, c["id"]))
    assert len(final) == len({c["id"] for c in final}) and 136 <= len(final) <= 176
    save_unit(root / "selection", {"choices.json": choices,
        "final_plan.json": {"source_plan_sha256": sha(root / "plan.json"), "cases": final,
            "random_controls": len(extras), "candidate_cases": 136, "created_utc": now()},
        "review.json": {"passed": True, "independently_ranked_groups": 8, "truth_count_when_selected": 0,
            "candidate_gate": receipt(complete(root / "candidate_gate"), root), "created_utc": now()}})
    progress(root, "selection_sealed_control_forecasts_pending")


def permit_truth(root, nonzero=False):
    final = final_plan(root)
    u = validate_gate(root, "prediction_gate", len(final["cases"]))
    selection_ref = read(u / "gate.json")["selection"]
    assert selection_ref == receipt(complete(root / "selection"), root)
    if nonzero:
        validate_gate(root, "baseline_gate", 8)


def truth(root, plan, limit):
    if complete(root / "truth_gate"):
        return
    permit_truth(root)
    final = final_plan(root)
    verify_checkpoint(root, "truth")
    made = 0
    for c in final["cases"]:
        cid = c["id"]
        if complete(root / "truth_reviews" / cid):
            continue
        nonzero = c["operation"]["target"] is not None
        if nonzero and not complete(root / "baseline_gate"):
            zero = [z for z in final["cases"] if z["operation"]["target"] is None]
            gate(root, "baseline_gate", entries(root, zero, False))
        permit_truth(root, nonzero)
        space(root)
        group, raw, enc, snapshot = context(root, plan, c)
        u = complete(root / "truth" / cid)
        if u is None:
            data = rollout(raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, c["operation"], prediction=False)
            u = save_unit(root / "truth" / cid, {"record.json": {"case": c, "worker_token": TOKEN,
                "pid": os.getpid(), "prediction": False, "prediction_gate": receipt(complete(root / "prediction_gate"), root),
                "future_true_inputs": False, "created_utc": now()}}, data)
            del data
        data = arrays(u)
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, c["operation"], prediction=False)
        if nonzero:
            base = arrays(complete(root / "truth" / (group["id"] + "__z")))
            quality["intervention"] = intervention_check(data, base, c["operation"])
            del base
        else:
            old = arrays(check_ref(E7, group["old_zero_reference"]))
            baseline_exact(data, old)
            quality["old_baseline_bitwise_exact"] = True
            del old
        save_unit(root / "truth_reviews" / cid, {"review.json": {"passed": True, "quality": quality,
            "record": receipt(u, root), "created_utc": now()}})
        del data
        made += 1
        checkpoint(root, "truth")
        progress(root, "measuring_truth", last_completed=cid)
        print("truth reviews", count(root, "truth_reviews"), "/", len(final["cases"]), cid, flush=True)
        if made >= limit:
            return
    assert count(root, "truth") == count(root, "truth_reviews") == len(final["cases"])
    gate(root, "truth_gate", entries(root, final["cases"], False))
    progress(root, "truth_complete_scoring_pending")


def driver(root):
    (root / "driver_lock").mkdir(exist_ok=True)
    with run_lock(root / "driver_lock"):
        verify(root, historical=True)
        while not complete(root / "delivery"):
            if (root / "STOP").exists():
                progress(root, "stopped_at_batch_boundary")
                return
            space(root)
            phase = ("candidates" if not complete(root / "candidate_gate") else "select" if not complete(root / "selection")
                else "controls" if not complete(root / "prediction_gate") else "truth" if not complete(root / "truth_gate") else "score")
            write_json(root / "driver.json", {"status": "running", "phase": phase, "pid": os.getpid(), "updated_utc": now()})
            result = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.e5_predictive_correction.run",
                phase, "--root", str(root), "--limit", "4"], cwd=PROJECT, check=False)
            if result.returncode:
                raise RuntimeError("Worker failed; no automatic retries, retuning or replacement")
        verify(root, historical=True)
        write_json(root / "driver.json", {"status": "completed", "pid": os.getpid(), "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "prepare", "candidates", "select", "controls", "truth", "score", "drive", "status"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if args.command in ("check", "prepare"):
        from .test_correction import startup_checks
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
                p = verify(root)
                if args.command in ("candidates", "controls"):
                    predict(root, p, args.command, args.limit)
                elif args.command == "select":
                    select(root, p)
                elif args.command == "truth":
                    truth(root, p, args.limit)
                else:
                    from .analysis import finalize
                    finalize(root, p)
    except BaseException:
        write_json(root / ("failure_" + TOKEN + ".json"), {"command": args.command, "created_utc": now(), "traceback": traceback.format_exc()})
        progress(root, "failed_preserving_records")
        raise


if __name__ == "__main__":
    main()
