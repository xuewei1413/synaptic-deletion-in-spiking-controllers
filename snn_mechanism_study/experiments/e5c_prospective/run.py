"""Bounded prediction-only reservation pipeline, with no truth command."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
import numpy as np
from .storage import (PROJECT, TOKEN, read, sha, write_json, complete, save_unit, arrays, receipt,
    check_ref, now, count, space, prepare, verify, input_context, probe_plan, progress)
from .policy import controls as matched_controls, merge_cases
from ..e5_predictive_correction.model import rollout as baseline_rollout, operation as baseline_operation
from ..e5_predictive_correction.policy import choose
from ..e5_predictive_correction.run import independently_best
from ..e5b_path_timing import run as previous
from ..e5b_path_timing.model import operation, resume_window, continuation
from ..e5b_path_timing.checks import check
from ..e5b_path_timing.policy import screen, shortlist
from ..e0_m1.full_io import run_lock


def gate(root, name, entries):
    if not complete(root / name):
        save_unit(root / name, {"gate.json": {"passed": True, "entries": entries,
            "context_plan_sha256": sha(root / "context_plan.json"), "new_truth": 0, "created_utc": now()}})


def validate(root, name, expected):
    unit = complete(root / name)
    assert unit
    content = read(unit / "gate.json")
    assert content["passed"] and len(content["entries"]) == expected
    assert content["context_plan_sha256"] == sha(root / "context_plan.json")
    for item in content["entries"]:
        check_ref(root, item)
        check_ref(root, item["record"])
    return unit


def base_entries(root, groups):
    entries = []
    for g in groups:
        unit = complete(root / "baseline_reviews" / g["id"])
        review = read(unit / "review.json")
        assert review["passed"] and review["quality"]["passed"]
        check_ref(root, review["record"])
        entries.append({"id": g["id"] + "__z", **receipt(unit, root), "record": review["record"]})
    return entries


def checkpoint(root):
    if count(root, "baselines") == 4 and not complete(root / "baseline_checkpoint"):
        files = sorted((root / "baselines").glob("*/attempt_*/completion.json"))
        save_unit(root / "baseline_checkpoint", {"checkpoint.json": {"worker_token": TOKEN,
            "files": {p.relative_to(root).as_posix(): sha(p) for p in files}, "created_utc": now()}})


def baselines(root, config, limit):
    if complete(root / "baseline_gate"):
        return
    cp = complete(root / "baseline_checkpoint")
    if cp:
        content = read(cp / "checkpoint.json")
        assert content["worker_token"] != TOKEN
        assert all(sha(root / p) == h for p, h in content["files"].items())
    made = 0
    for g in config["groups"]:
        if complete(root / "baseline_reviews" / g["id"]):
            continue
        space(root)
        raw, enc, snapshot = input_context(root, g)
        unit = complete(root / "baselines" / g["id"])
        if unit is None:
            data = baseline_rollout(raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, baseline_operation())
            unit = save_unit(root / "baselines" / g["id"], {"record.json": {"group": g, "prediction_only": True,
                "new_truth": 0, "worker_token": TOKEN, "pid": os.getpid(), "created_utc": now()}}, data)
        data = arrays(unit)
        quality = check(data, raw["w0"], raw["wd"], raw["initial_v"], enc, snapshot, operation())
        save_unit(root / "baseline_reviews" / g["id"], {"review.json": {"passed": True,
            "quality": quality, "record": receipt(unit, root), "created_utc": now()}})
        checkpoint(root)
        made += 1
        progress(root, "baseline_predictions", last_completed=g["id"])
        print("baseline reviews", count(root, "baseline_reviews"), "/ 16", g["id"], flush=True)
        if made >= limit:
            return
    assert count(root, "baselines") == count(root, "baseline_reviews") == 16
    gate(root, "baseline_gate", base_entries(root, config["groups"]))
    progress(root, "baselines_complete")


def screening(root, config):
    validate(root, "baseline_gate", 16)
    unit = complete(root / "screening")
    if unit is None:
        groups, cases = [], []
        for group in config["groups"]:
            raw, _, _ = input_context(root, group)
            bu = complete(root / "baselines" / group["id"])
            screened = screen(group, raw["wd"], arrays(bu))
            candidates = screened.pop("candidates")
            g = {**group, "baseline_reference": receipt(bu, root), "screening": screened}
            groups.append(g)
            for wi in screened["replay_windows"]:
                cases.append({"id": g["id"] + f"__replay_w{wi+1:02d}", "group_id": g["id"],
                    "window": wi, "operation": operation(), "role": "checkpoint_replay"})
            for c in candidates:
                cases.append({"id": g["id"] + "__" + c["operation"]["id"], "group_id": g["id"],
                    "window": c["operation"]["window"], "role": "probe", **c})
        cases.sort(key=lambda c: (c["role"] != "checkpoint_replay", c["id"]))
        assert len(cases) <= 1024 and len({c["id"] for c in cases}) == len(cases)
        assert all(sum(c["group_id"] == g["id"] for c in cases) == g["screening"]["single_window_calls"] <= 64
                   for g in groups)
        plan = {"groups": groups, "cases": cases, "single_window_calls": len(cases),
            "context_plan_sha256": sha(root / "context_plan.json"), "new_truth": 0,
            "created_utc": now()}
        unit = save_unit(root / "screening", {"plan.json": plan})
    if not (root / "plan.json").exists():
        write_json(root / "plan.json", read(unit / "plan.json"))
    assert sha(root / "plan.json") == sha(unit / "plan.json")
    progress(root, "probe_plan_frozen")


def select(root, plan):
    if complete(root / "shortlist"):
        return
    previous.validate_gate(root, "probe_gate", len(plan["cases"]))
    assert count(root, "forecasts") == 0
    cases, groups = [], []
    for g in plan["groups"]:
        candidates = [{**c, "action_changed": read(complete(root / "probe_reviews" / c["id"]) / "review.json")["effect"]["action_changed"]}
            for c in plan["cases"] if c["group_id"] == g["id"] and c["role"] == "probe"]
        selected = shortlist(candidates)
        cases.extend(selected)
        groups.append({"id": g["id"], "action_changing_probes": sum(c["action_changed"] for c in candidates),
            "selected_ids": [c["id"] for c in selected]})
    assert len(cases) <= 128
    save_unit(root / "shortlist", {"shortlist.json": {"cases": cases, "groups": groups,
        "source_plan_sha256": sha(root / "plan.json"), "full_forecast_count_at_selection": 0,
        "new_truth": 0, "created_utc": now()}})
    progress(root, "shortlist_frozen")


def case_for(g, op, role):
    return {"id": g["id"] + "__" + op["id"], "group_id": g["id"],
        "window": op["window"], "operation": op, "role": role}


def outcome(root, case):
    unit = complete(root / ("baselines" if case["operation"]["target"] is None else "forecasts") /
        (case["group_id"] if case["operation"]["target"] is None else case["id"]))
    with np.load(unit / "curves.npz", allow_pickle=False) as z:
        return {"case_id": case["id"], "windows": len(z["actions"]), "failure": bool(z["terminated"].any()),
            "cost": case["operation"]["cost"]}


def choices(root, plan):
    if complete(root / "choices"):
        return
    unit = complete(root / "shortlist")
    primary = read(unit / "shortlist.json")["cases"]
    previous.validate_gate(root, "forecast_gate", len(primary))
    assert count(root, "controls") == 0
    decisions, final = [], []
    for g in plan["groups"]:
        baseline = case_for(g, operation(), "baseline")
        cases = [baseline] + [{**c, "role": "candidate"} for c in primary if c["group_id"] == g["id"]]
        outcomes = [outcome(root, c) for c in cases]
        decision = choose(outcomes, baseline["id"])
        assert decision["selected_case_id"] == independently_best(outcomes, baseline["id"])
        selected = next(c for c in cases if c["id"] == decision["selected_case_id"])
        raw, _, _ = input_context(root, g)
        base = arrays(check_ref(root, g["baseline_reference"]))
        matches, metadata = matched_controls(g["id"], raw["wd"], base, selected["operation"])
        controls = [case_for(g, m["operation"], m["label"]) for m in matches]
        decisions.append({"group_id": g["id"], "holdout_type": g["holdout_type"], **decision,
            "selected_operation": selected["operation"], "primary_forecast_outcomes": outcomes,
            "controls": [{"label": m["label"], "case_id": c["id"]} for m, c in zip(matches, controls)],
            "matching": metadata})
        final.extend(cases + controls)
    final = merge_cases(final)
    assert len(final) <= 192
    save_unit(root / "choices", {"choices.json": decisions, "final_plan.json": {"cases": final,
        "source_context_sha256": sha(root / "context_plan.json"), "source_plan_sha256": sha(root / "plan.json"),
        "shortlist": receipt(unit, root), "control_forecasts_when_selected": 0,
        "new_truth": 0, "created_utc": now()}})
    progress(root, "choices_and_controls_frozen")


def controls(root, plan, limit):
    if complete(root / "prediction_gate"):
        return
    cu = complete(root / "choices")
    final = read(cu / "final_plan.json")
    primary = {c["id"] for c in read(complete(root / "shortlist") / "shortlist.json")["cases"]}
    made = 0
    for c in final["cases"]:
        if c["operation"]["target"] is None or c["id"] in primary or complete(root / "control_reviews" / c["id"]):
            continue
        g = next(g for g in plan["groups"] if g["id"] == c["group_id"])
        raw, enc, snap = input_context(root, g)
        base = arrays(check_ref(root, g["baseline_reference"]))
        unit = complete(root / "controls" / c["id"])
        space(root)
        if unit is None:
            local, _ = resume_window(raw["w0"], raw["wd"], raw["initial_v"], enc, base, c["window"], c["operation"])
            data = continuation(raw["w0"], raw["wd"], raw["initial_v"], enc, snap, base, local, c["operation"])
            unit = save_unit(root / "controls" / c["id"], {"record.json": {"case": c,
                "choices": receipt(cu, root), "prediction_only": True, "new_truth": 0,
                "worker_token": TOKEN, "created_utc": now()}}, data)
        quality = check(arrays(unit), raw["w0"], raw["wd"], raw["initial_v"], enc, snap, c["operation"])
        save_unit(root / "control_reviews" / c["id"], {"review.json": {"passed": True,
            "quality": quality, "record": receipt(unit, root), "created_utc": now()}})
        made += 1
        progress(root, "control_predictions", last_completed=c["id"])
        print("control reviews", count(root, "control_reviews"), c["id"], flush=True)
        if made >= limit:
            return
    entries = base_entries(root, plan["groups"])
    for c in final["cases"]:
        if c["operation"]["target"] is None:
            continue
        name = "forecast_reviews" if c["id"] in primary else "control_reviews"
        u = complete(root / name / c["id"])
        review = read(u / "review.json")
        assert review["passed"] and review["quality"]["passed"]
        entries.append({"id": c["id"], **receipt(u, root), "record": review["record"]})
    assert len(entries) == len(final["cases"])
    gate(root, "prediction_gate", entries)
    progress(root, "all_predictions_sealed")


def driver(root):
    (root / "driver_lock").mkdir(exist_ok=True)
    with run_lock(root / "driver_lock"):
        verify(root, historical=True)
        while not complete(root / "delivery"):
            if (root / "STOP").exists():
                progress(root, "stopped_at_batch_boundary")
                return
            phase = ("baselines" if not complete(root / "baseline_gate") else "screen" if not complete(root / "screening") or not (root / "plan.json").exists()
                else "probes" if not complete(root / "probe_gate") else "select" if not complete(root / "shortlist")
                else "forecasts" if not complete(root / "forecast_gate") else "choices" if not complete(root / "choices")
                else "controls" if not complete(root / "prediction_gate") else "seal")
            write_json(root / "driver.json", {"status": "running", "phase": phase, "pid": os.getpid(), "updated_utc": now()})
            result = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.e5c_prospective.run",
                phase, "--root", str(root), "--limit", "4"], cwd=PROJECT, check=False)
            if result.returncode:
                raise RuntimeError("Worker failed; no automatic retries, retuning or replacement")
        verify(root, historical=True)
        write_json(root / "driver.json", {"status": "completed_awaiting_truth_authorization", "pid": os.getpid(), "updated_utc": now()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "prepare", "baselines", "screen", "probes", "select", "forecasts", "choices", "controls", "seal", "drive", "status"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if args.command in ("check", "prepare"):
        from .test_prospective import startup_checks
        tests = startup_checks()
        print(prepare(tests) if args.command == "prepare" else tests, flush=True)
        return
    if args.root is None or args.limit < 1:
        parser.error("Existing root and positive batch size required")
    root = args.root.resolve()
    try:
        if args.command == "drive":
            driver(root)
        elif args.command == "status":
            print(read(root / "progress.json"))
        else:
            with run_lock(root):
                config = verify(root)
                if args.command == "baselines":
                    baselines(root, config, args.limit)
                elif args.command == "screen":
                    screening(root, config)
                else:
                    plan = probe_plan(root)
                    if args.command == "probes":
                        previous.probes(root, plan, args.limit)
                        progress(root, "probe_batch_saved")
                    elif args.command == "select":
                        select(root, plan)
                    elif args.command == "forecasts":
                        previous.forecasts(root, plan, args.limit)
                        progress(root, "primary_batch_saved")
                    elif args.command == "choices":
                        choices(root, plan)
                    elif args.command == "controls":
                        controls(root, plan, args.limit)
                    else:
                        from .seal import finalize
                        finalize(root, plan)
    except BaseException:
        write_json(root / ("failure_" + TOKEN + ".json"), {"command": args.command,
            "created_utc": now(), "traceback": traceback.format_exc()})
        progress(root, "failed_preserving_records")
        raise


if __name__ == "__main__":
    main()
