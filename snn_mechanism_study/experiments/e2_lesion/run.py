"""Prepare, engineer-check, or explicitly start the frozen E2 deletion pilot."""

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import io
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import unittest
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    read_json, write_json, now, new_unit, complete_unit, seal, run_lock,
)
from snn_mechanism_study.experiments.e0_m1.campaign_process import process_identity, process_matches
from snn_mechanism_study.experiments.e2_m1.run import event, gate as sham_gate, Paused, check_pause
from snn_mechanism_study.experiments.e2_m1.storage import prepare_snapshot
from .storage import create_run, verify_run, execute_case
from .reporting import audit, summarize


def update(root, state):
    state["updated_at_utc"] = now()
    write_json(root / "progress.json", state)
    (root / "progress_zh.md").write_text(
        "# E2 删边入口进度\n\n"
        f"状态：{state['status']}。快照 {state['completed_snapshots']}/{state['planned_snapshots']}；"
        f"分支 {state['completed_branches']}/{state['planned_branches']}。\n\n"
        f"当前：{state['current']}。恢复以完整分支为单位。\n", encoding="utf-8")


def request_pause(root, after_branches=None):
    if after_branches is not None and not read_json(root / "plan.json")["engineering_acceptance_only"]:
        raise ValueError("Numeric pause thresholds are engineering fixtures only")
    token = uuid4().hex
    write_json(root / "control_requests" / (token + ".json"), {"id": token, "after_branches": after_branches})


def storage_required(plan, completed):
    # Includes dense records, all-window states, paired curves and metadata allowance.
    raw = 0
    for case in plan["cases"]:
        if case["id"] in completed:
            continue
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        n = 6 if case["mode"] == "fixed_input" else 500 - anchor["completed_environment_steps"]
        dense = n if case["mode"] == "fixed_input" else min(100, n)
        raw += n * 18000 + dense * 70000
    return max(plan["minimum_free_bytes"], int(raw * 1.5) + 1024 ** 3)


def ensure_space(root, plan, completed):
    required = storage_required(plan, completed)
    free = shutil.disk_usage(root).free
    if free < required:
        raise Paused(f"Storage requires {required} free bytes, found {free}")
    return {"required_free_bytes": required, "actual_free_bytes": free}


def gate(root):
    from . import test_lesion
    legacy = sham_gate(root)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_lesion)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    unit = new_unit(root / "startup_checks")
    (unit / "tests.txt").write_text(log.getvalue(), encoding="utf-8")
    summary = {"passed": result.wasSuccessful(), "legacy_tests": legacy["tests"],
               "lesion_tests": result.testsRun, "total_tests": legacy["tests"] + result.testsRun}
    write_json(unit / "summary.json", summary)
    seal(unit)
    if not result.wasSuccessful():
        raise RuntimeError("Deletion entry startup tests failed")
    return summary


def run(root, allow_pilot=False):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        state = read_json(root / "progress.json")
        if not plan["engineering_acceptance_only"] and complete_unit(root / "launch_authorization") is None:
            if not allow_pilot:
                raise ValueError("Prepared pilot requires explicit --confirm-pilot")
            unit = new_unit(root / "launch_authorization")
            write_json(unit / "operator_start.json", {"at_utc": now(), "argv": sys.argv,
                       "explicit_pilot_start": True, "engineering_data_imported": False})
            seal(unit)
        if state["status"] in ("acceptance_completed", "pilot_completed"):
            audit(root)
            return state
        state.update(status="running", error=None, current="startup")
        state["sessions"].append({"started_at_utc": now(), "process": process_identity(os.getpid()), "argv": sys.argv})
        update(root, state)
        started = time.perf_counter()
        event(root, "session_started", process=state["sessions"][-1]["process"])
        try:
            state["startup_tests"] = gate(root)
            state["completed_snapshots"] = sum(complete_unit(root / "snapshots" / a["id"]) is not None for a in plan["anchors"])
            completed = {c["id"] for c in plan["cases"] if complete_unit(root / "branches" / c["id"]) is not None}
            state["completed_branches"] = len(completed)
            state["reused_snapshots_at_start"] = state["completed_snapshots"]
            state["reused_branches_at_start"] = len(completed)
            state["storage_check"] = ensure_space(root, plan, completed)
            for anchor in plan["anchors"]:
                check_pause(root, state)
                state["current"] = "snapshot:" + anchor["id"]
                update(root, state)
                _, reused = prepare_snapshot(root, plan, anchor)
                if not reused:
                    state["completed_snapshots"] += 1
                update(root, state)
            for case in plan["cases"]:
                check_pause(root, state)
                ensure_space(root, plan, completed)
                state["current"] = case["id"]
                update(root, state)
                _, reused = execute_case(root, plan, case)
                completed.add(case["id"])
                state["completed_branches"] = len(completed)
                update(root, state)
                event(root, "branch_complete", case=case["id"], reused=reused)
                print(f"{case['id']}: {len(completed)}/{len(plan['cases'])}; reused={reused}", flush=True)
            check_pause(root, state)
            state["current"] = "audit"
            update(root, state)
            audited = audit(root)
            analysis = summarize(root, plan, audited)
            if not (root / "report_zh.md").exists():
                shutil.copy2(analysis / "report_zh.md", root / "report_zh.md")
            state.update(status="acceptance_completed" if plan["engineering_acceptance_only"] else "pilot_completed",
                         current=None, audit=audited.relative_to(root).as_posix(),
                         analysis=analysis.relative_to(root).as_posix(), summary=read_json(analysis / "summary.json"))
        except Paused as exc:
            state.update(status="paused", pause_reason=str(exc) or "operator_request")
        except KeyboardInterrupt:
            state["status"] = "interrupted"
        except Exception:
            state.update(status="failed", error=traceback.format_exc())
            event(root, "failure", error=state["error"])
            print(state["error"], flush=True)
        state["sessions"][-1].update(finished_at_utc=now(), elapsed_seconds=time.perf_counter() - started, status=state["status"])
        update(root, state)
        event(root, "session_finished", status=state["status"])
        return state


def status(root):
    state = read_json(root / "progress.json")
    identity = state["sessions"][-1]["process"] if state["sessions"] else None
    live = process_matches(identity) if state["status"] == "running" else False
    return {"status": "interrupted" if state["status"] == "running" and not live else state["status"],
            "recorded_status": state["status"], "worker_alive": live,
            "completed_snapshots": state["completed_snapshots"], "planned_snapshots": state["planned_snapshots"],
            "completed_branches": state["completed_branches"], "planned_branches": state["planned_branches"],
            "current": state["current"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("--engineering-run", type=Path, required=True)
    sub.add_parser("acceptance").add_argument("--pause-after", type=int)
    start = sub.add_parser("start")
    start.add_argument("directory", type=Path)
    start.add_argument("--confirm-pilot", action="store_true", required=True)
    for name in ("resume", "pause", "status", "audit"):
        sub.add_parser(name).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        root = create_run(engineering_run=args.engineering_run)
        print(json.dumps({"directory": str(root), **status(root)}, ensure_ascii=True), flush=True)
        return 0
    if args.command == "acceptance":
        root = create_run(engineering=True)
        print(str(root), flush=True)
        if args.pause_after is not None:
            request_pause(root, args.pause_after)
        state = run(root)
    else:
        root = args.directory.resolve()
        if args.command == "pause":
            request_pause(root)
            return 0
        if args.command == "status":
            print(json.dumps(status(root), ensure_ascii=True), flush=True)
            return 0
        if args.command == "audit":
            print(str(audit(root)), flush=True)
            return 0
        state = run(root, allow_pilot=args.command == "start" and args.confirm_pilot)
    print(json.dumps({"directory": str(root), **status(root)}, ensure_ascii=True), flush=True)
    return int(state["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
