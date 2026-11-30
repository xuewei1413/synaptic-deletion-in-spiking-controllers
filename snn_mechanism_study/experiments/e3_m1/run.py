"""Freeze, engineering-check, prepare, or explicitly launch E3-A."""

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
    read_json, now, new_unit, complete_unit, seal, run_lock, sha256,
)
from snn_mechanism_study.experiments.e0_m1.campaign_process import process_identity, process_matches
from snn_mechanism_study.experiments.e2_m1.run import event, gate as legacy_gate, Paused, check_pause
from snn_mechanism_study.experiments.e2_m1.storage import prepare_snapshot
from .design import freeze
from .storage import create_run, verify_run, execute_case
from .reporting import audit, summarize
from .io import write_json


def update(root, state):
    state["updated_at_utc"] = now()
    write_json(root / "progress.json", state)
    (root / "progress_zh.md").write_text(
        f"# E3-A 运行进度\n\n状态：{state['status']}。起点 {state['completed_snapshots']}/{state['planned_snapshots']}；"
        f"分支 {state['completed_branches']}/{state['planned_branches']}。\n\n"
        f"当前：{state['current']}。恢复以完整分支为单位。\n", encoding="utf-8")


def request_pause(root, after_branches=None):
    if after_branches is not None and not read_json(root / "plan.json")["engineering_acceptance_only"]:
        raise ValueError("Numeric pause fixture is engineering-only")
    token = uuid4().hex
    write_json(root / "control_requests" / (token + ".json"), {"id": token, "after_branches": after_branches})


def require_launch(root, plan, confirm=False):
    if plan["engineering_acceptance_only"]:
        return
    unit = complete_unit(root / "launch_authorization")
    expected = {"plan_sha256": sha256(root / "plan.json"), "manifest_sha256": sha256(root / "manifest.json")}
    if unit is None:
        if not confirm:
            raise ValueError("Development launch requires explicit start --confirm-development; resume cannot authorize it")
        unit = new_unit(root / "launch_authorization")
        write_json(unit / "operator_start.json", {**expected, "created_at_utc": now(), "argv": sys.argv,
                   "explicit_development_start": True, "engineering_trajectories_imported": False})
        seal(unit)
    info = read_json(unit / "operator_start.json")
    if not info["explicit_development_start"] or any(info[k] != v for k, v in expected.items()):
        raise ValueError("Launch authorization differs from this prepared run")


def gate(root):
    from . import test_e3
    from snn_mechanism_study.experiments.e2_lesion import test_lesion, test_feedback
    old = legacy_gate(root)
    modules = (test_lesion, test_feedback, test_e3)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    unit = new_unit(root / "startup_checks")
    (unit / "tests.txt").write_text(output.getvalue(), encoding="utf-8")
    info = {"passed": result.wasSuccessful(), "legacy_tests": old["tests"],
            "additional_tests": result.testsRun, "total_tests": old["tests"] + result.testsRun}
    write_json(unit / "summary.json", info)
    seal(unit)
    if not result.wasSuccessful():
        raise RuntimeError("E3 startup checks failed")
    return info


def required_space(plan, completed):
    total = 0
    for case in plan["cases"]:
        if case["id"] in completed:
            continue
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        windows = 6 if case["mode"] == "fixed_input" else 500 - anchor["completed_environment_steps"]
        total += windows * 18000 + min(windows, 100) * 70000
    return max(plan["minimum_free_bytes"], int(total * 1.5) + 1024**3)


def run(root, confirm=False):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        require_launch(root, plan, confirm)
        state = read_json(root / "progress.json")
        if state["status"] in ("acceptance_completed", "development_completed"):
            audit(root)
            return state
        state.update(status="running", current="startup", error=None)
        state["sessions"].append({"started_at_utc": now(), "process": process_identity(os.getpid()), "argv": sys.argv})
        started = time.perf_counter()
        update(root, state)
        event(root, "session_started", process=state["sessions"][-1]["process"])
        try:
            state["startup_tests"] = gate(root)
            completed = {c["id"] for c in plan["cases"] if complete_unit(root / "branches" / c["id"]) is not None}
            state["completed_branches"] = len(completed)
            state["completed_snapshots"] = sum(complete_unit(root / "snapshots" / a["id"]) is not None for a in plan["anchors"])
            state["reused_branches_at_start"] = len(completed)
            for anchor in plan["anchors"]:
                check_pause(root, state)
                if shutil.disk_usage(root).free < required_space(plan, completed):
                    raise Paused("Insufficient disk space for remaining records")
                state["current"] = "snapshot:" + anchor["id"]
                update(root, state)
                _, reused = prepare_snapshot(root, plan, anchor)
                if not reused:
                    state["completed_snapshots"] += 1
                update(root, state)
            for case in plan["cases"]:
                check_pause(root, state)
                if shutil.disk_usage(root).free < required_space(plan, completed):
                    raise Paused("Insufficient disk space for remaining records")
                state["current"] = case["id"]
                update(root, state)
                _, reused = execute_case(root, plan, case)
                completed.add(case["id"])
                state["completed_branches"] = len(completed)
                update(root, state)
                event(root, "branch_complete", case=case["id"], reused=reused)
                print(f"{len(completed)}/{len(plan['cases'])} {case['id']} reused={reused}", flush=True)
            check_pause(root, state)
            state["current"] = "saved_file_audit"
            update(root, state)
            audited = audit(root)
            analysis = summarize(root, plan, audited)
            shutil.copy2(analysis / "report_zh.md", root / "report_zh.md")
            state.update(status="acceptance_completed" if plan["engineering_acceptance_only"] else "development_completed",
                         current=None, audit=audited.relative_to(root).as_posix(), analysis=analysis.relative_to(root).as_posix())
        except Paused as exc:
            state.update(status="paused", pause_reason=str(exc) or "operator_request")
        except KeyboardInterrupt:
            state["status"] = "interrupted"
        except Exception:
            state.update(status="failed", error=traceback.format_exc())
            print(state["error"], flush=True)
        state["sessions"][-1].update(finished_at_utc=now(), elapsed_seconds=time.perf_counter() - started, status=state["status"])
        update(root, state)
        event(root, "session_finished", status=state["status"])
        return state


def status(root):
    state = read_json(root / "progress.json")
    identity = state["sessions"][-1]["process"] if state["sessions"] else None
    alive = process_matches(identity) if state["status"] == "running" else False
    return {"recorded_status": state["status"], "worker_alive": alive,
            "status": "interrupted" if state["status"] == "running" and not alive else state["status"],
            **{k: state[k] for k in ("completed_snapshots", "planned_snapshots", "completed_branches", "planned_branches", "current")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    commands.add_parser("acceptance").add_argument("--pause-after", type=int)
    commands.add_parser("prepare").add_argument("--engineering-run", type=Path, required=True)
    start = commands.add_parser("start")
    start.add_argument("directory", type=Path)
    start.add_argument("--confirm-development", action="store_true", required=True)
    for name in ("resume", "pause", "status", "audit"):
        commands.add_parser(name).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        print(str(freeze()), flush=True)
        return 0
    if args.command == "prepare":
        root = create_run(False, args.engineering_run)
        print(json.dumps({"directory": str(root), **status(root)}, ensure_ascii=True), flush=True)
        return 0
    if args.command == "acceptance":
        root = create_run(True)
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
        state = run(root, confirm=args.command == "start" and args.confirm_development)
    print(json.dumps({"directory": str(root), **status(root)}, ensure_ascii=True), flush=True)
    return int(state["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
