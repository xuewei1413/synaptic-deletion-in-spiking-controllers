"""Sham-only E2 engineering acceptance; no treatment launch command exists."""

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
    read_json, write_json, now, new_unit, complete_unit, seal, run_lock, ensure_disk,
)
from snn_mechanism_study.experiments.e0_m1.campaign_process import process_identity, process_matches
from .storage import create_run, verify_run, prepare_snapshot, execute_case
from .reporting import audit, summarize


class Paused(Exception):
    pass


def event(root, name, **details):
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at_utc": now(), "event": name, **details}, ensure_ascii=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def update(root, state):
    state["updated_at_utc"] = now()
    write_json(root / "progress.json", state)
    (root / "progress_zh.md").write_text(
        "# E2 零删除验收进度\n\n"
        f"状态：{state['status']}。快照 {state['completed_snapshots']}/{state['planned_snapshots']}；"
        f"零删除分支 {state['completed_branches']}/{state['planned_branches']}。\n\n"
        f"当前：{state['current']}。实际删边分支：0。\n", encoding="utf-8")


def request_pause(root, after_branches=None):
    if after_branches is not None and not read_json(root / "plan.json")["development"]:
        raise ValueError("Numeric pause thresholds are for development acceptance")
    token = uuid4().hex
    write_json(root / "control_requests" / (token + ".json"), {"id": token, "after_branches": after_branches})


def check_pause(root, state):
    for path in sorted((root / "control_requests").glob("*.json")):
        request = read_json(path)
        if request["id"] in state["acknowledged_requests"]:
            continue
        if request["after_branches"] is not None and state["completed_branches"] < request["after_branches"]:
            continue
        state["acknowledged_requests"].append(request["id"])
        raise Paused()


def gate(root):
    from . import test_e2_sham
    from snn_mechanism_study.experiments.e0_m1 import test_e0_m1, test_full_e0, test_batch_campaign
    from snn_mechanism_study.experiments.e1_m1 import test_e1
    from snn_mechanism_study.experiments.e1_localization import test_localization
    from snn_mechanism_study.experiments.e1_state_metrics import test_state_metrics, test_readout_diagnostic
    modules = (test_e0_m1, test_full_e0, test_batch_campaign, test_e1, test_localization,
               test_state_metrics, test_readout_diagnostic, test_e2_sham)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    folder = new_unit(root / "startup_checks")
    (folder / "tests.txt").write_text(log.getvalue(), encoding="utf-8")
    summary = {"tests": result.testsRun, "passed": result.wasSuccessful()}
    write_json(folder / "summary.json", summary)
    seal(folder)
    if not result.wasSuccessful():
        raise RuntimeError("Sham acceptance startup tests failed")
    return summary


def run(root):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        state = read_json(root / "progress.json")
        if state["status"] in ("acceptance_completed", "development_completed"):
            audit(root, plan)
            return state
        state.update(status="running", error=None, current="startup")
        state["sessions"].append({"started_at_utc": now(), "process": process_identity(os.getpid()), "argv": sys.argv})
        update(root, state)
        started = time.perf_counter()
        event(root, "session_started", process=state["sessions"][-1]["process"])
        try:
            state["startup_tests"] = gate(root)
            state["completed_snapshots"] = sum(complete_unit(root / "snapshots" / a["id"]) is not None for a in plan["anchors"])
            state["completed_branches"] = sum(complete_unit(root / "branches" / c["id"]) is not None for c in plan["cases"])
            state["reused_snapshots_at_start"] = state["completed_snapshots"]
            state["reused_branches_at_start"] = state["completed_branches"]
            for anchor in plan["anchors"]:
                check_pause(root, state)
                ensure_disk(root, plan)
                state["current"] = "snapshot:" + anchor["id"]
                update(root, state)
                _, reused = prepare_snapshot(root, plan, anchor)
                if not reused:
                    state["completed_snapshots"] += 1
                update(root, state)
            for case in plan["cases"]:
                check_pause(root, state)
                ensure_disk(root, plan)
                state["current"] = case["id"]
                update(root, state)
                _, reused = execute_case(root, plan, case)
                if not reused:
                    state["completed_branches"] += 1
                update(root, state)
                event(root, "branch_complete", case=case["id"], reused=reused)
                print(f"{case['id']}: {state['completed_branches']}/{len(plan['cases'])}; reused={reused}", flush=True)
            check_pause(root, state)
            state["current"] = "audit"
            update(root, state)
            audited = audit(root, plan)
            folder = complete_unit(root / "analysis")
            if folder is None:
                folder = new_unit(root / "analysis")
                summary = summarize(root, plan, folder, audited)
                seal(folder)
            else:
                summary = read_json(folder / "summary.json")
            if not (root / "report_zh.md").exists():
                shutil.copy2(folder / "report_zh.md", root / "report_zh.md")
            state.update(status="development_completed" if plan["development"] else "acceptance_completed",
                         audit=audited.relative_to(root).as_posix(), report=folder.relative_to(root).as_posix(),
                         summary=summary, current=None)
        except Paused:
            state["status"] = "paused"
        except KeyboardInterrupt:
            state["status"] = "interrupted"
        except Exception:
            state.update(status="failed", error=traceback.format_exc())
            print(state["error"], flush=True)
            event(root, "failure", error=state["error"])
        state["sessions"][-1].update(finished_at_utc=now(), elapsed_seconds=time.perf_counter() - started, status=state["status"])
        update(root, state)
        event(root, "session_finished", status=state["status"])
        return state


def status(root):
    state = read_json(root / "progress.json")
    identity = state["sessions"][-1]["process"] if state["sessions"] else None
    live = process_matches(identity) if state["status"] == "running" else False
    return {**state, "worker_alive": live,
            "effective_status": "interrupted" if state["status"] == "running" and not live else state["status"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("acceptance")
    start.add_argument("--development", action="store_true")
    start.add_argument("--pause-after", type=int)
    for name in ("resume", "pause", "status", "audit"):
        sub.add_parser(name).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "acceptance":
        if args.pause_after is not None and not args.development:
            parser.error("Numeric pause thresholds are for development acceptance")
        root = create_run(args.development)
        print(str(root), flush=True)
        if args.pause_after is not None:
            request_pause(root, args.pause_after)
        state = run(root)
    else:
        root = args.directory.resolve()
        if args.command == "pause":
            request_pause(root)
            return 0
        if args.command == "audit":
            print(audit(root), flush=True)
            return 0
        state = run(root) if args.command == "resume" else status(root)
    print({"run_directory": str(root), "status": state["status"], "completed_branches": state["completed_branches"]}, flush=True)
    return int(state["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
