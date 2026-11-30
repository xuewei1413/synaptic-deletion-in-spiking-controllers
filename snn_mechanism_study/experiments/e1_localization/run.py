"""Execute the approved localization supplement in resumable, paired units."""

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import io
import json
from pathlib import Path
import sys
import time
import traceback
import unittest
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, np, now, read_json, write_json, npz, new_unit, complete_unit, seal, run_lock,
    ensure_disk, scaffold, load_encoder,
)
from .storage import create_run, verify_run, load_anchor, load_network, load_old_probe
from .kernel import simulate_case, CONDITIONS
from .analysis import analyze


class Paused(Exception):
    pass


def event(root, kind, **details):
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at_utc": now(), "event": kind, **details}, ensure_ascii=True)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def update(root, state):
    state["updated_at_utc"] = now()
    write_json(root / "progress.json", state)
    lines = ["# E1 定位补充实验进度", "", f"状态：{state['status']}。",
        f"完成单元：{state['completed_cases']}/{state['planned_cases']}；其中缺失：{state['missing_cases']}。",
        f"当前批次：{state['current_batch']}；当前单元：{state['current_case']}。", "",
        "| 批次 | 状态 |", "| --- | --- |"]
    for batch, status in state["batches"].items(): lines.append(f"| {batch} | {status} |")
    if state.get("report"):
        lines += ["", f"[中文报告]({(root / state['report'] / 'report_zh.md').as_posix()})"]
    if state.get("error"):
        lines += ["", "错误记录见 progress.json 和事件日志；原始尝试保留。"]
    (root / "progress_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def request_pause(root, after_cases=None):
    if after_cases is not None and not read_json(root / "plan.json")["development"]:
        raise ValueError("Numeric pause thresholds are for development acceptance only")
    token = uuid4().hex
    write_json(root / "control_requests" / (token+".json"), {"id": token, "after_cases": after_cases})


def check_pause(root, state):
    for path in sorted((root / "control_requests").glob("*.json")):
        item = read_json(path)
        if item["id"] in state["acknowledged_requests"]:
            continue
        if item["after_cases"] is not None and state["completed_cases"] < item["after_cases"]:
            continue
        state["acknowledged_requests"].append(item["id"])
        raise Paused()


def gate(root):
    from . import test_localization
    from snn_mechanism_study.experiments.e1_m1 import test_e1
    from snn_mechanism_study.experiments.e0_m1 import test_e0_m1, test_full_e0, test_batch_campaign
    modules = (test_e0_m1, test_full_e0, test_batch_campaign, test_e1, test_localization)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    folder = new_unit(root / "startup_checks")
    (folder / "tests.txt").write_text(log.getvalue(), encoding="utf-8")
    summary = {"tests": result.testsRun, "passed": result.wasSuccessful()}
    write_json(folder / "summary.json", summary)
    seal(folder)
    if not summary["passed"]:
        raise RuntimeError("Startup tests failed; no localization units executed")
    return folder, summary


def execute_case(root, plan, case, encoder):
    parent = root / "units" / case["id"]
    existing = complete_unit(parent)
    if existing is not None:
        if read_json(existing / "case.json") != case:
            raise ValueError("Case identity changed")
        return existing, True
    failures = list(parent.glob("attempt_*/failure.json"))
    if failures:
        raise ValueError("Review prior quality failure before a new attempt: " + str(failures[0]))
    ensure_disk(root, plan)
    folder = new_unit(parent)
    started = time.perf_counter()
    write_json(folder / "case.json", case)
    try:
        anchor = load_anchor(case["record"])
        if anchor is None:
            quality = {"passed": True, "available": False, "reason": "Recorded episode lacks the fixed six-window interval"}
        else:
            old_probe = load_old_probe(case["old_probe"])
            if case["input_mode"] == "constant" and old_probe is None:
                raise ValueError("Missing original constant-input reference")
            inputs, results = simulate_case(anchor, scaffold(case["network_seed"]), load_network(case["network"]),
                encoder, case["phase"], case["input_mode"], old_probe)
            npz(folder / "inputs.npz", **inputs)
            npz(folder / "responses.npz", **results)
            quality = {"passed": True, "available": True, "branch_count": len(CONDITIONS),
                "continuation_internal_steps": results["v_post"].shape[1], "unmodified_source_match": True,
                "prefix_state_preserved": True, "matched_voltage_budgets_equal": True,
                "environment_advanced": False, "formal_confirmation": False}
        write_json(folder / "quality.json", quality)
        write_json(folder / "runtime.json", {"elapsed_seconds": time.perf_counter()-started})
        seal(folder)
    except Exception as exc:
        write_json(folder / "failure.json", {"error": traceback.format_exc(), "quality_failed": isinstance(exc, AssertionError), "execution_failed": True})
        raise
    return folder, False


def run(root):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        state = read_json(root / "progress.json")
        if state["status"] in ("completed", "completed_with_missing", "development_completed"):
            complete_unit(root / "analysis")
            return state
        state.update(status="running", error=None)
        state["sessions"].append({"started_at_utc": now(), "pid": os.getpid(), "argv": sys.argv})
        update(root, state)
        event(root, "session_started", pid=os.getpid())
        try:
            folder, tests = gate(root)
            state["startup_checks"] = folder.relative_to(root).as_posix()
            state["startup_test_summary"] = tests
            state["completed_cases"] = 0
            state["missing_cases"] = 0
            reused = 0
            for case in plan["cases"]:
                folder = complete_unit(root / "units" / case["id"])
                if folder is not None:
                    state["completed_cases"] += 1
                    state["missing_cases"] += int(not read_json(folder / "quality.json")["available"])
                    reused += 1
            state["reused_at_start"] = reused
            update(root, state)
            encoder = load_encoder(PROJECT / plan["normalization"])
            indexed = {case["id"]: case for case in plan["cases"]}
            for batch in plan["batches"]:
                state["current_batch"] = batch["id"]
                state["batches"][batch["id"]] = "running"
                update(root, state)
                for case_id in batch["case_ids"]:
                    check_pause(root, state)
                    state["current_case"] = case_id
                    update(root, state)
                    folder, reused = execute_case(root, plan, indexed[case_id], encoder)
                    if not reused:
                        state["completed_cases"] += 1
                        state["missing_cases"] += int(not read_json(folder / "quality.json")["available"])
                    update(root, state)
                    event(root, "case_complete", case=case_id, reused=reused)
                state["batches"][batch["id"]] = "completed"
                update(root, state)
                event(root, "batch_complete", batch=batch["id"])
                print(json.dumps({"batch": batch["id"], "completed_cases": state["completed_cases"]}), flush=True)
            check_pause(root, state)
            state["current_case"] = None
            state["current_batch"] = "analysis"
            update(root, state)
            folder = complete_unit(root / "analysis")
            if folder is None:
                folder = new_unit(root / "analysis")
                summary = analyze(root, folder, plan)
                seal(folder)
            else:
                summary = read_json(folder / "summary.json")
            state["report"] = folder.relative_to(root).as_posix()
            state["summary"] = {k: summary[k] for k in ("planned_cases", "measured_cases", "missing_cases", "measured_branches")}
            state["status"] = "development_completed" if plan["development"] else ("completed_with_missing" if state["missing_cases"] else "completed")
            state["current_batch"] = "finished"
        except Paused:
            state["status"] = "paused"
        except KeyboardInterrupt:
            state["status"] = "interrupted"
        except Exception:
            state["status"] = "failed"
            state["error"] = traceback.format_exc()
            event(root, "execution_failed", error=state["error"])
            print(state["error"], flush=True)
        state["sessions"][-1].update(finished_at_utc=now(), status=state["status"])
        update(root, state)
        event(root, "session_finished", status=state["status"])
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--development", action="store_true")
    start.add_argument("--pause-after", type=int)
    for name in ("resume", "status", "pause"):
        command = sub.add_parser(name)
        command.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "start":
        if args.pause_after is not None and not args.development:
            parser.error("A numeric pause threshold is for development only")
        root = create_run(args.development)
        print(json.dumps({"run_directory": str(root)}, ensure_ascii=True), flush=True)
        if args.pause_after is not None: request_pause(root, args.pause_after)
        state = run(root)
    else:
        root = args.directory.resolve()
        if args.command == "pause":
            request_pause(root)
            print(json.dumps({"pause_requested": True}))
            return 0
        state = run(root) if args.command == "resume" else read_json(root / "progress.json")
    print(json.dumps({"run_directory": str(root), **state}, ensure_ascii=True, indent=2), flush=True)
    return 1 if state["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
