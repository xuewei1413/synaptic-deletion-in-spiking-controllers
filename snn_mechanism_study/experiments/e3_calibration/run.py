"""Prepare, execute, pause and verify the approved fixed-input calibration."""

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from pathlib import Path
import subprocess
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, complete_unit, new_unit, seal, read_json, now, run_lock, sha256,
)
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .storage import prepare, verify_run, execute_case
from .reporting import audit_and_analyze


def startup(root):
    unit = complete_unit(root / "startup_checks")
    if unit is not None:
        if not read_json(unit / "tests.json")["passed"]:
            raise ValueError("Startup tests failed")
        return unit
    unit = new_unit(root / "startup_checks")
    result = subprocess.run([sys.executable, "-B", "-m", "unittest",
                             "snn_mechanism_study.experiments.e3_calibration.test_calibration", "-v"],
                            cwd=PROJECT, capture_output=True, text=True, env=os.environ.copy())
    (unit / "tests.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    write_json(unit / "tests.json", {"passed": result.returncode == 0, "returncode": result.returncode,
               "scope": "18 test methods including all 66 scalar operations and fixed-input quality cases"})
    if result.returncode:
        raise RuntimeError("Startup tests failed; inspect tests.txt")
    seal(unit)
    return unit


def execute(root, limit=None):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        before = {c["id"]: complete_unit(root / "branches" / c["id"]) for c in plan["cases"]}
        state = read_json(root / "progress.json")
        if state["status"] == "calibration_completed":
            print({"already_completed": True, "branches": len(before)}, flush=True)
            return
        test_unit = startup(root)
        if state["sessions"] and state["sessions"][-1].get("finished_at_utc") is None:
            state["sessions"][-1].update(status="interrupted_before_current_session")
        session = {"id": uuid4().hex, "started_at_utc": now(), "pid": os.getpid(), "argv": sys.argv,
                   "reused_complete_branches": sum(u is not None for u in before.values()),
                   "new_branches": 0, "branch_limit": limit,
                   "completed_before_sha256": {k: sha256(v / "completion.json") for k, v in before.items() if v is not None}}
        state["sessions"].append(session)
        state.update(status="running", error=None, startup_unit=test_unit.relative_to(root).as_posix())
        started, new_count = time.perf_counter(), 0
        acknowledged = set(state.get("acknowledged_pause", []))
        outcome = "checkpointed"
        try:
            for case in plan["cases"]:
                if before[case["id"]] is not None:
                    continue
                requests = sorted(root.glob("control_requests/pause_*.json"))
                pending = [p for p in requests if p.name not in acknowledged]
                if pending:
                    acknowledged.update(p.name for p in pending)
                    outcome = "paused"
                    break
                if limit is not None and new_count >= limit:
                    break
                state.update(current=case["id"], updated_at_utc=now())
                write_json(root / "progress.json", state)
                unit, reused = execute_case(root, plan, case)
                before[case["id"]] = unit
                new_count += int(not reused)
                session["new_branches"] = new_count
                state.update(completed_branches=sum(u is not None for u in before.values()), current=None,
                             updated_at_utc=now())
                write_json(root / "progress.json", state)
                if state["completed_branches"] % 32 == 0 or state["completed_branches"] == 264:
                    print({"completed": state["completed_branches"], "planned": 264}, flush=True)
            if all(u is not None for u in before.values()):
                verify_run(root)
                analysis = audit_and_analyze(root, plan)
                state.update(analysis=analysis.relative_to(root).as_posix(),
                             audit=complete_unit(root / "audit").relative_to(root).as_posix())
                outcome = "calibration_completed"
            for key, expected in session["completed_before_sha256"].items():
                if sha256(before[key] / "completion.json") != expected:
                    raise ValueError("Completed branch changed during resume")
            state.update(status=outcome, current=None, acknowledged_pause=sorted(acknowledged))
        except Exception:
            outcome = "failed"
            state.update(status=outcome, error=traceback.format_exc())
            raise
        finally:
            session.update(finished_at_utc=now(), elapsed_seconds=time.perf_counter() - started, status=outcome,
                           resumed_units_unchanged=all(sha256(before[k] / "completion.json") == h
                                                       for k, h in session["completed_before_sha256"].items()))
            state["updated_at_utc"] = now()
            write_json(root / "progress.json", state)
        print({"status": outcome, "completed": state["completed_branches"], "new_branches": new_count}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("selftest")
    for name in ("execute", "verify", "pause"):
        sub = commands.add_parser(name)
        sub.add_argument("directory", type=Path)
        if name == "execute":
            sub.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(), flush=True)
    elif args.command == "selftest":
        result = subprocess.run([sys.executable, "-B", "-m", "unittest",
                                 "snn_mechanism_study.experiments.e3_calibration.test_calibration", "-v"], cwd=PROJECT)
        raise SystemExit(result.returncode)
    elif args.command == "execute":
        if args.limit is not None and args.limit <= 0:
            parser.error("--limit must be positive")
        execute(args.directory, args.limit)
    elif args.command == "verify":
        plan = verify_run(args.directory.resolve())
        for name in ("startup_checks", "audit", "analysis"):
            complete_unit(args.directory / name)
        print({"passed": True, "complete_branches": sum(complete_unit(args.directory / "branches" / c["id"]) is not None for c in plan["cases"])}, flush=True)
    elif args.command == "pause":
        request = args.directory / "control_requests" / ("pause_" + uuid4().hex + ".json")
        write_json(request, {"requested_at_utc": now(), "stop_at": "next complete branch boundary"})
        print(request, flush=True)


if __name__ == "__main__":
    main()
