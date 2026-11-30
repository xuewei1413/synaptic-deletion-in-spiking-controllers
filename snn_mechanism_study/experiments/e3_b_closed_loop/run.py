"""Freeze and execute the authorized 104 autonomous closed-loop branches."""

import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import argparse
from pathlib import Path
import subprocess
import sys
import time
import traceback
import unittest
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import PROJECT,now,read_json,sha256,complete_unit,new_unit,seal,run_lock
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .storage import prepare,verify_run,execute_case
from .reporting import audit_and_analyze

TESTS=("snn_mechanism_study.experiments.e3_b_pilot.test_pilot","snn_mechanism_study.experiments.e3_b_closed_loop.test_closed_loop")


def startup(root):
    previous=complete_unit(root/"startup_checks")
    if previous is not None:
        if not read_json(previous/"tests.json")["passed"]:
            raise ValueError("Startup checks failed")
        return previous
    unit=new_unit(root/"startup_checks")
    count=unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
    result=subprocess.run([sys.executable,"-B","-m","unittest",*TESTS,"-v"],cwd=PROJECT,capture_output=True,
                          text=True,encoding="utf-8",env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    (unit/"tests.txt").write_text(result.stdout+result.stderr,encoding="utf-8")
    write_json(unit/"tests.json",{"passed":result.returncode==0,"returncode":result.returncode,"test_methods":count,
               "scope":"native hidden scalar checks plus environment cloning, own feedback, termination, prefix, recording and readout"})
    if result.returncode:
        raise RuntimeError("Startup checks failed")
    seal(unit)
    return unit


def execute(root,limit=None):
    root=root.resolve()
    with run_lock(root):
        plan=verify_run(root)
        completed={c["id"]:complete_unit(root/"branches"/c["id"]) for c in plan["cases"]}
        state=read_json(root/"progress.json")
        if state["status"]=="closed_loop_completed":
            print({"already_completed":True,"branches":104},flush=True)
            return
        tests=startup(root)
        if state["sessions"] and state["sessions"][-1].get("finished_at_utc") is None:
            state["sessions"][-1]["status"]="interrupted_before_current_session"
        session={"id":uuid4().hex,"pid":os.getpid(),"argv":sys.argv,"started_at_utc":now(),"branch_limit":limit,
                 "new_branches":0,"reused_complete_branches":sum(u is not None for u in completed.values()),
                 "completed_before_sha256":{k:sha256(v/"completion.json") for k,v in completed.items() if v is not None}}
        state["sessions"].append(session)
        state.update(status="running",error=None,startup_unit=tests.relative_to(root).as_posix())
        acknowledged=set(state.get("acknowledged_pause",[]))
        start,outcome,count=time.perf_counter(),"checkpointed",0
        try:
            for case in plan["cases"]:
                if completed[case["id"]] is not None:
                    continue
                pending=[p for p in root.glob("control_requests/pause_*.json") if p.name not in acknowledged]
                if pending:
                    acknowledged.update(p.name for p in pending);outcome="paused";break
                if limit is not None and count>=limit:
                    break
                state.update(current=case["id"],updated_at_utc=now())
                write_json(root/"progress.json",state)
                completed[case["id"]]=execute_case(root,plan,case)
                count+=1;session["new_branches"]=count
                state.update(completed_branches=sum(v is not None for v in completed.values()),current=None,updated_at_utc=now())
                write_json(root/"progress.json",state)
                if state["completed_branches"]%8==0 or state["completed_branches"]==104:
                    print({"completed":state["completed_branches"],"planned":104},flush=True)
            if all(v is not None for v in completed.values()):
                verify_run(root)
                analysis=audit_and_analyze(root,plan)
                state.update(analysis=analysis.relative_to(root).as_posix(),audit=complete_unit(root/"audit").relative_to(root).as_posix())
                outcome="closed_loop_completed"
            for k,h in session["completed_before_sha256"].items():
                if sha256(completed[k]/"completion.json")!=h:
                    raise ValueError("Completed branch changed during resume")
            state.update(status=outcome,current=None,acknowledged_pause=sorted(acknowledged))
        except Exception:
            outcome="failed";state.update(status=outcome,error=traceback.format_exc());raise
        finally:
            session.update(finished_at_utc=now(),elapsed_seconds=time.perf_counter()-start,status=outcome,
                           resumed_units_unchanged=all(sha256(completed[k]/"completion.json")==h for k,h in session["completed_before_sha256"].items()))
            state["updated_at_utc"]=now();write_json(root/"progress.json",state)
        print({"status":outcome,"completed":state["completed_branches"],"new_branches":count},flush=True)


def verify(root):
    root=root.resolve();plan=verify_run(root);state=read_json(root/"progress.json")
    for category in ("startup_checks","audit","analysis"):
        complete_unit(root/category)
    count=sum(complete_unit(root/"branches"/c["id"]) is not None for c in plan["cases"])
    failures=list(root.glob("branches/*/attempt_*/failure.json"))
    if failures:
        raise ValueError("Failed unit requires review")
    if state["status"]=="closed_loop_completed" and (count!=104 or any(complete_unit(root/k) is None for k in ("startup_checks","audit","analysis"))):
        raise ValueError("Incomplete completion status")
    result={"passed":True,"status":state["status"],"completed_branches":count,"failures":len(failures),
            "plan_sha256":sha256(root/"plan.json"),"manifest_sha256":sha256(root/"manifest.json"),
            "all_sessions_resumed_units_unchanged":all(s.get("resumed_units_unchanged",False) for s in state["sessions"]),"checked_at_utc":now()}
    unit=new_unit(root/"verification");write_json(unit/"verification.json",result);seal(unit)
    print({**result,"verification_unit":unit.relative_to(root).as_posix()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("prepare");commands.add_parser("selftest")
    for name in ("execute","verify","pause"):
        p=commands.add_parser(name);p.add_argument("directory",type=Path)
        if name=="execute":p.add_argument("--limit",type=int)
    args=parser.parse_args()
    if args.command=="prepare":print(prepare(),flush=True)
    elif args.command=="selftest":
        raise SystemExit(subprocess.run([sys.executable,"-B","-m","unittest",*TESTS,"-v"],cwd=PROJECT).returncode)
    elif args.command=="execute":
        if args.limit is not None and args.limit<=0:parser.error("--limit must be positive")
        execute(args.directory,args.limit)
    elif args.command=="verify":verify(args.directory)
    else:
        path=args.directory/"control_requests"/("pause_"+uuid4().hex+".json")
        write_json(path,{"requested_at_utc":now(),"stop_at":"next complete branch boundary"});print(path,flush=True)


if __name__=="__main__":main()
