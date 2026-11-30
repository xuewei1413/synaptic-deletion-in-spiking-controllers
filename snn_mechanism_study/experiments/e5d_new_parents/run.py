"""One resumable authorized schedule from new training through sealed native testing."""

import argparse
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback
from .storage import (PROJECT,TOKEN,read,sha,write_json,complete,save_unit,now,count,space,
    prepare,verify,progress)
from . import setup,predict,truth
from ..e6_new_networks.training import train
from ..e0_m1.full_io import run_lock


def next_phase(root):
    tg = complete(root/"training_gate")
    if tg is None:
        return "train"
    if read(tg/"gate.json")["status"]!="eligible_networks_frozen":
        return "insufficient"
    for marker,phase in (("inventory","inventory"),("original_gate","originals"),("contexts","contexts"),
            ("baseline_gate","baselines"),("screening","screen"),("probe_gate","probes"),
            ("shortlist","select"),("forecast_gate","forecasts"),("choices","choices"),
            ("prediction_gate","controls"),("prediction_delivery","seal"),("truth_gate","truth"),
            ("delivery","score")):
        if complete(root/marker) is None:
            return phase
    return "completed"


def worker(root,command,limit):
    cfg = verify(root)
    if command in ("baselines","screen","probes","select","forecasts","choices","controls","seal"):
        assert count(root,"truth")==0,"No new model forecasts after native truth exists"
    if command=="train":
        if complete(root/"checkpoints/training"):
            predict.checkpoint(root,"training",[],1)
        train(root,cfg,limit)
        paths = sorted((root/"training").glob("*/generations/*/attempt_*/completion.json"))
        if len(paths)==1 and not complete(root/"checkpoints/training"):
            predict.checkpoint(root,"training",paths,1)
    elif command=="inventory":
        setup.inventory(root,cfg)
    elif command=="originals":
        setup.originals(root,setup.inventory(root,cfg),limit)
    elif command=="contexts":
        setup.contexts(root,setup.inventory(root,cfg))
    elif command=="baselines":
        predict.baselines(root,read(root/"context_plan.json"),limit)
    elif command=="screen":
        predict.screening(root,read(root/"context_plan.json"))
    elif command=="truth":
        truth.work(root,limit)
    elif command=="score":
        from .analysis import finalize
        finalize(root,cfg)
    else:
        plan = read(root/"plan.json")
        if command=="probes":
            predict.probes_and_forecasts.probes(root,plan,limit)
        elif command=="select":
            predict.select(root,plan)
        elif command=="forecasts":
            predict.probes_and_forecasts.forecasts(root,plan,limit)
        elif command=="choices":
            predict.choices(root,plan)
        elif command=="controls":
            predict.controls(root,plan,limit)
        elif command=="seal":
            predict.seal(root,plan)
        else:
            raise ValueError(command)
    progress(root,"completed" if complete(root/"delivery") else "batch_saved",last_phase=command)


def drive(root):
    (root/"driver_lock").mkdir(exist_ok=True)
    with run_lock(root/"driver_lock"):
        verify(root,historical=True)
        while True:
            if (root/"STOP").exists():
                progress(root,"stopped_at_batch_boundary")
                return
            phase = next_phase(root)
            if phase=="completed":
                verify(root,historical=True)
                progress(root,"completed")
                write_json(root/"driver.json",{"status":"completed","pid":os.getpid(),"updated_utc":now()})
                return
            if phase=="insufficient":
                gate = read(complete(root/"training_gate")/"gate.json")
                save_unit(root/"insufficient_delivery",{"result.json":{"completed_with_insufficient_networks":True,
                    "training_gate":gate,"no_extra_attempts_or_native_testing":True,"created_utc":now()}})
                progress(root,"insufficient_eligible_networks_no_automatic_extension")
                write_json(root/"driver.json",{"status":"insufficient_eligible_networks","pid":os.getpid(),"updated_utc":now()})
                return
            space(root)
            first_generation = not list((root/"training").glob("*/generations/*/attempt_*/completion.json"))
            limit = 1 if phase=="train" and first_generation else 4
            proc = subprocess.Popen([sys.executable,"-m","snn_mechanism_study.experiments.e5d_new_parents.run",
                phase,"--root",str(root),"--limit",str(limit)],cwd=PROJECT)
            write_json(root/"driver.json",{"status":"running","phase":phase,"pid":os.getpid(),
                "worker_pid":proc.pid,"updated_utc":now()})
            while proc.poll() is None:
                progress(root,phase,worker_pid=proc.pid,driver_pid=os.getpid())
                time.sleep(10)
            if proc.returncode:
                raise RuntimeError("Worker failed; preserving records without automatic retry or changed rules")


def main():
    parser = argparse.ArgumentParser()
    commands = ("check","prepare","drive","status","train","inventory","originals","contexts", "baselines",
        "screen","probes","select","forecasts","choices","controls","seal","truth","score")
    parser.add_argument("command",choices=commands)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--limit",type=int,default=4)
    args = parser.parse_args()
    if args.command in ("check","prepare"):
        from .test_pipeline import startup_checks
        checks = startup_checks()
        print(prepare(checks) if args.command=="prepare" else checks,flush=True)
        return
    assert args.root and args.limit>0
    root = args.root.resolve()
    try:
        if args.command=="drive":
            drive(root)
        elif args.command=="status":
            print(progress(root,read(root/"status.json")["status"]),flush=True)
        else:
            with run_lock(root):
                worker(root,args.command,args.limit)
    except BaseException:
        write_json(root/("failure_"+TOKEN+".json"),{"command":args.command,"created_utc":now(),"traceback":traceback.format_exc()})
        progress(root,"failed_preserving_records")
        raise


if __name__=="__main__":
    main()
