"""G3-B approval: fixed known-history plans, then sealed prospective interventions."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
import numpy as np
from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import complete,read,save_unit,sha,write_json
from .e5d_new_parents.storage import arrays,receipt,check_ref
from .final_mechanism_model import ScheduledMemory,_native as old_native
from .e5e_automatic_protection_model import AutomaticMemory
from .generalization_g1_core import equal_arrays
from .generalization_g2_core import initial_state
from .generalization_g2_run import freeze,pin_unit,space
from .generalization_g3_run import sources as inherited_sources
from .generalization_g3_core import common
from .generalization_g3b_selection import select
from .generalization_g3b_core import ROLES,schedules,rollout
from .generalization_g3b_budget import BranchBudget


STUDY=Path(__file__).resolve().parents[1];PROJECT=STUDY.parent
ROOT=STUDY/"results/M1_generalization_G3B_20261111_v1"
G2=STUDY/"results/M1_generalization_G2_20261111_v1"
G1=STUDY/"results/M1_generalization_G0_G1_20261111_v1"
NETWORKS=STUDY/"results/E5E_M1_automatic_new_parents_20261105_v1"
PROTOCOL=STUDY/"protocols/M1_generalization_G3B_execution_v1_20261111.md"
PROPOSAL=STUDY/"docs/plans/2026-11-11-G3B-late-history-bridge-proposal.md"
FILES=("generalization_g3b_selection.py","generalization_g3b_model.py","generalization_g3b_core.py",
       "generalization_g3b_budget.py","generalization_g3b_run.py","generalization_g3b_review.py","test_generalization_g3b.py")


def now():return datetime.now(timezone.utc).isoformat()


def count(root,phase,category="primary"):
    parent=root/phase if category=="primary" else root/category/phase
    return len(list(parent.glob("*/attempt_*/completion.json")))


def status(root,stage,**kw):
    write_json(root/"status.json",dict(stage=stage,updated_utc=now(),pid=os.getpid(),
        forecasts=count(root,"forecasts"),native_truth=count(root,"truth"),forecast_repeats=count(root,"forecasts","repeat"),
        truth_repeats=count(root,"truth","repeat"),engineering_truth=count(root,"truth","engineering"),
        formal_cap_each=170,new_training=0,G4_started=False,**kw))


def sources():
    pins=inherited_sources()
    for module in list(sys.modules.values()):
        name=getattr(module,"__file__",None)
        if name:
            p=Path(name).resolve()
            if p.suffix==".py" and (p.is_relative_to(STUDY) or p.is_relative_to(PROJECT/"code")):pins[str(p)]=sha(p)
    for name in FILES:
        p=Path(__file__).with_name(name);pins[str(p)]=sha(p)
    for p in (PROTOCOL,PROPOSAL,G2/"summary.json",G2/"plan.json",G2/"manifest.json",G2/"paired_contrasts.json"):
        pins[str(p)]=sha(p)
    return pins


def verify(root):
    m=read(root/"manifest.json")
    for p,h in m["pinned"].items():
        if sha(Path(p))!=h:raise ValueError("Frozen G3-B source changed: "+p)
    for p,h in m["root_files"].items():
        if sha(root/p)!=h:raise ValueError("Frozen G3-B plan/config changed")
    return read(root/"plan.json")


def preflight(root):
    old=complete(root/"preflight")
    if old:
        r=read(old/"record.json")
        assert all(sha(Path(p))==h for p,h in r["source_sha256"].items())
        return r
    from .generalization_g2_run import verify as verify_g2
    verify_g2(G2)
    if read(G2/"driver.json")["stage"]!="completed":raise ValueError("G2 must be complete")
    from . import test_generalization_g3b
    from .generalization_g3b_review import audit
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_generalization_g3b))
    if not result.wasSuccessful():raise RuntimeError("Logic checks failed before numerical calls")
    pins=sources();p2=read(G2/"plan.json")
    first=next(iter(p2["contexts"].values()));cu=check_ref(G2,first);pin_unit(cu,pins)
    snapshot=read(cu/"record.json")["snapshots"]["E0"]
    enc=load_encoder(G2/"normalization");enc_json=read(G2/"normalization/encoder.json")
    ledger=root/"preflight_window_budget.json"
    if ledger.exists():raise RuntimeError("Interrupted short checks need review; no extra calls allowed")
    charges=[]

    def charge(kind,fixture,role):
        charges.append(dict(kind=kind,fixture=fixture,role=role,windows=1))
        assert len(charges)<=32
        write_json(ledger,dict(previous_G1_G2_G3_short_calls=96,reserved_G3B_short_calls=len(charges),
            combined_cap=128,new_environment_steps=0,new_legacy_windows=0,charges=charges))

    for fixture in range(2):
        w=np.zeros((128,128));w[8,0]=.6
        for j in (9,10,11,12):w[j,8]=.6 if fixture==0 else -.6
        w[126,9]=w[126,11]=w[127,10]=w[127,12]=.6
        initial=np.linspace(-.08,.08,128);initial[8]=.55 if fixture else -.13
        spec=dict(anchor_window=0,commands=[[2,9,-.7],[4,10,.9]],matched_commands=[[2,11,-.7],[4,12,.9]],
            late_commands=[[5,9,-.7],[7,10,.9]],blocks=[[3,126,9],[5,127,10]],
            output_events=[dict(tick=3,output=126,parents=[9]),dict(tick=5,output=127,parents=[10])])
        replay=np.array([[.01,-.03,.02,-.04]],np.float32);saved={}
        for role in ROLES:
            for prediction in (False,True):
                charge("predictor" if prediction else "native",fixture,role)
                data,_=rollout(w,snapshot,initial,enc,spec,role,"fixed_input",prediction,replay)
                audit(data,w,enc_json,snapshot,initial,spec,role,"fixed_input",prediction)
                saved[(role,prediction)]=data
            equal_arrays(common(saved[(role,False)],"fixed_input"),common(saved[(role,True)],"fixed_input"),bitwise=False)
        for role in ("N","B"):
            matrices,_=schedules(w,spec,role)
            charge("old_native",fixture,role)
            a,c,v,tr=old_native(w,enc,initial,replay[0],matrices)
            np.testing.assert_array_equal(tr["dense_v_pre"],saved[(role,False)]["threshold_pre"][0])
            charge("old_automatic" if role=="N" else "old_scheduled",fixture,role)
            actor=AutomaticMemory(w,w,initial,"automatic") if role=="N" else ScheduledMemory(w,w,initial)
            a,c,tr=actor.forward(enc.encode(replay[0])/5.) if role=="N" else actor.forward(enc.encode(replay[0])/5.,matrices)
            for k in ("reference_pre","reference_post","effective_v_post","memory_before","memory_after"):
                np.testing.assert_array_equal(tr[k],saved[(role,True)][k][0])
            np.testing.assert_array_equal(tr["dense_v_pre"],saved[(role,True)]["threshold_pre"][0])
    assert len(charges)==32
    r=dict(passed=True,logic_tests=result.testsRun,short_calls=32,combined_short_calls=128,
           new_environment_steps=0,source_sha256=pins,python=sys.version,numpy=np.__version__)
    freeze(root/"preflight",r)
    return r


def physical_identity(w,meta,raw,spec,role,mode):
    matrices,q=schedules(w,spec,role);h=hashlib.sha256()
    h.update(json.dumps(dict(network_seed=meta["network_seed"],snapshot=meta["snapshot"],mode=mode,
        anchor=spec["anchor_window"]),sort_keys=True,separators=(",",":")).encode())
    for value in (w,raw["initial"],q):h.update(value.dtype.str.encode());h.update(value.tobytes())
    if matrices is not None:h.update(matrices.tobytes())
    if mode=="fixed_input":h.update(raw["fixed"].tobytes())
    return h.hexdigest()


def prepare(root):
    if (root/"manifest.json").exists():return verify(root)
    space(root,initial=True);pins=dict(preflight(root)["source_sha256"])
    p2=read(G2/"plan.json")
    selected=sorted([r for r in read(G2/"paired_contrasts.json") if not r["natural"] and r["mode"]=="fixed_input" and r["action_changed"]],key=lambda r:r["id"])
    if len(selected)!=17 or len({r["network_seed"] for r in selected})!=7:raise ValueError("Approved G2 case population changed")
    contexts={};logical=[];branches=[];canonical={};engineering=[];repeats=[];first_by_mother={}
    for index,r in enumerate(selected):
        cid=f"c{index:02d}";cu2=check_ref(G2,p2["contexts"][r["context"]]);pin_unit(cu2,pins)
        m2,raw2=read(cu2/"record.json"),arrays(cu2)
        nu=check_ref(NETWORKS,m2["network_reference"]);pin_unit(nu,pins)
        with np.load(nu/"curves.npz",allow_pickle=False) as z:w,types=z["w0"].copy(),z["types"].copy()
        refs={}
        for mode,suffix in (("fixed_input","F"),("closed_loop","C")):
            u=complete(G2/"truth"/(r["id"][:-1]+suffix));pin_unit(u,pins);refs[mode]=receipt(u,G2)
        b=arrays(check_ref(G2,refs["fixed_input"]))
        initial=initial_state(raw2["v0"],raw2["vd"],r["role"])
        np.testing.assert_array_equal(initial,b["start_v"][0])
        au=check_ref(G1,m2["sources"][r["recipient"]]);pin_unit(au,pins)
        original=arrays(au);t=r["completed_steps"]
        a={k:v[t:t+len(b["actions"])] for k,v in original.items()}
        selection=select(a,b,w,types)
        meta=dict(id=cid,source_id=r["id"],network_seed=r["network_seed"],distribution=r["distribution"],
            completed_steps=t,history_role=r["role"],recipient=r["recipient"],network_reference=m2["network_reference"],
            G2_context=p2["contexts"][r["context"]],baseline_references=refs,natural_reference=m2["sources"][r["recipient"]],
            snapshot=m2["snapshots"][r["recipient"]],selection=selection)
        raw=dict(initial=initial,fixed=b["observations"].copy())
        cu=freeze(root/"contexts"/cid,meta,raw);contexts[cid]=receipt(cu,root)
        roles=["S","B","SB"] if selection["eligible"] else []
        if selection["eligible"] and selection["spec"]["matched_commands"] is not None:roles.append("M")
        if selection["eligible"] and selection["spec"]["late_commands"] is not None:roles.append("L")
        for mode in ("fixed_input","closed_loop"):
            n=dict(id=cid+"_N_"+("F" if mode=="fixed_input" else "C"),context=cid,role="N",mode=mode,network_seed=r["network_seed"])
            freeze(root/"references"/n["id"],dict(**n,G2_reference=refs[mode],new_simulation=False))
            for role in roles:
                job=dict(id=cid+"_"+role+("_F" if mode=="fixed_input" else "_C"),context=cid,role=role,mode=mode,network_seed=r["network_seed"])
                fingerprint=physical_identity(w,meta,raw,selection["spec"],role,mode)
                if fingerprint not in canonical:
                    canonical[fingerprint]=job["id"];branches.append(job)
                logical.append(dict(**job,canonical=canonical[fingerprint],physical_sha256=fingerprint))
        if r["network_seed"] not in first_by_mother:
            first_by_mother[r["network_seed"]]=cid
            for mode in ("fixed_input","closed_loop"):
                engineering.append(dict(id=cid+"_N_"+("F" if mode=="fixed_input" else "C"),context=cid,role="N",mode=mode,network_seed=r["network_seed"]))
            if selection["eligible"]:
                repeats.append(next(j["canonical"] for j in logical if j["context"]==cid and j["role"]=="S" and j["mode"]=="closed_loop"))
    branches.sort(key=lambda b:(b["id"] not in repeats,b["id"]))
    assert len(branches)<=170 and len(engineering)<=14 and len(repeats)<=7
    (root/"normalization").mkdir(exist_ok=True);shutil.copy2(G2/"normalization/encoder.json",root/"normalization/encoder.json")
    plan=dict(contexts=contexts,branches=branches,logical_branches=logical,engineering=engineering,repeats=repeats,
        G2_root=str(G2),G1_root=str(G1),network_root=str(NETWORKS),natural_logical_references=34,
        new_truth_after_all_forecasts=True,first_case_by_mother=first_by_mother)
    config=dict(schema="G3B-late-history-group-bridge-v1",execution_authorized=True,
        authorization="2026-11-11 user: 按G3-B完整方案推进（推荐）",only_stage="G3-B",new_training=0,G4_authorized=False,
        maximum_primary_each=170,forecast_attempt_cap=185,truth_attempt_cap=199,
        proposal_sha256=sha(PROPOSAL),roles=list(ROLES),numeric_threads=1,
        predictor="AutomaticMemory frozen 20+16+one guard; known matrix/voltage interface, no refit",
        probe="Known within-window matrices and voltage commands enter both keep/drop probes; no future observation",
        selection="Recorded development cases; one bounded static plan, no complete-window candidate search")
    for name,value in (("plan.json",plan),("config.json",config)):
        if (root/name).exists():assert read(root/name)==value
        else:write_json(root/name,value)
    for path,h in pins.items():
        p=Path(path);assert sha(p)==h
        if p.suffix==".py" and p.is_relative_to(PROJECT):
            dest=root/"execution_sources"/p.relative_to(PROJECT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    write_json(root/"manifest.json",dict(pinned=pins,root_files={n:sha(root/n) for n in ("plan.json","config.json","normalization/encoder.json")},
        prepared_utc=now(),python=sys.version,numpy=np.__version__))
    freeze(root/"authorization",dict(authorized=True,only_G3B=True,primary_each=len(branches),primary_max_each=170,
        forecast_cap=185,truth_cap=199,short_calls=32,new_training=0,G4=False))
    status(root,"prepared",formal_each=len(branches),logical_each=len(logical),contexts=17)
    print("G3-B PREPARED",len(branches),"canonical each;",len(logical),"logical each;",len(repeats),"repeats",flush=True)
    return plan


def gate(root,name):
    u=complete(root/name)
    if not u:raise ValueError("Unsealed gate: "+name)
    return read(u/"record.json")


def inputs(root,plan,b):
    cu=check_ref(root,plan["contexts"][b["context"]]);meta,raw=read(cu/"record.json"),arrays(cu)
    nu=check_ref(NETWORKS,meta["network_reference"])
    with np.load(nu/"curves.npz",allow_pickle=False) as z:w=z["w0"].copy()
    identity=dict(case_id=b["id"],context_completion=sha(cu/"completion.json"),network_completion=sha(nu/"completion.json"),config_sha256=sha(root/"config.json"))
    return meta,raw,w,identity


def run_phase(root,phase,limit=None,prefix=False):
    plan=verify(root)
    if phase=="truth":gate(root,"prediction_gate")
    byid={b["id"]:b for b in plan["branches"]}
    jobs=[(b,"primary") for b in plan["branches"]]+[(byid[k],"repeat") for k in plan["repeats"]]
    if phase=="truth":jobs=[(b,"engineering") for b in plan["engineering"]]+jobs
    if prefix:jobs=[(byid[k],"repeat") for k in plan["repeats"] if complete(root/"forecasts"/k)]
    budget,enc,added=BranchBudget(root,phase),load_encoder(root/"normalization"),0
    for b,category in jobs:
        parent=root/phase/b["id"] if category=="primary" else root/category/phase/b["id"]
        if any(parent.glob("attempt_*/completion.json")):continue
        if limit is not None and added>=limit:break
        space(root);meta,raw,w,identity=inputs(root,plan,b)
        reserve=budget.reserve(b["id"]+"__"+category,identity,category)

        def beat(windows):
            if shutil.disk_usage(root).free<12*2**30:raise RuntimeError("Remaining disk gate reached")
            status(root,phase,current_case=b["id"],category=category,current_case_windows=windows,budget=budget.counts())

        beat(0)
        spec=meta["selection"].get("spec") or dict(anchor_window=0,commands=[],blocks=[],matched_commands=None,late_commands=None,output_events=[])
        data,result=rollout(w,meta["snapshot"],raw["initial"],enc,spec,b["role"],b["mode"],phase=="forecasts",raw["fixed"],beat)
        if category=="engineering":
            expected=arrays(check_ref(G2,meta["baseline_references"][b["mode"]]))
            equal_arrays(common(data,b["mode"]),expected,bitwise=True)
        if category=="repeat":equal_arrays(arrays(complete(root/phase/b["id"])),data,bitwise=True)
        freeze(parent,dict(**b,category=category,metrics=result,pid=os.getpid(),reservation=receipt(reserve,root),input_identity=identity),data)
        added+=1;status(root,phase,last_completed=b["id"],category=category,budget=budget.counts())
        print(phase.upper(),count(root,phase),"repeat",count(root,phase,"repeat"),"engineering",count(root,phase,"engineering"),b["id"],result["steps"],flush=True)
    if count(root,phase)==len(plan["branches"]) and count(root,phase,"repeat")==len(plan["repeats"]):
        eng={b["id"]:receipt(complete(root/"engineering/truth"/b["id"]),root) for b in plan["engineering"]} if phase=="truth" else {}
        freeze(root/("prediction_gate" if phase=="forecasts" else "truth_gate"),dict(records={b["id"]:receipt(complete(root/phase/b["id"]),root) for b in plan["branches"]},
            repeats={k:receipt(complete(root/"repeat"/phase/k),root) for k in plan["repeats"]},engineering=eng,budget=budget.counts()))
        status(root,phase+"_complete",budget=budget.counts())
    return added


def repeat_prefix(root):
    p=verify(root);done={k:receipt(complete(root/"forecasts"/k),root) for k in p["repeats"] if complete(root/"forecasts"/k)}
    if p["repeats"] and not done:raise ValueError("Complete a registered forecast first")
    for ref in done.values():assert read(check_ref(root,ref)/"record.json")["pid"]!=os.getpid()
    run_phase(root,"forecasts",prefix=True)
    assert done=={k:receipt(complete(root/"forecasts"/k),root) for k in done}
    freeze(root/"resume_checkpoint",dict(passed=True,original_receipts=done,repeated_cases=list(done),new_pid=os.getpid(),byte_identical=True))
    status(root,"resume_checked")


def drive(root):
    verify(root);gate(root,"resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json",dict(stage="running",pid=os.getpid(),started_utc=now(),command=sys.argv))
        try:
            while not complete(root/"truth_gate"):
                phase="forecasts" if not complete(root/"prediction_gate") else "truth"
                cmd=[sys.executable,"-m","snn_mechanism_study.experiments.generalization_g3b_run",phase,"--root",str(root),"--limit","4"]
                if subprocess.run(cmd,cwd=PROJECT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).returncode:raise RuntimeError("G3-B worker stopped; preserve records")
            cmd=[sys.executable,"-m","snn_mechanism_study.experiments.generalization_g3b_review","--root",str(root)]
            if subprocess.run(cmd,cwd=PROJECT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).returncode:raise RuntimeError("Saved-record review failed")
            write_json(root/"driver.json",dict(stage="completed",pid=os.getpid(),ended_utc=now()))
        except Exception:
            write_json(root/"driver_failure.json",dict(time=now(),traceback=traceback.format_exc()));status(root,"stopped_preserving_records");raise


def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=("preflight","prepare","forecasts","truth","repeat-prefix","drive","verify"))
    p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--limit",type=int);a=p.parse_args();root=a.root.resolve()
    if not root.is_relative_to((STUDY/"results").resolve()) or (a.limit is not None and a.limit<=0):raise ValueError("Invalid run root/batch size")
    root.mkdir(parents=True,exist_ok=True);(root/"driver_lock").mkdir(exist_ok=True)
    if a.command=="drive":return drive(root)
    with run_lock(root):
        if a.command=="preflight":preflight(root)
        elif a.command=="prepare":prepare(root)
        elif a.command in ("forecasts","truth"):run_phase(root,a.command,a.limit)
        elif a.command=="repeat-prefix":repeat_prefix(root)
        else:verify(root);print("G3-B frozen sources/plan verified")


if __name__=="__main__":main()
