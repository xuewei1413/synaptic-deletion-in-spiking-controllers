"""G4 preregistered holdout: freeze before draws; every forecast precedes truth."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from datetime import datetime,timezone
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
import numpy as np
from .e0_m1.full_io import run_lock
from .e1_m1.common import gym,load_encoder
from .e2_m1.environment import capture
from .e3c_formula_audit_v2.run import complete,read,save_unit,sha,write_json
from .e5d_new_parents.storage import arrays,receipt,check_ref
from .generalization_g1_core import equal_arrays
from .generalization_g2_core import ROLES,LOCAL,initial_state,recipient,rollout as history_run
from .generalization_g2_run import freeze as sealed,pin_unit,space
from .generalization_g3_core import rollout as path_run
from .generalization_g3_selection import choose
from .generalization_g3_run import sources as inherited_sources
from .generalization_g4_core import DISTRIBUTIONS,initial_snapshot,natural_run,base_arrays,suffix,history_context,history_identity,donor_equal
from .generalization_g4_budget import BranchBudget


STUDY=Path(__file__).resolve().parents[1];PROJECT=STUDY.parent
ROOT=STUDY/"results/M1_generalization_G4_20261112_v1"
G1=STUDY/"results/M1_generalization_G0_G1_20261111_v1"
G2=STUDY/"results/M1_generalization_G2_20261111_v1"
G3=STUDY/"results/M1_generalization_G3_20261111_v1"
G3B=STUDY/"results/M1_generalization_G3B_20261111_v1"
NETWORKS=STUDY/"results/E5E_M1_automatic_new_parents_20261105_v1"
PARAMS=STUDY/"protocols/M1_generalization_initial_composition_v1_20261111.params.json"
PROTOCOL=STUDY/"protocols/M1_generalization_G4_execution_v1_20261112.md"
FILES=("generalization_g4_core.py","generalization_g4_budget.py","generalization_g4_run.py","generalization_g4_review.py","test_generalization_g4.py")


def now():return datetime.now(timezone.utc).isoformat()


def count(root,phase,category="primary"):
    parent=root/phase if category=="primary" else root/category/phase
    return len(list(parent.glob("*/attempt_*/completion.json")))


def status(root,stage,**kw):
    write_json(root/"status.json",dict(stage=stage,updated_utc=now(),pid=os.getpid(),
        forecasts=count(root,"forecasts"),native_truth=count(root,"truth"),forecast_repeats=count(root,"forecasts","repeat"),
        truth_repeats=count(root,"truth","repeat"),engineering_truth=count(root,"truth","engineering"),
        natural_forecasts=len(list((root/"forecasts").glob("N_*/attempt_*/completion.json"))),
        natural_truth=len(list((root/"truth").glob("N_*/attempt_*/completion.json"))),
        natural_limit=640,logical_forecast_limit=1152,new_truth_limit=1120,new_training=0,G3B_rule_included=False,**kw))


def sources():
    pins=inherited_sources()
    for module in list(sys.modules.values()):
        name=getattr(module,"__file__",None)
        if name:
            p=Path(name).resolve()
            if p.suffix==".py" and (p.is_relative_to(STUDY) or p.is_relative_to(PROJECT/"code")):pins[str(p)]=sha(p)
    for name in FILES:
        p=Path(__file__).with_name(name);pins[str(p)]=sha(p)
    pins[str(PROTOCOL)]=sha(PROTOCOL)
    for previous in (G1,G2,G3,G3B):
        for name in ("summary.json","plan.json","manifest.json"):
            pins[str(previous/name)]=sha(previous/name)
        for name in ("preflight","saved_record_review"):
            u=complete(previous/name)
            if u:pin_unit(u,pins)
    return pins


def gate(root,name):
    u=complete(root/name)
    if not u:raise ValueError("Required G4 gate missing: "+name)
    return read(u/"record.json")


def verify(root):
    record=gate(root,"criteria_freeze")
    if sha(root/"manifest.json")!=record["manifest_sha256"]:raise ValueError("Frozen manifest changed")
    m=read(root/"manifest.json")
    for p,h in m["pinned"].items():
        if sha(Path(p))!=h:raise ValueError("Frozen G4 source changed: "+p)
    for name,h in m["root_files"].items():
        if sha(root/name)!=h:raise ValueError("Frozen G4 config/plan changed: "+name)
    return read(root/"plan.json")


def preflight(root):
    u=complete(root/"preflight")
    if u:
        r=read(u/"record.json");assert all(sha(Path(p))==h for p,h in r["source_sha256"].items());return r
    from .generalization_g2_run import verify as v2
    from .generalization_g3_run import verify as v3
    from .generalization_g3b_run import verify as v3b
    v2(G2);v3(G3);v3b(G3B)
    for previous in (G1,G2,G3,G3B):
        if read(previous/"driver.json")["stage"]!="completed":raise ValueError("Development stage incomplete")
    from . import test_generalization_g4
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_generalization_g4))
    if not result.wasSuccessful():raise RuntimeError("G4 logic checks failed; no holdout draws released")
    r=dict(passed=True,logic_tests=result.testsRun,source_sha256=sources(),new_forward_calls=0,new_environment_steps=0,
        new_short_fixtures=0,previous_short_fixture_budget_used=128,calibration="Reuse frozen G1/G2/G3/G3B acceptance receipts")
    sealed(root/"preflight",r);return r


def nid(seed,b,d):return f"N_n{seed}_b{b:02d}_{d}"


def freeze_rules(root):
    if complete(root/"criteria_freeze"):return verify(root)
    if list((root/"initial_states").glob("*/attempt_*/completion.json")):raise ValueError("Cannot freeze after realized draws")
    space(root,initial=True);pins=dict(preflight(root)["source_sha256"]);params=read(PARAMS)
    old=read(G1/"plan.json")
    networks=[b for b in old["branches"] if b["base_index"]==0 and b["distribution"]=="D0"]
    assert len(networks)==8
    for n in networks:pin_unit(check_ref(NETWORKS,n["network_reference"]),pins)
    branches=[dict(id=nid(n["network_seed"],b,d),family="natural",network_seed=n["network_seed"],
        network_reference=n["network_reference"],base_index=b,distribution=d,mode="closed_loop")
        for n in networks for b in range(16) for d in DISTRIBUTIONS]
    plan=dict(natural_branches=branches,networks={str(n["network_seed"]):n["network_reference"] for n in networks},
        holdout_seeds=params["sampling"]["holdout_episode_seeds"],distributions=list(DISTRIBUTIONS),
        path_base_indices=[0,7],history_base_index=3,history_completed_steps=20,network_root=str(NETWORKS),
        all_forecasts_before_any_truth=True,development_rule="Original frozen G2/G3 v1, not G3-B")
    config=dict(schema="M1-G4-frozen-combination-holdout-v1",execution_authorized=True,
        authorization="2026-11-12 user: 启动G4",only_stage="G4-v1",G4=params["G4"],sampling=params["sampling"],
        primary_comparison="DC versus paired D0 completion/duration; G3 matched pathway C; G2 ED hidden versus HD/negative",
        bootstrap_seed=96111101,bootstrap_replicates=10000,coverage=dict(complete_control_mothers=4,OOD_success_mothers=3,OOD_failure_mothers=3),
        new_training=0,G3B_voltage_rule_included=False,numerical_threads=1,new_short_fixtures=0,
        history_donor="Full uncompressed natural-reference forecast; native bitwise validation before hybrids",
        original_reference_is_computed=True,no_retuning_or_replacement=True)
    (root/"normalization").mkdir(exist_ok=True);shutil.copy2(G1/"normalization/encoder.json",root/"normalization/encoder.json")
    for name,value in (("plan.json",plan),("config.json",config)):
        if (root/name).exists():assert read(root/name)==value
        else:write_json(root/name,value)
    for path,h in pins.items():
        p=Path(path);assert sha(p)==h
        if p.suffix==".py" and p.is_relative_to(PROJECT):
            dest=root/"execution_sources"/p.relative_to(PROJECT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    write_json(root/"manifest.json",dict(pinned=pins,root_files={n:sha(root/n) for n in ("plan.json","config.json","normalization/encoder.json")},
        python=sys.version,numpy=np.__version__,prepared_utc=now()))
    sealed(root/"criteria_freeze",dict(manifest_sha256=sha(root/"manifest.json"),realized_holdout_states=0,
        holdout_seeds=plan["holdout_seeds"],rule_and_analysis_frozen_before_draws=True,only_original_G4=True))
    status(root,"rules_frozen_no_draws");return plan


def prepare(root):
    p=freeze_rules(root)
    for b,seed in enumerate(p["holdout_seeds"]):
        parent=root/"initial_states"/f"b{b:02d}"
        if complete(parent):continue
        reservation=root/"draw_reservations"/f"b{b:02d}"
        if complete(reservation):raise ValueError("Interrupted reset draw needs review; do not silently sample again")
        ru=save_unit(reservation,{"record.json":dict(base_index=b,seed=seed,draws=1,environment_steps=0)})
        env=gym.make("CartPole-v1")
        try:obs,_=env.reset(seed=seed);base=capture(env,obs)
        finally:env.close()
        sealed(parent,dict(base_index=b,seed=seed,raw_native_snapshot=base,
            distributions={d:initial_snapshot(base,b,d) for d in DISTRIBUTIONS},draw_reservation=receipt(ru,root),preparation_environment_steps=0))
    sealed(root/"initial_gate",dict(records={f"b{b:02d}":receipt(complete(root/"initial_states"/f"b{b:02d}"),root) for b in range(16)},
        unique_reset_draws=16,preparation_environment_steps=0,criteria_completion=sha(complete(root/"criteria_freeze")/"completion.json")))
    status(root,"prepared",natural_jobs=640);print("G4 PREPARED: 16 draws, 640 natural forecasts first",flush=True)
    return p


def snapshot(root,b,d):
    u=check_ref(root,gate(root,"initial_gate")["records"][f"b{b:02d}"])
    return read(u/"record.json")["distributions"][d]


@lru_cache(maxsize=8)
def weights(unit):
    with np.load(Path(unit)/"curves.npz",allow_pickle=False) as z:return z["w0"].copy(),z["types"].copy()


def natural_gate(root,phase,p):
    parent=root/("natural_forecast_gate" if phase=="forecasts" else "natural_truth_gate")
    if complete(parent):return
    sealed(parent,
        dict(records={b["id"]:receipt(complete(root/phase/b["id"]),root) for b in p["natural_branches"]}))


def build_mechanisms(root,p):
    u=complete(root/"mechanism_plan")
    if u:return read(u/"record.json")
    ng=gate(root,"natural_forecast_gate")
    if count(root,"truth") or count(root,"truth","engineering"):raise ValueError("Cannot build holdout specs after truth")
    jobs=[];repeats=[];path_contexts={};history_contexts={};history_logical=[];missing=[]
    for ss,netref in p["networks"].items():
        seed=int(ss);nu=check_ref(NETWORKS,netref);w,types=weights(str(nu))
        for b in p["path_base_indices"]:
            cid=f"p_n{seed}_b{b:02d}";refs={side:ng["records"][nid(seed,b,d)] for side,d in (("D0","D0"),("OOD","DC"))}
            raw={side:arrays(check_ref(root,ref)) for side,ref in refs.items()}
            selection=choose(w,types,raw["D0"],raw["OOD"]);spec=selection["spec"]
            meta=dict(id=cid,family="path",network_seed=seed,base_index=b,network_reference=netref,baseline_forecasts=refs,
                natural_ids={"D0":nid(seed,b,"D0"),"OOD":nid(seed,b,"DC")},selection=selection,
                snapshots={side:snapshot(root,b,d) for side,d in (("D0","D0"),("OOD","DC"))})
            cu=sealed(root/"path_contexts"/cid,meta,{"fixed_"+side:a["observations"][:80].copy() for side,a in raw.items()})
            path_contexts[cid]=receipt(cu,root)
            roles=["P","R","B","RB"] if spec else []
            if spec and spec["matched_target"] is not None:roles.append("M")
            if spec and spec["late_tick"] is not None:roles.append("L")
            if len(roles)<6:missing.append(dict(context=cid,family="path",missing=[r for r in ("P","M","L","R","B","RB") if r not in roles]))
            for side in ("D0","OOD"):
                for mode in ("fixed_input","closed_loop"):
                    for role in ("N",)+tuple(roles):
                        j=dict(id=cid+"_"+side+"_"+role+("_F" if mode=="fixed_input" else "_C"),family="path",context=cid,
                            network_seed=seed,role=role,side=side,mode=mode)
                        if role=="N":sealed(root/"path_references"/j["id"],dict(**j,natural_id=meta["natural_ids"][side],new_forward=False))
                        else:
                            jobs.append(j)
                            if b==0 and side=="OOD" and role=="P" and mode=="closed_loop":repeats.append(j)
        b=p["history_base_index"];t=p["history_completed_steps"];cid=f"h_n{seed}_b{b:02d}"
        refs={side:ng["records"][nid(seed,b,d)] for side,d in (("E0","D0"),("ED","DC"))}
        raw={side:arrays(check_ref(root,ref)) for side,ref in refs.items()}
        info,cdata=history_context(snapshot(root,b,"D0"),snapshot(root,b,"DC"),raw["E0"],raw["ED"],t)
        meta=dict(**info,id=cid,family="history",network_seed=seed,base_index=b,network_reference=netref,
            baseline_forecasts=refs,natural_ids={"E0":nid(seed,b,"D0"),"ED":nid(seed,b,"DC")})
        cu=sealed(root/"history_contexts"/cid,meta,cdata);history_contexts[cid]=receipt(cu,root)
        if not info["available"]:missing.append(dict(context=cid,family="history",reason=info["reason"]));continue
        identities={}
        for mode in ("fixed_input","closed_loop"):
            for side,v in (("E0",cdata["v0"]),("ED",cdata["vd"])):
                fingerprint=history_identity(meta["snapshots"][side],v,mode,cdata["fixed_"+side])
                identities[fingerprint]=dict(kind="natural_suffix",natural_id=meta["natural_ids"][side],offset=t,mode=mode)
        for role in ROLES+LOCAL:
            side=recipient(role);v=initial_state(cdata["v0"],cdata["vd"],role)
            for mode in ("fixed_input","closed_loop"):
                code={LOCAL[0]:"I",LOCAL[1]:"H",LOCAL[2]:"O",LOCAL[3]:"NEG"}.get(role,role)
                j=dict(id=cid+"_"+code+("_F" if mode=="fixed_input" else "_C"),family="history",context=cid,
                    network_seed=seed,role=role,side=side,mode=mode,completed_steps=t)
                fingerprint=history_identity(meta["snapshots"][side],v,mode,cdata["fixed_"+side])
                if fingerprint not in identities:
                    identities[fingerprint]=dict(kind="computed",job_id=j["id"]);jobs.append(j)
                resolved=identities[fingerprint]
                logical=dict(**j,resolution=resolved,initial_sha256=fingerprint);history_logical.append(logical)
                sealed(root/"history_references"/j["id"],logical)
                if role=="ED_H0" and mode=="closed_loop":repeats.append(logical)
    engineering=[b for b in p["natural_branches"] if b["base_index"]==0 and b["distribution"] in ("D0","DC")]
    r=dict(jobs=jobs,repeats=repeats,engineering=engineering,path_contexts=path_contexts,history_contexts=history_contexts,
        history_logical=history_logical,missing=missing,natural_count=640,actual_primary_count=640+len(jobs),
        logical_forecast_count=640+sum(j["family"]=="path" for j in jobs)+len(history_logical),
        path_no_edit_reference_count=64,history_nat_aliases=sum(j["resolution"]["kind"]=="natural_suffix" for j in history_logical))
    assert r["logical_forecast_count"]<=1152 and r["actual_primary_count"]<=1120 and len(repeats)<=16 and len(engineering)==16
    sealed(root/"mechanism_plan",r);status(root,"mechanisms_sealed_before_truth",actual_primary=r["actual_primary_count"],logical_forecasts=r["logical_forecast_count"],missing=missing)
    return r


def expected_history(root,phase,logical):
    r=logical.get("resolution")
    if r is None:return arrays(complete(root/phase/logical["id"]))
    if r["kind"]=="computed":return arrays(complete(root/phase/r["job_id"]))
    return suffix(arrays(complete(root/phase/r["natural_id"])),r["offset"],r["mode"])


def validate_natural(root,p,mp):
    if complete(root/"natural_validation_gate"):return
    ng=gate(root,"natural_truth_gate");checks=[]
    for b in p["natural_branches"]:
        equal_arrays(arrays(complete(root/"forecasts"/b["id"])),arrays(check_ref(root,ng["records"][b["id"]])),bitwise=True)
    for b in mp["engineering"]:
        equal_arrays(arrays(complete(root/"truth"/b["id"])),arrays(complete(root/"engineering/truth"/b["id"])),bitwise=True)
    for cid,ref in mp["history_contexts"].items():
        meta=read(check_ref(root,ref)/"record.json")
        if not meta["available"]:checks.append(dict(context=cid,available=False));continue
        for side,natural_id in meta["natural_ids"].items():
            donor_equal(arrays(complete(root/"forecasts"/natural_id)),arrays(complete(root/"truth"/natural_id)),meta["completed_steps"])
            checks.append(dict(context=cid,side=side,bitwise_verified=True,natural_id=natural_id))
    sealed(root/"natural_validation_gate",dict(passed=True,natural_records=640,engineering=16,donors=checks,
        no_truth_substitution=True,all_donors_from_pretruth_forecasts=True))


def payload(root,p,mp,b,phase,heartbeat):
    enc=load_encoder(root/"normalization")
    netref=p["networks"][str(b["network_seed"])];nu=check_ref(NETWORKS,netref);w,_=weights(str(nu))
    if b["family"]=="natural":return natural_run(w,snapshot(root,b["base_index"],b["distribution"]),enc,phase=="forecasts",heartbeat)
    refs=mp["path_contexts"] if b["family"]=="path" else mp["history_contexts"]
    cu=check_ref(root,refs[b["context"]]);meta,raw=read(cu/"record.json"),arrays(cu)
    if b["family"]=="path":
        return path_run(w,meta["snapshots"][b["side"]],enc,meta["selection"]["spec"],b["role"],b["mode"],phase=="forecasts",raw["fixed_"+b["side"]],heartbeat)
    v=initial_state(raw["v0"],raw["vd"],b["role"])
    return history_run(w,meta["snapshots"][b["side"]],v,raw["fixed_"+b["side"]],enc,b["mode"],phase=="forecasts",heartbeat)


def seal_final(root,p,mp,phase):
    jobs=p["natural_branches"]+mp["jobs"]
    if not all(any((root/phase/b["id"]).glob("attempt_*/completion.json")) for b in jobs):return
    if not all(any((root/"repeat"/phase/b["id"]).glob("attempt_*/completion.json")) for b in mp["repeats"]):return
    if phase=="truth":gate(root,"natural_validation_gate")
    sealed(root/("prediction_gate" if phase=="forecasts" else "truth_gate"),dict(
        records={b["id"]:receipt(complete(root/phase/b["id"]),root) for b in jobs},
        repeats={b["id"]:receipt(complete(root/"repeat"/phase/b["id"]),root) for b in mp["repeats"]},
        engineering={b["id"]:receipt(complete(root/"engineering/truth"/b["id"]),root) for b in mp["engineering"]} if phase=="truth" else {},
        logical_forecasts=mp["logical_forecast_count"],actual_primary=mp["actual_primary_count"],budget=BranchBudget(root,phase).counts()))
    status(root,phase+"_complete",actual_primary=mp["actual_primary_count"],logical_forecasts=mp["logical_forecast_count"])


def run_phase(root,phase,limit=None):
    p=verify(root);gate(root,"initial_gate")
    if phase=="truth":gate(root,"prediction_gate")
    mp=None
    ngname="natural_forecast_gate" if phase=="forecasts" else "natural_truth_gate"
    if not complete(root/ngname):
        jobs=[(b,"primary") for b in p["natural_branches"]]
    else:
        mp=build_mechanisms(root,p)
        if phase=="truth" and not complete(root/"natural_validation_gate"):
            jobs=[(b,"engineering") for b in mp["engineering"]]
        else:
            jobs=[(b,"primary") for b in mp["jobs"]]+[(b,"repeat") for b in mp["repeats"]]
    budget,added=BranchBudget(root,phase),0
    for b,category in jobs:
        parent=root/phase/b["id"] if category=="primary" else root/category/phase/b["id"]
        if any(parent.glob("attempt_*/completion.json")):continue
        if limit is not None and added>=limit:break
        if category=="repeat":
            original=b.get("resolution",dict(kind="computed",job_id=b["id"]))
            original_id=original.get("job_id",original.get("natural_id"))
            if read(complete(root/phase/original_id)/"record.json")["pid"]==os.getpid():break
        space(root)
        identity=dict(case_id=b["id"],family=b["family"],criteria_sha=sha(complete(root/"criteria_freeze")/"completion.json"),
            plan_sha=sha(root/"plan.json"),mechanism_sha=sha(complete(root/"mechanism_plan")/"completion.json") if mp else None)
        # A natural replay has the same inputs regardless of when the mechanisms were built.
        if b["family"]=="natural":identity["mechanism_sha"]=None
        reserve=budget.reserve(b["id"]+"__"+category,identity,category)

        def beat(windows):
            if shutil.disk_usage(root).free<12*2**30:raise RuntimeError("Remaining disk threshold reached")
            status(root,phase,current_case=b["id"],family=b["family"],category=category,current_case_windows=windows,budget=budget.counts())

        beat(0);data,metrics=payload(root,p,mp,b,phase,beat)
        u=sealed(parent,dict(**b,category=category,metrics=metrics,pid=os.getpid(),reservation=receipt(reserve,root),input_identity=identity),data)
        if category=="repeat":
            expected=expected_history(root,phase,b) if b["family"]=="history" else arrays(complete(root/phase/b["id"]))
            equal_arrays(expected,data,bitwise=True)
        if category=="engineering":equal_arrays(arrays(complete(root/"truth"/b["id"])),data,bitwise=True)
        added+=1;status(root,phase,last_completed=b["id"],family=b["family"],category=category,budget=budget.counts())
        print(phase.upper(),count(root,phase),"repeat",count(root,phase,"repeat"),"engineering",count(root,phase,"engineering"),b["id"],metrics["steps"],flush=True)
    if not complete(root/ngname) and all(any((root/phase/b["id"]).glob("attempt_*/completion.json")) for b in p["natural_branches"]):
        natural_gate(root,phase,p)
    if mp is not None and phase=="truth" and not complete(root/"natural_validation_gate") and complete(root/"natural_truth_gate") and all(complete(root/"engineering/truth"/b["id"]) for b in mp["engineering"]):
        validate_natural(root,p,mp)
    if mp is not None:seal_final(root,p,mp,phase)
    return added


def resume_check(root):
    p=verify(root);done=[b for b in p["natural_branches"] if complete(root/"forecasts"/b["id"])]
    if not done:raise ValueError("Complete a first natural forecast, exit, then verify in another process")
    checks={}
    for b in done[:4]:
        u=complete(root/"forecasts"/b["id"]);r=read(u/"record.json")
        assert r["pid"]!=os.getpid();a=arrays(u)
        np.testing.assert_array_equal(a["uncompressed_start_v"],a["start_v"])
        np.testing.assert_array_equal(a["environment_states"][0],snapshot(root,b["base_index"],b["distribution"])["state"])
        checks[b["id"]]=receipt(u,root)
    sealed(root/"resume_checkpoint",dict(passed=True,read_only_cross_process=True,new_pid=os.getpid(),records=checks,
        new_kernel_calls=0,registered_numerical_repeats_deferred_until_mechanism_forecasts=True))
    status(root,"resume_checked_read_only")


def drive(root):
    verify(root);gate(root,"resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json",dict(stage="running",pid=os.getpid(),started_utc=now(),command=sys.argv))
        try:
            while not complete(root/"truth_gate"):
                phase="forecasts" if not complete(root/"prediction_gate") else "truth"
                cmd=[sys.executable,"-m","snn_mechanism_study.experiments.generalization_g4_run",phase,"--root",str(root),"--limit","4"]
                if subprocess.run(cmd,cwd=PROJECT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).returncode:raise RuntimeError("G4 worker stopped; preserve records")
            cmd=[sys.executable,"-m","snn_mechanism_study.experiments.generalization_g4_review","--root",str(root)]
            if subprocess.run(cmd,cwd=PROJECT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).returncode:raise RuntimeError("G4 saved-record review failed")
            write_json(root/"driver.json",dict(stage="completed",pid=os.getpid(),ended_utc=now()))
        except Exception:
            write_json(root/"driver_failure.json",dict(time=now(),traceback=traceback.format_exc()));status(root,"stopped_preserving_records");raise


def main():
    ap=argparse.ArgumentParser();ap.add_argument("command",choices=("preflight","freeze","prepare","forecasts","truth","resume-check","drive","verify"))
    ap.add_argument("--root",type=Path,default=ROOT);ap.add_argument("--limit",type=int);a=ap.parse_args();root=a.root.resolve()
    if not root.is_relative_to((STUDY/"results").resolve()) or (a.limit is not None and a.limit<=0):raise ValueError("Invalid root/batch")
    root.mkdir(parents=True,exist_ok=True);(root/"driver_lock").mkdir(exist_ok=True)
    if a.command=="drive":return drive(root)
    with run_lock(root):
        if a.command=="preflight":preflight(root)
        elif a.command=="freeze":freeze_rules(root)
        elif a.command=="prepare":prepare(root)
        elif a.command in ("forecasts","truth"):run_phase(root,a.command,a.limit)
        elif a.command=="resume-check":resume_check(root)
        else:verify(root);print("G4 frozen criteria/source/plan verified; no simulation")


if __name__=="__main__":main()
