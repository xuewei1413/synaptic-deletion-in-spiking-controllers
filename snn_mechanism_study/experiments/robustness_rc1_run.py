"""RC1 fixed samples, immutable receipts, prediction-first gates and resumption."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
import numpy as np
import gymnasium as gym
from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e2_m1.environment import capture
from .e2_lesion.edits import hh_edges,apply
from .e3c_formula_audit_v2.run import read,sha,complete,write_json
from .e5d_new_parents.storage import arrays,receipt,check_ref
from .generalization_g2_run import freeze as sealed,pin_unit
from .generalization_gf2_run import runtime,now,state_hash,initial_snapshot,verify as verify_gf2
from .generalization_gf2_seed_audit import nested_seeds
from .robustness_rc1_budget import BranchBudget
from .robustness_rc1_core import baseline_run,rollout,branchpoint,common,audit
from .robustness_rc1_scores import NETWORKS,FRACTIONS,BOOTSTRAP_SEED,tensor,summary

STUDY=Path(__file__).resolve().parents[1]
PROJECT=STUDY.parent
ROOT=STUDY/"results/M1_robustness_RC1_20261116_v1"
GF2=STUDY/"results/M1_generalization_GF2_20261113_v1"
PROTOCOL=STUDY/"protocols/M1_robustness_RC1_execution_v1_20261116.md"
DOCS=(PROTOCOL,STUDY/"whitepaper/robustness_score_framework_zh.md",
      STUDY/"docs/plans/2026-11-16-RC1-robustness-score-calibration-proposal.md",
      STUDY/"docs/plans/2026-11-16-RC1-implementation-plan.md")
FILES=("robustness_rc1_core.py","robustness_rc1_scores.py","robustness_rc1_budget.py",
       "robustness_rc1_run.py","robustness_rc1_review.py","test_robustness_rc1.py")
SEEDS={"A":list(range(61277001,61277065)),"B":list(range(61278001,61278065))}
CHECKED={}


def unit(parent):
    p=Path(parent)
    if p not in CHECKED:
        u=complete(p)
        if u is not None:
            CHECKED[p]=u
        return u
    return CHECKED[p]


def gate(root,name):
    u=unit(root/name)
    if u is None:
        raise ValueError("Required RC1 gate missing: "+name)
    return read(u/"record.json")


def seed_for(block,network_index,base):
    return (626110000 if block=="A" else 626120000)+1000*network_index+base


def signature(selected):
    import hashlib
    return hashlib.sha256(np.asarray(selected,np.int64).tobytes()).hexdigest()


def status_counts(root):
    def number(p,pattern="*"):
        return len(list(p.glob(pattern+"/attempt_*/completion.json")))
    return dict(forecasts=number(root/"forecasts"),native_truth=number(root/"truth"),
        A_truth=number(root/"truth","A_*"),B_truth=number(root/"truth","B_*"),
        forecast_repeats=number(root/"repeat/forecasts"),truth_repeats=number(root/"repeat/truth"),
        forecast_aliases=number(root/"references/forecasts"),truth_aliases=number(root/"references/truth"),
        A_draws=number(root/"initial_states/A"),B_draws=number(root/"initial_states/B"))


def status(root,stage,counters=None,**extra):
    write_json(root/"status.json",dict(stage=stage,updated_utc=now(),pid=os.getpid(),
        **(status_counts(root) if counters is None else counters),forecast_limit=2560,truth_limit=5120,
        new_training=0,no_physical_correction=True,**extra))


def space(root,initial=False):
    if shutil.disk_usage(root).free < (44 if initial else 12)*2**30:
        raise RuntimeError("Insufficient free disk; preserve all records")
    if not initial and sum(p.stat().st_size for p in root.rglob("*") if p.is_file())+64*2**20>=32*2**30:
        raise RuntimeError("RC1 storage cap reached; preserve all records")


def verify(root):
    fr=gate(root,"criteria_freeze")
    if sha(root/"manifest.json")!=fr["manifest_sha256"]:
        raise ValueError("RC1 manifest changed")
    m=read(root/"manifest.json")
    if runtime()!=m["runtime"]:
        raise ValueError("Frozen runtime changed")
    for path,h in m["pinned"].items():
        if sha(Path(path))!=h:
            raise ValueError("Frozen RC1 source/input changed: "+path)
    for name,h in m["root_files"].items():
        if sha(root/name)!=h:
            raise ValueError("Frozen RC1 plan/config changed: "+name)
    if read(root/"config.json")["schema"]!="M1-RC1-robustness-score-v1":
        raise ValueError("Wrong study root")
    return read(root/"plan.json")


@lru_cache(maxsize=8)
def network(folder):
    return arrays(Path(folder))


def sources():
    pins=dict(read(GF2/"manifest.json")["pinned"])
    for name in ("manifest.json","plan.json","config.json","summary.json","RESULTS_ZH.md",
                 "independent_score_analysis.json","detailed_generalization_profiles.json"):
        pins[str(GF2/name)]=sha(GF2/name)
    pin_unit(complete(GF2/"saved_record_review"),pins)
    for name in FILES:
        p=Path(__file__).with_name(name)
        pins[str(p)]=sha(p)
    for p in DOCS:
        pins[str(p)]=sha(p)
    return pins


def registry(root):
    paths=set()
    for pattern in ("*/plan.json","*/config.json","*/context_plan.json","*/holdout/plan.json",
                    "*/regression/plan.json","*/validation_inventory/attempt_*/plan.json",
                    "*/criteria_freeze/attempt_*/record.json"):
        paths.update(p for p in (STUDY/"results").glob(pattern) if not p.is_relative_to(root))
    known,seeds,pins,seen_inputs={s:set() for s in NETWORKS},set(),{},set()
    def visit(v,base,seed=None,roots=()):
        if isinstance(v,list):
            for x in v: visit(x,base,seed,roots)
        elif isinstance(v,dict):
            seed=v.get("network_seed",seed)
            extra=tuple(Path(x) for k,x in v.items() if "root" in k.lower() and isinstance(x,str) and Path(x).is_dir())
            roots=tuple(dict.fromkeys(roots+extra+(base,)))
            if seed in known:
                for key in ("combination_sha256","selected_pairs_sha256","edge_set_sha256"):
                    if isinstance(v.get(key),str): known[seed].add(v[key])
                for ref in v.values():
                    if isinstance(ref,dict) and "unit" in ref and "completion_sha256" in ref:
                        found=next((r for r in roots if (r/ref["unit"]/"completion.json").exists()),None)
                        if found is not None:
                            u=check_ref(found,ref)
                            for fn in ("curves.npz","structure.npz"):
                                file=u/fn
                                if file.exists() and str(file) not in seen_inputs:
                                    seen_inputs.add(str(file))
                                    with np.load(file,allow_pickle=False) as z:
                                        selected=z["selected"] if "selected" in z else z["selected_target_source"] if "selected_target_source" in z else None
                                        if selected is None and "w0" in z and "wd" in z:
                                            selected=np.argwhere(z["w0"]!=z["wd"])
                                        if selected is not None and len(selected):
                                            known[seed].add(signature(selected))
                                    pins[str(file.resolve())]=sha(file)
            for x in v.values():
                if isinstance(x,(list,dict)): visit(x,base,seed,roots)
    for p in sorted(paths):
        v=read(p); seeds.update(nested_seeds(v)); pins[str(p.resolve())]=sha(p)
        base=p.parent.parent.parent if p.parent.parent.name=="validation_inventory" else p.parent
        visit(v,base)
    proposed=set(SEEDS["A"]+SEEDS["B"])
    proposed.update(seed_for(b,i,j) for b in ("A","B") for i in range(8) for j in range(64))
    if len(proposed)!=1152 or proposed&seeds:
        raise ValueError("RC1 seed collision; no replacement permitted")
    old=read(unit(GF2/"registration")/"record.json")
    raw,trans=set(old["raw_state_hashes"]),set(old["transformed_state_hashes"])
    for block in ("A","B"):
        for parent in sorted((GF2/"initial_states"/block).glob("b[0-9]*")):
            u=complete(parent); pin_unit(u,pins); v=read(u/"record.json")
            raw.add(state_hash(v["raw_native_snapshot"]))
            trans.update(state_hash(x) for x in v["distributions"].values())
    return dict(registry_files=len(paths),known_seed_values=len(seeds),proposed_seed_values=sorted(proposed),
        raw_state_hashes=sorted(raw),transformed_state_hashes=sorted(trans),
        known_edge_combinations={str(s):sorted(x) for s,x in known.items()},source_sha256=pins,
        no_sampling_or_model_calls=True)


def build_plan(old):
    cases={block:[dict(id=f"{block}_n{s}_b{b:02d}_d{d}",block=block,network_seed=s,
        base_index=b,dose_index=d,baseline_id=f"{block}_n{s}_b{b:02d}_d0")
        for s in NETWORKS for b in range(64) for d in range(5)] for block in ("A","B")}
    return dict(cases=cases,networks=old["networks"],network_root=old["network_root"],sampling_seeds=SEEDS,
        first_case=cases["A"][0]["id"],prediction_before_B_and_truth=True,
        prefix_only_repeats=[0,63],zero_suffix_clock=20,horizon=480)


def freeze_rules(root):
    if complete(root/"criteria_freeze"):
        return verify(root)
    if list((root/"initial_states").glob("*/*/attempt_*/completion.json")):
        raise ValueError("Rules must precede draws")
    space(root,True)
    old=verify_gf2(GF2)
    assert read(GF2/"driver.json")["stage"]=="completed"
    from . import test_robustness_rc1
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_robustness_rc1))
    if not result.wasSuccessful(): raise RuntimeError("RC1 pure checks failed")
    pins=sources()
    reg=registry(root); pins.update(reg["source_sha256"])
    ru=sealed(root/"registration",reg); pin_unit(ru,pins)
    plan=build_plan(old)
    actual=[]
    for seed in NETWORKS:
        u=check_ref(Path(old["network_root"]),old["networks"][str(seed)]); pin_unit(u,pins)
        n=len(hh_edges(network(str(u))["a0"]))
        actual.append([int(n*f)/n for f in FRACTIONS])
    config=dict(schema="M1-RC1-robustness-score-v1",execution_authorized=True,
        authorization="2026-11-16 user approved 64+64 complete calibration",
        primary="20% conditional robustness score MAE",base_draws=128,sign_strata=8,draws_each_stratum=8,
        clock=20,horizon=480,total_horizon=500,fractions=FRACTIONS,actual_fractions=actual,
        forecast_primary_cap=2560,truth_primary_cap=5120,forecast_cap=2656,truth_cap=5216,
        repeats_each=32,retries_each=64,additional_engineering_rollouts=0,training=0,
        no_physical_correction=True,bootstrap_replicates=10000,bootstrap_seed=BOOTSTRAP_SEED,
        frozen_predictor="AutomaticMemory/automatic",full_reference_computed=True)
    (root/"normalization").mkdir(exist_ok=True)
    shutil.copy2(GF2/"normalization/encoder.json",root/"normalization/encoder.json")
    for name,value in (("plan.json",plan),("config.json",config)):
        if (root/name).exists(): assert read(root/name)==value
        else: write_json(root/name,value)
    for path,h in pins.items():
        p=Path(path); assert sha(p)==h
        if p.suffix==".py" and p.is_relative_to(PROJECT):
            dest=root/"execution_sources"/p.relative_to(PROJECT)
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
    write_json(root/"manifest.json",dict(pinned=pins,runtime=runtime(),prepared_utc=now(),
        root_files={n:sha(root/n) for n in ("plan.json","config.json","normalization/encoder.json")}))
    sealed(root/"criteria_freeze",dict(manifest_sha256=sha(root/"manifest.json"),logic_tests=result.testsRun,
        new_draws=0,new_forward_calls=0,new_environment_steps=0,new_short_fixtures=0))
    status(root,"rules_frozen_no_draws")
    return plan


def draw_block(root,block):
    if block not in SEEDS: raise ValueError("Unknown sample block")
    p=verify(root)
    if block=="B": gate(root,"prediction_gate")
    if unit(root/("initial_gate_"+block)): return
    reg=gate(root,"registration")
    raw,trans=set(reg["raw_state_hashes"]),set(reg["transformed_state_hashes"])
    for b in ("A","B"):
        for parent in (root/"initial_states"/b).glob("b[0-9]*"):
            u=unit(parent)
            if u:
                r=read(u/"record.json"); raw.add(state_hash(r["raw_native_snapshot"])); trans.add(state_hash(r["snapshot"]))
    for j,seed in enumerate(p["sampling_seeds"][block]):
        parent=root/"initial_states"/block/f"b{j:02d}"
        if unit(parent): continue
        reservation=root/"draw_reservations"/block/f"b{j:02d}"
        if unit(reservation): raise ValueError("Interrupted initial draw: stop, do not redraw")
        ru=sealed(reservation,dict(block=block,base_index=j,seed=seed,draws=1,environment_steps=0))
        env=gym.make("CartPole-v1")
        try:
            obs,_=env.reset(seed=seed); original=capture(env,obs)
        finally: env.close()
        snap=initial_snapshot(original,j,"D0")
        if state_hash(original) in raw or state_hash(snap) in trans:
            raise ValueError("Duplicate physical initial state; do not replace")
        sealed(parent,dict(block=block,base_index=j,seed=seed,raw_native_snapshot=original,snapshot=snap,
                           draw_reservation=receipt(ru,root),preparation_environment_steps=0))
        raw.add(state_hash(original)); trans.add(state_hash(snap))
    sealed(root/("initial_gate_"+block),dict(block=block,draws=64,environment_steps=0,
        records={f"b{j:02d}":receipt(unit(root/"initial_states"/block/f"b{j:02d}"),root) for j in range(64)}))
    known={int(s):set(v) for s,v in reg["known_edge_combinations"].items()}
    for previous in ("A","B"):
        for ufile in (root/"structures"/previous).glob("*/attempt_*/record.json"):
            r=read(ufile)
            for sig in r["combination_sha256"].values(): known[r["network_seed"]].add(sig)
    for i,seed in enumerate(NETWORKS):
        nu=check_ref(Path(p["network_root"]),p["networks"][str(seed)])
        rawnet=network(str(nu)); edges=hh_edges(rawnet["a0"])
        for j in range(64):
            parent=root/"structures"/block/f"n{seed}_b{j:02d}"
            if unit(parent): continue
            reserve=root/"structure_draw_reservations"/block/f"n{seed}_b{j:02d}"
            if unit(reserve): raise ValueError("Interrupted permutation draw: preserve and stop")
            rs=seed_for(block,i,j)
            ru=sealed(reserve,dict(block=block,network_seed=seed,base_index=j,seed=rs,permutations=1))
            order=np.random.RandomState(rs).permutation(len(edges))
            data={"order":order}; signatures={}; qualities={}
            for d,f in enumerate(FRACTIONS,1):
                selected=edges[np.sort(order[:int(len(edges)*f)])]
                sig=signature(selected)
                if sig in known[seed]: raise ValueError("Duplicate historical/within-block full edge set; stop without resampling")
                _,_,quality=apply(rawnet["a0"],rawnet["w0"],rawnet["types"],selected)
                data[f"selected_d{d}"]=selected; signatures[str(d)]=sig; qualities[str(d)]=quality
                known[seed].add(sig)
            sealed(parent,dict(block=block,network_seed=seed,base_index=j,seed=rs,
                combination_sha256=signatures,qualities=qualities,draw_reservation=receipt(ru,root)),data)
    sealed(root/("structure_gate_"+block),dict(block=block,permutations=512,
        records={f"n{s}_b{j:02d}":receipt(unit(root/"structures"/block/f"n{s}_b{j:02d}"),root) for s in NETWORKS for j in range(64)}))
    status(root,"sample_"+block+"_sealed")


def snapshot(root,b):
    r=gate(root,"initial_gate_"+b["block"])["records"][f"b{b['base_index']:02d}"]
    return read(check_ref(root,r)/"record.json")["snapshot"]


def matrices(root,p,b):
    nu=check_ref(Path(p["network_root"]),p["networks"][str(b["network_seed"])])
    net=network(str(nu)); w0=net["w0"]
    if b["dose_index"]==0: return w0,w0,None
    key=f"n{b['network_seed']}_b{b['base_index']:02d}"
    u=check_ref(root,gate(root,"structure_gate_"+b["block"])["records"][key])
    with np.load(u/"curves.npz",allow_pickle=False) as z: selected=z[f"selected_d{b['dose_index']}"].copy()
    _,wd,quality=apply(net["a0"],w0,net["types"],selected)
    assert quality==read(u/"record.json")["qualities"][str(b["dose_index"])]
    return w0,wd,receipt(u,root)


def jobs(p,phase):
    a=p["cases"]["A"]
    priority=[b for b in a if b["base_index"] in (0,63) and b["dose_index"]==0]
    work=[(b,"primary","full") for b in priority]
    work += [(b,"repeat","zero_suffix") for b in priority]
    work += [(b,"primary","full") for b in a if b not in priority]
    if phase=="truth":
        work += [(b,"primary","full") for b in p["cases"]["B"]]
        rep=p["cases"]["B"]
    else: rep=a
    work += [(b,"repeat","full") for b in rep if b["base_index"] in (0,63) and b["dose_index"]==4]
    return work


def location(root,phase,b,category,kind):
    return root/phase/b["id"] if category=="primary" else root/"repeat"/phase/(kind+"_"+b["id"])


def alias_location(root,phase,b,category,kind):
    return root/"references"/phase/(category+"_"+kind+"_"+b["id"])


def done(root,phase,b,category="primary",kind="full"):
    return unit(location(root,phase,b,category,kind)) or unit(alias_location(root,phase,b,category,kind))


def zero_gate(root,phase,p):
    name="zero_"+phase+"_gate"
    if unit(root/name): return
    zero=[b for b in p["cases"]["A"] if b["base_index"] in (0,63) and b["dose_index"]==0]
    refs={b["id"]:done(root,phase,b,"repeat","zero_suffix") for b in zero}
    if all(refs.values()):
        sealed(root/name,dict(passed=True,logical=16,records={k:receipt(u,root) for k,u in refs.items()},
                              uses_approved_repeat_slots=True))


def case_rows(root,p,block,phase):
    result=[]
    for b in p["cases"][block]:
        r=read(done(root,phase,b)/"record.json")
        result.append(dict(**b,**{k:r["metrics"][k] for k in ("steps","failed","completed")},delivered=not r.get("alias",False)))
    return result


def seal_phase(root,phase,p):
    work=jobs(p,phase)
    if not all(done(root,phase,*job) for job in work): return
    if phase=="forecasts":
        if any((root/"truth").glob("*/attempt_*/completion.json")) or any((root/"initial_states/B").glob("*/attempt_*/completion.json")):
            raise ValueError("Forecast seal must precede any truth or B draw")
        y,t,d=tensor(case_rows(root,p,"A",phase),"A")
        sc=sealed(root/"A_scores_sealed",dict(scores=summary(y,t,d),prefix_A16=summary(y[:,:16],t[:,:16],d[:,:16]),
            no_B_realized_states=True,no_new_truth=True),dict(outcomes=y,lengths=t,delivered=d))
        score_ref=receipt(sc,root)
    else: score_ref=None
    sealed(root/("prediction_gate" if phase=="forecasts" else "truth_gate"),dict(logical_cases=2560 if phase=="forecasts" else 5120,
        A_scores=score_ref,budget=BranchBudget(root,phase).counts(),
        records={b["id"]+"__"+cat+"__"+kind:receipt(done(root,phase,b,cat,kind),root) for b,cat,kind in work}))
    status(root,phase+"_complete")


def run_phase(root,phase,limit=None):
    p=verify(root)
    if phase not in ("forecasts","truth"): raise ValueError("Unknown phase")
    gate(root,"initial_gate_A"); gate(root,"structure_gate_A")
    if phase=="truth":
        gate(root,"prediction_gate"); gate(root,"initial_gate_B"); gate(root,"structure_gate_B")
    budget=BranchBudget(root,phase); counters=status_counts(root); added=0
    enc=load_encoder(root/"normalization")
    space(root)
    for b,category,kind in jobs(p,phase):
        if done(root,phase,b,category,kind): continue
        if limit is not None and added>=limit: break
        if b["dose_index"]>0: gate(root,"zero_"+phase+"_gate")
        baseline_b=dict(b,id=b["baseline_id"],dose_index=0)
        base_u=done(root,phase,baseline_b) if b["dose_index"]>0 or kind=="zero_suffix" else None
        cp=None
        if base_u:
            base_data=arrays(base_u); cp=branchpoint(snapshot(root,b),base_data)
            if cp is None:
                sealed(alias_location(root,phase,b,category,kind),dict(**b,alias=True,category=category,kind=kind,
                    reason="Original branch ended before operation delivery",baseline=receipt(base_u,root),
                    metrics=dict(steps=0,failed=True,completed=False),pid=os.getpid()))
                counters["forecast_aliases" if phase=="forecasts" else "truth_aliases"]+=1
                zero_gate(root,phase,p)
                continue
        reference=done(root,phase,b) if category=="repeat" else None
        if reference and read(reference/"record.json")["pid"]==os.getpid(): break
        snap,initial=cp if cp else (snapshot(root,b),np.zeros(128))
        w0,wd,edit_ref=matrices(root,p,b)
        identity=dict(case=b["id"],category=category,kind=kind,plan_sha256=sha(root/"plan.json"),
                      source_baseline=receipt(base_u,root) if base_u else None,edit_reference=edit_ref)
        reserve=budget.reserve(b["id"]+"__"+category+"__"+kind,identity,category)
        def beat(windows):
            if shutil.disk_usage(root).free<12*2**30: raise RuntimeError("Free disk threshold reached")
            status(root,phase,counters,current_case=b["id"],category=category,kind=kind,
                   current_case_windows=windows,budget=budget.counts())
        beat(0)
        if b["dose_index"]==0 and kind=="full":
            data,metrics=baseline_run(w0,snap,enc,phase=="forecasts",beat)
        else:
            data,metrics=rollout(w0,wd,snap,initial,enc,phase=="forecasts",beat)
        if category=="repeat":
            target=common(base_data,20) if kind=="zero_suffix" else common(arrays(reference))
            actual=common(data)
            for key in target:
                assert target[key].dtype==actual[key].dtype and target[key].shape==actual[key].shape,key
                assert target[key].tobytes()==actual[key].tobytes(),key
        u=sealed(location(root,phase,b,category,kind),dict(**b,alias=False,category=category,kind=kind,
            metrics=metrics,pid=os.getpid(),reservation=receipt(reserve,root),input_identity=identity,
            baseline_reference=receipt(base_u,root) if base_u else None),data)
        CHECKED[location(root,phase,b,category,kind)]=u
        if category=="primary":
            counters["forecasts" if phase=="forecasts" else "native_truth"]+=1
            if phase=="truth": counters[b["block"]+"_truth"]+=1
        else: counters["forecast_repeats" if phase=="forecasts" else "truth_repeats"]+=1
        added+=1
        zero_gate(root,phase,p)
        status(root,phase,counters,last_completed=b["id"],category=category,kind=kind,budget=budget.counts())
        print(phase,b["id"],category,kind,metrics["steps"],flush=True)
    seal_phase(root,phase,p)
    return added


def resume_check(root):
    p=verify(root); b=p["cases"]["A"][0]; u=done(root,"forecasts",b)
    if u is None or read(u/"record.json")["pid"]==os.getpid(): raise ValueError("First full baseline must finish in an earlier process")
    w0,wd,_=matrices(root,p,b)
    result=audit(arrays(u),w0,wd,np.zeros(128),read(root/"normalization/encoder.json"),snapshot(root,b),True)
    sealed(root/"resume_checkpoint",dict(passed=True,first_baseline=receipt(u,root),measured=result,
        read_only=True,new_forward_calls=0,new_environment_steps=0))
    status(root,"resume_checked")


def drive(root):
    verify(root); gate(root,"resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json",dict(stage="running",pid=os.getpid(),started_utc=now()))
        try:
            while not unit(root/"truth_gate"):
                command=["forecasts","--limit","4"] if not unit(root/"prediction_gate") else ["draw-B"] if not unit(root/"structure_gate_B") else ["truth","--limit","4"]
                cmd=[sys.executable,"-m","snn_mechanism_study.experiments.robustness_rc1_run",*command,"--root",str(root)]
                proc=subprocess.run(cmd,cwd=PROJECT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                if proc.returncode: raise RuntimeError("RC1 worker exit code "+str(proc.returncode))
            proc=subprocess.run([sys.executable,"-m","snn_mechanism_study.experiments.robustness_rc1_review","--root",str(root)],cwd=PROJECT,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if proc.returncode: raise RuntimeError("RC1 reviewer exit code "+str(proc.returncode))
            write_json(root/"driver.json",dict(stage="completed",pid=os.getpid(),ended_utc=now()))
        except Exception:
            write_json(root/"driver_failure.json",dict(time=now(),traceback=traceback.format_exc()))
            status(root,"stopped_preserving_records"); raise


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=("prepare","draw-B","forecasts","truth","resume-check","drive","verify"))
    ap.add_argument("--root",type=Path,default=ROOT); ap.add_argument("--limit",type=int)
    a=ap.parse_args(); root=a.root.resolve()
    if not root.is_relative_to((STUDY/"results").resolve()) or (a.limit is not None and a.limit<=0): raise ValueError("Invalid root or limit")
    root.mkdir(parents=True,exist_ok=True); (root/"driver_lock").mkdir(exist_ok=True)
    if a.command=="drive": return drive(root)
    with run_lock(root):
        if a.command=="prepare": freeze_rules(root); draw_block(root,"A")
        elif a.command=="draw-B": draw_block(root,"B")
        elif a.command in ("forecasts","truth"): run_phase(root,a.command,a.limit)
        elif a.command=="resume-check": resume_check(root)
        else: verify(root); print("RC1 sources/config/runtime verified; no simulation")


if __name__=="__main__": main()
