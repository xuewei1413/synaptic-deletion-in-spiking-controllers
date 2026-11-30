"""Rules before prefixes; forecasts and decisions before native holdout truth."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import traceback
from uuid import uuid4

import numpy as np

from .e0_m1.full_io import run_lock
from .e1_m1.common import gym, load_encoder
from .e1_m1.dynamics import window as native_window
from .e2_m1.environment import capture
from .e2_lesion.edits import hh_edges, sample_edges
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit, write_json
from .e5d_new_parents.storage import arrays, check_ref, receipt
from .structure_state_cross import freeze, pin_unit
from .structure_state_cross_core import rollout, exact_comparison
from .layer_rule_holdout_rules import PHASES, calibrate, features, phase_description, early_risk, baselines, evaluate_risk

STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
RESULTS = STUDY / "results"
PARENT = RESULTS / "E5E_M1_automatic_new_parents_20261105_v1"
DEVELOPMENT = RESULTS / "M1_robustness_mechanism_synthesis_20261106_v1"
ROOT = RESULTS / "M1_layer_rule_holdout_20261108_v1"
DOSES = (.05, .2)


def integer_ids(value, key=""):
    if isinstance(value, dict):
        return set().union(*(integer_ids(v, k) for k, v in value.items())) if value else set()
    if isinstance(value, list):
        return set().union(*(integer_ids(v, key) for v in value)) if value else set()
    return {value} if type(value) is int and any(s in key.lower() for s in ("seed", "episode", "deletion")) else set()


def verify(root):
    m = read(root / "manifest.json")
    assert all(sha(Path(p)) == h for p, h in m["pinned"].items())
    assert sha(root / "plan.json") == m["plan_sha256"]
    assert sha(root / "normalization/encoder.json") == m["encoder_sha256"]
    assert complete(root / "rules") and sha(complete(root / "rules") / "record.json") == m["rule_sha256"]
    return read(root / "plan.json")


def setup(root):
    if (root / "manifest.json").exists():
        return verify(root)
    prior = RESULTS / "M1_structure_state_cross_20261106_v1"
    pins = dict(read(prior / "manifest.json")["pinned"])
    for name in ("layer_rule_holdout.py", "layer_rule_holdout_rules.py", "layer_rule_holdout_review.py", "test_layer_rule_holdout.py"):
        p = Path(__file__).with_name(name).resolve(); pins[str(p)] = sha(p)
    for rel in ("protocols/M1_layer_rule_holdout_v1_20261108.md", "docs/plans/2026-11-08-layer-rule-holdout.md"):
        p = STUDY / rel; pins[str(p)] = sha(p)
    for name in ("rows.json", "structures.json", "summary.json", "completion.json"):
        p = DEVELOPMENT / name; pins[str(p)] = sha(p)
    assert sha(DEVELOPMENT / "summary.json") == "a0936d40fe1a0ad9e1cb558474b875c821c7041dffeb0516d4d46f65de274274"
    paths = set(RESULTS.glob("*/plan.json")) | set(RESULTS.glob("*/config.json")) | set(RESULTS.glob("*/context_plan.json"))
    paths |= set(RESULTS.glob("*/collection_plan/attempt_*/plan.json"))
    paths |= set(RESULTS.glob("*/*/attempt_*/*plan.json"))
    paths |= set(RESULTS.glob("*/*config.json"))
    seen = set()
    for p in sorted(paths):
        if p.resolve().is_relative_to(root): continue
        pins[str(p.resolve())] = sha(p); seen |= integer_ids(read(p))
    episode_seeds, deletion_seeds = list(range(61268001, 61268017)), list(range(71268001, 71268017))
    assert not seen.intersection(episode_seeds + deletion_seeds)
    assert not set(episode_seeds).intersection(deletion_seeds)
    inv = complete(PARENT / "inventory"); pin_unit(inv, pins)
    parents = read(inv / "inventory.json")["networks"]
    assert [n["network_seed"] for n in parents] == list(range(261300100, 261300108))
    old_inputs = {}
    for u in (PARENT / "inputs").glob("*/attempt_*/input.json"):
        pin_unit(u.parent, pins)
        old_inputs[read(u)["network_seed"]] = read(u)["wd_sha256"]
    source_norm = PARENT / "normalization/encoder.json"
    pins[str(source_norm.resolve())] = sha(source_norm)
    assert all(sha(Path(p)) == h for p, h in pins.items())
    root.mkdir(parents=True, exist_ok=True)
    rule = calibrate(read(DEVELOPMENT / "rows.json"), read(DEVELOPMENT / "structures.json"), read(DEVELOPMENT / "summary.json")["original_graphs"])
    ru = freeze(root / "rules", rule)
    trials, graphs = [], {}
    for i, parent in enumerate(parents):
        unit = check_ref(PARENT, parent["reference"]); pin_unit(unit, pins)
        w0 = arrays(unit)["w0"]
        for j, dose in enumerate(DOSES):
            gid = f"n{parent['network_seed']}_d{int(dose*100):02d}"
            seed = deletion_seeds[2*i+j]
            edges = sample_edges((w0 != 0).astype(np.uint8), int(dose * len(hh_edges(w0 != 0))), seed)
            wd = w0.copy(); wd[tuple(edges.T)] = 0.
            signature = hashlib.sha256(wd.tobytes()).hexdigest()
            assert signature != old_inputs[parent["network_seed"]]
            gu = freeze(root / "structures" / gid, {"id": gid, "network_seed": parent["network_seed"], "dose": dose,
                "deletion_seed": seed, "deleted_count": len(edges), "actual_fraction": len(edges)/len(hh_edges(w0 != 0)),
                "prior_wd_sha256_compared": old_inputs[parent["network_seed"]], "wd_sha256": signature,
                "features": features(w0,wd)}, {"w0":w0,"wd":wd,"edges":edges})
            graphs[gid] = receipt(gu, root)
        for j in range(2):
            ai = 2*i+j
            trials.append({"id":f"a{ai:02d}","network_seed":parent["network_seed"],"episode_seed":episode_seeds[ai],
                           "parent_reference":parent["reference"],"requested_anchor":40,
                           "graphs":[f"n{parent['network_seed']}_d05",f"n{parent['network_seed']}_d20"]})
    plan = {"schema":"M1-layer-rule-holdout-v1","trials":trials,"graphs":graphs,"target_pairs":32,
            "forecasts_limit":96,"native_truth_limit":96,"prefix_limit":16,"native_episode_cap":500,
            "rule":receipt(ru,root),"authorization":"按8母网、96条真值推进（推荐）",
            "new_training":0,"physical_corrections":0,"no_replacement_or_retuning":True}
    write_json(root / "plan.json",plan)
    (root / "normalization").mkdir(exist_ok=True)
    shutil.copy2(source_norm,root / "normalization/encoder.json")
    assert all(sha(Path(p)) == h for p,h in pins.items())
    write_json(root / "manifest.json",{"pinned":pins,"plan_sha256":sha(root / "plan.json"),
        "encoder_sha256":sha(root / "normalization/encoder.json"),"rule_sha256":sha(ru / "record.json")})
    for p,h in pins.items():
        p=Path(p)
        if p.suffix==".py" and p.is_relative_to(PROJECT):
            dest=root / "execution_sources" / p.relative_to(PROJECT); dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest); assert sha(dest)==h
    return plan


def prefixes(root):
    plan, encoder = verify(root), load_encoder(root / "normalization")
    for trial in plan["trials"]:
        if complete(root / "prefixes" / trial["id"]): continue
        weights=arrays(check_ref(PARENT,trial["parent_reference"]))["w0"]
        env=gym.make("CartPole-v1"); obs,_=env.reset(seed=trial["episode_seed"])
        initial_snapshot=capture(env,obs)
        v,rows=np.zeros(128),{}
        start=datetime.now(timezone.utc).isoformat()
        try:
            for _ in range(40):
                observation,before,clock=obs.copy(),np.asarray(env.unwrapped.state).copy(),env._elapsed_steps
                initial=v.copy(); action,counts,v,trace=native_window(weights,encoder,v,obs,True)
                obs,reward,terminated,truncated,_=env.step(action)
                values={"observations":observation,"start_v":initial,"counts":counts,"actions":action,"window_final_v":v,
                    "environment_states":before,"environment_state_after":np.asarray(env.unwrapped.state).copy(),
                    "next_observations":obs.copy(),"elapsed_steps":clock,"rewards":reward,"terminated":terminated,"truncated":truncated,
                    **{"dense_"+k:value for k,value in trace.items()}}
                for key,value in values.items(): rows.setdefault(key,[]).append(np.array(value,copy=True))
                if terminated or truncated: break
            eligible=len(rows["actions"])==40 and not terminated and not truncated
            snapshot=capture(env,obs) if eligible else None
        finally: env.close()
        data={k:np.asarray(value) for k,value in rows.items()}; data["final_v"]=v.copy()
        freeze(root / "prefixes" / trial["id"],{**trial,"started_at_utc":start,"eligible":bool(eligible),
            "snapshot":snapshot,"initial_snapshot":initial_snapshot,"preparation_steps":len(data["actions"]),"no_early_anchor_fallback":True},data)
        print("prefix",trial["id"],len(data["actions"]),eligible,flush=True)


def raw_input(root, trial, gid=None, stimulus=None):
    u=complete(root / "prefixes" / trial["id"]); meta=read(u / "record.json")
    if not meta["eligible"]: raise ValueError("Unreachable predeclared checkpoint")
    state=arrays(u)["final_v"]
    w0=arrays(check_ref(PARENT,trial["parent_reference"]))["w0"]
    wd=w0 if gid is None else arrays(check_ref(root,verify_graph_ref(root,gid)))["wd"]
    return {"w0":w0,"wd":wd,"v0":state.copy(),"vd":state.copy(),
            "fixed_observations":np.empty((0,4),np.float32) if stimulus is None else stimulus},meta["snapshot"]


def verify_graph_ref(root,gid):
    return read(root / "plan.json")["graphs"][gid]


def branch_key(aid,variant,mode): return aid+"_"+variant+"_"+mode


def forecast_one(root,trial,variant,mode,encoder,stimulus=None):
    key=branch_key(trial["id"],variant,mode)
    u=complete(root / "forecasts" / key)
    if not u:
        raw,cp=raw_input(root,trial,None if variant=="z" else variant,stimulus)
        data,metrics=rollout(raw,cp,encoder,"OO" if variant=="z" else "DO",mode,True)
        u=freeze(root / "forecasts" / key,{"trial":trial["id"],"variant":variant,"mode":mode,"metrics":metrics},data)
    return u


def forecast(root):
    plan,encoder=verify(root),load_encoder(root / "normalization")
    rule=read(check_ref(root,plan["rule"]) / "record.json")
    records,decisions={},{}
    for trial in plan["trials"]:
        pre=complete(root / "prefixes" / trial["id"]); assert pre
        if not read(pre / "record.json")["eligible"]: continue
        zero=forecast_one(root,trial,"z","closed_loop",encoder)
        records[branch_key(trial["id"],"z","closed_loop")]=receipt(zero,root)
        zd=arrays(zero); stim=zd["observations"][:6].copy(); full_probe=len(stim)==6
        freeze(root / "stimuli" / trial["id"],{"predicted_reference":receipt(zero,root),"six_windows_available":full_probe,
            "generated_from_prediction_not_true_future":True},{"observations":stim})
        zfixed=None
        if full_probe:
            zfixed=forecast_one(root,trial,"z","fixed_input",encoder,stim)
            records[branch_key(trial["id"],"z","fixed_input")]=receipt(zfixed,root)
        for gid in trial["graphs"]:
            gu=check_ref(root,plan["graphs"][gid]); gm=read(gu / "record.json")
            bas=baselines(gm["features"],gm["dose"],rule)
            closed=forecast_one(root,trial,gid,"closed_loop",encoder)
            records[branch_key(trial["id"],gid,"closed_loop")]=receipt(closed,root)
            phase=None
            if full_probe:
                fixed=forecast_one(root,trial,gid,"fixed_input",encoder,stim)
                records[branch_key(trial["id"],gid,"fixed_input")]=receipt(fixed,root)
                phase=phase_description(arrays(zfixed),arrays(fixed))
            pair=trial["id"]+"_"+gid
            dec={"pair_id":pair,"trial":trial["id"],"network_seed":trial["network_seed"],"graph":gid,
                "phase_forecast":phase,"early_risk":early_risk(phase["phase"],rule) if phase else None,
                "full_failure_forecast":float(read(closed / "record.json")["metrics"]["failed"]),
                "baseline_completed_forecast":read(zero / "record.json")["metrics"]["completed"],**bas}
            du=freeze(root / "decisions" / pair,dec); decisions[pair]=receipt(du,root)
        write_json(root / "status.json",{"stage":"forecasting","forecasts":len(records),"decisions":len(decisions),"native_truth":0,"forecast_limit":96})
        print("forecasts",len(records),"/96; decisions",len(decisions),flush=True)
    expected=sum(6 if read(complete(root / "stimuli" / t["id"]) / "record.json")["six_windows_available"] else 3
                 for t in plan["trials"] if read(complete(root / "prefixes" / t["id"]) / "record.json")["eligible"])
    assert len(records)==expected<=96
    freeze(root / "prediction_gate",{"records":records,"decisions":decisions,"expected_available":expected,
        "planned_limit":96,"all_available_forecasts_and_decisions_sealed":True})


def require_gate(root):
    u=complete(root / "prediction_gate")
    if not u: raise ValueError("Predictions and risk decisions must precede truth")
    g=read(u / "record.json")
    assert len(g["records"])==g["expected_available"]
    for ref in list(g["records"].values())+list(g["decisions"].values()): check_ref(root,ref)
    return g


def true_one(root,trial,variant,mode,encoder):
    key=branch_key(trial["id"],variant,mode); old=complete(root / "truth" / key)
    if old: return old
    stim=arrays(complete(root / "stimuli" / trial["id"]))["observations"]
    raw,cp=raw_input(root,trial,None if variant=="z" else variant,stim)
    data,metrics=rollout(raw,cp,encoder,"OO" if variant=="z" else "DO",mode,False)
    if variant=="z":
        pred=arrays(complete(root / "forecasts" / key))
        for field in data: np.testing.assert_array_equal(data[field],pred[field])
    unit=freeze(root / "truth" / key,{"trial":trial["id"],"variant":variant,"mode":mode,"metrics":metrics,
        "zero_deletion_bitwise":variant=="z"},data)
    print("truth",key,metrics["steps"],metrics.get("failed"),flush=True)
    return unit


def truth(root):
    plan,g=verify(root),require_gate(root); encoder=load_encoder(root / "normalization")
    by_trial={t["id"]:t for t in plan["trials"]}; zeros={}
    for key,ref in g["records"].items():
        meta=read(check_ref(root,ref) / "record.json")
        if meta["variant"]=="z": zeros[key]=receipt(true_one(root,by_trial[meta["trial"]],"z",meta["mode"],encoder),root)
    freeze(root / "zero_truth_gate",{"records":zeros,"all_zero_deletion_bitwise":True})
    for key,ref in g["records"].items():
        meta=read(check_ref(root,ref) / "record.json")
        if meta["variant"]!="z": true_one(root,by_trial[meta["trial"]],meta["variant"],meta["mode"],encoder)
        write_json(root / "status.json",{"stage":"native_truth","forecasts":len(g["records"]),
            "native_truth":len(list((root / "truth").glob("*/attempt_*/completion.json"))),"truth_limit":96})


def analyze(root):
    plan,g=verify(root),require_gate(root)
    comparisons={}
    for key,pref in g["records"].items():
        pu=check_ref(root,pref); pm=read(pu / "record.json"); tu=complete(root / "truth" / key); assert tu
        comparisons[key]={**pm,"actual_metrics":read(tu / "record.json")["metrics"],"truth_reference":receipt(tu,root),
            **exact_comparison(arrays(pu),arrays(tu),pm["mode"])}
    by_trial={t["id"]:t for t in plan["trials"]}; rows=[]
    for pair,ref in g["decisions"].items():
        decision=read(check_ref(root,ref) / "record.json"); aid,gid=decision["trial"],decision["graph"]
        z=read(complete(root / "truth" / branch_key(aid,"z","closed_loop")) / "record.json")["metrics"]
        d=read(complete(root / "truth" / branch_key(aid,gid,"closed_loop")) / "record.json")["metrics"]
        phase=None
        f=complete(root / "truth" / branch_key(aid,gid,"fixed_input"))
        if f: phase=phase_description(arrays(complete(root / "truth" / branch_key(aid,"z","fixed_input"))),arrays(f))
        rows.append({**decision,"baseline_complete":z["completed"],"new_failure":bool(z["completed"] and d["failed"]),
            "baseline_actual":z,"deleted_actual":d,"phase_actual":phase,
            "phase_correct":phase["phase"]==decision["phase_forecast"]["phase"] if phase else None,
            "late_failure_with_no_early_action_change":bool(z["completed"] and d["failed"] and phase and not phase["actions_changed"]),
            "risk":{"dose":decision["dose_risk"],"static":decision["static_risk"],"early":decision["early_risk"],"full":decision["full_failure_forecast"]}})
    available=[r for r in rows if r["phase_actual"]]
    phase_accuracy={model:sum((r["phase_forecast"]["phase"] if model=="mechanistic" else r[model+"_phase"])==r["phase_actual"]["phase"] for r in available) for model in ("mechanistic","dose","static")}
    risk=evaluate_risk(rows)
    early_brier=risk["early"]["macro_brier"]
    improved=bool(early_brier is not None and early_brier<risk["dose"]["macro_brier"] and early_brier<risk["static"]["macro_brier"])
    summary={"rows":rows,"comparison":comparisons,"risk_evaluation":risk,"early_brier_better_than_both_baselines":improved,
        "phase_correct_counts":phase_accuracy,"phase_available_pairs":len(available),"phase_actual_counts":dict(Counter(r["phase_actual"]["phase"] for r in available)),
        "late_failures_without_early_action_change":sum(r["late_failure_with_no_early_action_change"] for r in rows),
        "planned_pairs":32,"available_pairs":len(rows),"available_branches":len(comparisons),
        "missing_checkpoint_trials":[t["id"] for t in plan["trials"] if not read(complete(root / "prefixes" / t["id"]) / "record.json")["eligible"]],
        "new_training":0,"corrections":0,"rules_retuned_on_holdout":False}
    freeze(root / "analysis",summary); write_json(root / "summary.json",summary)
    write_json(root / "status.json",{"stage":"completed_pending_review","forecasts":len(comparisons),"native_truth":len(comparisons),
        "phase_correct":phase_accuracy,"early_brier_better_than_both_baselines":improved})
    print("ANALYZED",len(comparisons),"phase",phase_accuracy,"risk",risk,flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument("command",choices=("prepare","prefixes","predict","truth","analyze","all")); p.add_argument("--root",type=Path,default=ROOT)
    args=p.parse_args(); root=args.root.resolve(); root.mkdir(parents=True,exist_ok=True)
    try:
        with run_lock(root):
            if args.command in ("prepare","all"): setup(root)
            if args.command in ("prefixes","all"): prefixes(root)
            if args.command in ("predict","all"): forecast(root)
            if args.command in ("truth","all"): truth(root)
            if args.command in ("analyze","all"): analyze(root)
    except BaseException:
        save_unit(root / "failures" / uuid4().hex,{"failure.json":{"command":args.command,"traceback":traceback.format_exc(),"records_preserved":True}})
        raise


if __name__=="__main__": main()
