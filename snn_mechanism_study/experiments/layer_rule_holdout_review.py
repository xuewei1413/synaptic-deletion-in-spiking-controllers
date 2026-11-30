"""Separate holdout lineage, native dynamics, classification and risk review."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,check_ref
from .e5e_v04_independent_review import physical_update

LABELS=("no_output_current_detected","current_without_output_spike","spike_without_action","action_changed")


def native_check(data,weights,encoder,snapshot):
    np.testing.assert_array_equal(data["observations"],data["environment_states"].astype(np.float32)) if "environment_states" in data else None
    np.testing.assert_array_equal(data["start_v"][1:],data["window_final_v"][:-1])
    spikes=data["dense_spikes"]
    np.testing.assert_array_equal(spikes,data["dense_v_pre"]>=.4)
    post=np.where(spikes,0.,data["dense_v_pre"])
    np.testing.assert_array_equal(post,data["dense_v_post"])
    np.testing.assert_array_equal(post[:,-1],data["window_final_v"])
    np.testing.assert_array_equal(spikes.sum(axis=1),data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:,-2:],axis=1),data["actions"])
    nr=pr=0.
    for wi,obs in enumerate(data["observations"]):
        state,prev=data["start_v"][wi],np.zeros(128)
        drive=encoder.encode(obs)/5.
        for tick in range(20):
            syn=weights@prev if prev.any() else np.zeros(128)
            expected=.8*state; expected+=syn; expected[:8]+=drive
            nr=max(nr,float(np.max(np.abs(expected-data["dense_v_pre"][wi,tick]))))
            np.testing.assert_array_equal(syn,data["dense_synaptic"][wi,tick])
            state,prev=post[wi,tick],spikes[wi,tick].astype(float)
        if "environment_states" in data:
            expected=physical_update(data["environment_states"][wi],int(data["actions"][wi]),snapshot["parameters"])
            pr=max(pr,float(np.max(np.abs(expected-data["environment_state_after"][wi]))))
    assert nr<1e-12 and pr<1e-12
    if "environment_states" in data:
        np.testing.assert_array_equal(data["environment_states"][0],snapshot["state"])
        np.testing.assert_array_equal(data["environment_states"][1:],data["environment_state_after"][:-1])
        start=snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
        np.testing.assert_array_equal(data["elapsed_steps"],np.arange(start,start+len(data["actions"])))
    return {"neural_residual":nr,"physical_residual":pr,"steps":len(data["actions"])}


def phase(a,b):
    if not np.array_equal(np.argmax(a["counts"][:,-2:],axis=1),np.argmax(b["counts"][:,-2:],axis=1)): return LABELS[3]
    if not np.array_equal(a["dense_spikes"][:,:,-2:],b["dense_spikes"][:,:,-2:]): return LABELS[2]
    if np.max(np.abs(a["dense_synaptic"][:,:,-2:]-b["dense_synaptic"][:,:,-2:]))>1e-12: return LABELS[1]
    return LABELS[0]


def run(root):
    m,p,s=read(root/"manifest.json"),read(root/"plan.json"),read(root/"summary.json")
    assert all(sha(Path(f))==h for f,h in m["pinned"].items())
    assert sha(root/"plan.json")==m["plan_sha256"] and sha(root/"normalization/encoder.json")==m["encoder_sha256"]
    ru=check_ref(root,p["rule"]); rule=read(ru/"record.json")
    assert sha(ru/"record.json")==m["rule_sha256"]
    encoder=load_encoder(root/"normalization")
    pg,zg=complete(root/"prediction_gate"),complete(root/"zero_truth_gate"); assert pg and zg
    g=read(pg/"record.json"); zero_keys=set(read(zg/"record.json")["records"])
    assert len(g["records"])==len(list((root/"truth").glob("*/attempt_*/completion.json")))==s["available_branches"]
    assert max(f.stat().st_mtime for f in (root/"forecasts").glob("*/attempt_*/completion.json"))<(pg/"completion.json").stat().st_mtime
    assert max(f.stat().st_mtime for f in (root/"decisions").glob("*/attempt_*/completion.json"))<(pg/"completion.json").stat().st_mtime
    assert (pg/"completion.json").stat().st_mtime<min(f.stat().st_mtime for f in (root/"truth").glob("*/attempt_*/completion.json"))
    nonzero=[f for f in (root/"truth").glob("*/attempt_*/completion.json") if f.parent.parent.name not in zero_keys]
    if nonzero: assert (zg/"completion.json").stat().st_mtime<min(f.stat().st_mtime for f in nonzero)
    prefix_data={}; checked_prefix={}
    parent_root=root.parent/"E5E_M1_automatic_new_parents_20261105_v1"
    for t in p["trials"]:
        u=complete(root/"prefixes"/t["id"]); meta=read(u/"record.json"); d=arrays(u)
        assert datetime.fromisoformat(read(ru/"completion.json")["finished_at_utc"])<datetime.fromisoformat(meta["started_at_utc"])
        assert meta["episode_seed"]==t["episode_seed"]
        w0=arrays(check_ref(parent_root,t["parent_reference"]))["w0"]
        np.testing.assert_array_equal(d["start_v"][0],np.zeros(128))
        checked_prefix[t["id"]]=native_check(d,w0,encoder,meta["initial_snapshot"])
        assert len(d["actions"])<=40
        if meta["eligible"]:
            assert len(d["actions"])==40 and not d["terminated"].any() and not d["truncated"].any()
            np.testing.assert_array_equal(meta["snapshot"]["state"],d["environment_state_after"][-1])
            np.testing.assert_array_equal(d["final_v"],d["window_final_v"][-1])
        else: assert d["terminated"][-1] or d["truncated"][-1]
        prefix_data[t["id"]]=(t,meta,d,w0)
    for gid,ref in p["graphs"].items():
        gu=check_ref(root,ref); raw=arrays(gu); gm=read(gu/"record.json")
        np.testing.assert_array_equal(raw["wd"][tuple(raw["edges"].T)],0.)
        expected=raw["w0"].copy(); expected[tuple(raw["edges"].T)]=0.
        np.testing.assert_array_equal(expected,raw["wd"])
        assert gm["wd_sha256"]!=gm["prior_wd_sha256_compared"]
        assert gm["deleted_count"]==len(raw["edges"])
    reviewed={}
    for key,pref in g["records"].items():
        pu=check_ref(root,pref); pm=read(pu/"record.json"); tu=complete(root/"truth"/key)
        prediction,actual=arrays(pu),arrays(tu)
        trial,meta,pre,w0=prefix_data[pm["trial"]]
        weights=w0 if pm["variant"]=="z" else arrays(check_ref(root,p["graphs"][pm["variant"]]))["wd"]
        np.testing.assert_array_equal(actual["start_v"][0],pre["final_v"])
        np.testing.assert_array_equal(prediction["start_v"][0],pre["final_v"])
        assert not actual["guard_saved"].any() and not actual["guard_incoming"].any()
        info=native_check(actual,weights,encoder,meta["snapshot"])
        if pm["mode"]=="fixed_input":
            stimulus=arrays(complete(root/"stimuli"/trial["id"]))["observations"]
            zp=arrays(complete(root/"forecasts"/(trial["id"]+"_z_closed_loop")))
            np.testing.assert_array_equal(stimulus,zp["observations"][:6])
            np.testing.assert_array_equal(actual["observations"],stimulus)
            assert len(actual["actions"])==6 and "environment_states" not in actual
        else:
            assert actual["terminated"][-1] or actual["truncated"][-1]
            assert len(actual["actions"])<=460
        if key in zero_keys:
            for field in actual: np.testing.assert_array_equal(actual[field],prediction[field])
        out=s["comparison"][key]
        for field,flag in (("actions","actions_whole_exact"),("dense_spikes","output_spikes_whole_exact"),("counts","output_counts_whole_exact")):
            a,b=prediction[field],actual[field]
            if field=="counts": a,b=a[:,-2:],b[:,-2:]
            if field=="dense_spikes": a,b=a[:,:,-2:],b[:,:,-2:]
            assert out[flag]==bool(np.array_equal(a,b))
        if pm["mode"]=="closed_loop":
            assert out["environment_whole_exact"]==bool(np.array_equal(prediction["environment_state_after"],actual["environment_state_after"]))
            assert out["duration_and_failure_exact"]==((len(prediction["actions"]),bool(prediction["terminated"].any()))==(len(actual["actions"]),bool(actual["terminated"].any())))
        reviewed[key]=info
        print("review",len(reviewed),key,flush=True)
    risk_by_model={k:defaultdict(list) for k in ("dose","static","early","full")}
    stage_correct={"mechanistic":0,"dose":0,"static":0}
    for row in s["rows"]:
        aid,gid=row["trial"],row["graph"]
        gm=read(check_ref(root,p["graphs"][gid])/"record.json")
        x=np.asarray(gm["features"]); scale=np.asarray(rule["scale"])
        neighbors=sorted(rule["prototypes"],key=lambda z:(float(np.sum(((np.asarray(z["x"])-x)/scale)**2)),z["id"]))[:5]
        dose=rule["dose"][str(gm["dose"])]
        assert row["nearest_prototypes"]==[z["id"] for z in neighbors]
        assert row["dose_risk"]==dose["risk"]
        assert row["static_risk"]==float(np.mean([z["risk"] for z in neighbors]))
        assert row["dose_phase"]==LABELS[int(np.argmax(dose["phase_probabilities"]))]
        assert row["static_phase"]==LABELS[int(np.argmax(np.mean([z["phase_probabilities"] for z in neighbors],axis=0)))]
        original=arrays(complete(root/"truth"/(aid+"_z_closed_loop")))
        deleted=arrays(complete(root/"truth"/(aid+"_"+gid+"_closed_loop")))
        good=not original["terminated"].any() and bool(original["truncated"][-1])
        bad=bool(good and deleted["terminated"].any())
        assert row["baseline_complete"]==good and row["new_failure"]==bad
        if row["phase_actual"]:
            zf=arrays(complete(root/"truth"/(aid+"_z_fixed_input"))); df=arrays(complete(root/"truth"/(aid+"_"+gid+"_fixed_input")))
            label=phase(zf,df); assert label==row["phase_actual"]["phase"]
            zp=arrays(complete(root/"forecasts"/(aid+"_z_fixed_input"))); dp=arrays(complete(root/"forecasts"/(aid+"_"+gid+"_fixed_input")))
            assert phase(zp,dp)==row["phase_forecast"]["phase"]
            timing_only=bool(not np.array_equal(zf["dense_spikes"][:,:,-2:],df["dense_spikes"][:,:,-2:]) and np.array_equal(zf["counts"][:,-2:],df["counts"][:,-2:]))
            assert row["phase_actual"]["timing_only"]==timing_only
            for model in stage_correct:
                predicted=row["phase_forecast"]["phase"] if model=="mechanistic" else row[model+"_phase"]
                stage_correct[model]+=predicted==label
            assert row["early_risk"]==rule["phase"][row["phase_forecast"]["phase"]]["risk"]
        if good and row["risk"]["early"] is not None:
            for model in risk_by_model:
                risk_by_model[model][str(row["network_seed"])].append((row["risk"][model]-int(bad))**2)
    assert stage_correct==s["phase_correct_counts"]
    macro={k:float(np.mean([np.mean(v) for v in groups.values()])) if groups else None for k,groups in risk_by_model.items()}
    for k,v in macro.items(): assert v==s["risk_evaluation"][k]["macro_brier"]
    assert all(sha(Path(f))==h for f,h in m["pinned"].items())
    result={"engineering_and_provenance_passed":True,"native_branches_reviewed":len(reviewed),"prefixes_reviewed":len(checked_prefix),
        "reviewed":reviewed,"checked_prefix":checked_prefix,"rules_precede_fresh_prefixes":True,"all_predictions_and_decisions_precede_truth":True,
        "zero_reproduction_branches":len(zero_keys),"stage_correct_counts":stage_correct,"macro_brier_independently_recomputed":macro,
        "summary_sha256":sha(root/"summary.json"),"source_sha256":sha(Path(__file__)),"early_improvement_is_separate_scientific_result":True}
    old=complete(root/"independent_review")
    if old: assert read(old/"review.json")==result
    else: old=save_unit(root/"independent_review",{"review.json":result})
    dest=root/"review_sources"/Path(__file__).name; dest.parent.mkdir(exist_ok=True)
    if not dest.exists(): shutil.copy2(Path(__file__),dest)
    assert sha(dest)==sha(Path(__file__))
    write_json(root/"status.json",{"stage":"completed_reviewed","forecasts":len(reviewed),"native_truth":len(reviewed),
        "stage_correct_counts":stage_correct,"early_brier_better_than_both_baselines":s["early_brier_better_than_both_baselines"],"new_training":0})
    print(old); print("MACRO BRIER",macro)


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",type=Path); run(p.parse_args().root.resolve())
