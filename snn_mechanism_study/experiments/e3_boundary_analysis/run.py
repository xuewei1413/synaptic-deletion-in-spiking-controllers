"""Read the archived grid and produce auditable paired boundary tables."""

import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import csv
from datetime import datetime,timezone
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys
import time
import unittest
from uuid import uuid4

import scipy
from scipy.stats import spearmanr
from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT,STUDY,np,now,read_json,sha256,verify_unit,complete_unit,new_unit,seal,
)
from snn_mechanism_study.experiments.e3_m1.io import write_json
from snn_mechanism_study.experiments.e3_a_boundary.storage import verify_run
from .core import loss,longest_run,groups,aggregate,make_curves,paired_factor,contrasting_pairs

SOURCE=STUDY/"results/E3_A_M1_boundary_measurement_20261026T032924_6c267d"
PROTOCOL=STUDY/"protocols/E3_A_M1_boundary_analysis_v1_20261026.md"
PLAN_HASH="7161b9342112690a81ed11dbe4310a0b6b108757542ede18cfcae8106d24d826"
AUDIT_HASH="1df4f8bf6735ffaf28f7b4d81debc221ee1eff31e8138dde4581c5e2c441420a"


def table(path,rows):
    rows=list(rows)
    if not rows:
        path.write_text("",encoding="utf-8")
        return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})


def load(unit,mode):
    keys=["counts","actions","neural_actions","window_final_v","dense_output_delta"]
    keys+=(["dense_spikes"] if mode=="fixed_input" else
            ["environment_states","environment_state_after","rewards","terminated","truncated"])
    with np.load(unit/"trajectory.npz",allow_pickle=False) as z:
        return {k:z[k].copy() for k in keys}


def recovery(data,baseline,duration):
    for wi in range(duration,20):
        if all(np.array_equal(data[k][wi:],baseline[k][wi:]) for k in ("counts","actions","window_final_v","dense_spikes")):
            return wi+1
    return None


def measures(case,data,baseline,metrics,anchor):
    n,n0=len(data["actions"]),len(baseline["actions"])
    np.testing.assert_array_equal(data["neural_actions"],np.argmax(data["counts"][:,-2:],axis=1))
    if case["operation"]["arm"]!="interface":
        np.testing.assert_array_equal(data["actions"],data["neural_actions"])
    q0,q=data["counts"][0,-2:],baseline["counts"][0,-2:]
    changes=data["counts"][:min(n,n0),-2:]-baseline["counts"][:min(n,n0),-2:]
    changed=data["actions"][:min(n,n0)]!=baseline["actions"][:min(n,n0)]
    first=np.flatnonzero(changed)
    delta=data["dense_output_delta"]
    amount=float(np.linalg.norm(delta,axis=2).sum())
    if not np.isclose(amount,metrics["operation_l2_time_sum"],rtol=0,atol=1e-10):
        raise ValueError("Stored operation norm differs")
    result=dict(counts_first=q0.astype(int).tolist(),baseline_counts_first=q.astype(int).tolist(),
        delta_first=(q0-q).astype(int).tolist(),first_count_delta_l1=int(np.abs(q0-q).sum()),
        action_changed=bool(changed.any()),first_action_difference=None if not len(first) else int(first[0])+1,
        action_difference_count=int(changed.sum()),budget_l2=amount,budget_first_l2=float(np.linalg.norm(delta[0],axis=1).sum()),
        count_change_l1=float(np.abs(changes).sum()))
    if result["action_changed"]!=metrics["action_changed"] or bool(np.any(changes))!=metrics["output_count_changed"]:
        raise ValueError("Stored response flag differs")
    if case["mode"]=="fixed_input":
        duration=case["operation"]["duration"]
        result.update(recovery_window=recovery(data,baseline,duration),
            action_sequence_op=data["actions"][:duration].astype(int).tolist(),
            action_diff_op=int(changed[:duration].sum()),longest_action_diff_op=longest_run(changed[:duration]),
            prefix_count_l1=float(np.abs(changes[:duration]).sum()),
            final_output_v_first=data["window_final_v"][0,-2:].tolist(),
            delta_output_v_first=(data["window_final_v"][0,-2:]-baseline["window_final_v"][0,-2:]).tolist())
        if result["recovery_window"]!=metrics["core_equal_from_window_after_operation"]:
            raise ValueError("Stored recovery differs")
    else:
        horizon=500-anchor["completed_environment_steps"]
        term,trunc=bool(data["terminated"][-1]),bool(data["truncated"][-1])
        term0,trunc0=bool(baseline["terminated"][-1]),bool(baseline["truncated"][-1])
        L=loss(n0,n,horizon)
        D100=float((baseline["rewards"][:100].sum()-data["rewards"][:100].sum())/100)
        if L!=metrics["full_remaining_loss_fraction"] or D100!=metrics["D100"] or n0-n!=metrics["lost_steps"]:
            raise ValueError("Stored paired loss differs")
        release=case["operation"]["duration"]
        result.update(remaining_steps=n,reference_steps=n0,horizon=horizon,lost_steps=n0-n,loss=L,D100=D100,
            terminated=term,truncated=trunc,baseline_cap=bool(trunc0 and not term0),
            strict_preserved=bool(trunc0 and not term0 and trunc and not term),
            extra_failure=bool(trunc0 and not term0 and term),
            boundary_termination=bool(term and trunc),
            earlier_during_op=bool(n<n0 and n<=release),earlier_after_op=bool(n<n0 and n>release),
            late_loss_after100=bool(n<n0 and n>100),
            release_observed=bool(n>release),
            release_pole_angle=None if n<=release else float(data["environment_state_after"][release-1,2]),
            release_pole_speed=None if n<=release else float(data["environment_state_after"][release-1,3]),
            release_cart_position=None if n<=release else float(data["environment_state_after"][release-1,0]),
            pole_peak=float(np.abs(data["environment_state_after"][:,2]).max()),
            cart_peak=float(np.abs(data["environment_state_after"][:,0]).max()),
            all_actions_same=bool(np.all(data["actions"]==data["actions"][0])))
    return result


def correlation(rows,x,y):
    a,b=[r[x] for r in rows],[r[y] for r in rows]
    if len(set(a))<2 or len(set(b))<2:
        return None
    return float(spearmanr(a,b).statistic)


def analyze():
    started=time.perf_counter()
    if np.__version__!="1.26.4":raise ValueError("Original numerical runtime required")
    plan=verify_run(SOURCE)
    state=read_json(SOURCE/"progress.json")
    if state["status"]!="measurement_completed" or sha256(SOURCE/"plan.json")!=PLAN_HASH:
        raise ValueError("Completed source differs")
    original=SOURCE/state["analysis"];verify_unit(original)
    if sha256(original/"audit.json")!=AUDIT_HASH:raise ValueError("Source audit differs")
    audit,source_summary=read_json(original/"audit.json"),read_json(original/"summary.json")
    anchors={a["id"]:a for a in plan["anchors"]}
    cases={c["id"]:c for c in plan["cases"]}
    units={}
    for cid,entry in audit["branches"].items():
        unit=SOURCE/entry["unit"]
        if sha256(unit/"completion.json")!=entry["sha256"]:raise ValueError("Branch receipt differs")
        units[cid]=unit
    if set(cases)!=set(units) or len(units)!=2688:raise ValueError("Incomplete source grid")
    sham={}
    metrics={cid:read_json(unit/"metrics.json") for cid,unit in units.items()}
    for case in plan["cases"]:
        if case["is_sham"]:sham[(case["anchor_id"],case["mode"])]=load(units[case["id"]],case["mode"])
    results={}
    for index,case in enumerate(plan["cases"]):
        data=load(units[case["id"]],case["mode"])
        value=measures(case,data,sham[(case["anchor_id"],case["mode"])],metrics[case["id"]],anchors[case["anchor_id"]])
        results[case["id"]]=value
        if (index+1)%384==0:print(dict(reread=index+1,total=2688),flush=True)
    rows=[]
    lookup={(c["anchor_id"],json.dumps(c["operation"],sort_keys=True),c["mode"]):c for c in plan["cases"]}
    for case in plan["cases"]:
        if case["mode"]!="closed_loop":continue
        op=case["operation"];anchor=anchors[case["anchor_id"]]
        row=dict(case_id=case["id"],anchor_id=case["anchor_id"],network_seed=case["network_seed"],
                 arm=op["arm"],direction=op["direction"],phase=op["phase"],coverage=op["coverage"],duration=op["duration"])
        row.update(results[case["id"]])
        row["closed_action_changed"]=row.pop("action_changed")
        raw=anchor["state"]
        row.update(theta=raw[2],omega=raw[3],cart=raw[0],cart_speed=raw[1],band=anchor["band"],motion=anchor["motion"],
            extreme=anchor["extreme"],episode_seed=anchor["episode_seed"],anchor_step=anchor["completed_environment_steps"],
            pole_fraction=anchor["pole_fraction_of_limit"],cart_fraction=anchor["cart_fraction_of_limit"])
        row.update(fixed_case=None,fixed_action_changed=False,fixed_budget_l2=0.0,fixed_first_favored_margin_delta=0.0)
        fixed=lookup.get((case["anchor_id"],json.dumps(op,sort_keys=True),"fixed_input"))
        if fixed is not None:
            f=results[fixed["id"]]
            row.update(fixed_case=fixed["id"],**{"fixed_"+k:v for k,v in f.items()})
            row["fixed_first_counts"]=f["counts_first"]
            row["fixed_first_delta"]=f["delta_first"]
            row["fixed_recovered"]=f["recovery_window"] is not None
            if op["arm"]=="aligned":
                fav=op["direction"]
                row["fixed_first_favored_margin_delta"]=f["delta_first"][fav]-f["delta_first"][1-fav]
                force=2*fav-1
                row["force_with_tilt"]=bool(force*row["theta"]>0)
                row["force_with_angular_motion"]=bool(force*row["omega"]>0)
                baseline_action=int(sham[(case["anchor_id"],"closed_loop")]["actions"][0])
                row["favored_matches_initial_baseline_action"]=fav==baseline_action
        rows.append(row)
    main=[r for r in rows if r["arm"]=="aligned"]
    if len(main)!=1152 or sum(r["strict_preserved"] or (r["truncated"] and not r["terminated"]) for r in main)!=662:
        raise ValueError("Derived summary differs")
    if sum(r["terminated"] for r in main)!=490 or sum(r["fixed_action_changed"] for r in main)!=872:
        raise ValueError("Derived response count differs")
    durations=make_curves(main,"duration",[1,3,10])
    coverages=make_curves(main,"coverage",[1,3,6])
    direction_pairs=paired_factor(main,"direction",0,1)
    phase_pairs=paired_factor(main,"phase",1,15)
    coverage_pairs=paired_factor(main,"coverage",1,6)
    duration_pairs=paired_factor(main,"duration",1,10)
    first_counts_examples=contrasting_pairs(main,["anchor_id","direction","duration","fixed_first_counts","fixed_first_delta"])
    state_examples=contrasting_pairs(main,["network_seed","direction","phase","coverage","duration","fixed_first_counts","fixed_baseline_counts_first"])
    inv=[]
    for key,part in groups(main,["anchor_id","direction","phase","duration"]).items():
        part=sorted(part,key=lambda r:r["coverage"])
        for i,a in enumerate(part):
            for b in part[i+1:]:
                if b["fixed_first_favored_margin_delta"]>a["fixed_first_favored_margin_delta"] and b["loss"]<a["loss"]:
                    inv.append(dict(smaller=a["case_id"],larger=b["case_id"],margin_a=a["fixed_first_favored_margin_delta"],
                        margin_b=b["fixed_first_favored_margin_delta"],loss_a=a["loss"],loss_b=b["loss"],gap=a["loss"]-b["loss"]))
    inv.sort(key=lambda r:(-r["gap"],r["smaller"]))
    selected_direction=sorted([p for p in direction_pairs if p["only_a_failed"] or p["only_b_failed"]],
                              key=lambda p:(-abs(p["loss_b_minus_a"]),p["a_case"]))
    nonmono=sorted([c for c in durations if c["baseline_cap"] and c["nonmonotone"]],key=lambda c:(-max(c["losses"]),c["anchor_id"]))
    correlations=[]
    for seed in range(261022100,261022104):
        part=[r for r in main if r["network_seed"]==seed]
        for variable in ("fixed_first_favored_margin_delta","fixed_prefix_count_l1","fixed_longest_action_diff_op","fixed_budget_l2"):
            correlations.append(dict(network_seed=seed,n_conditions=len(part),variable=variable,
                spearman_loss=correlation(part,variable,"loss"),interpretation="descriptive within network; repeated conditions; no p value"))
    interface=[]
    for row in rows:
        if row["arm"]!="interface":continue
        strong=next(r for r in main if r["anchor_id"]==row["anchor_id"] and r["direction"]==row["direction"] and
                    (r["phase"],r["coverage"],r["duration"])==(1,6,10))
        a=load(units[strong["case_id"]],"closed_loop");b=load(units[row["case_id"]],"closed_loop")
        upto=min(10,len(a["actions"]),len(b["actions"]))
        interface.append(dict(anchor_id=row["anchor_id"],network_seed=row["network_seed"],direction=row["direction"],
            strong_case=strong["case_id"],interface_case=row["case_id"],strong_loss=strong["loss"],interface_loss=row["loss"],
            strong_steps=strong["remaining_steps"],interface_steps=row["remaining_steps"],
            first10_actions_equal=bool(np.array_equal(a["actions"][:upto],b["actions"][:upto])),prefix_compared=upto,
            strong_preserved=strong["strict_preserved"],strong_terminated=strong["terminated"]))
    root=STUDY/"results"/("E3_A_M1_boundary_analysis_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid4().hex[:6])
    root.mkdir();(root/"tables").mkdir()
    outputs=dict(conditions=rows,main_grid=main,duration_curves=durations,coverage_curves=coverages,
        direction_pairs=direction_pairs,phase_pairs=phase_pairs,coverage_pairs=coverage_pairs,duration_pairs=duration_pairs,
        by_network=aggregate(main,["network_seed"]),by_duration=aggregate(main,["duration"]),
        by_phase=aggregate(main,["phase"]),by_coverage=aggregate(main,["coverage"]),
        by_factor=aggregate(main,["phase","coverage","duration"]),
        by_network_factor=aggregate(main,["network_seed","phase","coverage","duration"]),
        by_motion=aggregate(main,["motion"]),by_band=aggregate(main,["band"]),
        by_force_tilt=aggregate(main,["force_with_tilt"]),by_force_motion=aggregate(main,["force_with_angular_motion"]),
        by_baseline_action=aggregate(main,["favored_matches_initial_baseline_action"]),
        by_anchor=aggregate(main,["anchor_id","network_seed","theta","omega","cart","pole_fraction","band","motion"]),
        first_count_counterexamples=first_counts_examples,state_counterexamples=state_examples,
        magnitude_inversions=inv,diagnostic_correlations=correlations,interface_pairs=interface)
    for name,values in outputs.items():table(root/"tables"/(name+".csv"),values)
    write_json(root/"derived.json",outputs)
    examples=dict(direction=None if not selected_direction else selected_direction[0],
        nonmonotone_duration=None if not nonmono else nonmono[0],
        same_first_counts=None if not first_counts_examples else first_counts_examples[0],
        same_counts_different_state=None if not state_examples else state_examples[0],
        magnitude_inversion=None if not inv else inv[0])
    write_json(root/"examples.json",examples)
    def pattern_counts(curves):
        answer={}
        for c in curves:
            if c["baseline_cap"]:answer[c["pattern"]]=answer.get(c["pattern"],0)+1
        return answer
    summary=dict(source_run=SOURCE.relative_to(PROJECT).as_posix(),no_new_simulation=True,no_prediction_fit=True,
        source_branches_reread=2688,main_conditions=1152,mother_networks=4,anchors=32,baseline_cap_anchors=31,
        main_earlier=sum(r["lost_steps"]>0 for r in main),main_improved=sum(r["lost_steps"]<0 for r in main),
        main_equal=sum(r["lost_steps"]==0 for r in main),strict_preserved=sum(r["strict_preserved"] for r in main),
        extra_failure=sum(r["extra_failure"] for r in main),raw_termination=sum(r["terminated"] for r in main),
        duration_patterns=pattern_counts(durations),coverage_patterns=pattern_counts(coverages),
        duration_nonmonotone=sum(c["baseline_cap"] and c["nonmonotone"] for c in durations),
        coverage_nonmonotone=sum(c["baseline_cap"] and c["nonmonotone"] for c in coverages),
        fixed_recovered=sum(r["fixed_recovered"] for r in main),
        fixed_recovered_and_earlier=sum(r["fixed_recovered"] and r["lost_steps"]>0 for r in main),
        earlier_during_operation=sum(r["earlier_during_op"] for r in main),
        earlier_after_operation=sum(r["earlier_after_op"] for r in main),
        late_loss_after100=sum(r["late_loss_after100"] for r in main),
        D100_zero_but_later_loss=sum(r["D100"]==0 and r["lost_steps"]>0 for r in main),
        fixed_action_unchanged_but_earlier=sum(not r["fixed_action_changed"] and r["lost_steps"]>0 for r in main),
        same_first_count_opposite_outcome_groups=len(first_counts_examples),same_counts_different_state_groups=len(state_examples),
        magnitude_inversion_pairs=len(inv),by_duration=outputs["by_duration"],by_network=outputs["by_network"],
        elapsed_seconds=time.perf_counter()-started)
    write_json(root/"summary.json",summary)
    files=common.source_files()+list(Path(__file__).parent.glob("*.py"))+[PROTOCOL]
    hashes={}
    for file in sorted(set(files)):
        rel=file.relative_to(PROJECT);target=root/"analysis_sources"/rel
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,target);hashes[rel.as_posix()]=sha256(file)
    verify_run(SOURCE)
    write_json(root/"provenance.json",dict(created_at_utc=now(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        startup_tests="15 passed before entrypoint analysis",
        source_manifest_sha256=sha256(SOURCE/"manifest.json"),
        source_plan_sha256=PLAN_HASH,source_audit_sha256=AUDIT_HASH,
        source_analysis_completion_sha256=sha256(original/"completion.json"),
        all_source_units_unchanged_after_analysis=True,source_code_sha256=hashes,
        source_receipts={k:sha256(v/"completion.json") for k,v in units.items()},
        dependent_records=True,uncertainty="network-specific values and paired counts; no pseudoreplicated p values"))
    seal(root)
    print(json.dumps(dict(directory=str(root),summary=summary),ensure_ascii=False),flush=True)
    return root


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments.e3_boundary_analysis.test_analysis")
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
    analyze()
