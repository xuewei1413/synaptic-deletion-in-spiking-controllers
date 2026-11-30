"""Read-only interpretation after the sealed prospective test and native review."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np

from .layer_rule_holdout import verify, branch_key
from .layer_rule_holdout_rules import PHASES
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit
from .e5d_new_parents.storage import arrays, check_ref


def first_difference(a, b):
    n=min(len(a),len(b)); indices=np.flatnonzero(a[:n]!=b[:n])
    return int(indices[0])+1 if len(indices) else n+1 if len(a)!=len(b) else None


def run(root):
    plan=verify(root); reviewed=complete(root/"independent_review"); assert reviewed
    assert read(reviewed/"review.json")["summary_sha256"]==sha(root/"summary.json")
    summary=read(root/"summary.json")
    paths=list(root.glob("**/completion.json"))
    paths=[p for p in paths if not any(k in p.relative_to(root).parts for k in ("interpretation","completion_checks","delivery"))]
    pins={str(p):sha(p) for p in paths}
    pins[str(root/"summary.json")]=sha(root/"summary.json")
    pins[str(Path(__file__).resolve())]=sha(Path(__file__))
    details={}; clocks=[]
    for key,item in summary["comparison"].items():
        pu=complete(root/"forecasts"/key); tu=complete(root/"truth"/key)
        prediction,actual=arrays(pu),arrays(tu)
        n=min(len(actual["actions"]),len(prediction["actions"]))
        h0,h1=prediction["dense_spikes"][:n,:,8:126],actual["dense_spikes"][:n,:,8:126]
        details[key]={"hidden_pre_max_abs_common_windows":float(np.max(np.abs(prediction["dense_v_pre"][:n,:,8:126]-actual["dense_v_pre"][:n,:,8:126]))),
            "output_pre_max_abs_common_windows":float(np.max(np.abs(prediction["dense_v_pre"][:n,:,-2:]-actual["dense_v_pre"][:n,:,-2:]))),
            "hidden_extra_spikes":int((h0 & ~h1).sum()),"hidden_missing_spikes":int((~h0 & h1).sum()),
            "forecast_guards_consumed":int(prediction["guard_incoming"].sum()),"mode":item["mode"],"variant":item["variant"]}
        clocks.append(read(tu/"completion.json")["finished_at_utc"])
    confusion={method:{truth:dict.fromkeys(PHASES,0) for truth in PHASES} for method in ("mechanistic","dose","static")}
    row_details=[]; by_graph=defaultdict(list); dose=defaultdict(Counter); by_stage=defaultdict(Counter)
    for row in summary["rows"]:
        aid,gid=row["trial"],row["graph"]
        a=arrays(complete(root/"truth"/branch_key(aid,"z","closed_loop")))
        b=arrays(complete(root/"truth"/branch_key(aid,gid,"closed_loop")))
        first=first_difference(a["actions"],b["actions"])
        category="background_failed" if not row["baseline_complete"] else "new_failure" if row["new_failure"] else "retained"
        phase=row["phase_actual"]["phase"] if row["phase_actual"] else None
        if phase:
            for method in confusion:
                prediction=row["phase_forecast"]["phase"] if method=="mechanistic" else row[method+"_phase"]
                confusion[method][phase][prediction]+=1
            by_stage[phase][category]+=1
        gm=read(check_ref(root,plan["graphs"][gid])/"record.json")
        dose[str(gm["dose"])][category]+=1
        if row["baseline_complete"]: by_graph[gid].append((aid,bool(row["new_failure"])))
        row_details.append({"pair":row["pair_id"],"network_seed":row["network_seed"],"dose":gm["dose"],"phase":phase,
            "outcome":category,"original_remaining_steps":len(a["actions"]),"deleted_remaining_steps":len(b["actions"]),
            "first_closed_action_difference_one_based":first,"early_score":row["early_risk"],
            "threshold_false_negative":bool(row["new_failure"] and row["early_risk"] is not None and row["early_risk"]<.5),
            "threshold_false_positive":bool(row["baseline_complete"] and not row["new_failure"] and row["early_risk"] is not None and row["early_risk"]>=.5),
            "cart_crossed":row["deleted_actual"]["cart_crossed"],"angle_crossed":row["deleted_actual"]["angle_crossed"]})
    mixed={gid:items for gid,items in by_graph.items() if len(items)==2 and len({v for _,v in items})==2}
    features=[read(check_ref(root,ref)/"record.json")["features"] for ref in plan["graphs"].values()]
    static_range={name:[float(min(x[i] for x in features)),float(max(x[i] for x in features))] for i,name in enumerate(read(check_ref(root,plan["rule"])/"record.json")["features"])}
    eligible=[r for r in row_details if r["outcome"]!="background_failed"]
    per_parent_brier_wins={baseline:sum(summary["risk_evaluation"]["early"]["parent_brier"][parent]<value for parent,value in summary["risk_evaluation"][baseline]["parent_brier"].items()) for baseline in ("dose","static")}
    result={"new_simulation_steps":0,"new_training":0,"summary_sha256":sha(root/"summary.json"),"source_sha256":sha(Path(__file__)),
        "phase_confusion_rows_actual_columns_forecast":confusion,"by_stage_outcomes":dict(by_stage),"by_dose_outcomes":dict(dose),
        "branch_details":details,"row_details":row_details,"mixed_outcome_graphs_two_baseline_complete_trials":mixed,
        "two_baseline_complete_graphs":sum(len(items)==2 for items in by_graph.values()),"static_feature_ranges":static_range,
        "hidden_pre_max_abs":max(v["hidden_pre_max_abs_common_windows"] for v in details.values()),
        "output_pre_max_abs":max(v["output_pre_max_abs_common_windows"] for v in details.values()),
        "hidden_extra_spikes":sum(v["hidden_extra_spikes"] for v in details.values()),"hidden_missing_spikes":sum(v["hidden_missing_spikes"] for v in details.values()),
        "guard_consumptions_across_forecast_branches":sum(v["forecast_guards_consumed"] for v in details.values()),
        "early_macro_brier_better_parent_counts":per_parent_brier_wins,"eligible_outcomes":dict(Counter(r["outcome"] for r in eligible)),
        "last_native_completion_at_utc":max(clocks),"pinned":pins}
    assert all(sha(Path(p))==h for p,h in pins.items())
    old=complete(root/"interpretation")
    if old: assert read(old/"report.json")==result
    else: old=save_unit(root/"interpretation",{"report.json":result})
    dest=root/"interpretation_sources"/Path(__file__).name; dest.parent.mkdir(exist_ok=True)
    if not dest.exists(): shutil.copy2(Path(__file__),dest)
    assert sha(dest)==sha(Path(__file__))
    print(old)
    for k in ("by_stage_outcomes","by_dose_outcomes","mixed_outcome_graphs_two_baseline_complete_trials","two_baseline_complete_graphs","static_feature_ranges","hidden_pre_max_abs","output_pre_max_abs","hidden_extra_spikes","hidden_missing_spikes","guard_consumptions_across_forecast_branches","early_macro_brier_better_parent_counts","last_native_completion_at_utc"): print(k,result[k])


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",type=Path); run(p.parse_args().root.resolve())
