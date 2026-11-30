"""Same E5-C screening and choices, scaled only to the approved new cohort."""

import os
from .storage import (TOKEN,read,sha,complete,save_unit,arrays,receipt,check_ref,write_json,
    now,count,space,context,progress)
from ..e5_predictive_correction.model import rollout,operation as zero_operation
from ..e5_predictive_correction.policy import choose
from ..e5_predictive_correction.run import independently_best
from ..e5b_path_timing.model import operation
from ..e5b_path_timing.checks import check
from ..e5b_path_timing.policy import screen,shortlist
from ..e5b_path_timing import run as probes_and_forecasts
from ..e5c_prospective.run import gate,validate,base_entries,case_for,outcome,controls
from ..e5c_prospective.policy import controls as matched_controls,merge_cases


def checkpoint(root,kind,paths,expected):
    u = complete(root/"checkpoints"/kind)
    if u:
        old = read(u/"checkpoint.json")
        assert old["worker_token"] != TOKEN
        assert all(sha(root/p)==h for p,h in old["files"].items())
        return
    if len(paths) == expected:
        save_unit(root/"checkpoints"/kind,{"checkpoint.json":{"worker_token":TOKEN,
            "files":{p.relative_to(root).as_posix():sha(p) for p in paths},"created_utc":now()}})


def baselines(root,config,limit):
    if complete(root/"baseline_gate"):
        return
    paths = sorted((root/"baselines").glob("*/attempt_*/completion.json"))
    if complete(root/"checkpoints/baselines"):
        checkpoint(root,"baselines",paths,4)
    made = 0
    for g in config["groups"]:
        if complete(root/"baseline_reviews"/g["id"]):
            continue
        raw,enc,snap = context(root,g)
        space(root)
        u = complete(root/"baselines"/g["id"])
        if u is None:
            data = rollout(raw["w0"],raw["wd"],raw["initial_v"],enc,snap,zero_operation())
            u = save_unit(root/"baselines"/g["id"],{"record.json":{"group":g,"prediction_only":True,
                "worker_token":TOKEN,"pid":os.getpid(),"created_utc":now()}},data)
        quality = check(arrays(u),raw["w0"],raw["wd"],raw["initial_v"],enc,snap,operation())
        save_unit(root/"baseline_reviews"/g["id"],{"review.json":{"passed":True,"quality":quality,
            "record":receipt(u,root),"created_utc":now()}})
        if count(root,"baselines") == 4 and not complete(root/"checkpoints/baselines"):
            checkpoint(root,"baselines",sorted((root/"baselines").glob("*/attempt_*/completion.json")),4)
        made += 1
        progress(root,"new_parent_baseline_forecasts",last_completed=g["id"])
        if made >= limit:
            return
    assert count(root,"baselines") == count(root,"baseline_reviews") == len(config["groups"])
    gate(root,"baseline_gate",base_entries(root,config["groups"]))


def screening(root,config):
    validate(root,"baseline_gate",len(config["groups"]))
    u = complete(root/"screening")
    if u is None:
        groups,cases = [],[]
        for original in config["groups"]:
            raw,_,_ = context(root,original)
            bu = complete(root/"baselines"/original["id"])
            summary = screen(original,raw["wd"],arrays(bu))
            candidates = summary.pop("candidates")
            g = {**original,"baseline_reference":receipt(bu,root),"screening":summary}
            groups.append(g)
            for wi in summary["replay_windows"]:
                cases.append({"id":g["id"]+f"__replay_w{wi+1:02d}","group_id":g["id"],
                    "window":wi,"operation":operation(),"role":"checkpoint_replay"})
            for c in candidates:
                cases.append({"id":g["id"]+"__"+c["operation"]["id"],"group_id":g["id"],
                    "window":c["operation"]["window"],"role":"probe",**c})
        cases.sort(key=lambda c:(c["role"]!="checkpoint_replay",c["id"]))
        assert len(cases)<=64*len(groups) and len({c["id"] for c in cases})==len(cases)
        u = save_unit(root/"screening",{"plan.json":{"groups":groups,"cases":cases,
            "single_window_calls":len(cases),"context_plan_sha256":sha(root/"context_plan.json"),
            "created_utc":now()}})
    if not (root/"plan.json").exists():
        write_json(root/"plan.json",read(u/"plan.json"))
    assert sha(root/"plan.json")==sha(u/"plan.json")


def select(root,plan):
    if complete(root/"shortlist"):
        return
    probes_and_forecasts.validate_gate(root,"probe_gate",len(plan["cases"]))
    assert not count(root,"forecasts")
    chosen,groups = [],[]
    for g in plan["groups"]:
        candidates = [{**c,"action_changed":read(complete(root/"probe_reviews"/c["id"])/"review.json")["effect"]["action_changed"]}
            for c in plan["cases"] if c["group_id"]==g["id"] and c["role"]=="probe"]
        selected = shortlist(candidates)
        chosen.extend(selected)
        groups.append({"id":g["id"],"action_changing_probes":sum(c["action_changed"] for c in candidates),
            "selected_ids":[c["id"] for c in selected]})
    assert len(chosen)<=8*len(plan["groups"])
    save_unit(root/"shortlist",{"shortlist.json":{"cases":chosen,"groups":groups,
        "source_plan_sha256":sha(root/"plan.json"),"full_forecast_count_at_selection":0,"created_utc":now()}})


def choices(root,plan):
    if complete(root/"choices"):
        return
    su = complete(root/"shortlist")
    primary = read(su/"shortlist.json")["cases"]
    probes_and_forecasts.validate_gate(root,"forecast_gate",len(primary))
    assert not count(root,"controls")
    decisions,final = [],[]
    for g in plan["groups"]:
        baseline = case_for(g,operation(),"baseline")
        cases = [baseline]+[{**c,"role":"candidate"} for c in primary if c["group_id"]==g["id"]]
        outcomes = [outcome(root,c) for c in cases]
        decision = choose(outcomes,baseline["id"])
        assert decision["selected_case_id"]==independently_best(outcomes,baseline["id"])
        selected = next(c for c in cases if c["id"]==decision["selected_case_id"])
        raw,_,_ = context(root,g)
        matches,metadata = matched_controls(g["id"],raw["wd"],arrays(check_ref(root,g["baseline_reference"])),selected["operation"])
        matched = [case_for(g,m["operation"],m["label"]) for m in matches]
        decisions.append({"group_id":g["id"],"network_seed":g["network_seed"],"holdout_type":g["holdout_type"],
            **decision,"selected_operation":selected["operation"],"primary_forecast_outcomes":outcomes,
            "controls":[{"label":m["label"],"case_id":c["id"]} for m,c in zip(matches,matched)],"matching":metadata})
        final.extend(cases+matched)
    final = merge_cases(final)
    assert len(final)<=12*len(plan["groups"])
    save_unit(root/"choices",{"choices.json":decisions,"final_plan.json":{"cases":final,
        "source_context_sha256":sha(root/"context_plan.json"),"source_plan_sha256":sha(root/"plan.json"),
        "shortlist":receipt(su,root),"control_forecasts_when_selected":0,"created_utc":now()}})


def seal(root,plan):
    if complete(root/"prediction_delivery"):
        return
    assert not count(root,"truth")
    final = read(complete(root/"choices")/"final_plan.json")
    pg = validate(root,"prediction_gate",len(final["cases"]))
    entries = {e["id"]:e for e in read(pg/"gate.json")["entries"]}
    cases = [{**c,"record":entries[c["id"]]["record"]} for c in final["cases"]]
    assert len(cases)<=384 and sum(c["operation"]["target"] is None for c in cases)==32
    request = {"groups":plan["groups"],"cases":sorted(cases,key=lambda c:(c["operation"]["target"] is not None,c["id"])),
        "decisions":read(complete(root/"choices")/"choices.json"),"prediction_gate":receipt(pg,root),
        "source_plan_sha256":sha(root/"plan.json"),"source_context_sha256":sha(root/"context_plan.json"),
        "truth_count_at_seal":0,"case_count":len(cases),"created_utc":now()}
    unit = complete(root/"truth_request") or save_unit(root/"truth_request",{"request.json":request})
    save_unit(root/"prediction_delivery",{"delivery.json":{"passed":True,"request":receipt(unit,root),
        "prediction_gate":receipt(pg,root),"case_count":len(cases),"created_utc":now()}})
    progress(root,"all_predictions_and_choices_sealed")


def sealed_request(root):
    du = complete(root/"prediction_delivery")
    assert du,"All predictions and choices must be sealed before native truth"
    delivery = read(du/"delivery.json")
    request = read(check_ref(root,delivery["request"])/"request.json")
    assert request["truth_count_at_seal"]==0 and 32<=request["case_count"]==len(request["cases"])<=384
    assert len({c["id"] for c in request["cases"]})==len(request["cases"])
    assert request["source_plan_sha256"]==sha(root/"plan.json")
    assert request["source_context_sha256"]==sha(root/"context_plan.json")
    pg = validate(root,"prediction_gate",len(request["cases"]))
    assert request["prediction_gate"]==delivery["prediction_gate"]==receipt(pg,root)
    records = {e["id"]:e["record"] for e in read(pg/"gate.json")["entries"]}
    for c in request["cases"]:
        assert c["record"]==records[c["id"]]
        check_ref(root,c["record"])
    return {**request,"prediction_seal_utc":delivery["created_utc"]}
