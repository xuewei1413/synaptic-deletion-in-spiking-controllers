"""Independent full-state execution strictly after the frozen prediction delivery."""

from datetime import datetime
import os
from .storage import TOKEN,read,complete,save_unit,arrays,receipt,now,count,space,context,progress
from .predict import sealed_request,checkpoint
from ..e5c_truth.native import rollout,review
from ..e5c_truth.run import entries,gate,validate_gate


def work(root,limit):
    plan = sealed_request(root)
    if complete(root/"truth_gate"):
        return
    if complete(root/"checkpoints/truth"):
        checkpoint(root,"truth",[],4)
    base = [c for c in plan["cases"] if c["operation"]["target"] is None]
    assert len(base)==32
    made = 0
    for c in plan["cases"]:
        if complete(root/"reviews"/c["id"]):
            continue
        if c["operation"]["target"] is not None:
            if not complete(root/"native_baseline_gate"):
                gate(root,"native_baseline_gate",entries(root,base))
            validate_gate(root,"native_baseline_gate",len(base))
        g = next(g for g in plan["groups"] if g["id"]==c["group_id"])
        raw,enc,snap = context(root,g)
        space(root)
        u = complete(root/"truth"/c["id"])
        if u is None:
            started = now()
            assert datetime.fromisoformat(started)>datetime.fromisoformat(plan["prediction_seal_utc"])
            data = rollout(raw["w0"],raw["wd"],raw["initial_v"],enc,snap,c["operation"])
            u = save_unit(root/"truth"/c["id"],{"record.json":{"case":c,"native_full_state":True,
                "prediction_state_loaded":False,"teacher_forced":False,"worker_token":TOKEN,
                "pid":os.getpid(),"started_utc":started,"created_utc":now()}},data)
        assert datetime.fromisoformat(read(u/"record.json")["started_utc"])>datetime.fromisoformat(plan["prediction_seal_utc"])
        quality = review(arrays(u),raw["wd"],raw["initial_v"],enc,snap,c["operation"])
        save_unit(root/"reviews"/c["id"],{"review.json":{"passed":True,"quality":quality,
            "record":receipt(u,root),"created_utc":now()}})
        if count(root,"truth")==4 and not complete(root/"checkpoints/truth"):
            checkpoint(root,"truth",sorted((root/"truth").glob("*/attempt_*/completion.json")),4)
        made += 1
        progress(root,"new_parent_native_truth",last_completed=c["id"])
        print("native truth reviews",count(root,"reviews"),"/",len(plan["cases"]),flush=True)
        if made>=limit:
            return
    assert count(root,"truth")==count(root,"reviews")==len(plan["cases"])
    if not complete(root/"native_baseline_gate"):
        gate(root,"native_baseline_gate",entries(root,base))
    gate(root,"truth_gate",entries(root,plan["cases"]))
    progress(root,"native_truth_complete_scoring_pending")
