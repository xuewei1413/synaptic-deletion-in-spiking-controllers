"""New graphs and original-only anchors; no perturbed future in predictor inputs."""

import numpy as np
from .storage import (read, sha, complete, save_unit, arrays, receipt, check_ref, write_json,
    now, count, space, encoder, progress, gym)
from ..e6_new_networks.training import accepted
from ..e6_joint_holdout.storage import anchor_step, signature
from ..e2_lesion.edits import hh_edges, sample_edges, apply
from ..e2_m1.environment import capture, clone
from ..e5c_truth.native import rollout as native, review
from ..e5_predictive_correction.model import rollout as forecast, operation
from ..e5b_path_timing.model import operation as native_operation
from ..e5b_path_timing.checks import check


def inventory(root, cfg):
    unit = complete(root/"inventory")
    if unit:
        return read(unit/"inventory.json")
    tg = complete(root/"training_gate")
    assert tg and read(tg/"gate.json")["status"] == "eligible_networks_frozen"
    networks = accepted(root,cfg)
    assert len(networks) == 8
    variants,originals = [],[]
    for n in networks:
        seed = n["network_seed"]
        raw = arrays(check_ref(root,n["reference"]))
        used = set()
        for rep in range(2):
            rng = cfg["edge_seed_base"]+100*cfg["evolution_seeds"].index(seed)+rep
            retries = 0
            while True:
                edges = sample_edges(raw["a0"],int(len(hh_edges(raw["a0"]))* .2),rng)
                sig = signature(edges)
                if sig not in used:
                    break
                rng += 10000
                retries += 1
                assert retries <= 100
            used.add(sig)
            ad,wd,quality = apply(raw["a0"],raw["w0"],raw["types"],edges)
            vid = f"n{seed}_d20_r{rep}"
            v = {"id":vid,"network_seed":seed,"dose":.2,"replicate":rep,"random_seed":rng,
                "duplicate_retries":retries,"combination_sha256":sig,"deletion_count":len(edges)}
            vu = complete(root/"structures"/vid) or save_unit(root/"structures"/vid,
                {"variant.json":v,"quality.json":quality},{**raw,"wd":wd,"ad":ad,"selected":edges})
            assert read(vu/"variant.json") == v
            variants.append({**v,"reference":receipt(vu,root)})
        for ei,(episode,step) in enumerate(zip(cfg["record_seeds"],cfg["requested_steps"])):
            originals.append({"id":f"n{seed}_e{episode}","network_seed":seed,"episode_seed":episode,
                "requested_step":step,"episode_index":ei,"network_reference":n["reference"]})
    assert len(variants) == 16 and len(originals) == 16
    content = {"networks":networks,"variants":variants,"originals":originals,
        "contexts_planned":32,"formal_truth_count":count(root,"truth"),"created_utc":now()}
    assert not content["formal_truth_count"]
    save_unit(root/"inventory",{"inventory.json":content})
    progress(root,"graphs_and_original_inventory_frozen")
    return content


def originals(root, inv, limit):
    if complete(root/"original_gate"):
        return
    made = 0
    enc = encoder(root)
    for o in inv["originals"]:
        if complete(root/"zero_checks"/o["id"]):
            continue
        raw = arrays(check_ref(root,o["network_reference"]))
        unit = complete(root/"originals"/o["id"])
        space(root)
        if unit is None:
            env = gym.make("CartPole-v1")
            try:
                obs,_ = env.reset(seed=o["episode_seed"])
                initial = capture(env,obs)
            finally:
                env.close()
            data = native(raw["w0"],raw["w0"],np.zeros(128),enc,initial,native_operation())
            quality = review(data,raw["w0"],np.zeros(128),enc,initial,native_operation())
            unit = save_unit(root/"originals"/o["id"],{"original.json":{**o,"preparation_not_formal_truth":True,
                "created_utc":now()},"initial_environment.json":initial,"quality.json":quality},data)
        data = arrays(unit)
        step = anchor_step(o["requested_step"],len(data["actions"]))
        au = complete(root/"anchors"/o["id"])
        if au is None:
            env,obs = clone(read(unit/"initial_environment.json"))
            try:
                for wi in range(step):
                    np.testing.assert_array_equal(obs,data["observations"][wi])
                    obs,_,term,trunc,_ = env.step(int(data["actions"][wi]))
                    np.testing.assert_array_equal(env.unwrapped.state,data["environment_state_after"][wi])
                    assert not term and not trunc
                np.testing.assert_array_equal(obs,data["observations"][step])
                snap = capture(env,obs)
            finally:
                env.close()
            au = save_unit(root/"anchors"/o["id"],{"environment.json":snap,"anchor.json":{
                **o,"actual_step":step,"fallback_used":step!=o["requested_step"],
                "original_windows":len(data["actions"]),"original_failure":bool(data["terminated"].any()),
                "original":receipt(unit,root)}},{"initial_v":data["start_v"][step]})
        initial = arrays(au)["initial_v"]
        snap = read(au/"environment.json")
        pred = forecast(raw["w0"],raw["w0"],initial,enc,snap,operation())
        quality = check(pred,raw["w0"],raw["w0"],initial,enc,snap,native_operation())
        compared = ("observations","actions","counts","terminated","truncated","environment_state_after",
            "start_v","dense_v_pre","dense_v_post","dense_spikes","dense_synaptic")
        for key in compared:
            np.testing.assert_array_equal(pred[key],data[key][step:],err_msg=key)
        save_unit(root/"zero_checks"/o["id"],{"check.json":{"passed":True,"quality":quality,
            "original":receipt(unit,root),"anchor":receipt(au,root),"arrays_compared":list(compared),
            "engineering_rollout_not_formal_forecast":True,"created_utc":now()}})
        made += 1
        progress(root,"originals_and_zero_deletion_checks",last_completed=o["id"])
        print("original zero reviews",count(root,"zero_checks"),"/16",flush=True)
        if made >= limit:
            return
    assert count(root,"originals") == count(root,"zero_checks") == 16
    save_unit(root/"original_gate",{"gate.json":{"passed":True,"entries":[
        {"id":o["id"],**receipt(complete(root/"zero_checks"/o["id"]),root)} for o in inv["originals"]],"created_utc":now()}})


def contexts(root, inv):
    if complete(root/"contexts"):
        return
    assert complete(root/"original_gate") and not count(root,"baselines") and not count(root,"truth")
    groups = []
    for o in inv["originals"]:
        au = complete(root/"anchors"/o["id"])
        anchor = read(au/"anchor.json")
        for v in [v for v in inv["variants"] if v["network_seed"] == o["network_seed"]]:
            vu = check_ref(root,v["reference"])
            raw = arrays(vu)
            g = {"id":f"c{len(groups):02d}","network_seed":o["network_seed"],"episode_seed":o["episode_seed"],
                "elapsed_steps":anchor["actual_step"],"requested_step":o["requested_step"],
                "fallback_used":anchor["fallback_used"],"source_anchor_id":o["id"],
                "variant_id":v["id"],"holdout_type":"new_parent","targets":[]}
            iu = complete(root/"inputs"/g["id"]) or save_unit(root/"inputs"/g["id"],
                {"environment.json":read(au/"environment.json"),"origin.json":{"anchor":receipt(au,root),
                    "variant":v["reference"],"true_future_observations_copied":False}},
                {"w0":raw["w0"],"wd":raw["wd"],"initial_v":arrays(au)["initial_v"]})
            groups.append({**g,"input_reference":receipt(iu,root)})
    assert len(groups) == 32 and len({g["id"] for g in groups}) == 32
    cfg = {"schema":"E5D-new-parent-contexts-v1","groups":groups,"new_truth_authorized":True,
        "single_window_upper_bound":2048,"primary_forecast_upper_bound":256,
        "all_full_forecast_upper_bound":384,"created_utc":now()}
    cu = save_unit(root/"contexts",{"context_plan.json":cfg})
    write_json(root/"context_plan.json",read(cu/"context_plan.json"))
    progress(root,"all_new_parent_inputs_frozen")
