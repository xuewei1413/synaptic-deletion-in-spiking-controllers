"""G3 saved-array equations, pathway interactions and paired task consequences."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np
from .generalization_g1_review import unit, read, sha, arrays, env_after
from .e3c_formula_audit_v2.run import save_unit, write_json


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY/"results/M1_generalization_G3_20261111_v1"
BASE = ("observations", "encoded_drive", "preclip_z", "clipped_coordinate_mask", "start_v", "window_final_v",
        "threshold_pre", "spikes_packed", "counts", "actions")
ENV = ("environment_states", "environment_state_after", "next_observations", "elapsed_steps", "rewards",
       "terminated", "truncated", "cart_margin", "pole_margin", "cart_outward_speed", "pole_outward_speed")


def unpack(value):
    return np.unpackbits(value, axis=-1, count=128, bitorder="little").astype(bool)


@lru_cache(maxsize=4)
def source(path):
    return arrays(unit(Path(path).parent))


def same(a, b, byte=False):
    assert set(a) == set(b)
    for key in a:
        assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype, key
        np.testing.assert_array_equal(a[key], b[key])
        if byte: assert a[key].tobytes() == b[key].tobytes(), key


def baseline(raw, mode):
    stop = min(80, len(raw["actions"])) if mode == "fixed_input" else len(raw["actions"])
    return {k: raw[k][:stop] for k in BASE+(ENV if mode == "closed_loop" else ())}


def changes(spec, role):
    if role == "N": return []
    t, j, i = spec["tick"], spec["target"], spec["source"]
    if role == "M": j = spec["matched_target"]
    if role == "L": t = spec["late_tick"]
    first = t+1 if role in ("R", "RB") else t
    result = [(k, j, i) for k in range(first, t+3)]
    if role in ("B", "RB"): result.append((spec["tick"]+1, spec["output"], spec["target"]))
    return result


def audit(data, w, enc, snapshot, spec, b, prediction):
    pre, s = data["threshold_pre"], unpack(data["spikes_packed"])
    n = len(data["actions"])
    assert pre.shape == (n, 20, 128) and n > 0 and np.isfinite(pre).all()
    np.testing.assert_array_equal(pre >= .4, s)
    post = np.where(s, 0., pre)
    effective = data["effective_v_post"] if prediction else post
    np.testing.assert_array_equal(data["start_v"][0], np.zeros(128))
    np.testing.assert_array_equal(effective[:, -1], data["window_final_v"])
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(s.sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    previous = np.concatenate((np.zeros((n, 1, 128)), s[:, :-1].astype(float)), axis=1)
    prevv = np.concatenate((data["start_v"][:, None, :], effective[:, :-1]), axis=1)
    current = previous @ w.T
    edit = np.zeros_like(current)
    if spec is not None and spec["anchor_window"] < n:
        wi = spec["anchor_window"]
        modifications = defaultdict(list)
        for tick, target, src in changes(spec, b["role"]): modifications[tick].append((target, src))
        for tick, edges in modifications.items():
            wt = w.copy()
            for j, i in edges: wt[j, i] = 0.
            # Re-evaluate the temporary matrix in original order at edited ticks.
            current[wi, tick] = wt @ previous[wi, tick] if previous[wi, tick].any() else np.zeros(128)
            edit[wi, tick] = (wt-w) @ previous[wi, tick]
    u = .8*prevv
    u += current
    u[:, :, :8] += data["encoded_drive"][:, None, :]*1.0/5.0
    nr = float(abs(u-pre).max())
    assert nr <= 1e-12
    np.testing.assert_array_equal(edit, data["edit_current"])
    z = (data["observations"].astype(float)-np.array(enc["mu"]))/np.array(enc["sigma"])
    cl = np.clip(z, -enc["clip"], enc["clip"])
    drive = np.empty((n, 8))
    drive[:, ::2], drive[:, 1::2] = enc["input_gain"]*np.maximum(cl, 0), enc["input_gain"]*np.maximum(-cl, 0)
    np.testing.assert_array_equal(z, data["preclip_z"])
    np.testing.assert_array_equal(drive, data["encoded_drive"])
    np.testing.assert_array_equal(abs(z)>enc["clip"], data["clipped_coordinate_mask"])
    if spec is not None:
        np.testing.assert_allclose(data["selected_output_current"], current[:, :, spec["output"]], rtol=0, atol=1e-12)
        direct = w[spec["output"], spec["target"]]*previous[:, :, spec["target"]]
        if b["role"] in ("B", "RB") and spec["anchor_window"] < n:
            direct[spec["anchor_window"], spec["tick"]+1] = 0.
        np.testing.assert_array_equal(direct, data["selected_direct_current"])
    if prediction:
        rs = unpack(data["reference_spikes_packed"])
        rp = np.where(rs, 0., data["reference_pre"])
        np.testing.assert_array_equal(rp, data["reference_post"])
        np.testing.assert_array_equal(rs, data["reference_pre"] >= .4)
        rv0 = np.concatenate((np.zeros((1, 128)), rp[:-1, -1]), axis=0)
        rv = np.concatenate((rv0[:, None, :], rp[:, :-1]), axis=1)
        rsp = np.concatenate((np.zeros((n, 1, 128)), rs[:, :-1].astype(float)), axis=1)
        ur = .8*rv
        ur += rsp @ w.T
        ur[:, :, :8] += drive[:, None, :]/5.
        assert abs(ur-data["reference_pre"]).max() <= 1e-12
        np.testing.assert_array_equal(data["compression_injection"], effective-post)
        core, memory = unpack(data["base_correction_mask_packed"]), unpack(data["memory_mask_packed"])
        saved, incoming = unpack(data["guard_saved_mask_packed"]), unpack(data["guard_incoming_mask_packed"])
        assert (core[:, :, 8:126].sum(axis=2) <= 20).all()
        assert (memory[:, :, 8:126].sum(axis=2) <= 16).all()
        assert not (memory & core).any() and not memory[:, :, np.r_[0:8,126:128]].any()
        assert not saved[:, :-1].any() and (saved.sum(axis=2) <= 1).all()
        should_in = np.zeros_like(incoming)
        should_in[1:, 0] = saved[:-1, -1]
        np.testing.assert_array_equal(incoming, should_in)
        expected_effective = np.where(core, post, rp)+data["memory_after"]
        expected_effective = np.where(saved, post, expected_effective)
        np.testing.assert_array_equal(expected_effective, effective)
        np.testing.assert_array_equal(data["memory_after"] != 0., memory)
        before_memory = np.concatenate((np.zeros((1,128)), data["memory_after"][:-1,-1]), axis=0)
        bm = np.concatenate((before_memory[:,None,:], data["memory_after"][:,:-1]), axis=1)
        np.testing.assert_array_equal(bm, data["memory_before"])
    er = 0.
    if b["mode"] == "closed_loop":
        np.testing.assert_array_equal(data["environment_states"][0], snapshot["state"])
        np.testing.assert_array_equal(data["observations"], data["environment_states"].astype(np.float32))
        np.testing.assert_array_equal(data["next_observations"], data["environment_state_after"].astype(np.float32))
        np.testing.assert_array_equal(data["environment_states"][1:], data["environment_state_after"][:-1])
        er = float(abs(env_after(data["environment_states"], data["actions"])-data["environment_state_after"]).max())
        assert er <= 1e-12
        after = data["environment_state_after"]
        physical = (abs(after[:,0])>2.4) | (abs(after[:,2])>12*np.pi/180)
        np.testing.assert_array_equal(data["terminated"], physical)
        np.testing.assert_array_equal(data["elapsed_steps"], np.arange(n))
        np.testing.assert_array_equal(data["truncated"], np.arange(1,n+1)>=500)
        np.testing.assert_array_equal(data["rewards"], np.ones(n))
        np.testing.assert_array_equal(data["cart_margin"], 1-abs(after[:,0])/2.4)
        np.testing.assert_array_equal(data["pole_margin"], 1-abs(after[:,2])/(12*np.pi/180))
        assert not physical[:-1].any() and not data["truncated"][:-1].any()
        assert physical[-1] or data["truncated"][-1]
    else:
        assert n <= 80 and "environment_states" not in data
    return nr, er


def score(pred, actual, mode):
    na, npred = len(actual["actions"]), len(pred["actions"])
    n = min(na, npred)
    ps, ts = unpack(pred["spikes_packed"]), unpack(actual["spikes_packed"])
    err = abs(pred["threshold_pre"][:n,:,8:126]-actual["threshold_pre"][:n,:,8:126])
    action_errors = int((pred["actions"][:n] != actual["actions"][:n]).sum())
    output_errors = int((ps[:n,:,-2:] != ts[:n,:,-2:]).sum())
    count_errors = int((pred["counts"][:n,-2:] != actual["counts"][:n,-2:]).sum())
    r = dict(common_windows=n, predicted_steps=npred, actual_steps=na,
        omitted_actual_tail=na-n, extra_predicted_tail=npred-n, action_errors=action_errors,
        output_spike_errors=output_errors, output_count_errors=count_errors,
        whole_action_trajectory_exact=bool(na == npred and action_errors == 0),
        whole_output_spikes_exact=bool(na == npred and output_errors == 0),
        whole_output_counts_exact=bool(na == npred and count_errors == 0),
        hidden_pre_max_abs=float(err.max()), hidden_pre_mean_abs=float(err.mean()),
        hidden_pre_median_abs=float(np.median(err)), hidden_pre_p95_abs=float(np.quantile(err,.95)))
    if mode == "closed_loop":
        r.update(environment_trajectory_exact=bool(na == npred and np.array_equal(pred["environment_states"],actual["environment_states"]) and np.array_equal(pred["environment_state_after"],actual["environment_state_after"])),
            terminal_exact=bool(na == npred and pred["terminated"][-1] == actual["terminated"][-1] and pred["truncated"][-1] == actual["truncated"][-1]))
    return r


def consequence(data, base, mode):
    n = min(len(data["actions"]), len(base["actions"]))
    out = dict(steps=len(data["actions"]), baseline_steps=len(base["actions"]),
        common_windows=n, action_changed=bool((data["actions"][:n] != base["actions"][:n]).any() or len(data["actions"]) != len(base["actions"])),
        output_changed=bool((unpack(data["spikes_packed"])[:n,:,-2:] != unpack(base["spikes_packed"])[:n,:,-2:]).any()))
    if mode == "closed_loop":
        completed = bool(data["truncated"][-1] and not data["terminated"][-1])
        bc = bool(base["truncated"][-1] and not base["terminated"][-1])
        out.update(completed=completed, baseline_completed=bc,
            success_to_failure=bool(bc and not completed), failure_to_success=bool(not bc and completed),
            loss=(len(base["actions"])-len(data["actions"]))/500.,
            min_cart_margin=float(data["cart_margin"].min()), min_pole_margin=float(data["pole_margin"].min()),
            cart_crossed=bool(abs(data["environment_state_after"][-1,0])>2.4),
            angle_crossed=bool(abs(data["environment_state_after"][-1,2])>12*np.pi/180))
    return out


def event(data, w, spec):
    wi, t, j, o, i = (spec[k] for k in ("anchor_window", "tick", "target", "output", "source"))
    if wi >= len(data["actions"]): return dict(reached=False)
    s = unpack(data["spikes_packed"])[wi]
    return dict(reached=True, source_previous_fired=bool(s[t-1,i]), target_fired=bool(s[t,j]),
        target_pre=float(data["threshold_pre"][wi,t,j]), output_fired_next=bool(s[t+1,o]),
        output_pre_next=float(data["threshold_pre"][wi,t+1,o]),
        output_current_next=float(data["selected_output_current"][wi,t+1]),
        direct_current_next=float(data["selected_direct_current"][wi,t+1]),
        later_target_edit_abs=float(abs(data["edit_current"][wi,t+1:t+3,j]).sum()))


def review(root):
    plan, m = read(root/"plan.json"), read(root/"manifest.json")
    for path, digest in m["pinned"].items(): assert sha(Path(path)) == digest, path
    for name, digest in m["root_files"].items(): assert sha(root/name) == digest, name
    pu, tu = unit(root/"prediction_gate"), unit(root/"truth_gate")
    seal = datetime.fromisoformat(read(pu/"completion.json")["finished_at_utc"])
    encoder, networks, g1 = read(root/"normalization/encoder.json"), Path(plan["network_root"]), Path(plan["source_root"])
    contexts, weights = {}, {}
    for cid, ref in plan["contexts"].items():
        cu = root/ref["unit"]
        assert sha(cu/"completion.json") == ref["completion_sha256"]
        contexts[cid] = read(unit(cu.parent)/"record.json"), arrays(cu)
    rows, used = [], {"forecasts":set(),"truth":set()}
    max_neural, max_env = 0., 0.
    for b in plan["branches"]:
        meta, fixed = contexts[b["context"]]
        seed, spec = b["network_seed"], meta["selection"]["spec"]
        if seed not in weights:
            nu = networks/meta["network_reference"]["unit"]
            assert sha(nu/"completion.json") == meta["network_reference"]["completion_sha256"]
            with np.load(nu/"curves.npz",allow_pickle=False) as z: weights[seed] = z["w0"].copy()
        w = weights[seed]
        units = {phase:unit(root/phase/b["id"]) for phase in ("forecasts","truth")}
        saved = {phase:arrays(u) for phase,u in units.items()}
        records = {phase:read(u/"record.json") for phase,u in units.items()}
        raw_ref = meta["baseline_sources"][b["side"]]
        source_path = g1/raw_ref["unit"]
        assert sha(source_path/"completion.json") == raw_ref["completion_sha256"]
        base = baseline(source(str(source_path)), b["mode"])
        for phase, data in saved.items():
            rr = records[phase]
            reserve = root/rr["reservation"]["unit"]
            assert sha(reserve/"completion.json") == rr["reservation"]["completion_sha256"]
            unit(reserve.parent)
            used[phase].add(str(reserve))
            if phase == "truth": assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"]) > seal
            nr,er = audit(data,w,encoder,meta["snapshots"][b["side"]],spec,b,phase=="forecasts")
            max_neural,max_env = max(max_neural,nr),max(max_env,er)
            if b["mode"] == "fixed_input": np.testing.assert_array_equal(data["observations"],fixed["fixed_"+b["side"]])
            for field in BASE+(ENV if b["mode"]=="closed_loop" else ()):
                np.testing.assert_array_equal(data[field][:spec["anchor_window"]],base[field][:spec["anchor_window"]])
            assert abs(float(abs(data["edit_current"]).sum())-rr["metrics"]["realized_abs_current_budget"]) <= 1e-12
        rows.append(dict(**b, prediction_score=score(saved["forecasts"],saved["truth"],b["mode"]),
            actual=consequence(saved["truth"],base,b["mode"]), predicted=consequence(saved["forecasts"],base,b["mode"]),
            actual_event=event(saved["truth"],w,spec), predicted_event=event(saved["forecasts"],w,spec),
            actual_budget=records["truth"]["metrics"], predicted_budget=records["forecasts"]["metrics"]))
    for phase in ("forecasts","truth"):
        for key in plan["repeats"]:
            u = unit(root/"repeat"/phase/key)
            same(arrays(u),arrays(unit(root/phase/key)),byte=True)
            rr=read(u/"record.json"); reserve=root/rr["reservation"]["unit"]
            assert sha(reserve/"completion.json")==rr["reservation"]["completion_sha256"]
            unit(reserve.parent); used[phase].add(str(reserve))
            if phase=="truth": assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>seal
    for b in plan["engineering"]:
        u=unit(root/"engineering/truth"/b["id"]); data=arrays(u); rr=read(u/"record.json")
        meta,_=contexts[b["context"]]; ref=meta["baseline_sources"][b["side"]]
        sr=source(str(g1/ref["unit"])); expected=baseline(sr,b["mode"])
        same({key:data[key] for key in expected},expected,byte=True)
        reserve=root/rr["reservation"]["unit"]
        assert sha(reserve/"completion.json")==rr["reservation"]["completion_sha256"]
        unit(reserve.parent); used["truth"].add(str(reserve))
        assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>seal
    budgets={}
    for phase in ("forecasts","truth"):
        journals=[unit(p) for p in sorted((root/"budget"/phase).glob("r[0-9]*"))]
        records=[read(u/"record.json") for u in journals]
        assert [r["sequence"] for r in records]==list(range(len(records)))
        limits=dict(primary=576,repeat=8,engineering=0 if phase=="forecasts" else 16,retry=16)
        counts={key:sum(r["category"]==key for r in records) for key in limits}
        assert all(counts[k]<=v for k,v in limits.items()) and sum(counts.values())==len(records)
        assert used[phase].issubset({str(u) for u in journals})
        budgets[phase]=dict(**counts,reserved=len(records),completed_records=len(used[phase]),
            unmatched_reservations=len(records)-len(used[phase]),cap=sum(limits.values()))
    grouped=defaultdict(dict)
    for r in rows: grouped[(r["context"],r["side"],r["mode"])][r["role"]]=r
    interactions=[]
    for (cid,side,mode),group in sorted(grouped.items()):
        if not all(role in group for role in ("P","R","B","RB")): continue
        spec=contexts[cid][0]["selection"]["spec"]; w=weights[contexts[cid][0]["network_seed"]]
        pair={}
        for kind in ("actual","predicted"):
            events={role:group[role][kind+"_event"] for role in ("P","R","B","RB")}
            if not all(v["reached"] for v in events.values()): pair[kind]=dict(reached=False); continue
            value=events["R"]["output_current_next"]-events["P"]["output_current_next"]-events["RB"]["output_current_next"]+events["B"]["output_current_next"]
            direct=float(w[spec["output"],spec["target"]])*(int(events["R"]["target_fired"])-int(events["P"]["target_fired"]))
            pair[kind]=dict(reached=True,interaction=value,direct_edge_formula=direct,
                residual=value-direct,target_firing_changed=events["R"]["target_fired"]!=events["P"]["target_fired"],
                R_remainder_has_current=events["R"]["later_target_edit_abs"]>0,
                P_later_blocks_have_current=events["P"]["later_target_edit_abs"]>0)
        match=bool(pair["actual"]["reached"] and pair["predicted"]["reached"] and abs(pair["actual"]["interaction"]-pair["predicted"]["interaction"])<=1e-12)
        interactions.append(dict(context=cid,side=side,mode=mode,**pair,prediction_matches=match))
    contrasts=[]
    for cid,(meta,_) in contexts.items():
        groups=[grouped.get((cid,side,"closed_loop"),{}) for side in ("D0","OOD")]
        if not all("P" in g and "M" in g for g in groups):
            contrasts.append(dict(context=cid,available=False,reason="no_hard_matched_control"));continue
        values={side:{role:groups[k][role]["actual"]["loss"] for role in ("P","M")} for k,side in enumerate(("D0","OOD"))}
        value=(values["OOD"]["P"]-values["OOD"]["M"])-(values["D0"]["P"]-values["D0"]["M"])
        contrasts.append(dict(context=cid,network_seed=meta["network_seed"],distribution=meta["distribution"],available=True,C=value,components=values,
            durations={side:dict(N=groups[k]["P"]["actual"]["baseline_steps"],
                P=groups[k]["P"]["actual"]["steps"],M=groups[k]["M"]["actual"]["steps"]) for k,side in enumerate(("D0","OOD"))},
            actual_current_budgets={side:{role:groups[k][role]["actual_budget"]["realized_abs_current_budget"] for role in ("P","M")} for k,side in enumerate(("D0","OOD"))}))
    available=[c for c in contrasts if c["available"]]
    bootstrap=None
    if available:
        bymother=defaultdict(list)
        for c in available:bymother[c["network_seed"]].append(c["C"])
        means=np.array([np.mean(v) for _,v in sorted(bymother.items())]);rng=np.random.default_rng(96111101)
        draws=means[rng.integers(0,len(means),(10000,len(means)))].mean(axis=1)
        bootstrap=dict(seed=96111101,replicates=10000,covered_mothers=len(means),mother_mean=float(means.mean()),
            mother_bootstrap_95=np.quantile(draws,[.025,.975]).tolist(),interpretation="Descriptive mother-level interval among available matched blocks; paired components intact; fixed three designated bases, no independent-episode inference")
    selected=sum(meta["selection"]["eligible"] for meta,_ in contexts.values())
    all_mothers,full_mothers,ood_success,ood_failure,full_success,full_failure=set(),set(),set(),set(),set(),set()
    directions=defaultdict(int)
    for cid,(meta,_) in contexts.items():
        if not meta["selection"]["eligible"]:continue
        seed=meta["network_seed"];all_mothers.add(seed)
        complete_controls=set(("P","M","L","R","B","RB")).issubset(meta["available_roles"])
        if complete_controls:full_mothers.add(seed)
        sr=source(str(g1/meta["baseline_sources"]["OOD"]["unit"]))
        finished=bool(sr["truncated"][-1] and not sr["terminated"][-1])
        (ood_success if finished else ood_failure).add(seed)
        if complete_controls:(full_success if finished else full_failure).add(seed)
        event_kind=meta["selection"]["local_algebra"]["OOD"]
        directions[str(int(event_kind["original_fired"]))+"->"+str(int(event_kind["blocked_fired"]))]+=1
    coverage=dict(route_mothers=sorted(all_mothers),complete_control_mothers=sorted(full_mothers),
        tested_OOD_success_mothers=sorted(ood_success),tested_OOD_failure_mothers=sorted(ood_failure),
        complete_control_OOD_success_mothers=sorted(full_success),complete_control_OOD_failure_mothers=sorted(full_failure),
        design_coverage_gate=bool(len(full_mothers)>=4 and len(ood_success)>=3 and len(ood_failure)>=3),
        stricter_complete_control_coverage_gate=bool(len(full_mothers)>=4 and len(full_success)>=3 and len(full_failure)>=3),
        selected_OOD_hidden_flip_directions=dict(directions),interpretation="Coverage threshold only; not statistical proof or G4 generalization")
    local_reservations=[unit(p) for p in sorted((root/"local_check_budget").glob("r[0-9]*"))]
    assert len(local_reservations)<=48
    for cid,(meta,_) in contexts.items():
        if not meta["selection"]["eligible"]:continue
        for side in ("D0","OOD"):
            lu=unit(root/"local_checks"/(cid+"_"+side));lr=read(lu/"record.json")
            reserve=root/lr["reservation"]["unit"]
            assert reserve in local_reservations and sha(reserve/"completion.json")==lr["reservation"]["completion_sha256"]
            if side=="OOD":assert lr["original_fired"]!=lr["blocked_fired"]
    summary=dict(stage="completed_reviewed",contexts=len(contexts),selected_routes=selected,
        missing_controls=plan["missing"],formal_forecasts=len(rows),new_native_truth=len(rows),natural_logical_references=96,
        forecast_repeats=len(plan["repeats"]),truth_repeats=len(plan["repeats"]),engineering_truth=len(plan["engineering"]),
        whole_action_trajectory_exact=sum(r["prediction_score"]["whole_action_trajectory_exact"] for r in rows),
        whole_output_spikes_exact=sum(r["prediction_score"]["whole_output_spikes_exact"] for r in rows),
        whole_output_counts_exact=sum(r["prediction_score"]["whole_output_counts_exact"] for r in rows),
        closed_branches=sum(r["mode"]=="closed_loop" for r in rows),
        environment_trajectory_exact=sum(r["prediction_score"].get("environment_trajectory_exact",False) for r in rows),
        terminal_exact=sum(r["prediction_score"].get("terminal_exact",False) for r in rows),
        hidden_pre_max_abs=max((r["prediction_score"]["hidden_pre_max_abs"] for r in rows),default=0.),
        interaction_groups=len(interactions),interaction_prediction_matches=sum(r["prediction_matches"] for r in interactions),
        actual_interaction_nonzero=sum(r["actual"].get("reached",False) and abs(r["actual"].get("interaction",0))>1e-12 for r in interactions),
        matched_task_contrasts=len(available),matched_contrast_bootstrap=bootstrap,coverage=coverage,
        local_arithmetic_checks=len(local_reservations),local_matrix_evaluations=2*len(local_reservations),
        max_neural_equation_residual=max_neural,max_environment_residual=max_env,budgets=budgets,
        all_anchors_first_window=all(meta["selection"]["spec"] is None or meta["selection"]["spec"]["anchor_window"]==0 for meta,_ in contexts.values()),
        new_training=0,G4_started=False,scientific_mismatches_retained=True)
    outputs={"summary.json":summary,"prediction_and_consequences.json":rows,"pathway_interactions.json":interactions,"paired_task_contrasts.json":contrasts}
    for name,value in outputs.items():write_json(root/name,value)
    report=["# G3传播路径干预：完成报告","",
        f"{len(contexts)}配对块，{selected}条合格路径；正式预测/新增原生真值各{len(rows)}条，自然N参照96个逻辑身份复用G1。",
        f"各{len(plan['repeats'])}条预测/真值重复及{len(plan['engineering'])}条自然工程重放完成。无新训练，不自动启动G4。","",
        "## 预测与方程","",f"完整动作轨迹一致{summary['whole_action_trajectory_exact']}/{len(rows)}；完整输出脉冲一致{summary['whole_output_spikes_exact']}/{len(rows)}。",
        f"闭环环境过程一致{summary['environment_trajectory_exact']}/{summary['closed_branches']}；终止类型与时长一致{summary['terminal_exact']}/{summary['closed_branches']}。",
        f"隐藏阈值前连续电位最大预测误差{summary['hidden_pre_max_abs']:.6g}，与离散输出准确性分开报告。",
        f"记录方程最大残差：神经{max_neural:.3g}、环境{max_env:.3g}；重复全数组逐字节一致。","",
        "## 路径作用","",f"恢复×下游阻断交互共{len(interactions)}个背景-模式，预测符合{summary['interaction_prediction_matches']}；原生非零交互{summary['actual_interaction_nonzero']}。零交互也完整保留。",
        f"有严格M对照的任务比较{len(available)}个配对块。主要C及四组成量、实际电流预算完整保留，不按改善筛选。","",
        f"完整对照覆盖{len(full_mothers)}母网；所测OOD成功/失败分别覆盖{len(ood_success)}/{len(ood_failure)}母网。设计覆盖门槛满足：{coverage['design_coverage_gate']}，更严格完整对照内门槛满足：{coverage['stricter_complete_control_coverage_gate']}。",
        "## 解释边界","","临时编辑只在规定窗/内部步生效，不改进化基因型。首事件恢复不等于恢复控制；相同名义边时长不代表实际电流相同。",
        "固定输入比较各自背景的已知刺激；闭环分歧后的观测来自自身环境反馈。",
        "本批目标若全在首窗，只验证初期输入传播，不直接替代G2第20/80步历史交换的具体归因。",
        "母网、匹配对照、OOD成功/失败及发放方向覆盖需一起看；不以局部电流恒等式或C单项宣称全部泛化机制已成立。",
        "G1是已见开发资料，本轮不是新组合或新母网盲测。G4尚未启动。",
        "详细见prediction_and_consequences.json、pathway_interactions.json及paired_task_contrasts.json。"]
    (root/"RESULTS_ZH.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    parent=root/"saved_record_review"
    if not list(parent.glob("attempt_*/completion.json")):
        save_unit(parent,{"record.json":dict(passed=True,saved_arrays_only=True,no_new_environment_steps=True,no_controller_forward=True,
            summary_sha256=sha(root/"summary.json"),report_sha256=sha(root/"RESULTS_ZH.md"),budgets=budgets)})
    write_json(root/"status.json",dict(**summary,updated_utc=datetime.now().astimezone().isoformat()))
    print("G3 REVIEWED",len(rows),"actions exact",summary["whole_action_trajectory_exact"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT)
    review(p.parse_args().root.resolve())
