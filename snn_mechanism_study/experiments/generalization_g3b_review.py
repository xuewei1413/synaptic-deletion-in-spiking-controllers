"""Saved-record G3-B audit and causal contrasts, with no model/environment calls."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np
from .generalization_g1_review import read,sha,unit,arrays,env_after
from .generalization_g3_review import score,consequence,same
from .e3c_formula_audit_v2.run import save_unit,write_json


STUDY=Path(__file__).resolve().parents[1];ROOT=STUDY/"results/M1_generalization_G3B_20261111_v1"


def unpack(x):return np.unpackbits(x,count=128,axis=-1,bitorder="little").astype(bool)


def intervention(spec,role):
    q=np.zeros((20,128));blocks=[]
    key="commands" if role in ("S","SB") else "matched_commands" if role=="M" else "late_commands" if role=="L" else None
    if key:
        for tick,node,delta in spec[key]:q[tick,node]=delta
    if role in ("B","SB"):blocks=spec["blocks"]
    return q,blocks


def audit(data,w,enc,snapshot,initial,spec,role,mode,prediction):
    n=len(data["actions"]);pre=data["threshold_pre"];s=unpack(data["spikes_packed"])
    assert pre.shape==(n,20,128) and n>0 and np.isfinite(pre).all()
    np.testing.assert_array_equal(pre>=.4,s)
    post=np.where(s,0.,pre);effective=data["effective_v_post"] if prediction else post
    np.testing.assert_array_equal(data["start_v"][0],initial)
    np.testing.assert_array_equal(effective[:,-1],data["window_final_v"])
    np.testing.assert_array_equal(data["start_v"][1:],data["window_final_v"][:-1])
    np.testing.assert_array_equal(s.sum(axis=1),data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:,-2:],axis=1),data["actions"])
    previous=np.concatenate((np.zeros((n,1,128)),s[:,:-1].astype(float)),axis=1)
    prevv=np.concatenate((data["start_v"][:,None,:],effective[:,:-1]),axis=1)
    current=previous@w.T;edit=np.zeros_like(current);commands=np.zeros_like(current)
    q,blocks=intervention(spec,role);anchor=spec["anchor_window"]
    if anchor<n:
        commands[anchor]=q
        for tick in sorted({e[0] for e in blocks}):
            matrix=w.copy()
            for at,o,j in blocks:
                if at==tick:matrix[o,j]=0.
            current[anchor,tick]=matrix@previous[anchor,tick] if previous[anchor,tick].any() else np.zeros(128)
            edit[anchor,tick]=(matrix-w)@previous[anchor,tick]
    u=.8*prevv;u+=current;u[:,:,:8]+=data["encoded_drive"][:,None,:]*1.0/5.;u+=commands
    nr=float(abs(u-pre).max());assert nr<=1e-12
    np.testing.assert_array_equal(data["voltage_injection"],commands)
    np.testing.assert_array_equal(data["edit_current"],edit)
    np.testing.assert_allclose(data["output_current"],current[:,:,-2:],rtol=0,atol=1e-12)
    z=(data["observations"].astype(float)-np.array(enc["mu"]))/np.array(enc["sigma"])
    cl=np.clip(z,-enc["clip"],enc["clip"]);drive=np.empty((n,8))
    drive[:,::2]=enc["input_gain"]*np.maximum(cl,0);drive[:,1::2]=enc["input_gain"]*np.maximum(-cl,0)
    np.testing.assert_array_equal(z,data["preclip_z"]);np.testing.assert_array_equal(drive,data["encoded_drive"])
    np.testing.assert_array_equal(abs(z)>enc["clip"],data["clipped_coordinate_mask"])
    if prediction:
        rs=unpack(data["reference_spikes_packed"]);rp=np.where(rs,0.,data["reference_pre"])
        np.testing.assert_array_equal(rs,data["reference_pre"]>=.4);np.testing.assert_array_equal(rp,data["reference_post"])
        rv0=np.concatenate((initial[None,:],rp[:-1,-1]),axis=0)
        rv=np.concatenate((rv0[:,None,:],rp[:,:-1]),axis=1)
        rprevious=np.concatenate((np.zeros((n,1,128)),rs[:,:-1].astype(float)),axis=1)
        ur=.8*rv;ur+=rprevious@w.T;ur[:,:,:8]+=drive[:,None,:]/5.
        assert abs(ur-data["reference_pre"]).max()<=1e-12
        core,memory=unpack(data["base_correction_mask_packed"]),unpack(data["memory_mask_packed"])
        guard,incoming=unpack(data["guard_saved_mask_packed"]),unpack(data["guard_incoming_mask_packed"])
        assert (core[:,:,8:126].sum(axis=2)<=20).all() and (memory[:,:,8:126].sum(axis=2)<=16).all()
        assert not (core&memory).any() and not memory[:,:,np.r_[0:8,126:128]].any()
        assert not guard[:,:-1].any() and (guard.sum(axis=2)<=1).all()
        expected_incoming=np.zeros_like(incoming);expected_incoming[1:,0]=guard[:-1,-1]
        np.testing.assert_array_equal(incoming,expected_incoming)
        expected=np.where(core,post,rp)+data["memory_after"];expected=np.where(guard,post,expected)
        np.testing.assert_array_equal(expected,effective)
        np.testing.assert_array_equal(data["compression_injection"],effective-post)
        np.testing.assert_array_equal(data["memory_after"]!=0,memory)
        mb0=np.concatenate((np.zeros((1,128)),data["memory_after"][:-1,-1]),axis=0)
        np.testing.assert_array_equal(np.concatenate((mb0[:,None,:],data["memory_after"][:,:-1]),axis=1),data["memory_before"])
    er=0.;t=snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if mode=="closed_loop":
        np.testing.assert_array_equal(data["environment_states"][0],snapshot["state"])
        np.testing.assert_array_equal(data["observations"],data["environment_states"].astype(np.float32))
        np.testing.assert_array_equal(data["next_observations"],data["environment_state_after"].astype(np.float32))
        np.testing.assert_array_equal(data["environment_states"][1:],data["environment_state_after"][:-1])
        er=float(abs(env_after(data["environment_states"],data["actions"])-data["environment_state_after"]).max());assert er<=1e-12
        after=data["environment_state_after"];physical=(abs(after[:,0])>2.4)|(abs(after[:,2])>12*np.pi/180)
        np.testing.assert_array_equal(data["terminated"],physical)
        np.testing.assert_array_equal(data["elapsed_steps"],np.arange(t,t+n))
        np.testing.assert_array_equal(data["truncated"],np.arange(t+1,t+n+1)>=500)
        np.testing.assert_array_equal(data["rewards"],np.ones(n))
        np.testing.assert_array_equal(data["cart_margin"],1-abs(after[:,0])/2.4)
        np.testing.assert_array_equal(data["pole_margin"],1-abs(after[:,2])/(12*np.pi/180))
        assert not physical[:-1].any() and not data["truncated"][:-1].any()
        assert physical[-1] or data["truncated"][-1]
    else:assert n<=20 and "environment_states" not in data
    return nr,er


@lru_cache(maxsize=4)
def loaded(path):return arrays(unit(Path(path).parent))


def events(data,spec,w,role):
    wi=spec["anchor_window"]
    if wi>=len(data["actions"]):return dict(reached=False,events=[])
    s=unpack(data["spikes_packed"])[wi];out=[]
    for e in spec["output_events"]:
        tick,o=e["tick"],e["output"];previous=s[tick-1].astype(float)
        current=float(data["output_current"][wi,tick,o-126]) if "output_current" in data else float((w@previous)[o])
        contribution=float(sum(w[o,j]*previous[j] for j in e["parents"]))
        out.append(dict(tick=tick,output=o,output_pre=float(data["threshold_pre"][wi,tick,o]),
            output_fired=bool(s[tick,o]),output_current=current,unblocked_path_current=contribution,
            expected_natural_fired=e["natural_fired"],output_event_restored=bool(s[tick,o])==e["natural_fired"],
            parent_fired=[bool(s[tick-1,j]) for j in e["parents"]],
            expected_natural_parent_fired=e["natural_parent_fired"]))
    return dict(reached=True,events=out,anchor_action=int(data["actions"][wi]),anchor_counts=data["counts"][wi,-2:].astype(int).tolist())


def review(root):
    p,m=read(root/"plan.json"),read(root/"manifest.json")
    for path,h in m["pinned"].items():assert sha(Path(path))==h,path
    for path,h in m["root_files"].items():assert sha(root/path)==h,path
    pu,tu=unit(root/"prediction_gate"),unit(root/"truth_gate")
    seal=datetime.fromisoformat(read(pu/"completion.json")["finished_at_utc"])
    enc=read(root/"normalization/encoder.json");g2=Path(p["G2_root"]);net=Path(p["network_root"])
    contexts={};weights={};used={"forecasts":set(),"truth":set()};scored={};max_n=max_e=0.
    for cid,ref in p["contexts"].items():
        u=root/ref["unit"];assert sha(u/"completion.json")==ref["completion_sha256"]
        contexts[cid]=read(unit(u.parent)/"record.json"),arrays(u)
    for b in p["branches"]:
        meta,raw=contexts[b["context"]];seed=b["network_seed"];spec=meta["selection"]["spec"]
        if seed not in weights:
            u=net/meta["network_reference"]["unit"];assert sha(u/"completion.json")==meta["network_reference"]["completion_sha256"]
            with np.load(u/"curves.npz",allow_pickle=False) as z:weights[seed]=z["w0"].copy()
        w=weights[seed];units={phase:unit(root/phase/b["id"]) for phase in ("forecasts","truth")}
        data={phase:arrays(u) for phase,u in units.items()}
        ref=meta["baseline_references"][b["mode"]];baseline_path=g2/ref["unit"]
        assert sha(baseline_path/"completion.json")==ref["completion_sha256"]
        baseline=loaded(str(baseline_path))
        for phase,d in data.items():
            rr=read(units[phase]/"record.json");reserve=root/rr["reservation"]["unit"]
            assert sha(reserve/"completion.json")==rr["reservation"]["completion_sha256"]
            unit(reserve.parent);used[phase].add(str(reserve))
            if phase=="truth":assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>seal
            nr,er=audit(d,w,enc,meta["snapshot"],raw["initial"],spec,b["role"],b["mode"],phase=="forecasts")
            max_n,max_e=max(max_n,nr),max(max_e,er)
            if b["mode"]=="fixed_input":np.testing.assert_array_equal(d["observations"],raw["fixed"])
            for key in baseline:np.testing.assert_array_equal(d[key][:spec["anchor_window"]],baseline[key][:spec["anchor_window"]])
            assert abs(float(abs(d["voltage_injection"]).sum())-rr["metrics"]["voltage_L1"])<=1e-12
        scored[b["id"]]=dict(**b,prediction_score=score(data["forecasts"],data["truth"],b["mode"]))
    for phase in ("forecasts","truth"):
        for key in p["repeats"]:
            u=unit(root/"repeat"/phase/key);same(arrays(u),arrays(unit(root/phase/key)),byte=True)
            rr=read(u/"record.json");reserve=root/rr["reservation"]["unit"]
            assert sha(reserve/"completion.json")==rr["reservation"]["completion_sha256"]
            unit(reserve.parent);used[phase].add(str(reserve))
            if phase=="truth":assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>seal
    for b in p["engineering"]:
        u=unit(root/"engineering/truth"/b["id"]);d=arrays(u);rr=read(u/"record.json");meta,_=contexts[b["context"]]
        ref=meta["baseline_references"][b["mode"]];base=loaded(str(g2/ref["unit"]))
        same({k:d[k] for k in base},base,byte=True)
        reserve=root/rr["reservation"]["unit"]
        assert sha(reserve/"completion.json")==rr["reservation"]["completion_sha256"]
        unit(reserve.parent);used["truth"].add(str(reserve))
        assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>seal
    budgets={}
    for phase in ("forecasts","truth"):
        journals=[unit(x) for x in sorted((root/"budget"/phase).glob("r[0-9]*"))];records=[read(x/"record.json") for x in journals]
        assert [r["sequence"] for r in records]==list(range(len(records)))
        limits=dict(primary=170,repeat=7,engineering=14 if phase=="truth" else 0,retry=8)
        counts={k:sum(r["category"]==k for r in records) for k in limits}
        assert all(counts[k]<=v for k,v in limits.items()) and sum(counts.values())==len(records)
        assert used[phase].issubset({str(x) for x in journals})
        budgets[phase]=dict(**counts,reserved=len(records),completed_records=len(used[phase]),
            unmatched_reservations=len(records)-len(used[phase]),cap=sum(limits.values()))
    rows=[];groups={}
    for b in p["logical_branches"]:
        meta,raw=contexts[b["context"]];w=weights[b["network_seed"]];spec=meta["selection"]["spec"]
        base=loaded(str(g2/meta["baseline_references"][b["mode"]]["unit"]))
        point=dict(**b,source_id=meta["source_id"],completed_steps=meta["completed_steps"],prediction_score=scored[b["canonical"]]["prediction_score"])
        for phase,label in (("forecasts","predicted"),("truth","actual")):
            d=loaded(str(unit(root/phase/b["canonical"])));measurement=events(d,spec,w,b["role"])
            c=consequence(d,base,b["mode"])
            c.update(event_measurement=measurement,voltage_L1=float(abs(d["voltage_injection"]).sum()),
                removed_current_L1=float(abs(d["edit_current"]).sum()),
                natural_anchor_action_restored=bool(measurement["reached"] and measurement["anchor_action"]==meta["selection"]["natural_action"]))
            point[label]=c
        rows.append(point);groups.setdefault((b["context"],b["mode"]),{})[b["role"]]=point
    interactions=[]
    for (cid,mode),group in sorted(groups.items()):
        if not all(role in group for role in ("S","B","SB")):continue
        meta,_=contexts[cid];spec=meta["selection"]["spec"];w=weights[meta["network_seed"]]
        base=loaded(str(g2/meta["baseline_references"][mode]["unit"]));ne=events(base,spec,w,"N")
        for index,e in enumerate(spec["output_events"]):
            sides={}
            for label in ("actual","predicted"):
                ev={role:group[role][label]["event_measurement"] for role in ("S","B","SB")}
                if not ne["reached"] or not all(x["reached"] for x in ev.values()):sides[label]=dict(reached=False);continue
                x={role:ev[role]["events"][index] for role in ev};n=ne["events"][index]
                interaction=x["S"]["output_current"]-n["output_current"]-x["SB"]["output_current"]+x["B"]["output_current"]
                direct=x["S"]["unblocked_path_current"]-n["unblocked_path_current"]
                sides[label]=dict(reached=True,interaction=interaction,path_formula=direct,residual=interaction-direct,
                    hidden_S_equals_SB=x["S"]["parent_fired"]==x["SB"]["parent_fired"],
                    hidden_N_equals_B=n["parent_fired"]==x["B"]["parent_fired"])
            matches=bool(sides["actual"]["reached"] and sides["predicted"]["reached"] and abs(sides["actual"]["interaction"]-sides["predicted"]["interaction"])<=1e-12)
            interactions.append(dict(context=cid,mode=mode,event_index=index,**sides,prediction_matches=matches))
    closed=[r for r in rows if r["mode"]=="closed_loop"];sclosed=[r for r in closed if r["role"]=="S"]
    summary=dict(stage="completed_reviewed",contexts=len(contexts),canonical_formal_forecasts=len(scored),canonical_new_native_truth=len(scored),
        logical_formal_each=len(rows),aliases=len(rows)-len(scored),natural_logical_references=34,
        independent_mothers=len({r["network_seed"] for r in rows}),
        forecast_repeats=len(p["repeats"]),truth_repeats=len(p["repeats"]),engineering_truth=len(p["engineering"]),
        whole_action_trajectory_exact=sum(r["prediction_score"]["whole_action_trajectory_exact"] for r in scored.values()),
        whole_output_spikes_exact=sum(r["prediction_score"]["whole_output_spikes_exact"] for r in scored.values()),
        hidden_pre_max_abs=max((r["prediction_score"]["hidden_pre_max_abs"] for r in scored.values()),default=0.),
        canonical_closed=sum(r["mode"]=="closed_loop" for r in scored.values()),
        environment_trajectory_exact=sum(r["prediction_score"].get("environment_trajectory_exact",False) for r in scored.values()),
        terminal_exact=sum(r["prediction_score"].get("terminal_exact",False) for r in scored.values()),
        S_closed=len(sclosed),S_natural_anchor_action_restored=sum(r["actual"]["natural_anchor_action_restored"] for r in sclosed),
        S_duration_changed=sum(r["actual"]["steps"]!=r["actual"]["baseline_steps"] for r in sclosed),
        S_success_to_failure=sum(r["actual"]["success_to_failure"] for r in sclosed),S_failure_to_success=sum(r["actual"]["failure_to_success"] for r in sclosed),
        interaction_records=len(interactions),interaction_prediction_matches=sum(r["prediction_matches"] for r in interactions),
        max_neural_equation_residual=max_n,max_environment_residual=max_e,budgets=budgets,new_training=0,G4_started=False,
        interpretation="Known conditional development cases; natural action is not presumed optimal; no untested-condition generalization claim")
    for name,value in (("summary.json",summary),("logical_results.json",rows),("canonical_prediction_scores.json",list(scored.values())),("pathway_interactions.json",interactions)):
        write_json(root/name,value)
    report=["# G3-B较晚历史路径干预：完成报告","",
        f"17个已见动作敏感条件，实际正式预测/真值各{len(scored)}条，对应{len(rows)}逻辑分支；精确身份别名{len(rows)-len(scored)}条。",
        f"零操作参照34逻辑身份复用G2；自然历史动作不是最优或安全动作的假设。","",
        "## 预测与审核","",f"完整动作一致{summary['whole_action_trajectory_exact']}/{len(scored)}；输出脉冲一致{summary['whole_output_spikes_exact']}/{len(scored)}。",
        f"闭环环境过程一致{summary['environment_trajectory_exact']}/{summary['canonical_closed']}，终止过程一致{summary['terminal_exact']}/{summary['canonical_closed']}；隐藏pre最大误差{summary['hidden_pre_max_abs']:.6g}。",
        f"自身方程残差神经{max_n:.3g}、环境{max_e:.3g}；各{len(p['repeats'])}重复字节一致，{len(p['engineering'])}零操作工程重放通过。","",
        "## 历史—路径—动作—控制","",f"S闭环{len(sclosed)}条件中，首个目标窗恢复自然动作{summary['S_natural_anchor_action_restored']}，改变存活时长{summary['S_duration_changed']}。",
        f"相对混合历史N，完成转失败{summary['S_success_to_failure']}、失败转完成{summary['S_failure_to_success']}；撤销G2救回也是机制证据，不自动解释为策略失败。",
        f"局部校正×路径阻断交互{len(interactions)}记录，预测符合{summary['interaction_prediction_matches']}。","",
        "## 每个条件的S闭环","","|条件|原始G2条件|恢复自然动作|N时长|S时长|N完成|S完成|","|---|---|---|---:|---:|---|---|"]
    for r in sclosed:
        a=r["actual"];report.append(f"|{r['context']}|{r['source_id']}|{a['natural_anchor_action_restored']}|{a['baseline_steps']}|{a['steps']}|{a['baseline_completed']}|{a['completed']}|")
    report += ["","## 边界","","校正q从已见自然/混合记录冻结，不是运行时读取真实未来；局部静态计数校正不等于整窗或闭环一定恢复。",
        "S、匹配位置M、错时L、仅下游阻断B和SB均按原清单保留，科学不符不换方案。实际电位操作和删去电流分开计量。",
        "多个供体/分层条件可能共享同一母网与物理背景，不按操作分支数充当独立网络。",
        "固定输入与闭环分别评价，首次动作分歧后的观察差异含环境反馈。既有17条件开发不称新条件泛化；G4未启动。"]
    (root/"RESULTS_ZH.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    if not list((root/"saved_record_review").glob("attempt_*/completion.json")):
        save_unit(root/"saved_record_review",{"record.json":dict(passed=True,saved_arrays_only=True,new_model_calls=0,new_environment_steps=0,
            summary_sha256=sha(root/"summary.json"),report_sha256=sha(root/"RESULTS_ZH.md"),budgets=budgets)})
    write_json(root/"status.json",dict(**summary,updated_utc=datetime.now().astimezone().isoformat()))
    print("G3-B REVIEWED",len(scored),"predictions; S action restored",summary["S_natural_anchor_action_restored"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);review(p.parse_args().root.resolve())
