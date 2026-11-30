"""RC1 saved-record review only: no controller forward, reset or environment step."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np
from .e3c_formula_audit_v2.run import read,sha,write_json
from .e5d_new_parents.storage import arrays,receipt,check_ref
from .generalization_g2_run import freeze as sealed
from .generalization_g3_review import score
from .robustness_rc1_core import common,branchpoint,audit
from .robustness_rc1_scores import tensor,summary,evaluation,NETWORKS,FRACTIONS,clean


def byte_equal(a,b):
    return set(a)==set(b) and all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype
                                and a[k].tobytes()==b[k].tobytes() for k in a)


def verify_samples(root,p):
    from .robustness_rc1_run import gate,unit,state_hash,seed_for,matrices,network
    criteria=datetime.fromisoformat(read(unit(root/"criteria_freeze")/"completion.json")["finished_at_utc"])
    seal=datetime.fromisoformat(read(unit(root/"prediction_gate")/"completion.json")["finished_at_utc"])
    reg=gate(root,"registration")
    raw,trans=set(reg["raw_state_hashes"]),set(reg["transformed_state_hashes"])
    known={int(k):set(v) for k,v in reg["known_edge_combinations"].items()}
    signs=np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                    [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
    samples=[]
    for block in ("A","B"):
        lower=criteria if block=="A" else seal
        initial=gate(root,"initial_gate_"+block)
        assert len(initial["records"])==64
        for j in range(64):
            u=check_ref(root,initial["records"][f"b{j:02d}"])
            r=read(u/"record.json")
            reserve=check_ref(root,r["draw_reservation"])
            assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>lower
            assert r["seed"]==p["sampling_seeds"][block][j] and r["base_index"]==j
            assert state_hash(r["raw_native_snapshot"]) not in raw and state_hash(r["snapshot"]) not in trans
            raw.add(state_hash(r["raw_native_snapshot"])); trans.add(state_hash(r["snapshot"]))
            expected=np.array(r["raw_native_snapshot"]["state"],float)
            assert abs(expected).max()<=.05
            expected[1:]=abs(expected[1:])*signs[j%8]
            np.testing.assert_array_equal(r["snapshot"]["state"],expected)
            np.testing.assert_array_equal(np.array(r["snapshot"]["observation"],np.float32),expected.astype(np.float32))
            for key in ("parameters","wrappers","environment_rng","action_space_rng","observation_space_rng"):
                assert r["snapshot"][key]==r["raw_native_snapshot"][key]
            samples.append(dict(block=block,base_index=j,seed=r["seed"],passed=True))
        structs=gate(root,"structure_gate_"+block)
        assert len(structs["records"])==512
        for i,seed in enumerate(NETWORKS):
            nu=check_ref(Path(p["network_root"]),p["networks"][str(seed)])
            net=network(str(nu)); edges=np.argwhere(net["a0"][8:126,8:126]!=0)+8
            for j in range(64):
                u=check_ref(root,structs["records"][f"n{seed}_b{j:02d}"])
                r=read(u/"record.json"); a=arrays(u)
                reserve=check_ref(root,r["draw_reservation"])
                assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>lower
                assert r["seed"]==seed_for(block,i,j)
                np.testing.assert_array_equal(np.sort(a["order"]),np.arange(len(edges)))
                last=set()
                for d,f in enumerate(FRACTIONS,1):
                    sel=a[f"selected_d{d}"]
                    np.testing.assert_array_equal(sel,edges[np.sort(a["order"][:int(len(edges)*f)])])
                    current=set(map(tuple,sel.tolist())); assert last<=current; last=current
                    sig=r["combination_sha256"][str(d)]
                    assert sig not in known[seed]; known[seed].add(sig)
                    b=dict(block=block,network_seed=seed,base_index=j,dose_index=d)
                    w0,wd,_=matrices(root,p,b)
                    np.testing.assert_array_equal(np.argwhere(w0!=wd),sel)
    return samples


def review(root):
    from .robustness_rc1_run import (verify,gate,unit,done,jobs,snapshot,matrices,case_rows)
    from .robustness_rc1_budget import BranchBudget
    p=verify(root); gate(root,"prediction_gate"); gate(root,"truth_gate")
    sample_audit=verify_samples(root,p)
    sealed_score=check_ref(root,gate(root,"prediction_gate")["A_scores"])
    seal_time=datetime.fromisoformat(read(unit(root/"prediction_gate")/"completion.json")["finished_at_utc"])
    assert datetime.fromisoformat(read(sealed_score/"completion.json")["finished_at_utc"])<seal_time
    assert not list((root/"forecasts").glob("B_*/attempt_*/completion.json"))
    enc=read(root/"normalization/encoder.json")
    used={"forecasts":set(),"truth":set()}
    max_neural=max_env=max_ref=0.
    guards=0
    aliases={"forecasts":0,"truth":0}
    @lru_cache(maxsize=4)
    def data_for(phase,key):
        return arrays(unit(root/phase/key))
    def mark(u,phase):
        r=read(u/"record.json")
        if r.get("alias"):
            aliases[phase]+=1
            base=check_ref(root,r["baseline"])
            rr=read(base/"record.json")["metrics"]
            assert rr["steps"]<=20 and rr["failed"] and r["metrics"]["steps"]==0
            return r
        reserve=check_ref(root,r["reservation"])
        used[phase].add(str(reserve))
        if phase=="truth":
            assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>seal_time
        return r
    for phase in ("forecasts","truth"):
        for b,cat,kind in jobs(p,phase):
            u=done(root,phase,b,cat,kind); r=mark(u,phase)
            if r.get("alias"): continue
            data=arrays(u); w0,wd,_=matrices(root,p,b)
            snap,initial=snapshot(root,b),np.zeros(128)
            if b["dose_index"]>0 or kind=="zero_suffix":
                base=data_for(phase,b["baseline_id"])
                cp=branchpoint(snap,base); assert cp is not None
                snap,initial=cp
            measured=audit(data,w0,wd,initial,enc,snap,phase=="forecasts")
            for key in ("steps","failed","completed"): assert r["metrics"][key]==measured[key]
            max_neural=max(max_neural,measured["neural_residual"])
            max_env=max(max_env,measured["environment_residual"])
            max_ref=max(max_ref,measured["reference_residual"]); guards+=measured["guards"]
            if cat=="repeat":
                reference=data_for(phase,b["id"])
                expected=common(reference,20) if kind=="zero_suffix" else common(reference)
                assert byte_equal(common(data),expected)
                assert r["pid"]!=read(unit(root/phase/b["id"])/"record.json")["pid"]
    scores=[]
    for b in p["cases"]["A"]:
        values={}
        for phase in ("forecasts","truth"):
            u=done(root,phase,b); r=read(u/"record.json")
            base=data_for(phase,b["baseline_id"])
            if b["dose_index"]==0 or r.get("alias"):
                values[phase]=common(base)
            else:
                suffix=common(arrays(u))
                values[phase]={k:np.concatenate((base[k][:20],suffix[k]),axis=0) for k in suffix}
        scores.append(dict(**b,score=score(values["forecasts"],values["truth"],"closed_loop"),
                           byte_equal=byte_equal(values["forecasts"],values["truth"])))
    forecast_rows=case_rows(root,p,"A","forecasts")
    truth_a=case_rows(root,p,"A","truth"); truth_b=case_rows(root,p,"B","truth")
    ya,ta,da=tensor(forecast_rows,"A"); yta,tta,dta=tensor(truth_a,"A"); yb,tb,db=tensor(truth_b,"B")
    sealed_arrays=arrays(sealed_score)
    for k,v in (("outcomes",ya),("lengths",ta),("delivered",da)):
        np.testing.assert_array_equal(sealed_arrays[k],v)
    assert summary(ya,ta,da)==read(sealed_score/"record.json")["scores"]
    config=read(root/"config.json")
    analysis=evaluation(ya,ta,da,yb,tb,db,config["actual_fractions"])
    budgets={}
    for phase in used:
        budget=BranchBudget(root,phase); all_res={str(u) for u,_ in budget.records}
        assert used[phase]<=all_res
        budgets[phase]=dict(**budget.counts(),completed_records=len(used[phase]),unmatched_reservations=len(all_res-used[phase]))
    same_sample=dict(completion_label_errors=int((ya!=yta).sum()),baseline_label_errors=int((ya[:,:,0]!=yta[:,:,0]).sum()),
        whole_outputs_exact=sum(x["score"]["whole_output_spikes_exact"] for x in scores),
        whole_actions_exact=sum(x["score"]["whole_action_trajectory_exact"] for x in scores),
        whole_environments_exact=sum(x["score"]["environment_trajectory_exact"] for x in scores),
        terminal_exact=sum(x["score"]["terminal_exact"] for x in scores),byte_exact=sum(x["byte_equal"] for x in scores),
        hidden_pre_max_abs=max(x["score"]["hidden_pre_max_abs"] for x in scores),
        A_predicted_scores=summary(ya,ta,da),A_actual_scores=summary(yta,tta,dta))
    result=dict(stage="completed_reviewed",A_forecasts=2560,A_truth=2560,B_truth=2560,
        B_episode_forecasts=0,A_draws=64,B_draws=64,registered_repeats_each=32,
        aliases=aliases,budgets=budgets,same_sample=same_sample,
        primary_20_mae=analysis["metrics"]["A64"]["primary_20_mae"],
        combined_mae=analysis["metrics"]["A64"]["combined_mae"],
        max_neural_residual=max_neural,max_reference_residual=max_ref,max_environment_residual=max_env,
        saved_guard_events=guards,new_training=0,no_physical_correction=True)
    outputs={"summary.json":result,"A_forecast_rows.json":forecast_rows,"A_truth_rows.json":truth_a,
        "B_truth_rows.json":truth_b,"A_process_scores.json":scores,"independent_score_analysis.json":analysis,
        "A_truth_scores.json":summary(yta,tta,dta),"B_truth_scores.json":summary(yb,tb,db),"sample_audit.json":sample_audit}
    for name,value in outputs.items(): write_json(root/name,clean(value))
    lines=["# RC1鲁棒性评分独立校准","","2560逻辑A预测、A2560/B2560逻辑真值和两侧各32指定重复/引用完成。",
        "早终止引用与实际调用分开记账，未补样；所有A预测评分先封存，再抽B及运行新真值。",
        "8已见母网，A/B各64个D0新基础，第20步四剂量HH嵌套删除，观察至原500步，无训练或纠偏。","",
        f"A保持标签错误{same_sample['completion_label_errors']}/2560；完整输出/动作/环境/终止匹配：{same_sample['whole_outputs_exact']}/{same_sample['whole_actions_exact']}/{same_sample['whole_environments_exact']}/{same_sample['terminal_exact']}，分母各2560。",
        f"独立B主20%保持率MAE={result['primary_20_mae']}，综合MAE={result['combined_mae']}，单位为概率差，乘100得到百分点。",
        "B没有逐回合预测，以上为A分布评分对B实际评分的比较。", "",
        "|母网|A原网成功/64|B原网成功/64|A20%保持率|B20%保持率|A减B|",
        "|---|---:|---:|---:|---:|---:|"]
    sa,sb=analysis["A_scores"],analysis["B_scores"]
    for i,s in enumerate(NETWORKS):
        av,bv=sa["rho"][i][3],sb["rho"][i][3]
        delta=av-bv if av is not None and bv is not None else None
        lines.append(f"|{s}|{sa['denominator'][i]}|{sb['denominator'][i]}|{av}|{bv}|{delta}|")
    lines += ["","## 解释口径","",
        "保持率仅在原网成功条件中计算，原网p0、受扰pU、四类结果和有效分母并列保留；rho不等于pU/p0。",
        "零删除后缀逐数组重现用于复制验收，剂量零不进入综合分；末步物理失败记失败。",
        "区间由八符号层内基础重抽样取得，分母每次重算，未定义次数保留，不按分支数扩大独立母网数量。",
        "独立评分误差、同条件过程误差和接口一致性分别报告；完整原网参照仍计算。",
        "固定基线1、1-f和A16前缀的配对比较见统计JSON；不按结果改参数、换模型、重新选样或自动追加。",
        f"神经/参照/环境残差：{max_neural}/{max_ref}/{max_env}；预算及已知中断预约差额见summary.json。"]
    (root/"RESULTS_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    sealed(root/"saved_record_review",dict(passed=True,saved_arrays_only=True,new_model_calls=0,new_environment_steps=0,
        summary_sha256=sha(root/"summary.json"),report_sha256=sha(root/"RESULTS_ZH.md"),
        analysis_sha256=sha(root/"independent_score_analysis.json"),budgets=budgets))
    write_json(root/"status.json",dict(**clean(result),updated_utc=datetime.now().astimezone().isoformat()))
    print("RC1 completed and reviewed",flush=True)


if __name__=="__main__":
    from .robustness_rc1_run import ROOT
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,default=ROOT)
    review(ap.parse_args().root.resolve())
