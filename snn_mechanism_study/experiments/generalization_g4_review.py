"""G4 saved-data review: paired holdout performance, paths and history mechanisms."""

import os
for _name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"
import argparse
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np
from .generalization_g1_review import unit,read,sha,arrays,audit_native
from .generalization_g2_review import audit as history_audit,paired as history_pair
from .generalization_g3_review import audit as path_audit,score,consequence,event
from .e3c_formula_audit_v2.run import save_unit,write_json


STUDY=Path(__file__).resolve().parents[1];ROOT=STUDY/"results/M1_generalization_G4_20261112_v1"
DISTS=("D0","Dtheta","Domega","Dv","DC")
EXTRAS=("uncompressed_start_v","uncompressed_final_v")


def equal(a,b,byte=False):
    assert set(a)==set(b)
    for k in a:
        assert a[k].shape==b[k].shape and a[k].dtype==b[k].dtype,k
        np.testing.assert_array_equal(a[k],b[k])
        if byte:assert a[k].tobytes()==b[k].tobytes(),k


@lru_cache(maxsize=4)
def data_at(path):return arrays(unit(Path(path).parent))


def base(a):return {k:v for k,v in a.items() if k not in EXTRAS}


def sliced(a,t,mode):
    keys=("observations","encoded_drive","preclip_z","clipped_coordinate_mask","start_v","window_final_v","threshold_pre","spikes_packed","counts","actions") if mode=="fixed_input" else tuple(base(a))
    stop=min(t+20,len(a["actions"])) if mode=="fixed_input" else len(a["actions"])
    return {k:a[k][t:stop] for k in keys}


def resolved(root,phase,j):
    r=j["resolution"]
    if r["kind"]=="computed":return data_at(str(unit(root/phase/r["job_id"])))
    return sliced(data_at(str(unit(root/phase/r["natural_id"]))),r["offset"],r["mode"])


def bootstrap(rows):
    done=np.zeros((8,16,5));duration=np.zeros_like(done)
    for r in rows:
        i,j,k=r["network_seed"]-261300100,r["base_index"],DISTS.index(r["distribution"])
        done[i,j,k]=r["completed"];duration[i,j,k]=r["steps"]/500.
    rng=np.random.default_rng(96111101);dc=[];dt=[];per=[]
    for _ in range(10000):
        bases=(np.arange(8)[:,None]+8*rng.integers(0,2,(8,2))).ravel()
        parents=rng.integers(0,8,8)
        c,t=done[:,bases].mean(axis=1),duration[:,bases].mean(axis=1)
        dc.append(c[parents].mean(axis=0));dt.append(t[parents].mean(axis=0));per.append(c)
    c,t,pc=np.array(dc),np.array(dt),np.array(per)
    interval=lambda x:np.quantile(x,[.025,.975],axis=0).T.tolist()
    return dict(seed=96111101,replicates=10000,distributions=list(DISTS),
        completion_count=done.sum(axis=(0,1)).astype(int).tolist(),count_each=128,
        macro_completion=done.mean(axis=(0,1)).tolist(),macro_completion_95=interval(c),
        macro_duration=duration.mean(axis=(0,1)).tolist(),macro_duration_95=interval(t),
        paired_completion_change=(done.mean(axis=(0,1))-done.mean(axis=(0,1))[0]).tolist(),
        paired_completion_change_95=interval(c-c[:,:1]),
        primary_DC_minus_D0=float(done[:,:,4].mean()-done[:,:,0].mean()),primary_DC_minus_D0_95=np.quantile(c[:,4]-c[:,0],[.025,.975]).tolist(),
        per_mother_completion=done.mean(axis=1).tolist(),per_mother_completion_95=np.quantile(pc,[.025,.975],axis=0).transpose(1,2,0).tolist(),
        interpretation="Paired mother/sign-stratum bootstrap; two magnitude draws per sign; eight known mothers, not new networks or universal rates")


def audit_donors(root,mp):
    checks=[]
    for cid,ref in mp["history_contexts"].items():
        cu=root/ref["unit"];meta=read(cu/"record.json")
        if not meta["available"]:checks.append(dict(context=cid,available=False));continue
        raw=arrays(cu);t=meta["completed_steps"]
        for side,key in meta["natural_ids"].items():
            pf=data_at(str(unit(root/"forecasts"/key)));tr=data_at(str(unit(root/"truth"/key)))
            for k in ("start_v","window_final_v","threshold_pre","spikes_packed","counts","actions","observations","environment_states","elapsed_steps"):
                equal({k:pf[k][:t+1]},{k:tr[k][:t+1]},byte=True)
            voltage=raw["v0"] if side=="E0" else raw["vd"]
            assert voltage.tobytes()==pf["uncompressed_start_v"][t].tobytes()==tr["start_v"][t].tobytes()
            np.testing.assert_array_equal(raw["fixed_"+side],pf["observations"][t:t+20])
            snap=meta["snapshots"][side]
            assert snap["wrappers"][0]["fields"]["_elapsed_steps"]==t
            np.testing.assert_array_equal(snap["state"],pf["environment_states"][t])
            checks.append(dict(context=cid,side=side,bitwise=True))
    return checks


def review(root):
    p,m=read(root/"plan.json"),read(root/"manifest.json")
    freeze=unit(root/"criteria_freeze");fr=read(freeze/"record.json")
    assert sha(root/"manifest.json")==fr["manifest_sha256"]
    for path,h in m["pinned"].items():assert sha(Path(path))==h,path
    for name,h in m["root_files"].items():assert sha(root/name)==h,name
    freeze_time=datetime.fromisoformat(read(freeze/"completion.json")["finished_at_utc"])
    ig=unit(root/"initial_gate");igrec=read(ig/"record.json");assert len(igrec["records"])==16
    for i,seed in enumerate(p["holdout_seeds"]):
        ref=igrec["records"][f"b{i:02d}"];u=root/ref["unit"]
        assert sha(u/"completion.json")==ref["completion_sha256"]
        assert datetime.fromisoformat(read(u/"completion.json")["finished_at_utc"])>freeze_time
        r=read(u/"record.json");assert r["seed"]==seed and r["preparation_environment_steps"]==0
        original=np.array(r["raw_native_snapshot"]["state"]);signs=np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],[1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])[i%8]
        for d,snap in r["distributions"].items():
            expected=original.copy();expected[1:]=signs*abs(original[1:])
            shifted={"D0":(),"Dtheta":(2,),"Domega":(3,),"Dv":(1,),"DC":(1,2,3)}[d]
            for axis in shifted:expected[axis]=signs[axis-1]*(.06+.8*abs(original[axis]))
            np.testing.assert_array_equal(expected,np.array(snap["state"]))
            np.testing.assert_array_equal(expected.astype(np.float32),np.array(snap["observation"],np.float32))
            for field in ("environment_rng","action_space_rng","observation_space_rng","parameters","wrappers"):
                assert snap[field]==r["raw_native_snapshot"][field]
    pu,tu=unit(root/"prediction_gate"),unit(root/"truth_gate")
    seal=datetime.fromisoformat(read(pu/"completion.json")["finished_at_utc"])
    mp=read(unit(root/"mechanism_plan")/"record.json")
    assert datetime.fromisoformat(read(unit(root/"mechanism_plan")/"completion.json")["finished_at_utc"])<seal
    nv=unit(root/"natural_validation_gate");assert read(nv/"record.json")["passed"]
    enc=read(root/"normalization/encoder.json");weights={};used={"forecasts":set(),"truth":set()}
    nr=er=0.;natural_rows=[];path_rows=[];history_rows=[];prediction_scores=[]

    def mark(u,phase):
        r=read(u/"record.json");ref=r["reservation"];ru=root/ref["unit"]
        assert sha(ru/"completion.json")==ref["completion_sha256"];unit(ru.parent);used[phase].add(str(ru))
        if phase=="truth":assert datetime.fromisoformat(read(ru/"completion.json")["finished_at_utc"])>seal
        return r

    for b in p["natural_branches"]:
        seed=b["network_seed"]
        if seed not in weights:
            u=Path(p["network_root"])/b["network_reference"]["unit"]
            assert sha(u/"completion.json")==b["network_reference"]["completion_sha256"]
            with np.load(u/"curves.npz",allow_pickle=False) as z:weights[seed]=z["w0"].copy()
        uf,ut=unit(root/"forecasts"/b["id"]),unit(root/"truth"/b["id"])
        a,d=arrays(uf),arrays(ut);mark(uf,"forecasts");mark(ut,"truth");equal(a,d,byte=True)
        for data in (a,d):
            np.testing.assert_array_equal(data["uncompressed_start_v"],data["start_v"])
            np.testing.assert_array_equal(data["uncompressed_final_v"],data["window_final_v"])
        measured=audit_native(d,weights[seed],enc);nr=max(nr,measured["native_residual"]);er=max(er,measured["environment_residual"])
        row=dict(**b,**measured,min_cart_margin=float(d["cart_margin"].min()),min_pole_margin=float(d["pole_margin"].min()),
            clipped_coordinate_fraction=float(d["clipped_coordinate_mask"].mean()),
            first_window_input_spike_sha=__import__("hashlib").sha256(d["spikes_packed"][0,:,:1].tobytes()).hexdigest())
        natural_rows.append(row)
    donors=audit_donors(root,mp)
    validation_time=datetime.fromisoformat(read(nv/"completion.json")["finished_at_utc"])
    for b in mp["jobs"]:
        uf,ut=unit(root/"forecasts"/b["id"]),unit(root/"truth"/b["id"]);a,d=arrays(uf),arrays(ut)
        mark(uf,"forecasts");rr=mark(ut,"truth")
        reserve=root/rr["reservation"]["unit"]
        assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])>validation_time
        sc=score(a,d,b["mode"]);prediction_scores.append(dict(**b,score=sc));w=weights[b["network_seed"]]
        if b["family"]=="path":
            ref=mp["path_contexts"][b["context"]];cu=root/ref["unit"];assert sha(cu/"completion.json")==ref["completion_sha256"]
            meta,raw=read(unit(cu.parent)/"record.json"),arrays(cu);spec=meta["selection"]["spec"]
            for data,pred in ((a,True),(d,False)):
                x,y=path_audit(data,w,enc,meta["snapshots"][b["side"]],spec,b,pred)
                nr,er=max(nr,x),max(er,y)
                if b["mode"]=="fixed_input":np.testing.assert_array_equal(data["observations"],raw["fixed_"+b["side"]])
            ndata=data_at(str(unit(root/"truth"/meta["natural_ids"][b["side"]])))
            n=80 if b["mode"]=="fixed_input" else len(ndata["actions"])
            baseline={k:v[:n] for k,v in base(ndata).items() if b["mode"]=="closed_loop" or k in ("observations","encoded_drive","preclip_z","clipped_coordinate_mask","start_v","window_final_v","threshold_pre","spikes_packed","counts","actions")}
            path_rows.append(dict(**b,actual=consequence(d,baseline,b["mode"]),prediction_score=sc,
                actual_event=event(d,w,spec),predicted_event=event(a,w,spec),
                actual_budget=read(ut/"record.json")["metrics"],predicted_budget=read(uf/"record.json")["metrics"]))
        else:
            ref=mp["history_contexts"][b["context"]];cu=root/ref["unit"];meta,raw=read(unit(cu.parent)/"record.json"),arrays(cu)
            role=b["role"]
            v=raw["v0"].copy() if role.endswith("H0") else raw["vd"].copy()
            if role=="input_only_donor":v[:8]=raw["v0"][:8]
            elif role=="hidden_only_donor":v[8:126]=raw["v0"][8:126]
            elif role=="output_only_donor":v[126:]=raw["v0"][126:]
            elif role=="negative_hidden_difference":v[8:126]=raw["vd"][8:126]-(raw["v0"][8:126]-raw["vd"][8:126])
            for data in (a,d):
                x,y=history_audit(data,v,w,enc,b,meta["snapshots"][b["side"]]);nr,er=max(nr,x),max(er,y)
    for j in mp["history_logical"]:
        ref=mp["history_contexts"][j["context"]];cu=root/ref["unit"];meta,raw=read(cu/"record.json"),arrays(cu)
        a,d=resolved(root,"forecasts",j),resolved(root,"truth",j)
        ndata=data_at(str(unit(root/"truth"/meta["natural_ids"][j["side"]])))
        baseline=sliced(ndata,20,j["mode"])
        row=history_pair(d,baseline,j)
        original=raw["v0"] if j["side"]=="E0" else raw["vd"]
        row["initial_delta_l1"]=float(abs(d["start_v"][0]-original).sum())
        row["prediction_score"]=score(a,d,j["mode"])
        history_rows.append(row)
    for phase in ("forecasts","truth"):
        for b in mp["repeats"]:
            u=unit(root/"repeat"/phase/b["id"]);d=arrays(u);mark(u,phase)
            if b["family"]=="history":expected=resolved(root,phase,b)
            else:expected=arrays(unit(root/phase/b["id"]))
            equal(d,expected,byte=True)
    for b in mp["engineering"]:
        u=unit(root/"engineering/truth"/b["id"]);mark(u,"truth")
        equal(arrays(u),arrays(unit(root/"truth"/b["id"])),byte=True)
    budgets={}
    for phase in ("forecasts","truth"):
        journals=[unit(x) for x in sorted((root/"budget"/phase).glob("r[0-9]*"))];records=[read(x/"record.json") for x in journals]
        assert [r["sequence"] for r in records]==list(range(len(records)))
        limits=dict(primary=1152 if phase=="forecasts" else 1120,repeat=16,engineering=16 if phase=="truth" else 0,retry=16)
        counts={k:sum(r["category"]==k for r in records) for k in limits}
        assert all(counts[k]<=v for k,v in limits.items()) and sum(counts.values())==len(records)
        assert used[phase].issubset({str(x) for x in journals})
        budgets[phase]=dict(**counts,reserved=len(records),completed_records=len(used[phase]),unmatched_reservations=len(records)-len(used[phase]),cap=sum(limits.values()))
    grouped=defaultdict(dict)
    for r in path_rows:grouped[(r["context"],r["side"],r["mode"])][r["role"]]=r
    interactions=[]
    for (cid,side,mode),g in sorted(grouped.items()):
        if not all(k in g for k in ("P","R","B","RB")):continue
        meta=read((root/mp["path_contexts"][cid]["unit"])/"record.json");spec=meta["selection"]["spec"];w=weights[meta["network_seed"]]
        sides={}
        for kind in ("actual","predicted"):
            e={k:g[k][kind+"_event"] for k in ("P","R","B","RB")}
            if not all(x["reached"] for x in e.values()):sides[kind]=dict(reached=False);continue
            interaction=e["R"]["output_current_next"]-e["P"]["output_current_next"]-e["RB"]["output_current_next"]+e["B"]["output_current_next"]
            direct=float(w[spec["output"],spec["target"]])*(int(e["R"]["target_fired"])-int(e["P"]["target_fired"]))
            sides[kind]=dict(reached=True,interaction=interaction,direct_formula=direct,residual=interaction-direct)
        match=bool(sides["actual"]["reached"] and sides["predicted"]["reached"] and abs(sides["actual"]["interaction"]-sides["predicted"]["interaction"])<=1e-12)
        interactions.append(dict(context=cid,side=side,mode=mode,**sides,prediction_matches=match))
    contrasts=[]
    coverage=dict(route_mothers=set(),complete_control_mothers=set(),OOD_success_mothers=set(),OOD_failure_mothers=set())
    for cid,ref in mp["path_contexts"].items():
        meta=read((root/ref["unit"])/"record.json");seed=meta["network_seed"]
        if meta["selection"]["eligible"]:
            coverage["route_mothers"].add(seed)
            oo=next(r for r in natural_rows if r["id"]==meta["natural_ids"]["OOD"])
            coverage["OOD_success_mothers" if oo["completed"] else "OOD_failure_mothers"].add(seed)
        gs=[grouped.get((cid,side,"closed_loop"),{}) for side in ("D0","OOD")]
        if all(set(("P","M","L","R","B","RB")).issubset(g) for g in gs):coverage["complete_control_mothers"].add(seed)
        if not all("P" in g and "M" in g for g in gs):contrasts.append(dict(context=cid,available=False));continue
        values={side:{r:gs[i][r]["actual"]["loss"] for r in ("P","M")} for i,side in enumerate(("D0","OOD"))}
        C=(values["OOD"]["P"]-values["OOD"]["M"])-(values["D0"]["P"]-values["D0"]["M"])
        contrasts.append(dict(context=cid,network_seed=seed,base_index=meta["base_index"],available=True,C=C,components=values,
            durations={side:dict(N=gs[i]["P"]["actual"]["baseline_steps"],P=gs[i]["P"]["actual"]["steps"],M=gs[i]["M"]["actual"]["steps"]) for i,side in enumerate(("D0","OOD"))}))
    coverage={k:sorted(v) for k,v in coverage.items()}
    coverage["design_gate"]=len(coverage["complete_control_mothers"])>=4 and len(coverage["OOD_success_mothers"])>=3 and len(coverage["OOD_failure_mothers"])>=3
    Cavailable=[r for r in contrasts if r["available"]]
    cboot=None
    if Cavailable:
        pools=defaultdict(list)
        for r in Cavailable:pools[r["network_seed"]].append(r["C"])
        means=np.array([np.mean(v) for _,v in sorted(pools.items())]);rng=np.random.default_rng(96111101)
        draws=means[rng.integers(0,len(means),(10000,len(means)))].mean(axis=1)
        cboot=dict(covered_mothers=len(means),mean=float(means.mean()),mother_95=np.quantile(draws,[.025,.975]).tolist(),interpretation="Conditional available matched blocks; no replacement for missing controls")
    stats=bootstrap(natural_rows)
    actual_jobs=mp["actual_primary_count"]
    summary=dict(stage="completed_reviewed",natural_forecasts=640,natural_truth=640,
        logical_forecast_count=mp["logical_forecast_count"],actual_primary_forecasts=actual_jobs,actual_primary_truth=actual_jobs,
        path_branches=len(path_rows),history_computed_branches=sum(b["family"]=="history" for b in mp["jobs"]),
        history_logical_branches=len(history_rows),history_natural_aliases=mp["history_nat_aliases"],
        registered_repeats=len(mp["repeats"]),engineering_truth=16,missing=mp["missing"],
        natural_bitwise_exact=640,mechanism_full_action_exact=sum(r["score"]["whole_action_trajectory_exact"] for r in prediction_scores),
        mechanism_full_output_exact=sum(r["score"]["whole_output_spikes_exact"] for r in prediction_scores),
        mechanism_hidden_pre_max_abs=max((r["score"]["hidden_pre_max_abs"] for r in prediction_scores),default=0.),
        path_interactions=len(interactions),path_interaction_predictions_match=sum(r["prediction_matches"] for r in interactions),
        matched_task_contrasts=len(Cavailable),matched_task_bootstrap=cboot,coverage=coverage,natural_statistics=stats,
        max_neural_equation_residual=nr,max_environment_residual=er,budgets=budgets,new_training=0,
        full_uncompressed_donors_native_verified=True,G3B_voltage_rule_tested=False,
        scope="New episodes/input combination in eight known M1 networks; no new physics/task/network training; no retuning")
    outputs={"summary.json":summary,"natural_results.json":natural_rows,"mechanism_prediction_scores.json":prediction_scores,
        "path_results.json":path_rows,"history_results.json":history_rows,"path_interactions.json":interactions,
        "paired_path_contrasts.json":contrasts,"donor_audit.json":donors}
    for name,value in outputs.items():write_json(root/name,value)
    text=["# G4冻结规则的新组合验证","",f"640自然预测/真值完成；实际总预测/真值各{actual_jobs}，对应{mp['logical_forecast_count']}逻辑预测。",
        f"路径新增{len(path_rows)}条、历史实际新增{summary['history_computed_branches']}条；历史{len(history_rows)}逻辑分支中的无编辑/重复物理身份按清单复用。",
        f"登记重复每路{len(mp['repeats'])}条、16工程重放完成；全部预测先封存，自然真值和完整供体逐位核验后才放行受扰真值。","",
        "## 自然表现","","|分布|完成|数量|","|---|---:|---:|"]
    for d,n in zip(DISTS,stats["completion_count"]):text.append(f"|{d}|{n}|128|")
    text += ["",f"预定主比较DC−D0的宏完成率差{stats['primary_DC_minus_D0']:.6g}，配对分层95%区间{stats['primary_DC_minus_D0_95']}。",
        "区间是八个已见母网上的描述性结果，不是新母网、跨物理或跨任务泛化。","",
        "## 机制迁移","",f"实际机制分支的完整动作预测一致{summary['mechanism_full_action_exact']}/{len(prediction_scores)}；输出一致{summary['mechanism_full_output_exact']}/{len(prediction_scores)}。",
        f"隐藏pre最大误差{summary['mechanism_hidden_pre_max_abs']:.6g}，与离散输出准确性分开报告。",
        f"路径局部交互{len(interactions)}组，预测匹配{summary['path_interaction_predictions_match']}；任务匹配C覆盖{len(Cavailable)}块，完整覆盖门槛满足{coverage['design_gate']}。",
        "历史主对比按同一ED环境中的隐藏换入、自然HD和反方向分别报告；无初始变化的操作不当非零干预。","",
        "## 工程与范围","",f"自然640条逐数组字节一致，所有预定重复字节一致。记录递推残差神经{nr:.3g}、环境{er:.3g}。",
        "G4使用原G2/G3规则，不把G3-B晚时点小组校正暗中替换进原留出检验。原规则可能仍选首窗、可能不改变控制结局，均保留。",
        "原网参照完整计算；自然/同结构历史重放精确不等于低维无仿真的新定理。",
        "本轮不训练、不换样、不补缺失、不改规则，完成后不自动追加或改论文。各背景/计数/双边界/失败类别与实际电流详见JSON。"]
    (root/"RESULTS_ZH.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    if not list((root/"saved_record_review").glob("attempt_*/completion.json")):
        save_unit(root/"saved_record_review",{"record.json":dict(passed=True,saved_arrays_only=True,new_model_calls=0,new_environment_steps=0,
            summary_sha256=sha(root/"summary.json"),report_sha256=sha(root/"RESULTS_ZH.md"),budgets=budgets)})
    write_json(root/"status.json",dict(**summary,updated_utc=datetime.now().astimezone().isoformat()))
    print("G4 REVIEWED",actual_jobs,"primary actual each",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=ROOT);review(ap.parse_args().root.resolve())
