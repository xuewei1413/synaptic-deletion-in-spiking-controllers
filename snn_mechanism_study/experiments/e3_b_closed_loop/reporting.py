"""Re-read all saved closed loops and summarize paired survival and feedback."""

from collections import defaultdict,Counter
import hashlib
from snn_mechanism_study.experiments.e1_m1.common import np,read_json,sha256,complete_unit,new_unit,seal
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import CORE,ENV
from .storage import load_context,fixed_arrays
from .metrics import quality


def aggregate(rows):
    return {"n":len(rows),"action_changed":sum(r["action_changed"] for r in rows),
            "maintained_to_cap":sum(r["maintained_to_cap"] for r in rows),
            "physical_termination":sum(r["termination_kind"]=="physical_termination" for r in rows),
            "boundary_termination":sum(r["termination_kind"]=="boundary_termination" for r in rows),
            "lost_steps_positive":sum(r["lost_steps"]>0 for r in rows),
            "lost_steps_max":max((r["lost_steps"] for r in rows),default=0),
            "D100_positive":sum(r["D100"]>0 for r in rows),
            "late_after100_loss":sum(r["late_after100_loss"] for r in rows)}


def audit_and_analyze(root,plan):
    previous=complete_unit(root/"analysis")
    if previous is not None:
        return previous
    rows,windows,branches=[],[],{}
    shams={}
    for case in plan["cases"]:
        unit=complete_unit(root/"branches"/case["id"])
        if unit is None:
            raise ValueError("All 104 branches required")
        with np.load(unit/"trajectory.npz",allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        ending=read_json(unit/"ending.json")
        w,encoder,snapshot,initial,reference=load_context(str(root),case["anchor_id"])
        fixed=fixed_arrays(root,case)
        measures=quality(data,ending,snapshot,initial,w,encoder,case["operation"],reference,fixed)
        if measures!=read_json(unit/"metrics.json"):
            raise ValueError("Saved metrics changed on re-read")
        refs=read_json(unit/"references.json")
        if case["is_sham"]:
            if case["anchor_id"] not in shams:
                shams[case["anchor_id"]]={key:data[key].copy() for key in CORE+ENV}
            else:
                for key in CORE+ENV:
                    np.testing.assert_array_equal(data[key],shams[case["anchor_id"]][key])
        elif sha256(root/refs["matched_sham_unit"]/"completion.json")!=refs["matched_sham_sha256"]:
            raise ValueError("Paired zero branch changed")
        fixed_metrics=read_json(root/plan["selection_metrics"][case["id"]])
        op=case["operation"]
        row={"case_id":case["id"],"anchor_id":case["anchor_id"],"network_seed":case["network_seed"],
             "pair_id":case["pair_id"],"is_sham":case["is_sham"],"selection_reason":case["selection_reason"],
             **op,"fixed_action_changed":fixed_metrics["action_changed"],
             "fixed_output_count_changed":fixed_metrics["output_count_changed"],**measures}
        endstate=data["environment_state_after"][-1]
        row["pole_threshold_exceeded"]=bool(abs(endstate[2])>snapshot["parameters"]["theta_threshold_radians"])
        row["cart_threshold_exceeded"]=bool(abs(endstate[0])>snapshot["parameters"]["x_threshold"])
        signature=hashlib.sha256(data["actions"].astype(np.int64).tobytes()+data["environment_state_after"].tobytes()).hexdigest()
        row["behavior_sha256"]=signature
        rows.append(row)
        branches[case["id"]]={"unit":unit.relative_to(root).as_posix(),"completion_sha256":sha256(unit/"completion.json")}
        for wi in range(len(data["actions"])):
            windows.append({"case_id":case["id"],"network_seed":case["network_seed"],"window":wi+1,
                            "elapsed_before":int(data["elapsed_steps"][wi]),
                            "counts":data["counts"][wi,-2:].tolist(),"reference_counts":reference["counts"][wi,-2:].tolist(),
                            "action":int(data["actions"][wi]),"reference_action":int(reference["actions"][wi]),
                            "state_after":data["environment_state_after"][wi].tolist(),
                            "reference_state_after":reference["environment_state_after"][wi].tolist(),
                            "reward":float(data["rewards"][wi]),"terminated":bool(data["terminated"][wi]),"truncated":bool(data["truncated"][wi])})
    treated=[r for r in rows if not r["is_sham"]]
    if len(rows)!=104 or len(treated)!=96:
        raise ValueError("Wrong result budget")
    groups=defaultdict(list)
    for r in treated:
        key=(r["anchor_id"],r["pair_id"],r["phase"],r["arm"],r["delta_v"] if r["arm"]=="equal" else None)
        groups[key].append(r)
    pairs=[]
    prior=read_json(root/plan["source_plan"])
    for key,group in groups.items():
        if len(group)!=2:
            raise ValueError("Unpaired selected condition")
        aid,pairid,phase,arm,delta=key
        pair=next(p for p in prior["target_selection"][aid]["pairs"] if p["pair_id"]==pairid)
        a=next(r for r in group if r["target"]==pair["direct_target"])
        b=next(r for r in group if r["target"]==pair["indirect_target"])
        pairs.append({"anchor_id":aid,"pair_id":pairid,"phase":phase,"arm":arm,"equal_delta_v":delta,
                      "direct_case":a["case_id"],"indirect_case":b["case_id"],
                      "direct_lost_steps":a["lost_steps"],"indirect_lost_steps":b["lost_steps"],
                      "direct_maintained":a["maintained_to_cap"],"indirect_maintained":b["maintained_to_cap"],
                      "direct_action_changed":a["action_changed"],"indirect_action_changed":b["action_changed"]})
    audit=complete_unit(root/"audit")
    if audit is None:
        audit=new_unit(root/"audit")
        write_json(audit/"audit.json",{"passed":True,"branches":branches,"branch_count":104,
                   "environment_steps_checked":sum(r["remaining_steps"] for r in rows),
                   "max_injection_error":max(r["injection_max_error"] for r in rows),
                   "max_voltage_error":max(r["voltage_max_error"] for r in rows),
                   "max_current_error":max(r["current_max_error"] for r in rows),
                   "all_8_shams_exact":True,"same_anchor_two_phase_shams_equal":True,
                   "all_fixed_prefixes_checked":True})
        seal(audit)
    unit=new_unit(root/"analysis")
    write_csv(unit/"all_conditions.csv",rows)
    write_csv(unit/"environment_readout_windows.csv",windows)
    write_csv(unit/"position_pairs.csv",pairs)
    write_csv(unit/"fixed_action_change_cases.csv",[r for r in treated if r["fixed_action_changed"]])
    strata={}
    for key in ("network_seed","phase","arm","selection_reason"):
        strata[key]=[{key:v,**aggregate([r for r in treated if r[key]==v])} for v in sorted({r[key] for r in treated})]
        write_csv(unit/("by_"+key+".csv"),strata[key])
    fixed_positive=[r for r in treated if r["fixed_action_changed"]]
    actual_positive=[r for r in treated if r["action_changed"]]
    unchanged=[r for r in treated if not r["action_changed"]]
    if len(fixed_positive)!=17 or not all(r["action_changed"] for r in fixed_positive):
        raise ValueError("Fixed-positive action prefix was not reproduced")
    summary={"branches":104,"shams":8,"mother_networks":4,"treated":aggregate(treated),
             "fixed_action_change_cases":aggregate(fixed_positive),"closed_action_change_cases":aggregate(actual_positive),
             "closed_action_unchanged_cases":aggregate(unchanged),
             "new_late_action_cases":sum(r["action_changed"] and not r["fixed_action_changed"] for r in treated),
             "unique_behavior_trajectories_treated":len({r["behavior_sha256"] for r in treated}),
             "unique_behavior_trajectories_action_changed":len({r["behavior_sha256"] for r in actual_positive}),
             "position_pairs":len(pairs),"environment_steps":len(windows),"internal_ticks":20*len(windows),
             "all_neurons_recorded":128,"strata":strata,"independent_confirmation":False,
             "audit_completion_sha256":sha256(audit/"completion.json")}
    write_json(unit/"summary.json",summary)
    f,t=summary["fixed_action_change_cases"],summary["treated"]
    report=["# E3-B配对闭环先导完成摘要","","104条闭环分支全部完成，8条零操作重现原480步剩余回合。",
            "",f"- 96条受扰条件：{t['maintained_to_cap']}条无物理终止地达到时间上限，{t['physical_termination']}条提前物理终止，{t['boundary_termination']}条末步同时终止。",
            f"- 原固定输入下17个动作变化条件：闭环均重现首次动作差异，{f['maintained_to_cap']}条达到上限，{f['physical_termination']}条提前物理终止。",
            f"- 全部受扰条件中{t['action_changed']}条改变动作；另有{summary['new_late_action_cases']}条在原六窗口未改变动作、在完整闭环中后来出现动作差异。",
            f"- 完整剩余回合中存活减少{t['lost_steps_positive']}条，最多减少{t['lost_steps_max']}步；D100大于0有{t['D100_positive']}条，100步后才提前结束有{t['late_after100_loss']}条。",
            f"- 全部104条共保存{len(windows)}个环境转移、{20*len(windows)}个内部步的128神经元完整记录。",
            "","## 主要判读","",
            "动作变化是否造成存活损失，应看每条实际终止与完整回合，不从神经活动或计数变化大小推定。达到上限可称本回合控制保持；它本身不证明由某个主动补偿机制完成，也不能比较未测的潜在裕量。",
            "","首次动作分歧后的神经活动差异包含环境反馈，动作不同可能是对不同环境状态的响应。杆角度、角速度、小车位置和速度的偏差分别保存，不把后续每次动作不同都记为错误。",
            "","本轮按已见固定输入结果选择跟进条件，且不同剂量可能产生相同闭环轨迹。96条不是96个独立网络，失败比例不是总体鲁棒性估计；具体路径与回路的必要性仍需E4。",
            "","## 文件","","- all_conditions.csv：全部104条件的完整存活、动作、终止及状态偏差指标。",
            "- fixed_action_change_cases.csv：原17个动作变化条件的闭环后果。",
            "- environment_readout_windows.csv：每步实际/原网计数、动作及环境状态。",
            "- position_pairs.csv：48组位置配对。","- branches目录：全部原始神经与环境轨迹、操作及来源回执。",""]
    (unit/"report_zh.md").write_text("\n".join(report),encoding="utf-8")
    seal(unit)
    return unit
