"""Separate cross-parent prediction, actual benefit, coverage and selection risk."""

import numpy as np
from .storage import (read,sha,complete,save_unit,arrays,receipt,check_ref,now,count,context,progress,verify)
from .predict import sealed_request
from ..e5c_truth.run import validate_gate
from ..e5c_truth.score import observed,mode,summarize
from ..e5c_prospective.metrics import trajectory,selection
from ..e6_new_networks.analysis import binomial_interval


def verdicts(rows,decisions,groups,cfg):
    by_parent = {}
    for seed in sorted({g["network_seed"] for g in groups}):
        gids = {g["id"] for g in groups if g["network_seed"]==seed}
        rr = [r for r in rows if r["group_id"] in gids]
        dd = [d for d in decisions if d["group_id"] in gids]
        summary = summarize(rr)
        horizons = {g["id"]:500-g["elapsed_steps"] for g in groups if g["id"] in gids}
        mae = float(np.mean([r["duration_absolute_error"]/horizons[r["group_id"]] for r in rr]))
        exact_fraction = summary["whole_actions_exact"]/summary["n"]
        by_parent[str(seed)] = {**summary,"whole_action_fraction":exact_fraction,"normalized_duration_mae":mae,
            "meets_process_gate":exact_fraction>=cfg["gate"]["per_network_whole_actions_min"] and mae<=cfg["gate"]["per_network_duration_mae_max"],
            "baseline_failures":sum(d["baseline"]["failure"] for d in dd),
            "nonzero_selected":sum(d["selected_operation"]["target"] is not None for d in dd),
            "improved":sum(d["improved"] for d in dd),"rescued":sum(d["rescued"] for d in dd),
            "harmed":sum(d["harmed"] for d in dd),"nonzero_without_gain":sum(d["nonzero_without_gain"] for d in dd)}
    failed = [r for r in rows if r["truth"]["failure"]]
    successful = [r for r in rows if not r["truth"]["failure"]]
    parent = {g["id"]:g["network_seed"] for g in groups}
    coverage = len(failed)>=cfg["gate"]["actual_failures_min"] and len(successful)>=cfg["gate"]["actual_nonfailures_min"] and len({parent[r["group_id"]] for r in failed})>=2 and len({parent[r["group_id"]] for r in successful})>=2
    misses = sum(not r["prediction"]["failure"] and r["truth"]["failure"] for r in rows)
    alarms = sum(r["prediction"]["failure"] and not r["truth"]["failure"] for r in rows)
    passed = sum(v["meets_process_gate"] for v in by_parent.values())
    improving_parents = sum(v["improved"]>0 for v in by_parent.values())
    return {"by_parent":by_parent,"process_gate":"passed" if passed==len(by_parent) else "not_passed",
        "parents_meeting_process_gate":passed,"parent_count":len(by_parent),
        "mother_fraction_95_interval":binomial_interval(passed,len(by_parent)),
        "failure_coverage_sufficient":coverage,"failure_misses":misses,"failure_false_alarms":alarms,
        "failure_classification_gate":"inconclusive" if not coverage else "passed" if misses==alarms==0 else "not_passed",
        "improving_parents":improving_parents,
        "cross_parent_benefit":"supported_in_this_cohort" if improving_parents>=cfg["gate"]["improving_parent_networks_min"] else "not_demonstrated_in_this_cohort"}


def finalize(root,cfg):
    if complete(root/"delivery"):
        return
    verify(root,historical=True)
    plan = sealed_request(root)
    truth_gate = validate_gate(root,"truth_gate",len(plan["cases"]))
    rows,native,predicted = [],{},{}
    for c in plan["cases"]:
        u = complete(root/"truth"/c["id"])
        t,p = arrays(u),arrays(check_ref(root,c["record"]))
        tn,pn = observed(t),observed(p)
        native[c["id"]],predicted[c["id"]] = tn,pn
        value = trajectory(p["actions"],t["actions"],pn["failure"],tn["failure"],c["operation"]["window"])
        wrong = sum(int(a)!=int(b) for a,b in zip(p["actions"],t["actions"]))
        assert value["common_action_errors"]==wrong
        assert value["full_actions_exact"]==(len(p["actions"])==len(t["actions"]) and wrong==0)
        g = next(g for g in plan["groups"] if g["id"]==c["group_id"])
        _,_,snap = context(root,g)
        quality = read(complete(root/"reviews"/c["id"])/"review.json")["quality"]
        n = min(tn["windows"],pn["windows"])
        rows.append({"case_id":c["id"],"group_id":c["group_id"],"network_seed":g["network_seed"],
            "roles":c["roles"],"operation":c["operation"],"truth":tn,"prediction":pn,**value,
            "failure_type":mode(t,snap["parameters"]),"predicted_failure_type":mode(p,snap["parameters"]),
            "whole_output_spikes_exact":np.array_equal(t["dense_spikes"][:,:,-2:],p["dense_spikes"][:,:,-2:]),
            "whole_output_counts_exact":np.array_equal(t["counts"][:,-2:],p["counts"][:,-2:]),
            "common_output_count_mae":float(np.mean(np.abs(t["counts"][:n,-2:]-p["counts"][:n,-2:]))),
            "operation_applicable":quality["operation_applicable"],"operation_delivered":quality["operation_delivered"],
            "native_record":receipt(u,root)})
    decisions = []
    for g in plan["groups"]:
        d = next(d for d in plan["decisions"] if d["group_id"]==g["id"])
        base,selected = native[g["id"]+"__z"],native[d["selected_case_id"]]
        candidates = [native[c["id"]] for c in plan["cases"] if c["group_id"]==g["id"] and "candidate" in c["roles"]]
        risk = selection(selected,base,candidates,predicted[d["selected_case_id"]],d["selected_operation"]["target"] is not None,500-g["elapsed_steps"])
        assert risk["duration_gain"]==selected["windows"]-base["windows"]
        controls = [{**c,"truth":native[c["case_id"]],"prediction":predicted[c["case_id"]]} for c in d["controls"]]
        decisions.append({"group_id":g["id"],"network_seed":g["network_seed"],"selected_case_id":d["selected_case_id"],
            "selected_operation":d["selected_operation"],"baseline":base,"selected":selected,**risk,"controls":controls})
    v = verdicts(rows,decisions,plan["groups"],cfg)
    summary = {**summarize(rows),"groups":len(decisions),"selected_nonzero":sum(d["selected_operation"]["target"] is not None for d in decisions),
        "improved_groups":sum(d["improved"] for d in decisions),"rescued_groups":sum(d["rescued"] for d in decisions),
        "harmed_groups":sum(d["harmed"] for d in decisions),"nonzero_without_gain":sum(d["nonzero_without_gain"] for d in decisions),
        "missed_main_opportunities":sum(d["missed_main_opportunity"] for d in decisions),
        "main_completion_regrets":sum(d["main_completion_regret"] for d in decisions),
        "false_completion_predictions":sum(d["predicted_completion_but_failed"] for d in decisions),
        "original_preparation_rollouts":count(root,"originals"),"engineering_zero_rollouts":count(root,"zero_checks"),
        "selection_episodes":len(list((root/"training").glob("*/selection/*/attempt_*/completion.json")))*len(cfg["selection_seeds"]),
        "screening_episodes":len(list((root/"training").glob("*/screening/attempt_*/completion.json")))*len(cfg["screen_seeds"]),
        "created_utc":now(),"verdicts":v}
    unit = complete(root/"analysis") or save_unit(root/"analysis",{"conditions.json":rows,
        "decisions.json":decisions,"summary.json":summary,"independent_checks.json":{"passed":True,
            "action_records_recounted":len(rows),"decision_gains_recounted":len(decisions),"no_posthoc_reselection":True}})
    lines = ["# E5-D：全新母网预测与有限纠偏", "",
        f"完成{len(v['by_parent'])}个新合格母网、32背景、{len(rows)}条正式预测与同数独立完整SNN真值。全部预测和选择先封存；没有按真值改规则、换赢家或补样。", "",
        "## 预测", "",
        f"完整动作序列{summary['whole_actions_exact']}/{len(rows)}，完整输出脉冲{summary['whole_output_spikes_exact']}/{len(rows)}，时长一致{summary['duration_exact']}/{len(rows)}，是否物理失败正确{summary['failure_class_correct']}/{len(rows)}。",
        f"逐母网过程门槛：{v['parents_meeting_process_gate']}/{v['parent_count']}；过程判定{v['process_gate']}，终局分类判定{v['failure_classification_gate']}。", "",
        "|母网|完整动作|归一化时长MAE|原失败背景|实际改善|救回|有害选择|", "|---|---:|---:|---:|---:|---:|---:|"]
    for seed,x in v["by_parent"].items():
        lines.append(f"|{seed}|{x['whole_actions_exact']}/{x['n']}|{x['normalized_duration_mae']:.6g}|{x['baseline_failures']}|{x['improved']}|{x['rescued']}|{x['harmed']}|")
    lines += ["", "## 冻结选择的实际后果", "",
        f"非零选择{summary['selected_nonzero']}/32；实际改善{summary['improved_groups']}，由失败转完成{summary['rescued_groups']}，造成恶化{summary['harmed_groups']}，非零却无收益{summary['nonzero_without_gain']}。跨网收益判读：{v['cross_parent_benefit']}。",
        f"保守不干预遗漏主候选改善{summary['missed_main_opportunities']}，主候选完成机会差距{summary['main_completion_regrets']}，所选预测完成但真值失败{summary['false_completion_predictions']}。三类同预算对照逐组保存在decisions.json，不用于后验重选。", "",
        "## 范围与成本", "",
        "新母网是同一M1训练/筛查流程下的合格网络，不等于新任务或M2。以8个母网为样本单位，32背景及候选不是独立网络。过程、终局及纠偏结果分别解释，输出/动作准确不等于隐藏连续电位精确；观测零误选不等于总体风险为零。",
        f"原网准备{summary['original_preparation_rollouts']}回合，完整零删除工程核验{summary['engineering_zero_rollouts']}次，与正式受扰真值分开。档案选网{summary['selection_episodes']}回合、独立筛查{summary['screening_episodes']}回合；训练代/回合、单窗探测及正式预测/真值见status.json。",
        "全部候选失败只说明本次有限候选集未找到恢复方案。旧7例机制审计与本轮独立测试分开，不因结果不佳追加多次干预或训练。", ""]
    report = root/"interpretation_zh.md"
    report.write_text("\n".join(lines),encoding="utf-8")
    verify(root,historical=True)
    save_unit(root/"delivery",{"delivery.json":{"passed":True,"analysis":receipt(unit,root),
        "truth_gate":receipt(truth_gate,root),"report_sha256":sha(report),"created_utc":now()}})
    progress(root,"completed",scientific_verdicts=v)
