"""Frozen decision evaluation against all candidates, without hindsight reselection."""

import csv
from functools import lru_cache
import io
from pathlib import Path
import numpy as np
from .storage import (read, sha, complete, save_unit, receipt, verify, final_plan, now, progress)
from .run import validate_gate, independently_best
from ..e7_unseen_intervention.analysis import score_one


@lru_cache(maxsize=24)
def brief(root_text, kind, cid):
    u = complete(Path(root_text) / kind / cid)
    with np.load(u / "curves.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in ("observations", "actions")}
        data["counts"] = z["counts"][:, -2:].copy()
        full = z["dense_spikes"]
        data["first_spikes"] = full[0].copy()
        data["spikes"] = full[:, :, -2:].copy()
        data["first_pre"] = z["dense_v_pre"][0].copy()
        data["failure"] = bool(z["terminated"].any())
    return data


def value(row):
    return int(not row["true_failure"]), int(row["truth_windows"])


def evaluate_group(group, candidate_rows, decision, all_rows):
    rows = {r["case_id"]: r for r in all_rows}
    baseline = rows[group["id"] + "__z"]
    selected = rows[decision["selected_case_id"]]
    best_value = max(value(r) for r in candidate_rows)
    best_rows = [r for r in candidate_rows if value(r) == best_value]
    best_cost = min(r["cost"] for r in best_rows)
    best_id = min(r["case_id"] for r in best_rows if r["cost"] == best_cost)
    best = rows[best_id]
    h = 500 - group["elapsed_steps"]
    random_rows = [rows[cid] for cid in decision["random_case_ids"]]
    improved = value(selected) > value(baseline)
    harmful = value(selected) < value(baseline)
    opportunity = best_value > value(baseline)
    if not baseline["true_failure"]:
        reason = "baseline completed; no extra survival available"
    elif not opportunity:
        reason = "no tested candidate improves the behavioral objective"
    elif harmful:
        reason = "selected operation worsens control; forecast consequence error"
    elif not improved:
        reason = "tested candidate improves control but frozen selection misses it"
    elif value(selected) != best_value:
        reason = "selection improves control but misses the best tested behavior"
    elif selected["cost"] > best_cost:
        reason = "best tested behavior attained, but not at the smallest tested cost"
    else:
        reason = "best tested behavior and minimum tested cost attained"
    return {"group_id": group["id"], "network_seed": group["network_seed"], "anchor": group["source_anchor_id"],
        "elapsed_steps": group["elapsed_steps"], "remaining_horizon": h,
        "selected_case_id": decision["selected_case_id"], "selected_operation": decision["selected_operation"],
        "selected_no_operation": decision["selected_operation"]["target"] is None,
        "baseline_windows": baseline["truth_windows"], "baseline_failure": baseline["true_failure"],
        "selected_windows": selected["truth_windows"], "selected_failure": selected["true_failure"],
        "survival_gain": selected["truth_windows"] - baseline["truth_windows"],
        "normalized_survival_gain": (selected["truth_windows"] - baseline["truth_windows"]) / h,
        "behavior_improved": improved, "behavior_harmed": harmful,
        "rescued_from_failure": bool(baseline["true_failure"] and not selected["true_failure"]),
        "candidate_opportunity_exists": opportunity, "hindsight_best_case_id": best_id,
        "hindsight_best_windows": best["truth_windows"], "hindsight_best_failure": best["true_failure"],
        "matches_best_candidate_behavior": value(selected) == best_value,
        "matches_minimum_cost_at_best_behavior": value(selected) == best_value and selected["cost"] == best_cost,
        "candidate_survival_regret": best["truth_windows"] - selected["truth_windows"],
        "missed_candidate_success": bool(not best["true_failure"] and selected["true_failure"]),
        "selected_action_forecast_exact": selected["whole_actions_exact"],
        "selected_output_forecast_exact": selected["whole_output_spikes_exact"],
        "selected_duration_forecast_exact": selected["prediction_windows"] == selected["truth_windows"],
        "random_controls": len(random_rows),
        "same_budget_random_mean_windows": float(np.mean([r["truth_windows"] for r in random_rows])) if random_rows else None,
        "selected_minus_same_budget_random_mean": float(selected["truth_windows"] - np.mean([r["truth_windows"] for r in random_rows])) if random_rows else None,
        "reverse_windows": rows[decision["reverse_case_id"]]["truth_windows"] if decision["reverse_case_id"] else None,
        "shifted_windows": rows[decision["shifted_case_id"]]["truth_windows"] if decision["shifted_case_id"] else None,
        "uniform_nonzero_candidate_mean_windows": float(np.mean([r["truth_windows"] for r in candidate_rows if r["target"] is not None])),
        "reason_category": reason}


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    path.write_text("\ufeff" + stream.getvalue(), encoding="utf-8")


def finalize(root, plan):
    if complete(root / "delivery"):
        return
    final = final_plan(root)
    n = len(final["cases"])
    for name, expected in (("candidate_gate", 136), ("prediction_gate", n), ("baseline_gate", 8), ("truth_gate", n)):
        validate_gate(root, name, expected)
    verify(root, historical=True)
    selected = complete(root / "selection")
    decisions = read(selected / "choices.json")
    pred_time = read(complete(root / "prediction_gate") / "gate.json")["created_utc"]
    first_truth = min(read(complete(root / "truth" / c["id"]) / "record.json")["created_utc"] for c in final["cases"])
    assert pred_time < first_truth and read(selected / "review.json")["truth_count_when_selected"] == 0
    rows = []
    for c in final["cases"]:
        p, t = (brief(str(root), kind, c["id"]) for kind in ("predictions", "truth"))
        op = c["operation"]
        baseline = brief(str(root), "truth", c["group_id"] + "__z")
        row = {"case_id": c["id"], "group_id": c["group_id"], "network_seed": c["network_seed"],
            "role": c["role"], **op, **score_one(p, t),
            "baseline_windows": len(baseline["actions"]), "baseline_failure": baseline["failure"],
            "survival_gain_from_baseline": len(t["actions"]) - len(baseline["actions"])}
        assert row["whole_actions_exact"] == (p["actions"].tolist() == t["actions"].tolist())
        if op["target"] is not None:
            tick, target = op["tick"], op["target"]
            row.update(target_pre_before_correction=float(baseline["first_pre"][tick, target]),
                target_pre_after_correction=float(t["first_pre"][tick, target]),
                target_event_changed=bool(t["first_spikes"][tick, target] != baseline["first_spikes"][tick, target]),
                target_event_forecast_correct=bool(p["first_spikes"][tick, target] == t["first_spikes"][tick, target]))
        rows.append(row)
    groups = []
    for g, d in zip(plan["groups"], decisions):
        assert g["id"] == d["group_id"]
        assert independently_best(d["candidate_forecast_outcomes"], g["id"] + "__z") == d["selected_case_id"]
        pool = [r for r in rows if r["group_id"] == g["id"] and r["role"] == "candidate"]
        assert len(pool) == 17
        groups.append(evaluate_group(g, pool, d, rows))
    selected_rows = [next(r for r in rows if r["case_id"] == g["selected_case_id"]) for g in groups]
    summary = {"completed": True, "forecasts": n, "truth": n, "candidate_cases": 136,
        "random_control_cases": n - 136, "seen_baseline_truth": 8, "new_voltage_truth": n - 8,
        "groups": 8, "seen_mother_networks": 4, "new_training": 0,
        "prediction_sealed_utc": pred_time, "first_truth_utc": first_truth, "all_predictions_and_choices_before_truth": True,
        "chosen_nonzero": sum(not g["selected_no_operation"] for g in groups),
        "chosen_no_operation": sum(g["selected_no_operation"] for g in groups),
        "baseline_failures": sum(g["baseline_failure"] for g in groups),
        "selected_failures": sum(g["selected_failure"] for g in groups),
        "rescued": sum(g["rescued_from_failure"] for g in groups),
        "improved": sum(g["behavior_improved"] for g in groups), "harmed": sum(g["behavior_harmed"] for g in groups),
        "groups_with_candidate_opportunity": sum(g["candidate_opportunity_exists"] for g in groups),
        "best_candidate_behavior_selected": sum(g["matches_best_candidate_behavior"] for g in groups),
        "best_candidate_behavior_at_minimum_cost_selected": sum(g["matches_minimum_cost_at_best_behavior"] for g in groups),
        "mean_normalized_survival_gain": float(np.mean([g["normalized_survival_gain"] for g in groups])),
        "whole_actions_exact": sum(r["whole_actions_exact"] for r in rows),
        "whole_output_spikes_exact": sum(r["whole_output_spikes_exact"] for r in rows),
        "duration_exact": sum(r["prediction_windows"] == r["truth_windows"] for r in rows),
        "failure_class_exact": sum(r["failure_class_exact"] for r in rows),
        "selected_action_forecasts_exact": sum(r["whole_actions_exact"] for r in selected_rows),
        "selected_duration_forecasts_exact": sum(r["prediction_windows"] == r["truth_windows"] for r in selected_rows),
        "pilot_benefit_without_observed_harm": any(g["behavior_improved"] for g in groups) and not any(g["behavior_harmed"] for g in groups),
        "created_utc": now()}
    text = ["# E5-A 依据预测后果选择有限电位纠偏", "",
        f"{n}条完整闭环预测及独立重建先封存，随后执行{n}条真值及独立审核；含8条旧零操作重现、128个新主候选及{n - 136}个同预算随机位置控制。4已见母网、8已见起点/结构的新隐藏电位组合，不新增训练。", "",
        "## 冻结选择与实际后果", "", "剩余步数从各自起点计算，不跨行直接比较能力。完成指到原500步上限且未物理失败。", "",
        "| 背景 | 选择 | 不干预剩余步 | 选中后剩余步 | 候选中实际最好 | 是否选中最好行为 |", "| --- | --- | --- | --- | --- | --- |"]
    for g in groups:
        op = g["selected_operation"]
        label = "不干预" if op["target"] is None else f"{op['target']}号 {op['delta']:+g} / 第{op['tick'] + 1}步"
        fmt = lambda count, failure: str(count) + ("（失败）" if failure else "（完成）")
        text.append(f"| {g['group_id']} / {g['network_seed']} | {label} | {fmt(g['baseline_windows'],g['baseline_failure'])} | {fmt(g['selected_windows'],g['selected_failure'])} | {fmt(g['hindsight_best_windows'],g['hindsight_best_failure'])} | {'是' if g['matches_best_candidate_behavior'] else '否'} |")
    text += ["", "## 汇总", "",
        f"选择非零操作{summary['chosen_nonzero']}/8，不干预{summary['chosen_no_operation']}/8；实际改善{summary['improved']}、恶化{summary['harmed']}，原失败后完成{summary['rescued']}。候选中存在实际改善的背景{summary['groups_with_candidate_opportunity']}/8，选中候选最好行为{summary['best_candidate_behavior_selected']}/8，且代价最小{summary['best_candidate_behavior_at_minimum_cost_selected']}/8。", "",
        f"完整动作预测{summary['whole_actions_exact']}/{n}，完整输出脉冲{summary['whole_output_spikes_exact']}/{n}，闭环时长{summary['duration_exact']}/{n}，失败分类{summary['failure_class_exact']}/{n}。选中方案动作/时长预测分别{summary['selected_action_forecasts_exact']}/8、{summary['selected_duration_forecasts_exact']}/8；未只核对赢家。", "",
        "## 对照与原因", "", "随机位置控制只对非零选择生成，保持源类型、单步幅值符号及作用时点，输出距离匹配不足另列。反向与换时点已包含于主候选，不重复计算独立样本。选择不干预时同预算随机位置对照不适用，不把零操作重复当独立控制。逐组对照、最优差距及原因分类见decisions.csv和分析JSON。", "",
        "候选中真实最好仅用于事后评分，不回填冻结选择。原本完成的背景不记成修复成功；原本失败而全候选均无改善，表示本候选覆盖不足，不能自动增加幅度或样本。电位注入实现但未改变当步发放是有效记录，不当作工程排除。", "",
        "这是有限候选、一次性操作的先导，不是通用主动抗扰、新母网泛化或全局最优控制。8背景来自4母网，分支数不当独立网络数。模型仍计算完整原网参照、全事件和环境，不声称总状态36或加速；连续隐藏电位未宣称全精确。无后验调参、训练或自动追加。", ""]
    (root / "completion_zh.md").write_text("\n".join(text), encoding="utf-8")
    write_csv(root / "conditions.csv", rows)
    write_csv(root / "decisions.csv", groups)
    unit = save_unit(root / "analysis", {"rows.json": rows, "decisions.json": groups, "summary.json": summary,
        "deviations.json": [{"group_id": g["group_id"], "reason": g["reason_category"],
            "candidate_regret": g["candidate_survival_regret"], "harm": g["behavior_harmed"]} for g in groups],
        "independent_checks.json": {"passed": True, "whole_action_indicators_recounted": n,
            "frozen_decisions_recounted": 8, "all_candidate_opportunities_evaluated": 8, "sources_reverified": True}})
    save_unit(root / "delivery", {"delivery.json": {"passed": True, "analysis": receipt(unit, root),
        "reports": {p: sha(root / p) for p in ("completion_zh.md", "conditions.csv", "decisions.csv")}, "created_utc": now()}})
    progress(root, "completed")
