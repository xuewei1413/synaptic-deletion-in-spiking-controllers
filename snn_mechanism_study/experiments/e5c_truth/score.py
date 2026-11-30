"""Frozen prospective endpoints, native benefits and bounded selection risk."""

from pathlib import Path
import numpy as np
from .storage import (read, sha, complete, save_unit, arrays, receipt, check_ref, now, count,
    verify, progress, context, after_seal)
from .run import validate_gate
from ..e5c_prospective.metrics import trajectory, selection


def observed(data):
    return {"windows": len(data["actions"]), "failure": bool(data["terminated"].any())}


def mode(data, parameters):
    if not bool(data["terminated"].any()):
        return "completed"
    last = data["environment_state_after"][-1]
    cart = abs(last[0]) > parameters["x_threshold"]
    angle = abs(last[2]) > parameters["theta_threshold_radians"]
    assert cart or angle
    return "both" if cart and angle else "cart" if cart else "angle"


def summarize(rows):
    return {"n": len(rows), "whole_actions_exact": sum(r["full_actions_exact"] for r in rows),
        "whole_output_spikes_exact": sum(r["whole_output_spikes_exact"] for r in rows),
        "duration_exact": sum(r["duration_absolute_error"] == 0 for r in rows),
        "failure_class_correct": sum(r["failure_class_correct"] for r in rows),
        "mean_absolute_duration_error": float(np.mean([r["duration_absolute_error"] for r in rows])) if rows else None,
        "macro_action_error_fraction": float(np.mean([r["common_action_error_fraction"] for r in rows])) if rows else None,
        "predicted_only_tail_windows": sum(r["predicted_only_tail"] for r in rows),
        "recorded_only_tail_windows": sum(r["recorded_only_tail"] for r in rows),
        "undelivered_nonzero": sum(r["operation_applicable"] and not r["operation_delivered"] for r in rows)}


def finalize(root, plan):
    if complete(root / "delivery"):
        return
    verify(root, historical=True)
    truth_gate = validate_gate(root, "truth_gate", len(plan["cases"]))
    prediction = Path(plan["prediction_root"])
    rows, native_outcomes, forecast_outcomes = [], {}, {}
    for case in plan["cases"]:
        unit = complete(root / "truth" / case["id"])
        record = read(unit / "record.json")
        after_seal(plan, record["started_utc"])
        native = arrays(unit)
        pred = arrays(check_ref(prediction, case["record"]))
        tn, pn = observed(native), observed(pred)
        native_outcomes[case["id"]], forecast_outcomes[case["id"]] = tn, pn
        value = trajectory(pred["actions"], native["actions"], pn["failure"], tn["failure"], case["operation"]["window"])
        shared = min(tn["windows"], pn["windows"])
        # Separate recount does not rely on the frozen metric implementation.
        wrong = [i for i, (a, b) in enumerate(zip(pred["actions"], native["actions"])) if int(a) != int(b)]
        assert value["common_action_errors"] == len(wrong)
        assert value["full_actions_exact"] == (pn["windows"] == tn["windows"] and not wrong)
        review = read(complete(root / "reviews" / case["id"]) / "review.json")["quality"]
        _, _, _, snap = context(root, plan, case)
        row = {"case_id": case["id"], "group_id": case["group_id"], "roles": case["roles"],
            "operation": case["operation"], "prediction": pn, "truth": tn, **value,
            "failure_type": mode(native, snap["parameters"]),
            "whole_output_spikes_exact": pn["windows"] == tn["windows"] and np.array_equal(pred["dense_spikes"][:, :, -2:], native["dense_spikes"][:, :, -2:]),
            "whole_output_counts_exact": pn["windows"] == tn["windows"] and np.array_equal(pred["counts"][:, -2:], native["counts"][:, -2:]),
            "common_output_count_mae": float(np.mean(np.abs(pred["counts"][:shared, -2:] - native["counts"][:shared, -2:]))),
            "operation_applicable": review["operation_applicable"], "operation_delivered": review["operation_delivered"],
            "native_record": receipt(unit, root)}
        rows.append(row)
    groups = []
    for g in plan["groups"]:
        d = next(d for d in plan["decisions"] if d["group_id"] == g["id"])
        base_id, selected_id = g["id"] + "__z", d["selected_case_id"]
        base, selected = native_outcomes[base_id], native_outcomes[selected_id]
        candidates = [native_outcomes[c["id"]] for c in plan["cases"] if c["group_id"] == g["id"] and "candidate" in c["roles"]]
        risk = selection(selected, base, candidates, forecast_outcomes[selected_id],
                         d["selected_operation"]["target"] is not None, 500-g["elapsed_steps"])
        assert risk["duration_gain"] == selected["windows"]-base["windows"]
        controls = [{**c, "truth": native_outcomes[c["case_id"]], "prediction": forecast_outcomes[c["case_id"]],
            "selected_minus_control_windows": selected["windows"]-native_outcomes[c["case_id"]]["windows"]} for c in d["controls"]]
        groups.append({"group_id": g["id"], "network_seed": g["network_seed"], "holdout_type": g["holdout_type"],
            "selected_case_id": selected_id, "selected_operation": d["selected_operation"], "baseline": base,
            "selected": selected, "predicted_selected": forecast_outcomes[selected_id], **risk, "controls": controls})
    nonzero = [g for g in groups if g["selected_operation"]["target"] is not None]
    summary = {**summarize(rows), "groups": 16, "selected_nonzero": len(nonzero),
        "selected_no_operation": 16-len(nonzero), "improved_groups": sum(g["improved"] for g in groups),
        "harmed_groups": sum(g["harmed"] for g in groups), "rescued_groups": sum(g["rescued"] for g in groups),
        "new_failure_groups": sum(g["new_failure"] for g in groups),
        "nonzero_without_gain": sum(g["nonzero_without_gain"] for g in groups),
        "nonzero_without_gain_denominator": len(nonzero),
        "false_completion_predictions_all_groups": sum(g["predicted_completion_but_failed"] for g in groups),
        "false_completion_predictions_nonzero": sum(g["predicted_completion_but_failed"] for g in nonzero),
        "missed_main_opportunities": sum(g["missed_main_opportunity"] for g in groups),
        "main_completion_regrets": sum(g["main_completion_regret"] for g in groups),
        "mean_normalized_duration_gain": float(np.mean([g["normalized_duration_gain"] for g in groups])),
        "by_mother": {str(seed): summarize([r for r in rows if next(g for g in plan["groups"] if g["id"] == r["group_id"])["network_seed"] == seed])
            for seed in sorted({g["network_seed"] for g in groups})},
        "by_holdout": {kind: summarize([r for r in rows if next(g for g in plan["groups"] if g["id"] == r["group_id"])["holdout_type"] == kind])
            for kind in sorted({g["holdout_type"] for g in groups})},
        "primary_candidates": summarize([r for r in rows if "candidate" in r["roles"]]), "created_utc": now()}
    analysis = complete(root / "analysis") or save_unit(root / "analysis", {"conditions.json": rows,
        "decisions.json": groups, "summary.json": summary,
        "independent_checks.json": {"passed": True, "action_indicators_recounted": len(rows),
            "gains_recounted": 16, "predictions_sealed_before_all_native_starts": True}})
    text = ["# E5-C 前瞻纠偏真值结果", "",
        f"全部{len(rows)}条不同基线/主候选/对照已完成完整SNN真值与独立递推/环境审核。所有预测及选择先封存，才开始真值；没有按真值调参、换赢家或补样。", "",
        "## 预测过程与终局", "",
        f"完整动作序列（含长度）一致{summary['whole_actions_exact']}/{len(rows)}，完整输出脉冲一致{summary['whole_output_spikes_exact']}/{len(rows)}；时长一致{summary['duration_exact']}/{len(rows)}，失败类别正确{summary['failure_class_correct']}/{len(rows)}。", "",
        f"时长平均绝对误差{summary['mean_absolute_duration_error']:.6g}步；共同窗口宏平均动作误差率{summary['macro_action_error_fraction']:.6%}。预测多出的尾窗{summary['predicted_only_tail_windows']}，真值多出的尾窗{summary['recorded_only_tail_windows']}，未从评价中删掉。", "",
        "## 冻结选择的实际后果", "",
        "|组合|母网|选择|无操作真值|所选真值|实际变化|", "|---|---:|---|---|---|---:|"]
    fmt = lambda x: str(x["windows"]) + ("步失败" if x["failure"] else "步完成")
    for g in groups:
        label = "不干预" if g["selected_operation"]["target"] is None else g["selected_operation"]["id"]
        text.append(f"|{g['group_id']}|{g['network_seed']}|{label}|{fmt(g['baseline'])}|{fmt(g['selected'])}|{g['duration_gain']:+d}|")
    text += ["", f"选择非零{len(nonzero)}/16。实际改善{summary['improved_groups']}、恶化{summary['harmed_groups']}；原失败后完成{summary['rescued_groups']}，原完成后失败{summary['new_failure_groups']}。原本完成且保持不计救回。", "",
        f"非零却无实际收益{summary['nonzero_without_gain']}/{len(nonzero)}（分母为非零选择，零分母不解释为零风险）；所选预测完成但真值失败{summary['false_completion_predictions_all_groups']}/16，其中非零选择{summary['false_completion_predictions_nonzero']}。保守不干预却存在主候选改善{summary['missed_main_opportunities']}，错过主候选完成机会{summary['main_completion_regrets']}。", "",
        "## 对照与判读", "",
        "同预算位置、时刻和反方向对照逐组列于decisions.json；重复操作共用一条真值且保留角色，不算独立分支。主候选真实最好仅用于评分，对照没有回填到选择池。", "",
        f"有{summary['undelivered_nonzero']}条非零操作在计划时点前已经终止而未送达；保留原分配评价，不当作工程排除或换样。首动作偏差发生于操作前/当窗/之后及缺失尾段见conditions.json。", "",
        "本轮来自4个已见母网和16个E5新起点/背景组合；更早机制研究使用过起点，不等于全局未见状态或新母网确认。按母网与两类留出分别汇总，分支数不作为独立网络数。输出或动作全对不据此宣称连续隐藏电位全精确。", "",
        "原预测、选择、指标、对照及旧实验保持冻结，无新增训练或后验修正。", ""]
    report = root / "interpretation_zh.md"
    report.write_text("\n".join(text), encoding="utf-8")
    verify(root, historical=True)
    save_unit(root / "delivery", {"delivery.json": {"passed": True, "analysis": receipt(analysis, root),
        "truth_gate": receipt(truth_gate, root), "prediction_delivery": plan["prediction_delivery"],
        "report_sha256": sha(report), "created_utc": now()}})
    progress(root, "completed")
