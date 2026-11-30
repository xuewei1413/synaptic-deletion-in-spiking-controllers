"""Seal all forecasts and a pending, explicitly unauthorized truth request."""

import numpy as np
from .storage import (read, sha, write_json, complete, save_unit, receipt, check_ref, now,
    count, verify, progress)
from .run import validate
from ..e5_predictive_correction.run import independently_best


def record_unit(root, case):
    if case["operation"]["target"] is None:
        return complete(root / "baselines" / case["group_id"])
    return complete(root / ("forecasts" if "candidate" in case["roles"] else "controls") / case["id"])


def finalize(root, plan):
    if complete(root / "delivery"):
        return
    verify(root, historical=True)
    choices_unit = complete(root / "choices")
    final = read(choices_unit / "final_plan.json")
    decisions = read(choices_unit / "choices.json")
    gate = validate(root, "prediction_gate", len(final["cases"]))
    rows, outcomes = [], {}
    for c in final["cases"]:
        u = record_unit(root, c)
        assert u
        with np.load(u / "curves.npz", allow_pickle=False) as z:
            o = {"case_id": c["id"], "windows": len(z["actions"]), "failure": bool(z["terminated"].any()),
                "cost": c["operation"]["cost"]}
        outcomes[c["id"]] = o
        rows.append({**c, "forecast": o, "record": receipt(u, root)})
    groups = []
    for g in plan["groups"]:
        d = next(d for d in decisions if d["group_id"] == g["id"])
        assert d["selected_case_id"] == independently_best(d["primary_forecast_outcomes"], g["id"] + "__z")
        for o in d["primary_forecast_outcomes"]:
            assert o == outcomes[o["case_id"]]
        groups.append({"group_id": g["id"], "network_seed": g["network_seed"], "holdout_type": g["holdout_type"],
            "anchor_id": g["source_anchor_id"], "variant_id": g["variant_id"],
            "baseline": outcomes[g["id"] + "__z"], "selected": outcomes[d["selected_case_id"]],
            "selected_operation": d["selected_operation"], "matching": d["matching"],
            "control_forecasts": [{**c, "forecast": outcomes[c["case_id"]]} for c in d["controls"]]})
    assert len(rows) == count(root, "baselines") + count(root, "forecasts") + count(root, "controls") <= 192
    analysis = complete(root / "analysis") or save_unit(root / "analysis", {"predictions.json": {
        "groups": groups, "cases": rows, "scope": "E5-specific held-out combinations, known M1 mothers",
        "new_truth": 0, "new_training": 0, "actual_prediction_accuracy": None, "actual_correction_benefit": None,
        "created_utc": now()}})
    request = complete(root / "truth_request") or save_unit(root / "truth_request", {"request.json": {
        "authorized": False, "status": "requires_separate_human_authorization", "case_count": len(rows),
        "cases": rows, "decisions": decisions, "prediction_gate": receipt(gate, root),
        "choices": receipt(choices_unit, root), "source_plan_sha256": sha(root / "plan.json"),
        "source_context_sha256": sha(root / "context_plan.json"),
        "frozen_metric_source": "snn_mechanism_study/experiments/e5c_prospective/metrics.py",
        "all_primary_candidates_not_just_winners": True, "observations_and_states_not_teacher_forced": True,
        "new_truth_when_requested": 0, "created_utc": now()}})
    text = ["# E5-C 预测已封存，等待真值授权", "",
        f"16个E5留出起点/背景组合，完成{count(root,'probes')}次候选单窗计算与独立复核、{len(rows)}条不同完整闭环预测与独立重建（包括基线、主候选及对照）。真值和训练均为0。", "",
        "本轮起点与母网在更早机制研究中出现过，留出针对E5操作选择，不声称全局未见状态或新母网泛化。选择在对照结果之前冻结，未按对照结果改赢家。", "",
        "|组合|留出类型|母网|起点/结构|基线预测|所选预测|", "|---|---|---:|---|---|---|"]
    for g in groups:
        fmt = lambda o: str(o["windows"]) + ("步失败" if o["failure"] else "步完成")
        kind = "E5新起点" if g["holdout_type"] == "new_e5_start" else "E5新背景"
        text.append(f"|{g['group_id']}|{kind}|{g['network_seed']}|{g['anchor_id']}/{g['variant_id'].split('_')[-1]}|{fmt(g['baseline'])}|{fmt(g['selected'])}|")
    text += ["", "以上全部为模型预测，不能报告真实动作准确率、实际改善或误选风险。", "",
        "后续需单独授权，才对truth_request中的全部基线、主候选与匹配对照运行完整SNN真值；不只测试赢家。动作序列、失败时间、实际收益和误选风险按已冻结设计/指标分别评价。未到计划注入时点就终止的条件仍保留并记录未送达。", "",
        "本入口没有truth命令，交付后停止，不自动运行真值、训练、补搜或追加样本。", ""]
    report = root / "prediction_package_zh.md"
    report.write_text("\n".join(text), encoding="utf-8")
    verify(root, historical=True)
    save_unit(root / "delivery", {"delivery.json": {"passed": True, "analysis": receipt(analysis, root),
        "prediction_gate": receipt(gate, root), "truth_request": receipt(request, root),
        "report_sha256": sha(report), "new_truth": 0, "new_truth_authorized": False, "created_utc": now()}})
    progress(root, "predictions_sealed_awaiting_truth_authorization")
