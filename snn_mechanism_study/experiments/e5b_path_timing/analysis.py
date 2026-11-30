"""Model-only development report; no predictive accuracy or observed rescue claims."""

from .storage import (read, sha, write_json, complete, save_unit, arrays, receipt, check_ref,
    now, count, verify, context, progress)
from .run import validate_gate
from ..e5_predictive_correction.policy import choose
from ..e5_predictive_correction.run import independently_best


def finalize(root, plan):
    if complete(root / "delivery"):
        return
    verify(root, historical=True)
    validate_gate(root, "probe_gate", len(plan["cases"]))
    su = complete(root / "shortlist")
    selection = read(su / "shortlist.json")
    validate_gate(root, "forecast_gate", len(selection["cases"]))
    rows, groups, probe_rows = [], [], []
    for group in plan["groups"]:
        _, _, base, _, _ = context(root, plan, group["id"])
        baseline_id = group["id"] + "__z"
        outcomes = [{"case_id": baseline_id, "windows": len(base["actions"]),
            "failure": bool(base["terminated"].any()), "cost": 0.}]
        gprobes = [c for c in plan["cases"] if c["group_id"] == group["id"] and c["role"] == "probe"]
        reviews = [read(complete(root / "probe_reviews" / c["id"]) / "review.json") for c in gprobes]
        for c, r in zip(gprobes, reviews):
            probe_rows.append({"case_id": c["id"], "group_id": group["id"], "operation": c["operation"],
                "band": c["band"], "type": c["type"], "direction": c["direction"],
                "surrogate_next_output_spike_change": c["next_output_spike_change"], **r["effect"]})
        for c in selection["cases"]:
            if c["group_id"] != group["id"]:
                continue
            u = complete(root / "forecasts" / c["id"])
            data = arrays(u)
            outcome = {"case_id": c["id"], "windows": len(data["actions"]),
                "failure": bool(data["terminated"].any()), "cost": c["operation"]["cost"]}
            outcomes.append(outcome)
            rows.append({**outcome, "group_id": group["id"], "operation": c["operation"],
                "baseline_windows": len(base["actions"]), "baseline_failure": bool(base["terminated"].any()),
                "predicted_duration_change": len(data["actions"]) - len(base["actions"]),
                "model_only": True, "record": receipt(u, root)})
        decision = choose(outcomes, baseline_id)
        assert decision["selected_case_id"] == independently_best(outcomes, baseline_id)
        groups.append({"id": group["id"], "network_seed": group["network_seed"],
            "screening": group["screening"], "nonzero_probes": len(gprobes),
            "action_changing_probes": sum(r["effect"]["action_changed"] for r in reviews),
            "output_spike_changing_probes": sum(r["effect"]["whole_output_spikes_changed"] for r in reviews),
            "surrogate_action_not_preserved": sum(not r["effect"]["action_changed"] for r in reviews),
            "max_direct_current_residual": max((r["effect"]["direct_current_residual"] for r in reviews), default=0.),
            "predicted_outcomes": outcomes, "decision": decision})
    result = {"scope": "known-background model-only development", "groups": groups, "probes": probe_rows, "forecasts": rows,
        "single_window_calls": count(root, "probes"), "full_forecasts": count(root, "forecasts"),
        "new_truth": 0, "new_training": 0, "created_utc": now()}
    analysis = save_unit(root / "analysis", {"analysis.json": result})
    changed = sum(g["action_changing_probes"] for g in groups)
    tested = sum(g["nonzero_probes"] for g in groups)
    choices = sum(g["decision"]["selected_case_id"] != g["id"] + "__z" for g in groups)
    text = ("# E5-B 路径与时点开发结果\n\n"
        f"本轮已完成{result['single_window_calls']}次单窗计算（含无操作状态复制核验），其中{tested}次为非零操作；"
        f"{changed}次改变完整单窗动作。按预先规则封存{len(rows)}个候选，再完成各自自主闭环预测和独立数组重建。\n\n"
        f"8个背景中，模型在{choices}组选择非零操作；其余选择不干预。以下全部是预测后果，不是新的实际实验结果。\n\n"
        "|背景|非零探测|改变单窗动作|闭环候选|基线预测存活|所选预测存活|基线/所选预测失败|\n"
        "|---|---:|---:|---:|---:|---:|---|\n")
    for g in groups:
        outcomes = g["predicted_outcomes"]
        base = outcomes[0]
        selected = next(o for o in outcomes if o["case_id"] == g["decision"]["selected_case_id"])
        text += f"|{g['id']}|{g['nonzero_probes']}|{g['action_changing_probes']}|{len(outcomes)-1}|{base['windows']}|{selected['windows']}|{base['failure']}/{selected['failure']}|\n"
    text += ("\n候选只覆盖能在下一内部步直接影响输出、并可能翻转计数读出的路径。未覆盖多跳延迟、组合操作或更晚的窗口。"
        "单步近似只负责有限候选筛选，不保证整窗动作变化；筛选失败与预测变差的候选均留存，未按结果扩搜。\n\n"
        f"{tested-changed}次代理动作翻转未在完整窗口中保持；这只能定位后续动态作用的存在，不能直接归因于某一个复位或回路。"
        "逐条输出脉冲、计数变化和直接电流残差见analysis.json的probes部分；分层缺格和预算见groups部分。\n\n"
        "预测器在实际注入时点复制完整估计状态，保留原网参照、显式状态、带符号记忆、窗内脉冲及计数；"
        "干预前的共同预测前缀不改变。未读取真实未来输入或真实隐藏状态。\n\n"
        "这一步检验的是能否找到具有行为影响的模型候选，不能评估新条件预测准确率，也不能宣称纠偏已被实际验证。"
        "后续需另行冻结前瞻条件、预测和对照，再授权运行真值。\n")
    # Human-readable report is generated from the frozen result, never used by the search.
    report = root / "development_zh.md"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(report)
    verify(root, historical=True)
    save_unit(root / "delivery", {"delivery.json": {"analysis": receipt(analysis, root),
        "shortlist": receipt(su, root), "report": {"path": "development_zh.md", "sha256": sha(report)},
        "new_truth": 0, "created_utc": now()}})
    progress(root, "completed_development_only")
