"""Local mediation, matched exposure and complete behavioral consequences."""

import csv
from functools import lru_cache
import io
import numpy as np
from .storage import (read, sha, complete, save_unit, receipt, now, verify, context, progress)
from .run import validate_gate
from ..e7_unseen_intervention.analysis import score_one


@lru_cache(maxsize=16)
def brief(root_text, kind, cid):
    from pathlib import Path
    unit = complete(Path(root_text) / kind / cid)
    with np.load(unit / "curves.npz", allow_pickle=False) as z:
        result = {k: z[k] for k in ("observations", "actions")}
        result["counts"] = z["counts"][:, -2:].copy()
        result["spikes"] = z["dense_spikes"][:, :, -2:].copy()
        result["failure"] = bool(z["terminated"].any()) if "terminated" in z else None
        for key in ("dense_v_pre", "dense_spikes", "dense_synaptic", "edit_current"):
            result[key] = z[key][0].copy()
    return result


def mediation(arms, target, weight):
    b, r, rb, block = (arms[k] for k in ("baseline", "restore", "restore_block", "block_only"))
    target_delta = int(r["dense_spikes"][2, target]) - int(b["dense_spikes"][2, target])
    current_effect = float(r["dense_synaptic"][3, 126] - b["dense_synaptic"][3, 126])
    blocked_effect = float(rb["dense_synaptic"][3, 126] - block["dense_synaptic"][3, 126])
    did = current_effect - blocked_effect
    pre_did = float((r["dense_v_pre"][3, 126] - b["dense_v_pre"][3, 126])
                    - (rb["dense_v_pre"][3, 126] - block["dense_v_pre"][3, 126]))
    event_effect = int(r["dense_spikes"][3, 126]) - int(b["dense_spikes"][3, 126])
    blocked_event_effect = int(rb["dense_spikes"][3, 126]) - int(block["dense_spikes"][3, 126])
    local = (target_delta != 0 and bool(rb["dense_spikes"][2, target]) == bool(r["dense_spikes"][2, target])
        and abs(current_effect - weight * target_delta) <= 1e-12 and abs(blocked_effect) <= 1e-12)
    return {"target_spike_change": target_delta, "output_current_restore_effect": current_effect,
        "output_current_restore_effect_with_block": blocked_effect, "output_current_difference_in_differences": did,
        "output_pre_difference_in_differences": pre_did, "output_event_restore_effect": event_effect,
        "output_event_restore_effect_with_block": blocked_event_effect,
        "local_direct_path_supported": bool(local),
        "first_window_count_effect": (r["counts"][0] - b["counts"][0]).tolist(),
        "first_window_blocked_count_effect": (rb["counts"][0] - block["counts"][0]).tolist(),
        "first_window_count_difference_in_differences": ((r["counts"][0] - b["counts"][0]) - (rb["counts"][0] - block["counts"][0])).tolist()}


def finalize(root, plan):
    if complete(root / "delivery"):
        return
    for name, n in (("prediction_gate", 48), ("baseline_gate", 8), ("truth_gate", 48)):
        validate_gate(root, name, n)
    verify(root, historical=True)
    sealed = read(complete(root / "prediction_gate") / "gate.json")["created_utc"]
    earliest = min(read(complete(root / "truth" / c["id"]) / "record.json")["created_utc"] for c in plan["cases"])
    assert sealed < earliest
    rows = []
    for c in plan["cases"]:
        spec, raw, _, snapshot = context(root, plan, c)
        p, t = (brief(str(root), kind, c["id"]) for kind in ("predictions", "truth"))
        b = brief(str(root), "truth", c["spec_id"] + "__baseline__" + c["mode"][0])
        row = {"case_id": c["id"], "chain": c["spec_id"], "role": c["role"], "mode": c["mode"], **score_one(p, t),
            "target_pre_tick3": float(t["dense_v_pre"][2, spec["target"]]),
            "target_spike_tick3": bool(t["dense_spikes"][2, spec["target"]]),
            "output126_pre_tick4": float(t["dense_v_pre"][3, 126]), "output126_spike_tick4": bool(t["dense_spikes"][3, 126]),
            "first_counts": t["counts"][0].tolist(), "first_action": int(t["actions"][0]),
            "predicted_target_event_correct": bool(p["dense_spikes"][2, spec["target"]] == t["dense_spikes"][2, spec["target"]]),
            "predicted_output_event_correct": bool(p["dense_spikes"][3, 126] == t["dense_spikes"][3, 126]),
            "same_first_action_as_baseline": bool(t["actions"][0] == b["actions"][0])}
        pairs = spec["matched"] if c["role"] == "matched" else spec["restore"] if c["role"] in ("restore", "restore_block", "late") else []
        tick = 3 if c["role"] == "late" else 2
        edge_currents = [float(raw["w0"][j, i]) * int(t["dense_spikes"][tick - 1, i]) for j, i in pairs]
        row.update(restore_edge_current_l1=sum(abs(x) for x in edge_currents), restore_edge_current_net=sum(edge_currents),
            recipient_edit_l1_tick3=float(np.abs(t["edit_current"][2]).sum()),
            recipient_edit_net_tick3=float(t["edit_current"][2].sum()))
        if c["mode"] == "closed_loop":
            h = 500 - spec["elapsed_steps"]
            row.update(remaining_horizon=h, baseline_windows=len(b["actions"]),
                survival_change_from_baseline=len(t["actions"]) - len(b["actions"]),
                normalized_survival_change=(len(t["actions"]) - len(b["actions"])) / h,
                completed_without_physical_failure=not t["failure"],
                exact_duration_prediction=len(p["actions"]) == len(t["actions"]))
        assert row["whole_actions_exact"] == (p["actions"].tolist() == t["actions"].tolist())
        rows.append(row)
    effects = []
    for s in plan["specs"]:
        arms = {role: brief(str(root), "truth", s["id"] + "__" + role + "__f")
                for role in ("baseline", "restore", "matched", "late", "restore_block", "block_only")}
        for role in arms:
            closed = brief(str(root), "truth", s["id"] + "__" + role + "__c")
            for key in ("dense_v_pre", "dense_spikes", "dense_synaptic", "edit_current"):
                np.testing.assert_array_equal(arms[role][key], closed[key])
            np.testing.assert_array_equal(arms[role]["counts"][0], closed["counts"][0])
        inp = context(root, plan, next(c for c in plan["cases"] if c["spec_id"] == s["id"]))[1]
        effect = {"chain": s["id"], **mediation(arms, s["target"], float(inp["wd"][126, s["target"]]))}
        local_rows = {r["role"]: r for r in rows if r["chain"] == s["id"] and r["mode"] == "fixed_input"}
        effect["matched_edge_budget_equal"] = all(abs(local_rows["restore"][k] - local_rows["matched"][k]) < 1e-12
            for k in ("restore_edge_current_l1", "restore_edge_current_net"))
        effect["target_spike_under_matched"] = local_rows["matched"]["target_spike_tick3"]
        effect["matched_output_event_effect"] = int(arms["matched"]["dense_spikes"][3, 126]) - int(arms["baseline"]["dense_spikes"][3, 126])
        effect["matching_limitations"] = s["matching"]
        effects.append(effect)
    summary = {"completed": True, "forecasts": 48, "truth": 48, "seen_baseline_truth": 8,
        "new_intervention_truth": 40, "chains": 4, "mother_networks": 3, "new_training": 0,
        "all_forecasts_sealed_before_truth": sealed < earliest, "prediction_sealed_utc": sealed, "first_truth_utc": earliest,
        "whole_actions_exact": sum(r["whole_actions_exact"] for r in rows),
        "whole_output_spikes_exact": sum(r["whole_output_spikes_exact"] for r in rows),
        "target_event_correct": sum(r["predicted_target_event_correct"] for r in rows),
        "output_event_correct": sum(r["predicted_output_event_correct"] for r in rows),
        "closed_duration_exact": sum(r.get("exact_duration_prediction", False) for r in rows),
        "supported_local_direct_paths": sum(e["local_direct_path_supported"] for e in effects),
        "matched_budgets_equal": sum(e["matched_edge_budget_equal"] for e in effects), "created_utc": now()}
    report = ["# E4-A 局部连接因果检验", "", "4条已定位链来自3个已见母网；48条预测先封存，再运行8条基线重现及40条局部连接干预，全部保存并独立核验。不是新母网或病例的独立检验。", "",
        "## 即时传播", "", "| 链 | 恢复后目标发放变化 | 输出电流变化 | 下游阻断后的恢复电流效应 | 局部路径判读 |", "| --- | --- | --- | --- | --- |"]
    for e in effects:
        report.append(f"| {e['chain']} | {e['target_spike_change']} | {e['output_current_restore_effect']:.6g} | {e['output_current_restore_effect_with_block']:.6g} | {'支持' if e['local_direct_path_supported'] else '未完整支持，见原因'} |")
    report += ["", "## 闭环后果", "", "表中为从本轮起点计算的剩余环境步；括号表示物理失败。达到时限但同时物理终止仍算失败。", "",
        "| 链 | 不编辑 | 恢复 | 匹配恢复 | 错时 | 恢复并阻断 | 仅阻断 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in plan["specs"]:
        cells = [s["id"]]
        for role in ("baseline", "restore", "matched", "late", "restore_block", "block_only"):
            r = next(r for r in rows if r["chain"] == s["id"] and r["role"] == role and r["mode"] == "closed_loop")
            cells.append(str(r["truth_windows"]) + ("（失败）" if r["true_failure"] else "（完成）"))
        report.append("| " + " | ".join(cells) + " |")
    report += ["", "## 预测与解释边界", "",
        f"主20+16预测：完整动作{summary['whole_actions_exact']}/48，完整输出脉冲{summary['whole_output_spikes_exact']}/48；闭环终止时长{summary['closed_duration_exact']}/24，目标事件{summary['target_event_correct']}/48，首输出事件{summary['output_event_correct']}/48。误差保留，未按结果调参。", "",
        "局部连接恢复的作用与控制是否改善分开判断；阻断对照检验指定直接输出边的即时参与，不证明整条轨迹只有这条路径、回路永久持续或一次局部操作必能救回。链C恢复的是5边组，不能拆称5条单边因果；链D原删边会延缓失败，恢复可能使表现更差。", "",
        "匹配边数、逐边权重与符号、接收类型及初始源活动；A/D输出距离不能完全匹配，C输入汇合位置不同。逐边电流L1预算与接收端聚合后L1分开记录，错时源活动也可能不同，不能都称等剂量。所有操作及无效/负向结果均保留。", "",
        "本轮是机制核验，不是E5通用补偿或新网络泛化。模型仍计算完整原网参照和事件，不声称加速。详细条件、路径差异中的差异及原因见分析单元与conditions.csv。", ""]
    reasons = []
    for e in effects:
        c = next(r for r in rows if r["chain"] == e["chain"] and r["role"] == "restore" and r["mode"] == "closed_loop")
        reasons.append({"chain": e["chain"], "local_supported": e["local_direct_path_supported"],
            "survival_change": c["survival_change_from_baseline"], "physical_failure_after_restore": c["true_failure"],
            "interpretation": "只恢复一内部步的输入；未修复其他删除连接或完整隐藏状态，长期效应由记录判定。",
            "long_term_failure_cause_proved": False})
    (root / "completion_zh.md").write_text("\n".join(report), encoding="utf-8")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    (root / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    unit = save_unit(root / "analysis", {"rows.json": rows, "effects.json": effects, "summary.json": summary,
        "deviations.json": reasons, "independent_checks.json": {"passed": True,
            "first_window_fixed_closed_exact": 24, "whole_action_indicators_recounted": 48,
            "source_hashes_and_stage_gates_verified": True}})
    save_unit(root / "delivery", {"delivery.json": {"passed": True, "analysis": receipt(unit, root),
        "reports": {n: sha(root / n) for n in ("completion_zh.md", "conditions.csv")}, "created_utc": now()}})
    progress(root, "completed")
