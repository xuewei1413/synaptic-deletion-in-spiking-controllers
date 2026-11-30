"""Recompute persisted paired metrics and keep mother-network summaries separate."""

import csv

from snn_mechanism_study.experiments.e1_m1.common import (
    np, read_json, write_json, complete_unit, new_unit, seal, sha256, now, scaffold,
)
from snn_mechanism_study.experiments.e2_m1.storage import load_record
from snn_mechanism_study.experiments.e2_m1.validation import compare_sham
from .storage import verify_run, baseline_case, load_branch
from .metrics import validate, measure


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(root):
    plan = verify_run(root)
    units, rows = {}, []
    for name in ("reference", "inventory"):
        unit = complete_unit(root / name)
        units[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
    for variant in plan["variants"]:
        unit = complete_unit(root / "variants" / variant["id"])
        units[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
    for anchor in plan["anchors"]:
        unit = complete_unit(root / "snapshots" / anchor["id"])
        if unit is None:
            raise ValueError("Missing snapshot")
        units[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
    for case in plan["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is None:
            raise ValueError("Missing planned branch")
        refs = read_json(unit / "references.json")
        expected = {"snapshot": complete_unit(root / "snapshots" / case["anchor_id"]),
                    "structure": complete_unit(root / "variants" / case["variant_id"]),
                    "inventory": complete_unit(root / "inventory")}
        if case["deletion_count"]:
            expected["baseline"] = complete_unit(root / "branches" / baseline_case(plan, case)["id"])
        if set(refs) != set(expected):
            raise ValueError("Missing or unexpected branch reference")
        for key, target in expected.items():
            if target is None or refs[key] != {"unit": target.relative_to(root).as_posix(), "completion_sha256": sha256(target / "completion.json")}:
                raise ValueError("Branch reference changed")
        data, ending = load_branch(unit)
        with np.load(expected["snapshot"] / "initial_state.npz", allow_pickle=False) as saved:
            initial = {key: saved[key] for key in saved.files}
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        base, base_ending = load_branch(expected["baseline"]) if "baseline" in expected else (data, ending)
        quality = validate(data, ending, base, initial, anchor, case["mode"])
        quality["original_sham_check"] = None
        if not case["deletion_count"]:
            source, metadata = load_record(anchor["record_unit"])
            quality["original_sham_check"] = compare_sham(data, ending, source, metadata, anchor, case["mode"], scaffold(case["network_seed"]))
        if quality != read_json(unit / "quality.json"):
            raise ValueError("Saved quality result differs")
        metrics, curves = measure(data, ending, base, base_ending, initial, anchor, case["mode"])
        if metrics != read_json(unit / "metrics.json"):
            raise ValueError("Saved paired metrics differ")
        with np.load(unit / "paired_curves.npz", allow_pickle=False) as saved:
            if set(saved.files) != set(curves):
                raise ValueError("Saved curve schema differs")
            for key, value in curves.items():
                np.testing.assert_array_equal(saved[key], value)
        units[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
        rows.append({"case_id": case["id"], "passed": True, "windows": len(data["actions"])})
    content = {"schema": "E2-lesion-audit-v1", "complete": True, "passed": True,
               "engineering_acceptance_only": plan["engineering_acceptance_only"],
               "snapshots": len(plan["anchors"]), "branches": len(rows), "actual_deletion_sets": 80,
               "completed_units_sha256": units, "cases": rows}
    existing = complete_unit(root / "audit")
    if existing is not None:
        if read_json(existing / "audit.json") != content:
            raise ValueError("Immutable audit differs")
        return existing
    unit = new_unit(root / "audit")
    write_json(unit / "audit.json", content)
    write_json(unit / "receipt.json", {"at_utc": now(), "audit_sha256": sha256(unit / "audit.json")})
    seal(unit)
    return unit


def aggregate(pairs):
    rows = []
    keys = sorted({(r["network_seed"], r["nominal_fraction"]) for r in pairs})
    for network, dose in keys:
        group = [r for r in pairs if r["network_seed"] == network and r["nominal_fraction"] == dose]
        for anchor in (None, 20, 200):
            selected = group if anchor is None else [r for r in group if r["anchor"] == anchor]
            if not selected:
                continue
            rows.append({"network_seed": network, "nominal_fraction": dose,
                         "anchor": "both_equal_weight" if anchor is None else anchor,
                         "paired_conditions": len(selected), "edge_sets": len({r["variant_id"] for r in selected}),
                         "episodes": len({r["episode_seed"] for r in selected}),
                         "mean_d100": float(np.mean([r["d100"] for r in selected])),
                         "minimum_d100": min(r["d100"] for r in selected),
                         "maximum_d100": max(r["d100"] for r in selected),
                         "mean_fixed_hidden_voltage_post": float(np.mean([r["fixed_hidden_voltage_post_mean"] for r in selected])),
                         "mean_fixed_output_count_abs_delta": float(np.mean([r["fixed_output_count_abs_delta"] for r in selected])),
                         "improvement_conditions": sum(r["d100"] < 0 for r in selected),
                         "zero_damage_conditions": sum(r["d100"] == 0 for r in selected),
                         "damage_conditions": sum(r["d100"] > 0 for r in selected)})
    between = []
    for dose in sorted({r["nominal_fraction"] for r in rows}):
        selected = [r for r in rows if r["nominal_fraction"] == dose and r["anchor"] == "both_equal_weight"]
        values = [r["mean_d100"] for r in selected]
        between.append({"nominal_fraction": dose, "mother_networks": len(values),
                        "mean_of_network_mean_d100": float(np.mean(values)),
                        "minimum_network_mean_d100": min(values), "maximum_network_mean_d100": max(values)})
    return rows, between


def summarize(root, plan, audited):
    existing = complete_unit(root / "analysis")
    if existing is not None:
        if read_json(existing / "summary.json")["audit_completion_sha256"] != sha256(audited / "completion.json"):
            raise ValueError("Analysis refers to another audit")
        return existing
    unit = new_unit(root / "analysis")
    rows, pairs = [], []
    for case in plan["cases"]:
        saved = complete_unit(root / "branches" / case["id"])
        metrics = read_json(saved / "metrics.json")
        runtime = read_json(saved / "runtime.json")
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        variant = next(v for v in plan["variants"] if v["id"] == case["variant_id"])
        rows.append({**case, "anchor": anchor["completed_environment_steps"],
                     "nominal_fraction": variant["nominal_fraction"], "actual_fraction": variant["actual_fraction"],
                     **{k: v for k, v in metrics.items() if not isinstance(v, list)}, **runtime})
    for row in rows:
        if row["mode"] != "closed_loop" or row["deletion_count"] == 0:
            continue
        fixed = next(r for r in rows if r["anchor_id"] == row["anchor_id"] and r["variant_id"] == row["variant_id"] and r["mode"] == "fixed_input")
        pairs.append({"network_seed": row["network_seed"], "episode_seed": row["episode_seed"],
                      "anchor": row["anchor"], "variant_id": row["variant_id"],
                      "nominal_fraction": row["nominal_fraction"], "actual_fraction": row["actual_fraction"],
                      "d100": row["d100"], "y100": row["y100"], "baseline_y100": row["baseline_y100"],
                      "survival_steps_difference": row["survival_steps_difference"],
                      "fixed_hidden_voltage_post_mean": fixed["hidden_voltage_post_mean"],
                      "fixed_output_voltage_post_mean": fixed["output_voltage_post_mean"],
                      "fixed_hidden_spike_disagreement_mean": fixed["hidden_spike_disagreement_mean"],
                      "fixed_output_count_abs_delta": fixed["output_count_abs_delta_common_mean"],
                      "fixed_first_action_difference_window": fixed["first_action_difference_window_1based"],
                      "closed_first_action_difference_window": row["first_action_difference_window_1based"]})
    within, between = aggregate(pairs)
    write_table(unit / "all_branches.csv", rows)
    write_table(unit / "all_paired_conditions.csv", pairs)
    write_table(unit / "within_network_dose.csv", within)
    write_table(unit / "between_network_dose.csv", between)
    summary = {"passed": True, "engineering_acceptance_only": plan["engineering_acceptance_only"],
               "formal_confirmation": False, "branches": len(rows), "snapshots": len(plan["anchors"]),
               "sham_branches": sum(r["deletion_count"] == 0 for r in rows),
               "treated_branches": sum(r["deletion_count"] > 0 for r in rows),
               "actual_deletion_sets_sealed": 80,
               "treated_structures_executed": len({r["variant_id"] for r in rows if r["deletion_count"]}),
               "paired_conditions": len(pairs), "mother_networks_executed": len({r["network_seed"] for r in rows}),
               "simulated_windows": sum(read_json(complete_unit(root / "branches" / c["id"]) / "ending.json")["windows"] for c in plan["cases"]),
               "raw_trajectory_array_bytes": sum(r["raw_array_bytes"] for r in rows),
               "compressed_trajectory_bytes": sum(r["compressed_trajectory_bytes"] for r in rows),
               "branch_elapsed_seconds_sum": sum(r["elapsed_seconds"] for r in rows),
               "audit_completion_sha256": sha256(audited / "completion.json"),
               "actual_power_loss_tested": False, "new_predictor_fitted": False}
    write_json(unit / "summary.json", summary)
    title = "E2 删边入口工程验收" if plan["engineering_acceptance_only"] else "E2 四网络删边先导"
    lines = ["# " + title, "", f"完成 {len(rows)} 条分支、{len(plan['anchors'])} 个起点；全部保存数据通过重新核验。",
             "", "## 质量检查", "",
             "最小兴奋链、抑制汇合与循环结构均与独立标量参考逐步一致。全部 80 个实际删边集在分支运行前封存；输入/输出接口与未选连接保持不变。",
             "固定输入中的输入端电位和发放一致；闭环在动作分歧前的环境轨迹一致。零删除分支另与原始神经和环境记录核对。",
             "", "## 数据入口", "",
             "all_branches.csv：所有分支与读出/状态/行为指标。",
             "all_paired_conditions.csv：固定输入神经变化与同条件闭环损伤的全部配对。",
             "within_network_dose.csv：母网络内按剂量和起点汇总。between_network_dose.csv：母网络均值及范围。",
             "各分支 paired_curves.npz 保留完整规定时段的配对曲线；质量文件、原始轨迹和来源引用同时保存。",
             "", "## 结果范围", ""]
    if plan["engineering_acceptance_only"]:
        lines += ["本次仅首网首回合、两个起点、零删除及首个 1% 边集，共八条工程分支。它验证编辑、配对、记录和恢复入口，不用于估计总体剂量效应或证明机制。正式 3,360 分支未启动；工程轨迹不导入正式先导。"]
    else:
        lines += ["本次为四个已见母网络的先导，不是独立确认。工程已见条件在 plan.json 登记。负损伤、零效应、天花板和原网失败全部保留，没有拟合预测器或作确认性显著性检验。"]
    lines += ["", "未发生首次差异以空值与可比较时长表示；活动变化、读出变化与任务损失分别记录。闭环动作分歧后的神经变化包含环境反馈。", ""]
    (unit / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    seal(unit)
    return unit
