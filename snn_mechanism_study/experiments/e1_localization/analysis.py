"""Descriptive, source-linked localization tables, separated by phase and input."""

from collections import defaultdict
import csv
import json
from snn_mechanism_study.experiments.e1_m1.common import np, read_json, write_json, complete_unit
from .kernel import GROUPS, effects, interactions, conditional_effects


def save_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=True) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def analyze(root, output, plan):
    effect_rows, interaction_rows, conditional_rows, missing = [], [], [], []
    for case in plan["cases"]:
        folder = complete_unit(root / "units" / case["id"])
        if folder is None:
            raise ValueError("Analysis requires every planned unit to have a completion marker")
        quality = read_json(folder / "quality.json")
        if not quality["available"]:
            missing.append({"case_id": case["id"], "reason": quality["reason"]})
            continue
        if not quality["passed"]:
            raise ValueError("Quality-failed case cannot enter analysis")
        with np.load(folder / "responses.npz", allow_pickle=False) as data:
            result = {key: data[key] for key in data.files}
        identity = {"case_id": case["id"], "network_seed": case["network_seed"], "episode_seed": case["episode_seed"],
                    "phase": case["phase"], "input_mode": case["input_mode"]}
        effect_rows.extend({**identity, **row} for row in effects(result))
        interaction_rows.extend({**identity, **row} for row in interactions(result))
        conditional_rows.extend({**identity, **row} for row in conditional_effects(result))
    save_csv(output / "paired_effects.csv", effect_rows)
    save_csv(output / "factorial_interactions.csv", interaction_rows)
    save_csv(output / "conditional_effects.csv", conditional_rows)
    write_json(output / "missing_cases.json", missing)
    grouped = defaultdict(list)
    for row in effect_rows:
        grouped[(row["phase"], row["input_mode"], row["network_seed"], row["group"], row["kind"])].append(row)
    by_network = []
    for (phase, mode, network, group, kind), rows in sorted(grouped.items()):
        by_network.append({"phase": phase, "input_mode": mode, "network_seed": network, "group": group, "kind": kind,
            "anchors": len(rows), "voltage_changed": sum(r["voltage_changed"] for r in rows),
            "first_count_changed": sum(r["first_count_changed"] for r in rows),
            "count_sequence_changed": sum(r["count_sequence_changed"] for r in rows),
            "total_count_changed": sum(r["total_count_changed"] for r in rows),
            "first_action_changed": sum(r["first_action_changed"] for r in rows),
            "any_action_changed": sum(r["action_disagreement_windows"] > 0 for r in rows)})
    save_csv(output / "per_network_summary.csv", by_network)
    strata = defaultdict(list)
    for row in effect_rows:
        strata[(row["phase"], row["input_mode"], row["group"], row["kind"])].append(row)
    summaries = []
    for (phase, mode, group, kind), rows in sorted(strata.items()):
        summaries.append({"phase": phase, "input_mode": mode, "group": group, "kind": kind, "anchors": len(rows),
            "zero_voltage_change": sum(not r["voltage_changed"] for r in rows),
            "first_count_changed": sum(r["first_count_changed"] for r in rows),
            "count_sequence_changed": sum(r["count_sequence_changed"] for r in rows),
            "total_count_changed": sum(r["total_count_changed"] for r in rows),
            "first_action_changed": sum(r["first_action_changed"] for r in rows),
            "any_action_changed": sum(r["action_disagreement_windows"] > 0 for r in rows)})
    save_csv(output / "stratified_summary.csv", summaries)
    interaction_summary = []
    for phase in (1, 5, 15):
        for mode in ("constant", "replay"):
            relevant = [r for r in interaction_rows if r["phase"] == phase and r["input_mode"] == mode]
            for factors, context in sorted({(r["factors"], r["fixed_reset"]) for r in relevant}):
                rows = [r for r in relevant if (r["factors"], r["fixed_reset"]) == (factors, context)]
                interaction_summary.append({"phase": phase, "input_mode": mode, "factors": factors, "fixed_reset": context,
                    "anchors": len(rows), "first_nonzero": sum(r["first_nonzero"] for r in rows),
                    "sequence_nonzero": sum(r["sequence_nonzero"] for r in rows), "total_nonzero": sum(r["total_nonzero"] for r in rows)})
    save_csv(output / "interaction_summary.csv", interaction_summary)
    summary = {"development": plan["development"], "formal_confirmation": False,
        "planned_cases": len(plan["cases"]), "measured_cases": len(plan["cases"])-len(missing), "missing_cases": len(missing),
        "measured_branches": (len(plan["cases"])-len(missing))*15, "paired_effect_rows": len(effect_rows),
        "interaction_rows": len(interaction_rows), "conditional_effect_rows": len(conditional_rows),
        "strata": summaries, "interactions": interaction_summary}
    write_json(output / "summary.json", summary)
    lookup = {(r["phase"], r["input_mode"], r["group"], r["kind"]): r for r in summaries}
    lines = ["# E1 M1 定位补充实验报告", "", "数据类型：" + ("入口开发验收" if plan["development"] else "现有四网络上的定位补充实验"),
             f"计划 {len(plan['cases'])} 个配对单元，实际测量 {summary['measured_cases']} 个，缺失 {len(missing)} 个；保存 {summary['measured_branches']} 个分支。",
             "操作前的发放标记与前缀计数保留；每个不操作分支均与来源记录或原先导探测核对。", "",
             "I/H/O 分别表示输入、隐藏、输出电位。反向对照与复位使用同位置、逐神经元等幅的电位改变，方向相反。",
             "表内为第一窗口计数或动作发生改变的起点数；零幅表示所选电位原本为零，因此没有施加实际电位改变。"]
    for phase in (1, 5, 15):
        for mode in ("constant", "replay"):
            lines += ["", f"## 第 {phase} 步／" + ("当前观测保持不变" if mode == "constant" else "原任务输入序列重放"), "",
                "| 位置 | 起点数 | 复位后计数改变 | 反向后计数改变 | 复位后动作改变 | 零幅起点 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for group in GROUPS:
                reset = lookup.get((phase, mode, group, "reset"))
                mirror = lookup.get((phase, mode, group, "mirror"))
                if reset:
                    lines.append(f"| {group} | {reset['anchors']} | {reset['first_count_changed']} | {mirror['first_count_changed']} | {reset['first_action_changed']} | {reset['zero_voltage_change']} |")
    lines += ["", "## 联合操作与时序", "",
        "完整的逐窗口计数、累计计数和动作差异见 paired_effects.csv；逐网络差异见 per_network_summary.csv。",
        "factorial_interactions.csv 保存二阶、三阶计数差分，conditional_effects.csv 保存其他位置不同复位条件下的单位置效应。差分不能解释为独立贡献百分比。",
        "不同操作时点具有不同的起始电位、前缀计数和剩余观察长度，故分层报告；不能只凭改变率判断某个时点更重要。",
        "", "## 证据范围", "",
        "这些分支接受给定输入，不推进环境。读出动作不同不等于闭环控制失败，动作相同或累计计数相同也不等于全部电位与发放时序相同。",
        "复位和反向操作可能改变多个后续驱动；本实验定位状态作用，不单独证明选择性删除历史、因果中介或干扰后行为预测。",
        "现有网络与原始起点已用于先导观察，本轮不构成独立确认。所有预定条件、零幅与缺失项均保留。"]
    (output / "report_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary
