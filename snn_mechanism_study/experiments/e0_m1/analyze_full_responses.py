"""Analyze an existing E0 run without executing or replacing any raw trajectory."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np

from .full_analysis import analyze_group, paired_differences
from .full_figures import make_figures
from .full_io import PROJECT, load_result, read_json, sha256, verify_completion, write_csv, write_json
from .full_plan import Group


def observed_findings(output, completed, pairs):
    indexed = {Group(**c["group"]): c for c in completed}
    findings = []

    def measured(group):
        return read_json(output / "groups" / (group.key + ".json")) if group in indexed else None

    temporal = measured(Group("E0.2","T2","P",gap=1,order="repeat"))
    if temporal:
        counts = {b: temporal["branches"][b]["output_counts_100"][1] for b in ("F","S","FS")}
        residual = temporal["combination_metrics"]["output_count_residual"][1]
        findings.append(f"T2 抑制历史、相位1、间隔1、M1-L：第一次单独输入、第二次单独输入、联合输入的 O1 发放数分别为 "
                        f"{counts['F']}、{counts['S']}、{counts['FS']}；联合相对加法预测的计数差为 {residual:+d}。")
    spatial = measured(Group("E0.3","T3",order="simultaneous"))
    if spatial:
        actual = spatial["branches"]["AB"]["output_counts_100"][1]
        additive = spatial["combination_metrics"]["output_count_additive"][1]
        zero = spatial["combination_metrics"]["v_after_reset"]["hidden"]["peak_absolute"] <= 1e-12
        findings.append(f"T3 同时汇合、相位1、M1-L：O1 实际发放 {actual} 次，加法预测 {additive} 次。"
                        + ("隐藏节点复位后电位残差为零，仍存在发放数交互。" if zero and actual != additive else "电位与发放差异分别见逐组记录。"))
    split = measured(Group("E0.3","T3-S",order="simultaneous"))
    if split:
        findings.append(f"T3-S 不汇合对照、相位1、M1-L：联合输入的 [O0,O1] 发放数为 "
                        f"{split['branches']['AB']['output_counts_100']}，相对加法预测的差为 "
                        f"{split['combination_metrics']['output_count_residual']}。")
    ba = measured(Group("E0.4","T4",gap=1,order="BA"))
    ab = measured(Group("E0.4","T4",gap=1,order="AB"))
    if ba:
        findings.append(f"T4 相位1、间隔1、M1-L：抑制先到时 O1 发放 "
                        f"{ba['branches']['AB']['output_counts_100'][1]} 次。"
                        + (f"兴奋先到时为 {ab['branches']['AB']['output_counts_100'][1]} 次。" if ab
                           else "本次开发清单未包含对应的反向顺序，完整顺序比较留待全量清单。"))
    for pair in pairs:
        if pair["comparison"] == "cut_output_minus_intact" and pair["hidden_spike_difference_bins"] == 0 and pair["hidden_voltage"]["peak_absolute"] <= 1e-12:
            findings.append("T5 断输出支路对照：所测隐藏电位与发放保持一致，输出计数差 [O0,O1] 为 "
                            + str(pair["output_count_difference"]) + "；隐藏再激活与输出发放分开记录。")
            break
    return findings


def analyze(directory, group_ids=None, stage_label=None):
    directory = Path(directory).resolve()
    manifest, state = read_json(directory / "manifest.json"), read_json(directory / "state.json")
    if sha256(directory / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Run plan changed")
    plan = read_json(directory / "plan.json")
    selected = plan["groups"]
    if group_ids is not None:
        requested = set(group_ids)
        if len(requested) != len(group_ids) or not requested <= {g["id"] for g in selected}:
            raise ValueError("Analysis group selection is invalid")
        selected = [g for g in selected if g["id"] in requested]
    selected_tids = {tid for group in selected for tid in group["branches"].values()}
    selected_branch_count = sum(len(g["branches"]) for g in selected)
    state_hash = sha256(directory / "state.json")
    folders, checks = {}, {}
    for tid, entry in state["trajectories"].items():
        if tid not in plan["trajectories"]:
            raise ValueError("Unknown trajectory in progress record")
        folder, completion = verify_completion(directory, entry)
        if completion["trajectory_id"] != tid or completion["content_sha256"] != plan["trajectories"][tid]["content_sha256"]:
            raise ValueError("Trajectory identity changed")
        checks[tid] = read_json(folder / "checks.json")
        if checks[tid]["quality_passed"]:
            folders[tid] = folder

    @lru_cache(maxsize=16)
    def load(tid):
        return load_result(folders[tid] / "measured.npz")

    output = directory / ("analysis_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    output.mkdir()
    (output / "groups").mkdir()
    source_hashes = {}
    for source in sorted(Path(__file__).parent.glob("*.py")):
        relative = source.relative_to(PROJECT)
        target = output / "analysis_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source,target)
        source_hashes[relative.as_posix()] = sha256(source)
    write_json(output / "analysis_provenance.json", {
        "python": sys.version, "numpy": np.__version__, "executable": sys.executable,
        "plan_sha256": manifest["plan_sha256"], "input_state_sha256": state_hash,
        "completion_records": {tid: e["completion_sha256"] for tid,e in state["trajectories"].items()},
        "analysis_source_sha256": source_hashes})
    write_json(output / "analysis_selection.json", {"stage_label": stage_label,
               "group_ids": [g["id"] for g in selected], "full_plan_groups": plan["group_count"]})
    rows, node_rows, window_rows, completed = [], [], [], []
    for comparison in selected:
        group = Group(**comparison["group"])
        ready = all(tid in folders for tid in comparison["branches"].values())
        if ready:
            results = {b: load(tid) for b, tid in comparison["branches"].items()}
            summary, arrays = analyze_group(group, results)
            write_json(output / "groups" / (group.key + ".json"), summary)
            if arrays:
                np.savez_compressed(output / "groups" / (group.key + ".npz"), **arrays)
            completed.append(comparison)
        for branch, tid in comparison["branches"].items():
            row = {"group_id": group.key, **comparison["group"], "branch": branch, "trajectory_id": tid,
                   "analysis_start": group.start, "analysis_stop": group.stop,
                   "status": "measured" if ready else "unavailable_or_quality_failed",
                   "quality_passed": checks.get(tid, {}).get("quality_passed"),
                   "prediction_supported": checks.get(tid, {}).get("prediction", {}).get("passed")}
            if ready:
                measured = summary["branches"][branch]
                row["output_counts_100"] = measured["output_counts_100"]
                row["combination_metrics"] = summary["combination_metrics"]
                row["cleared_events"] = measured["cleared_events"]
                row["hidden_spike_pending_at_analysis_end"] = measured["hidden_spike_pending_at_analysis_end"]
                for role, node in measured["nodes"].items():
                    node_rows.append({"group_id": group.key, "branch": branch, "role": role, **node})
                for window in measured["native_windows"]:
                    window_rows.append({"group_id": group.key, "branch": branch, **window})
            rows.append(row)
    pair_rows = paired_differences(completed, load)
    write_csv(output / "conditions.csv", rows)
    write_csv(output / "node_responses.csv", node_rows)
    write_csv(output / "native_windows.csv", window_rows)
    write_csv(output / "paired_differences.csv", pair_rows)
    write_json(output / "paired_differences.json", pair_rows)
    label = (stage_label if stage_label else "开发核验，非完整实验" if manifest["mode"] == "smoke"
             else "完整响应实验" if len(completed) == 136 and group_ids is None
             else f"阶段结果：{len(completed)}/{plan['group_count']}组已测")
    figures = make_figures(output / "figures", completed, load, label)
    deviations = [tid for tid, item in checks.items() if tid in selected_tids
                  if not item["quality_passed"] or not item["prediction"]["passed"]]
    sham_failures = [p for p in pair_rows if p["sham_full_state_exact"] is False]
    findings = observed_findings(output,completed,pair_rows)
    full_complete = (group_ids is None and manifest["mode"] == "full" and len(completed) == 136 and not sham_failures
                     and plan["branch_record_count"] == 456)
    summary = {"mode": manifest["mode"], "full_experiment_completed": full_complete,
               "planned_groups_this_run": len(selected), "analyzed_groups": len(completed),
               "planned_branch_records": selected_branch_count,
               "planned_unique_trajectories": len(selected_tids),
               "quality_passed_unique_trajectories": len(set(folders) & selected_tids),
               "prediction_deviation_unique_trajectories": len(deviations),
               "max_reference_error": max((c["reference_comparison"]["max_absolute_error"]
                                            for c in checks.values() if "reference_comparison" in c), default=0.0),
               "paired_comparisons": len(pair_rows), "figures": figures,
               "sham_quality_failures": len(sham_failures), "appendix_figures": len(completed),
               "observed_findings_zh": findings,
               "approved_full_scope": {"groups": 136, "branch_records": 456},
               "independent_validation": False}
    write_json(output / "summary.json", summary)
    lines = ["# M1 E0 响应分析报告", "", f"数据类型：{label}。", "",
             f"本次分析选择 {len(selected)} 个比较组、{selected_branch_count} 个分支记录项，"
             f"引用 {len(selected_tids)} 条执行轨迹。",
             f"已分析 {len(completed)} 个比较组；{len(set(folders) & selected_tids)} 条相关轨迹通过质量核验。",
             f"独立标量参考最大绝对误差：{summary['max_reference_error']:.17g}。",
             f"需要核查的质量或预测偏差：{len(deviations)} 条。", "",
             "## 本次已测条件的结果", "", *["- " + finding for finding in findings], "",
             "## 结果入口", "", "- conditions.csv：全部预定分支、状态及组合误差。",
             "- node_responses.csv：首次/最后已观测发放、次数与分析末电位。",
             "- native_windows.csv：原生完整窗口计数、动作、平局和分析区间重叠。",
             "- paired_differences.csv：历史、顺序、窗口及循环操作的配对差异。",
             "- groups/：逐组 JSON 与未截断的加法预测、残差数组。",
             "- figures/：四组主图（五页）、对应源数据和图件清单。",
             "- figures/appendix/：每个已分析比较组的轨迹附图与源数据。", "",
             "## 完成状态", "",
             "全量响应实验的清单及分析已完成。" if full_complete else "尚未完成全量响应实验；本报告仅覆盖上述实际记录。",
             "预期是否成立与运行质量分别记录。这里没有任务回报、统计显著性或独立网络验证。", "",
             "## 偏差记录", ""]
    if deviations:
        for tid in deviations:
            lines.append(f"- {tid}：原始尝试目录中的 deviation_report_zh.md、checks.json 和事前预测。")
    else:
        lines.append("本次已分析记录中无质量或解析预测偏差。未运行条件未作判断。")
    lines += ["", "## 图件", ""]
    for fig in figures:
        lines += [f"![{fig['svg']}]({(output / 'figures' / fig['svg']).as_posix()})", ""]
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    if sha256(directory / "state.json") != state_hash:
        raise RuntimeError("Input progress changed during analysis; repeat analysis on a stable run")
    if any(sha256(PROJECT / p) != digest for p,digest in source_hashes.items()):
        raise RuntimeError("Analysis source changed during execution")
    write_json(output / "artifact_sha256.json", {p.relative_to(output).as_posix(): sha256(p)
               for p in sorted(output.rglob("*")) if p.is_file()})
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    output, summary = analyze(args.run_directory)
    print(output)
    print("Analyzed groups:", summary["analyzed_groups"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
