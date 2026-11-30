"""Immutable sham audits and engineering-only reports."""

from pathlib import Path

from snn_mechanism_study.experiments.e1_m1.common import (
    np, read_json, write_json, complete_unit, new_unit, seal, sha256, now, scaffold,
)
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv
from .storage import verify_run, load_record, PROJECT
from .validation import compare_sham


def audit(root, plan=None):
    checked = verify_run(root)
    if plan is not None and plan != checked:
        raise ValueError("Audit plan differs")
    plan = checked
    units, rows = {}, []
    for anchor in plan["anchors"]:
        folder = complete_unit(root / "snapshots" / anchor["id"])
        if folder is None:
            raise AssertionError("Missing snapshot")
        units[folder.relative_to(root).as_posix()] = sha256(folder / "completion.json")
    for case in plan["cases"]:
        folder = complete_unit(root / "branches" / case["id"])
        if folder is None:
            raise AssertionError("Missing branch")
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        reference = read_json(folder / "snapshot_reference.json")
        snapshot_marker = root / reference["unit"] / "completion.json"
        if sha256(snapshot_marker) != reference["completion_sha256"]:
            raise AssertionError("Branch snapshot reference changed")
        with np.load(folder / "trajectory.npz", allow_pickle=False) as stored:
            data = {key: stored[key] for key in stored.files}
        source, metadata = load_record(anchor["record_unit"])
        actual = compare_sham(data, read_json(folder / "ending.json"), source, metadata,
                              anchor, case["mode"], scaffold(case["network_seed"]))
        if actual != read_json(folder / "quality.json"):
            raise AssertionError("Persisted quality result differs")
        units[folder.relative_to(root).as_posix()] = sha256(folder / "completion.json")
        rows.append({"case": case["id"], "passed": True, "windows": actual["windows"],
                     "core_float_max_abs_error": actual["core_float_max_abs_error"],
                     "feature_roundoff_max_error": actual["feature_roundoff_max_error"]})
    content = {"schema": "E2-sham-audit-v1", "passed": True, "branches": len(rows),
               "snapshots": len(plan["anchors"]), "completion_sha256": units, "cases": rows,
               "treatment_branches_executed": 0, "source_inputs_unchanged": True}
    existing = complete_unit(root / "audit")
    if existing is not None:
        if read_json(existing / "audit.json") != content:
            raise AssertionError("Immutable audit differs from current records")
        return existing
    folder = new_unit(root / "audit")
    write_json(folder / "audit.json", content)
    write_json(folder / "receipt.json", {"audited_at_utc": now(), "audit_sha256": sha256(folder / "audit.json")})
    seal(folder)
    return folder


def byte_model(data):
    n = len(data["actions"])
    dense_n = len(data["dense_spikes"])
    return {"per_window": sum(v.nbytes for k, v in data.items() if not k.startswith("dense_")) // n,
            "per_dense_window": sum(v.nbytes for k, v in data.items() if k.startswith("dense_")) // dense_n}


def summarize(root, plan, folder, audited):
    rows, sizes = [], {}
    for case in plan["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        q, ending, runtime = (read_json(unit / name) for name in ("quality.json", "ending.json", "runtime.json"))
        with np.load(unit / "trajectory.npz", allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        sizes.setdefault(case["mode"], byte_model(data))
        rows.append({"case": case["id"], "network_seed": case["network_seed"], "episode_seed": case["episode_seed"],
                     "anchor": anchor["completed_environment_steps"], "mode": case["mode"],
                     "windows": q["windows"], "dense_windows": q["dense_windows"],
                     "core_max_abs_error": q["core_float_max_abs_error"],
                     "feature_roundoff_max_error": q["feature_roundoff_max_error"],
                     "y100": ending["y100"], "remaining_reward": ending["remaining_reward"],
                     "terminated": bool(data["terminated"][-1]) if case["mode"] == "closed_loop" else None,
                     "truncated": bool(data["truncated"][-1]) if case["mode"] == "closed_loop" else None,
                     "elapsed_seconds": runtime["elapsed_seconds"], "raw_array_bytes": runtime["raw_array_bytes"],
                     "compressed_trajectory_bytes": runtime["compressed_trajectory_bytes"]})
    # Compare the shared six-window neural interval across the two sham modes.
    for anchor in plan["anchors"]:
        selected = {}
        for mode in ("fixed_input", "closed_loop"):
            case = next(c for c in plan["cases"] if c["anchor_id"] == anchor["id"] and c["mode"] == mode)
            unit = complete_unit(root / "branches" / case["id"])
            with np.load(unit / "trajectory.npz", allow_pickle=False) as saved:
                selected[mode] = saved["trace_sha256"][:6]
        np.testing.assert_array_equal(selected["fixed_input"], selected["closed_loop"])
    write_csv(folder / "branch_checks.csv", rows)
    design = read_json(PROJECT / "snn_mechanism_study/protocols/E2_M1_pilot_v1_20261023.json")
    raw_estimate = 0
    for anchor in design["anchors"]:
        for mode in ("fixed_input", "closed_loop"):
            n = 6 if mode == "fixed_input" else 500 - anchor["completed_environment_steps"]
            d = n if mode == "fixed_input" else min(100, n)
            raw_estimate += 21 * (n * sizes[mode]["per_window"] + d * sizes[mode]["per_dense_window"])
    closed = [r for r in rows if r["mode"] == "closed_loop"]
    summary = {"passed": True, "engineering_acceptance_only": True, "development": plan["development"],
               "snapshots": len(plan["anchors"]), "sham_branches": len(rows),
               "fixed_input_branches": len(rows) - len(closed), "closed_loop_branches": len(closed),
               "simulated_neural_windows": sum(r["windows"] for r in rows),
               "closed_loop_environment_steps": sum(r["windows"] for r in closed),
               "past_action_reconstruction_environment_steps": sum(a["completed_environment_steps"] for a in plan["anchors"]),
               "core_max_abs_error": max(r["core_max_abs_error"] for r in rows),
               "feature_roundoff_max_error": max(r["feature_roundoff_max_error"] for r in rows),
               "natural_terminations": sum(r["terminated"] for r in closed),
               "time_limit_truncations": sum(r["truncated"] for r in closed),
               "sub100_baseline_branches": sum(r["y100"] < 1 for r in closed),
               "branch_elapsed_seconds_sum": sum(r["elapsed_seconds"] for r in rows),
               "raw_array_bytes": sum(r["raw_array_bytes"] for r in rows),
               "compressed_trajectory_bytes": sum(r["compressed_trajectory_bytes"] for r in rows),
               "same_first_six_window_neural_hashes_across_modes": True,
               "deletion_sets_generated": 0, "treatment_branches_executed": 0,
               "actual_power_loss_tested": False,
               "audit_unit": audited.relative_to(root).as_posix()}
    write_json(folder / "summary.json", summary)
    write_json(folder / "resource_estimate.json", {
        "measured_on_sham_branches": True, "byte_model": sizes,
        "formal_3360_branch_raw_array_bound_bytes": raw_estimate,
        "suggested_array_storage_with_1_5_safety_bytes": int(raw_estimate * 1.5),
        "metadata_archives_and_filesystem_overhead_additional": True,
        "compression_savings_not_assumed": True,
        "treatment_runtime_measured": False,
        "runtime_note": "Observed sham cost is not a guarantee for deletion outcomes or compression."})
    lines = ["# E2 零删除工程验收报告", "",
             f"完成 {summary['snapshots']} 个起点快照和 {len(rows)} 条零删除分支，含相同输入与自主闭环各 {len(closed)} 条。", "",
             "## 复制与轨迹重现", "",
             f"核心电位、发放、计数、动作及环境轨迹与原记录一致，核心浮点最大绝对误差 {summary['core_max_abs_error']:.3g}。",
             f"全部窗口的神经轨迹摘要一致；60 列状态描述的分组滤波重建最大舍入差为 {summary['feature_roundoff_max_error']:.3g}。",
             f"自主闭环共推进 {summary['closed_loop_environment_steps']:,} 环境步，另用 {summary['past_action_reconstruction_environment_steps']:,} 个已记录的过去动作恢复起点。两模式共享的前六窗口神经轨迹均一致。", "",
             f"保留 {summary['natural_terminations']} 条自然终止分支和 {summary['time_limit_truncations']} 条时间截断分支；其中 {summary['sub100_baseline_branches']} 条原网分支在 100 步内自然结束，没有按是否满分剔除。", "",
             "## 保存与来源", "",
             "每起点保存独立环境/神经快照；每分支保存轨迹、质量结果、实际来源、资源统计与完成标记。较晚窗口按协议保存状态快照和完整神经轨迹摘要，前 100 步保存逐步神经数据。",
             "代码、依赖源码、原协议和输入摘要均封存。最终审计回执在独立封存单元中，重复审计不覆盖原回执。暂停与继续的实际验收另见开发验收记录。", "",
             "## 资源与范围", "",
             f"轨迹数组实际压缩后共 {summary['compressed_trajectory_bytes'] / 1024**2:.2f} MiB；未压缩数组共 {summary['raw_array_bytes'] / 1024**2:.2f} MiB。实际用时及逐分支结果见 branch_checks.csv。",
             f"按最大观察长度和当前数组格式，正式 3,360 分支的数组未压缩上界约 {raw_estimate / 1024**3:.2f} GiB，1.5 倍数组余量约 {raw_estimate * 1.5 / 1024**3:.2f} GiB，另需元数据和源码空间。不以零删除的压缩率或耗时保证受扰实验成本。", "",
             "本轮只通过零删除的状态复制、原轨迹重现和分支保存核验。没有生成删边集、运行受扰结构、新训练或 E3。实际删边范围、最小删边参考和受扰分支分析仍待实现及验收；不将本报告解释为正式 E2 已全部完成。"]
    (folder / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
