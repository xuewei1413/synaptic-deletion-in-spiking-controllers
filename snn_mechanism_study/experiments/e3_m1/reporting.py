"""Recalculate saved quality/metrics and issue separate engineering reports."""

import csv
from snn_mechanism_study.experiments.e1_m1.common import (
    np, read_json, new_unit, complete_unit, sha256, seal, now,
)
from snn_mechanism_study.experiments.e2_m1 import storage as legacy
from snn_mechanism_study.experiments.e2_m1.validation import compare_sham
from .storage import verify_run, baseline_case, load_branch
from .metrics import validate, measure
from .io import write_json


def audit(root):
    p = verify_run(root)
    receipts, rows = {}, []
    for name in ("inventory",):
        unit = complete_unit(root / name)
        receipts[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
    for source in p["network_sources"]:
        unit = complete_unit(root / "networks" / str(source["network_seed"]))
        receipts[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
    for anchor in p["anchors"]:
        unit = complete_unit(root / "snapshots" / anchor["id"])
        if unit is None:
            raise ValueError("Missing snapshot")
        receipts[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
    first_by_mode = {}
    max_sham_error, max_injection_error = 0.0, 0.0
    for case in p["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is None:
            raise ValueError("Missing planned branch")
        expected = {"snapshot": complete_unit(root / "snapshots" / case["anchor_id"]),
                    "inventory": complete_unit(root / "inventory"),
                    "network": complete_unit(root / "networks" / str(case["network_seed"]))}
        if not case["is_sham"]:
            expected["baseline"] = complete_unit(root / "branches" / baseline_case(p, case)["id"])
        refs = {key: {"unit": target.relative_to(root).as_posix(), "completion_sha256": sha256(target / "completion.json")}
                for key, target in expected.items()}
        if read_json(unit / "references.json") != refs:
            raise ValueError("Saved branch references differ")
        data, ending = load_branch(unit)
        anchor = next(a for a in p["anchors"] if a["id"] == case["anchor_id"])
        op = next(o for o in p["operations"] if o["id"] == case["operation_id"])
        source = next(s for s in p["network_sources"] if s["network_seed"] == case["network_seed"])
        sc, _, _ = legacy.network(case["network_seed"], source["selected_unit"], p["normalization"])
        with np.load(expected["snapshot"] / "initial_state.npz", allow_pickle=False) as saved:
            initial = {key: saved[key] for key in saved.files}
        base, base_end = (data, ending) if case["is_sham"] else load_branch(expected["baseline"])
        q = validate(data, ending, base, initial, anchor, case["mode"], op)
        q["original_sham_check"] = None
        if case["is_sham"]:
            original, metadata = legacy.load_record(anchor["record_unit"])
            q["original_sham_check"] = compare_sham(data, ending, original, metadata, anchor, case["mode"], sc)
            max_sham_error = max(max_sham_error, q["original_sham_check"]["core_float_max_abs_error"])
        if q != read_json(unit / "quality.json"):
            raise ValueError("Persisted quality differs")
        metrics, curves = measure(data, ending, base, base_end, initial, anchor, case["mode"], op)
        if metrics != read_json(unit / "metrics.json"):
            raise ValueError("Persisted metrics differ")
        with np.load(unit / "paired_curves.npz", allow_pickle=False) as saved:
            if set(saved.files) != set(curves):
                raise ValueError("Saved curve schema differs")
            for key, value in curves.items():
                np.testing.assert_array_equal(saved[key], value)
        key = (case["anchor_id"], case["operation_id"])
        first_by_mode.setdefault(key, {})[case["mode"]] = metrics["first_action_difference_window_1based"]
        max_injection_error = max(max_injection_error, q["injection_max_abs_error"])
        receipts[unit.relative_to(root).as_posix()] = sha256(unit / "completion.json")
        rows.append({"case_id": case["id"], "passed": True, "windows": len(data["actions"])})
    for modes in first_by_mode.values():
        fixed, closed = modes["fixed_input"], modes["closed_loop"]
        if fixed != (closed if closed is not None and closed <= 6 else None):
            raise AssertionError("Fixed/closed first action prefix differs")
    content = {"schema": "E3-A-audit-v1", "passed": True, "complete": True,
               "engineering_acceptance_only": p["engineering_acceptance_only"], "snapshots": len(p["anchors"]),
               "branches": len(rows), "zero_operation_branches": sum(c["is_sham"] for c in p["cases"]),
               "nonzero_operation_branches": sum(not c["is_sham"] for c in p["cases"]),
               "max_sham_core_error": max_sham_error, "max_injection_error": max_injection_error,
               "mode_prefix_pairs_checked": len(first_by_mode), "completed_units_sha256": receipts, "cases": rows}
    old = complete_unit(root / "audit")
    if old is not None:
        if read_json(old / "audit.json") != content:
            raise ValueError("Immutable audit differs")
        return old
    unit = new_unit(root / "audit")
    write_json(unit / "audit.json", content)
    write_json(unit / "receipt.json", {"created_at_utc": now()})
    seal(unit)
    return unit


def summarize(root, plan, audited):
    existing = complete_unit(root / "analysis")
    if existing is not None:
        if read_json(existing / "summary.json")["audit_completion_sha256"] != sha256(audited / "completion.json"):
            raise ValueError("Analysis points to another audit")
        return existing
    unit = new_unit(root / "analysis")
    rows = []
    for case in plan["cases"]:
        saved = complete_unit(root / "branches" / case["id"])
        op = next(o for o in plan["operations"] if o["id"] == case["operation_id"])
        metrics = read_json(saved / "metrics.json")
        rows.append({**case, **{k: v for k, v in op.items() if k not in ("id", "delta_output", "injection_ticks_1based")},
                     **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))},
                     **read_json(saved / "runtime.json")})
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (unit / "all_branches.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    information = read_json(audited / "audit.json")
    closed = [r for r in rows if r["mode"] == "closed_loop"]
    fixed = [r for r in rows if r["mode"] == "fixed_input"]
    runtime = {mode: {"branches": len(group), "mean_branch_seconds": float(np.mean([r["elapsed_seconds"] for r in group])),
                       "max_branch_seconds": max(r["elapsed_seconds"] for r in group),
                       "mean_compressed_trajectory_bytes": float(np.mean([r["compressed_trajectory_bytes"] for r in group]))}
               for mode, group in (("fixed_input", fixed), ("closed_loop", closed))}
    total_estimate = 1088 * sum(x["mean_branch_seconds"] for x in runtime.values())
    summary = {"engineering_acceptance_only": plan["engineering_acceptance_only"],
               "branches": len(rows), "snapshots": len(plan["anchors"]), "audit_completion_sha256": sha256(audited / "completion.json"),
               "max_sham_core_error": information["max_sham_core_error"], "max_injection_error": information["max_injection_error"],
               "runtime_by_mode": runtime, "rough_development_branch_seconds": total_estimate,
               "estimate_excludes_startup_and_full_saved_file_audit": True,
               "actual_result_directory_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file())}
    write_json(unit / "summary.json", summary)
    title = "E3-A 工程验收" if plan["engineering_acceptance_only"] else "E3-A 开发测量"
    text = (f"# {title}\n\n16 起点、{len(rows)} 分支已执行并从保存文件重新审计。\n\n"
            f"零操作核心轨迹最大误差：{information['max_sham_core_error']:.3g}；"
            f"实际注入量最大误差：{information['max_injection_error']:.3g}。\n\n"
            "核验包括注入先于泄漏、非目标状态没有直接改写、前缀计数、原生阈值和复位、"
            "固定输入的输入/隐层一致，以及闭环分歧前的环境和上游一致。\n\n"
            f"基于工程单元用时估算，2,176 分支的纯执行约 {total_estimate/60:.1f} 分钟；"
            "不含启动检查、来源核对及保存后审计，强操作的结束时刻也可能不同。\n\n"
            "完整表见 all_branches.csv；原始轨迹、实际注入和配对曲线均保留。"
            "工程结果只用于检查实现，不作为容许边界或机制成立的结论。正式开发数据不导入工程轨迹。\n")
    (unit / "report_zh.md").write_text(text, encoding="utf-8")
    seal(unit)
    return unit
