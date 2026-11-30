"""Run Q0-Q6 once, preserving the plan, sources, traces, and any failures."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import unittest
from uuid import uuid4

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from . import test_e0_m1
from .checks import PROJECT, ROLES, OBSERVATIONS, build_cases, compare_results, evaluate_expectations, run_original
from .reference import run_reference
from .simulator import describe, run, weights


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def source_files():
    files = set(Path(__file__).parent.glob("*.py"))
    for name, module in list(sys.modules.items()):
        location = getattr(module, "__file__", None)
        if name.startswith("experiments_v2") and location and location.endswith(".py"):
            files.add(Path(location).resolve())
    files.add(PROJECT / "snn_mechanism_study/protocols/E0_M1_basic_checks_v1_20261021.md")
    files.add(PROJECT / "snn_mechanism_study/protocols/E0_M1_verification_zh.md")
    return sorted(files)


def archive_sources(directory):
    hashes = {}
    for source in source_files():
        relative = source.relative_to(PROJECT)
        target = directory / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative.as_posix()] = sha256(source)
    return hashes


def save_result(path, result):
    data = {"final_v": result.final_v, "final_spikes": result.final_spikes,
            "window_counts": result.window_counts, "window_actions": result.window_actions,
            "window_final_v": result.window_final_v}
    if result.trace is not None:
        data.update({"trace_" + key: value for key, value in result.trace.items()})
    np.savez_compressed(path, **data)


def original_comparison(probe, result, directory):
    recorded = run_original(probe)
    plain = run_original(probe, return_trace=False)
    np.savez_compressed(directory / "original_recorded.npz", **recorded)
    np.savez_compressed(directory / "original_unrecorded.npz", **plain)
    mismatches, max_error = [], 0.0
    comparisons = [(key, getattr(result, key), recorded[key])
                   for key in ("window_actions", "window_counts", "window_final_v")]
    comparisons.append(("spikes", result.trace["spikes"], recorded["spikes"]))
    comparisons.extend(("original_record_toggle/" + key, recorded[key], plain[key])
                       for key in ("window_actions", "window_final_v"))
    for key, a, b in comparisons:
        max_error = max(max_error, float(np.abs(a.astype(float) - b.astype(float)).max(initial=0.0)))
        if not np.array_equal(a, b):
            indices = np.argwhere(a != b)
            mismatches.append({"field": key, "first_index": indices[0].tolist()})
    return {"passed": not mismatches, "max_absolute_error": max_error, "mismatches": mismatches}


def run_case(case, directory):
    directory.mkdir()
    write_json(directory / "input_spec.json", describe(case.probe))
    np.savez_compressed(directory / "input_arrays.npz", adjacency=case.probe.adjacency,
                        neuron_types=case.probe.neuron_types, initial_v=case.probe.initial_v,
                        effective_weights=weights(case.probe))
    started = time.perf_counter()
    item = {"case": case.probe.name, "group": case.group, "description": case.description}
    try:
        measured = run(case.probe)
        reference = run_reference(case.probe)
        save_result(directory / "measured.npz", measured)
        save_result(directory / "scalar_reference.npz", reference)
        item["reference_comparison"] = compare_results(measured, reference)
        unrecorded = run(case.probe, record=False)
        save_result(directory / "unrecorded.npz", unrecorded)
        item["recording_toggle"] = compare_results(replace(measured, trace=None), unrecorded, atol=0.0)
        item["expectations"] = evaluate_expectations(measured, case.expectations)
        item["original_comparison"] = original_comparison(case.probe, measured, directory) if case.original_oracle else None
        item["passed"] = (item["reference_comparison"]["passed"] and item["recording_toggle"]["passed"]
                          and all(x["passed"] for x in item["expectations"])
                          and (item["original_comparison"] is None or item["original_comparison"]["passed"]))
    except Exception:
        item.update(passed=False, error=traceback.format_exc())
    item["elapsed_seconds"] = time.perf_counter() - started
    write_json(directory / "checks.json", item)
    if not item["passed"]:
        lines = ["# 基本检查偏差记录", "", f"实验：{case.probe.name}",
                 "状态：未通过，原因待核查。", "", "## 原先预期",
                 case.description, "", "事前判据见运行根目录 plan.json。", "",
                 "## 实际结果", "完整数值及首个分歧见 checks.json 和逐步数据。", "",
                 "## 原因状态", "尚未确认；先区分输入、实现、参考及事前推断。",
                 "不得将此记录当作已确认的机制反证。", "",
                 "## 后续诊断", "待填写最早分歧、证据及修订范围；原记录保留。"]
        (directory / "deviation_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return item


def report(directory, manifest, results, unit_result):
    groups = sorted(set(x["group"] for x in results))
    lines = ["# M1 E0 基本检查报告", "", f"研究日期：{manifest['study_date']}  ",
             f"运行编号：{directory.name}  ", f"运行状态：{manifest['status']}  ",
             "范围：Q0–Q6 基本检查，不包含完整的单事件及组合实验，也不包含进化或小车任务。", "",
             "## 执行依据", "M1-L 为原规则；M1-C 仅为明确标记的窗口边界对照。",
             "完整事前配置与期望保存在 plan.json，执行源码保存在 execution_sources。",
             f"单元测试：{unit_result.testsRun} 项，失败 {len(unit_result.failures)} 项，错误 {len(unit_result.errors)} 项。", "",
             "## 检查结果", "| 组别 | 通过/已执行条件 |", "| --- | --- |"]
    for group in groups:
        group_results = [x for x in results if x["group"] == group]
        lines.append(f"| {group} | {sum(x['passed'] for x in group_results)}/{len(group_results)} |")
    maximum = max((r.get("reference_comparison", {}).get("max_absolute_error", 0.0) for r in results), default=0)
    lines.extend(["", f"向量实现与标量参考的最大绝对误差：{maximum:.17g}。",
                  "每个条件均保存输入、实测逐步轨迹、标量参考、记录关闭结果及判读。",
                  "Q5 另保存原控制器打开和关闭记录的结果。", "", "## 可得出的判断"])
    if manifest["status"] == "completed_passed":
        lines.extend(["预定基本条件通过：实现、记录开关和原生入口在所测条件中一致。",
                      "这不等于已完成 E0.1–E0.4，更不等于任务中的积分机制已被验证。"])
    else:
        lines.append("本次存在未通过或未执行项目。先完成原因核查，不进入组合实验。")
    lines.extend(["", "## 边界解释", "Q6 单独检验窗口末发放是否被清除，以及膜电位是否保留。",
                  "若传播因边界停止，应归于声明的窗口规则，而不是自然衰减的证据。", "",
                  "## 下一步", "基本检查通过后，另行开展 T1–T5 的单事件与组合响应并形成机制分析。",
                  "本次没有运行 M2，也没有验证检查点恢复或长时间任务。", ""])
    (directory / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-date", default="2026-10-21")
    args = parser.parse_args()
    datetime.strptime(args.study_date, "%Y-%m-%d")
    clock = datetime.now(timezone(timedelta(hours=8))).strftime("%H%M%S")
    directory = PROJECT / "snn_mechanism_study/results" / (
        f"E0_M1_basic_{args.study_date.replace('-', '')}_{clock}_{uuid4().hex[:6]}")
    directory.mkdir(exist_ok=False)
    cases = build_cases()
    plan = {"study_date": args.study_date, "scope": "Q0-Q6 basic verification only",
            "roles": ROLES, "native_observations": OBSERVATIONS.tolist(), "voltage_atol": 1e-12,
            "cases": [{"group": c.group, "description": c.description, "probe": describe(c.probe),
                       "expectations": [asdict(e) for e in c.expectations],
                       "original_oracle": c.original_oracle} for c in cases]}
    write_json(directory / "plan.json", plan)
    source_hashes = archive_sources(directory)
    manifest = {"study_date": args.study_date, "started_at_utc": timestamp(), "status": "running",
                "python": sys.version, "numpy": np.__version__, "executable": sys.executable,
                "platform": platform.platform(), "command": sys.argv, "cwd": str(Path.cwd()),
                "thread_environment": {k: os.environ[k] for k in (
                    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                "source_sha256": source_hashes, "plan_sha256": sha256(directory / "plan.json"),
                "provenance_note": "study_date is client study date; UTC timestamps are actual host clock"}
    write_json(directory / "manifest.json", manifest)
    log = io.StringIO()
    unit_result = unittest.TextTestRunner(stream=log, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(test_e0_m1))
    (directory / "unit_tests.txt").write_text(log.getvalue(), encoding="utf-8")
    results = []
    if unit_result.wasSuccessful():
        for case in cases:
            result = run_case(case, directory / case.probe.name)
            results.append(result)
            print(f"{case.probe.name}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    unchanged = all(sha256(PROJECT / relative) == digest for relative, digest in source_hashes.items())
    passed = unit_result.wasSuccessful() and unchanged and len(results) == len(cases) and all(r["passed"] for r in results)
    manifest.update(status="completed_passed" if passed else "completed_failed",
                    finished_at_utc=timestamp(), source_unchanged=unchanged,
                    planned_conditions=len(cases), completed_conditions=len(results),
                    passed_conditions=sum(r["passed"] for r in results),
                    unit_tests={"count": unit_result.testsRun, "passed": unit_result.wasSuccessful()})
    write_json(directory / "summary.json", results)
    write_json(directory / "manifest.json", manifest)
    report(directory, manifest, results, unit_result)
    hashes = {p.relative_to(directory).as_posix(): sha256(p)
              for p in sorted(directory.rglob("*")) if p.is_file()}
    write_json(directory / "artifact_sha256.json", hashes)
    print(log.getvalue(), flush=True)
    print(json.dumps({"run_directory": str(directory), "status": manifest["status"],
                      "conditions": len(results), "unit_tests": unit_result.testsRun}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
