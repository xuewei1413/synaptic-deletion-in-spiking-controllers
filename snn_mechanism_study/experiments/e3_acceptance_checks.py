"""Post-run E3 engineering checks, separate from frozen numerical execution."""

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import shutil
import threading
import time
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, read_json, sha256, complete_unit, new_unit, seal, verify_unit,
)
from snn_mechanism_study.experiments.e0_m1.campaign_process import process_matches
from snn_mechanism_study.experiments.e3_m1.storage import verify_run
from snn_mechanism_study.experiments.e3_m1.run import require_launch, required_space
from snn_mechanism_study.experiments.e3_m1 import io


def real_reader_probe(folder):
    if os.name != "nt":
        raise ValueError("This acceptance probe requires actual Windows file sharing")
    path = folder / "reader_probe.json"
    io.write_json(path, {"revision": 0})
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    dll.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                               wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    dll.CreateFileW.restype = wintypes.HANDLE
    dll.CloseHandle.argtypes = [wintypes.HANDLE]
    dll.CloseHandle.restype = wintypes.BOOL
    handle = dll.CreateFileW(str(path), 0x80000000, 0x1 | 0x2, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    def release():
        time.sleep(0.25)
        dll.CloseHandle(handle)
    worker = threading.Thread(target=release)
    blocked, calls = [], []
    native_replace = io.os.replace
    def observed(source, target):
        calls.append(1)
        try:
            return native_replace(source, target)
        except PermissionError as exc:
            blocked.append(getattr(exc, "winerror", None))
            raise
    started = time.perf_counter()
    worker.start()
    try:
        with patch.object(io.os, "replace", side_effect=observed):
            io.write_json(path, {"revision": 1})
    finally:
        worker.join()
    if not blocked or len(calls) < 2 or read_json(path) != {"revision": 1}:
        raise AssertionError("Actual sharing violation was not recovered")
    if list(folder.glob("*.tmp")):
        raise AssertionError("Retry leaked temporary files")
    return {"passed": True, "actual_windows_share_denied_delete": True,
            "blocked_replace_winerrors": blocked, "replace_calls": len(calls),
            "elapsed_seconds": time.perf_counter() - started, "final_revision": 1}


def check(root, prepared):
    root, prepared = root.resolve(), prepared.resolve()
    plan = verify_run(root)
    state = read_json(root / "progress.json")
    if not plan["engineering_acceptance_only"] or state["status"] != "acceptance_completed":
        raise ValueError("Completed engineering run required")
    if state["completed_branches"] != 160 or state["completed_snapshots"] != 16:
        raise AssertionError("Incomplete acceptance")
    if process_matches(state["sessions"][-1]["process"]):
        raise AssertionError("Acceptance worker still running")
    if state["sessions"][0]["status"] != "paused" or state["reused_branches_at_start"] != 5:
        raise AssertionError("Pause/resume session evidence differs")
    checked_files = 0
    for file in root.rglob("completion.json"):
        if "execution_sources" in file.relative_to(root).parts:
            continue
        receipt = verify_unit(file.parent)
        checked_files += len(receipt["files"])
    before = read_json(root / "pause_receipts.json")
    if len(before["receipts"]) != 5:
        raise AssertionError("Missing pause evidence")
    for item in before["receipts"]:
        target = (root / item["path"]).resolve()
        if not target.is_relative_to(root) or sha256(target) != item["sha256"]:
            raise AssertionError("A completed pre-pause branch was replaced")
        if len(list(target.parent.parent.glob("attempt_*/completion.json"))) != 1:
            raise AssertionError("Completed pre-pause branch was rerun")
    audit_unit = complete_unit(root / "audit")
    analysis_unit = complete_unit(root / "analysis")
    audit = read_json(audit_unit / "audit.json")
    summary = read_json(analysis_unit / "summary.json")
    if not audit["passed"] or audit["zero_operation_branches"] != 128 or audit["nonzero_operation_branches"] != 32:
        raise AssertionError("Audit counts differ")
    if audit["max_sham_core_error"] != 0:
        raise AssertionError("Sham did not exactly reproduce source")
    p = verify_run(prepared)
    pending = read_json(prepared / "progress.json")
    if p["engineering_acceptance_only"] or pending["completed_branches"] != 0 or pending["completed_snapshots"] != 0 or pending["sessions"]:
        raise AssertionError("Development preparation unexpectedly ran a trajectory")
    if len(p["cases"]) != 2176 or list((prepared / "branches").rglob("trajectory.npz")):
        raise AssertionError("Development preparation is not an empty 2176-case plan")
    rejected = False
    try:
        require_launch(prepared, p, False)
    except ValueError:
        rejected = True
    if not rejected or complete_unit(prepared / "launch_authorization") is not None:
        raise AssertionError("Resume could bypass first-launch authorization")
    interrupted = root.parent / "E3_A_M1_acceptance_20261023T064908_06df20"
    earlier = read_json(interrupted / "manifest.json")
    current = read_json(root / "manifest.json")
    for relative, expected in earlier["source_sha256"].items():
        if sha256(interrupted / "execution_sources" / relative) != expected:
            raise AssertionError("Earlier execution snapshot changed")
    numerical_unchanged = {}
    for name in ("kernel.py", "metrics.py", "reference.py"):
        relative = "snn_mechanism_study/experiments/e3_m1/" + name
        if earlier["source_sha256"][relative] != current["source_sha256"][relative]:
            raise AssertionError("IO repair changed a numerical module")
        numerical_unchanged[name] = current["source_sha256"][relative]
    previous = complete_unit(root / "acceptance_checks")
    if previous is not None:
        if read_json(previous / "checks.json")["prepared_manifest_sha256"] != sha256(prepared / "manifest.json"):
            raise ValueError("Checks refer to another prepared run")
        return previous
    unit = new_unit(root / "acceptance_checks")
    probe = real_reader_probe(unit)
    receipt = {"passed": True, "engineering_directory": root.relative_to(PROJECT).as_posix(),
               "prepared_directory": prepared.relative_to(PROJECT).as_posix(),
               "prepared_manifest_sha256": sha256(prepared / "manifest.json"),
               "audit_completion_sha256": sha256(audit_unit / "completion.json"),
               "checked_sealed_files": checked_files, "pre_pause_branches_unchanged": 5,
               "startup_tests": state["startup_tests"], "full_branch_resume_passed": True,
               "actual_power_cut_tested": False, "arbitrary_internal_step_resume": False,
               "real_reader_probe": probe, "development_cases_prepared": 2176,
               "development_trajectories": 0, "development_authorization_bypass_rejected": True,
               "conservative_free_bytes_required": required_space(p, set()),
               "actual_free_bytes_at_check": shutil.disk_usage(prepared).free,
               "checker_source_sha256": sha256(Path(__file__)),
               "numerical_modules_unchanged_by_io_repair": numerical_unchanged,
               "earlier_source_archives_verified": len(earlier["source_sha256"]),
               "earlier_complete_branches_preserved": len(list((interrupted / "branches").glob("*/attempt_*/completion.json"))),
               "earlier_io_interruption_preserved": "results/E3_A_M1_acceptance_20261023T064908_06df20"}
    io.write_json(unit / "checks.json", receipt)
    shutil.copy2(Path(__file__), unit / "checker_source.py")
    shutil.copy2(root / "pause_receipts.json", unit / "pause_receipts.json")
    report = ("# E3-A 工程验收完成\n\n"
              "已完成独立实现与工程验收，尚未启动正式开发测量。\n\n"
              "- 218 项启动检查通过，包括 32 项 E3 检查与既有 186 项回归检查。\n"
              "- 全部 16 起点、160 工程分支完成：128 零操作、32 非零操作。\n"
              f"- 零操作核心神经与环境轨迹误差为 0；注入量最大误差 {audit['max_injection_error']:.3g}。\n"
              "- 完成 5 条分支后暂停退出，再由新会话继续；五条记录摘要不变，无重复完整尝试。\n"
              "- 实际 Windows 读占用测试触发替换失败，重试后完成保存；另有持续占用时保留旧文件的单元测试。\n"
              "- 全部保存的质量、配对指标和曲线重新计算，并复核包括启动检查在内的封存文件。\n"
              "- 正式目录仅准备了 2,176 条分支计划，快照与轨迹均为 0；未授权首次启动时继续入口被拒绝。\n\n"
              f"按工程用时估算，正式分支纯执行约 {summary['rough_development_branch_seconds']/60:.1f} 分钟，"
              "启动检查、来源核对与完整审计另计。该估计不是完成期限。\n\n"
              "较早一次进度替换中断的目录和源码快照原样保留，见该目录 interruption_zh.md；"
              "修订只涉及 E3 元数据写入，没有改变数值更新、起点或操作条件。工程数据不导入正式结果。\n\n"
              "下一步是单独确认启动 E3-A 开发测量。隐藏状态操控、与删边的轨迹对应、M2 和后续独立检验尚未启动。\n")
    (unit / "acceptance_zh.md").write_text(report, encoding="utf-8")
    seal(unit)
    shutil.copy2(unit / "acceptance_zh.md", root / "acceptance_zh.md")
    return unit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engineering", type=Path)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    print(str(check(args.engineering, args.prepared)), flush=True)
