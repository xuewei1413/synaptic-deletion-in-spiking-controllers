"""Prepare, calibrate, audit and resume the M1 output-boundary study."""

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import unittest
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, np, now, read_json, sha256, complete_unit, new_unit, seal, run_lock,
)
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .storage import prepare, verify_run, execute_case, arrays, context
from .checks import quality, reference

TESTS = ("snn_mechanism_study.experiments.e3_b_pilot.test_pilot",
         "snn_mechanism_study.experiments.e3_b_closed_loop.test_closed_loop",
         "snn_mechanism_study.experiments.e3_a_boundary.test_boundary")


def startup(root):
    previous = complete_unit(root/"startup_checks")
    if previous is not None:
        return previous
    unit = new_unit(root/"startup_checks")
    count = unittest.defaultTestLoader.loadTestsFromNames(TESTS).countTestCases()
    result = subprocess.run([sys.executable, "-B", "-m", "unittest", *TESTS, "-v"], cwd=PROJECT,
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING":"utf-8"})
    (unit/"tests.txt").write_text(result.stdout+result.stderr, encoding="utf-8")
    write_json(unit/"tests.json", dict(passed=result.returncode==0, test_methods=count, returncode=result.returncode))
    if result.returncode:
        raise RuntimeError("Startup tests failed")
    seal(unit)
    return unit


def audit_and_report(root, plan):
    prior = complete_unit(root/"analysis")
    if prior is not None:
        return prior
    rows, receipts, mismatches = [], {}, 0
    for case in plan["cases"]:
        unit = complete_unit(root/"branches"/case["id"])
        if unit is None:
            raise ValueError("Incomplete branch")
        weights, encoder, initial, snap, record, index = context(str(root), case["anchor_id"])
        data = arrays(unit/"trajectory.npz")
        ref = reference(record, index, case["mode"])
        actual = quality(data, read_json(unit/"ending.json"), weights, encoder, initial, snap, case["operation"], ref)
        if actual != read_json(unit/"metrics.json"):
            raise ValueError("Saved metrics differ after rereading")
        if case["mode"] == "closed_loop" and case["operation"]["arm"] != "interface":
            companion = next(c for c in plan["cases"] if c["anchor_id"]==case["anchor_id"] and c["mode"]=="fixed_input" and c["operation"]==case["operation"])
            fixed_unit = complete_unit(root/"branches"/companion["id"])
            fixed = arrays(fixed_unit/"trajectory.npz")
            cut = min(20, len(data["actions"]), actual["first_action_difference_window"] or len(data["actions"]))
            for key in ("observations", "start_v", "counts", "actions", "neural_actions", "window_final_v",
                        "window_final_filters", "dense_v_pre", "dense_v_post", "dense_spikes", "dense_output_delta"):
                np.testing.assert_array_equal(data[key][:cut], fixed[key][:cut])
        runtime = read_json(unit/"runtime.json")
        rows.append(dict(case_id=case["id"], network_seed=case["network_seed"], mode=case["mode"],
            **case["operation"], **actual, **runtime))
        receipts[case["id"]] = dict(unit=unit.relative_to(root).as_posix(), sha256=sha256(unit/"completion.json"))
        mismatches += actual["unmatched_event_slots"]
    verify_run(root)
    report = new_unit(root/"analysis")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (report/"all_conditions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    fixed = [r for r in rows if r["mode"]=="fixed_input"]
    closed = [r for r in rows if r["mode"]=="closed_loop"]
    aligned = [r for r in fixed if r["arm"]=="aligned"]
    neural_closed = [r for r in closed if r["arm"]=="aligned"]
    interface = [r for r in closed if r["arm"]=="interface"]
    sham = [r for r in rows if r["arm"]=="sham"]
    byte_rates = [r["trajectory_bytes"]/r["windows"] for r in rows]
    time_rates = [r["elapsed_seconds"]/r["windows"] for r in rows]
    max_windows = 1312*20 + 1376*480
    summary = dict(kind=plan["kind"], branches=len(rows), fixed_branches=len(fixed), closed_branches=len(closed),
        sham_branches=len(sham), zero_operations_reproduced=True,
        intended_event_slots=sum(r["intended_event_slots"] for r in rows), unmatched_event_slots=mismatches,
        clipped_slots=sum(r["clipped_slots"] for r in rows), aligned_fixed=len(aligned),
        aligned_fixed_output_count_changed=sum(r["output_count_changed"] for r in aligned),
        aligned_fixed_action_changed=sum(r["action_changed"] for r in aligned),
        aligned_closed=len(neural_closed), aligned_closed_physical_failures=sum(r["termination_kind"]!="time_limit" for r in neural_closed),
        interface_closed=len(interface), interface_physical_failures=sum(r["termination_kind"]!="time_limit" for r in interface),
        closed_environment_steps=sum(r["windows"] for r in closed),
        execution_and_branch_audit_seconds=sum(r["elapsed_seconds"] for r in rows),
        saved_trajectory_bytes=sum(r["trajectory_bytes"] for r in rows),
        source_protocol_files=len(read_json(root/"manifest.json")["source_sha256"]),
        archived_input_files=len(plan["source_inputs"]),
        maximum_voltage_audit_error=max(r["voltage_max_error"] for r in rows),
        maximum_current_audit_error=max(r["synaptic_max_error"] for r in rows),
        main_measurement_started=plan["kind"]=="measurement",
        resource_projection=dict(maximum_windows=max_windows, observed_seconds_per_window_min=min(time_rates),
            observed_seconds_per_window_max=max(time_rates),
            observed_bytes_per_window_max=max(byte_rates),
            scaled_seconds_range=[max_windows*min(time_rates), max_windows*max(time_rates)],
            scaled_trajectory_bytes_at_observed_max=max_windows*max(byte_rates),
            free_disk_bytes=shutil.disk_usage(root).free,
            caveat="Linear projection from engineering branches; not a guarantee; source/archive/final audit overhead excluded"))
    write_json(report/"summary.json", summary)
    write_json(report/"audit.json", dict(passed=True, reread_all_trajectories=True, branches=receipts,
        all_saved_neural_updates_checked=True, all_environment_transitions_checked=True,
        fixed_vs_closed_prefix_checked=True, sources_reverified=True))
    lines = ["# E3-A 输出容许边界：校准与工程核验", "", "本报告只记录本目录实际执行的分支。校准不作为正式容许边界或独立验证。", "",
        "## 实际完成", "", "- 分支：{}；固定输入 {}，自主闭环 {}。".format(len(rows),len(fixed),len(closed)),
        "- 零操作 {} 条均重现原记录；逐步神经更新、真实环境转移、保存后重读及来源核验通过。".format(len(sham)),
        "- 阈值对齐目标共 {} 个神经元-内部步槽位，未实现 {}，限幅 {}。".format(summary["intended_event_slots"],mismatches,summary["clipped_slots"]),
        "- {} 条定向固定输入条件中，输出计数改变 {}，动作改变 {}。".format(len(aligned),summary["aligned_fixed_output_count_changed"],summary["aligned_fixed_action_changed"]),
        "- 定向闭环 {} 条，物理终止 {}；接口强制动作 {} 条，物理终止 {}。".format(len(neural_closed),summary["aligned_closed_physical_failures"],len(interface),summary["interface_physical_failures"]),
        "", "## 四网络闭环", "", "| 网络 | 操作 | 方向 | 存活剩余步数 | 终止类别 | 配对损失 |", "| --- | --- | --- | --- | --- | --- |"]
    for row in closed:
        lines.append("| {} | {} | {} | {} | {} | {:.4f} |".format(row["network_seed"],row["arm"],row["direction"],row["remaining_steps"],row["termination_kind"],row["full_remaining_loss_fraction"]))
    lines += ["", "## 操作与解释", "", "阈值对齐操作发生在原生泄漏、突触输入和编码输入之后、阈值判断之前，只改变两个输出电位。已满足目标发放时不注入；需要改变时置于阈值两侧，有限幅。它是定向电位操作，不是突触损伤或生理噪声模型。",
        "", "共同方向采用每输出正负0.8的固定电位增量，仅作方向参照，未声称与在线阈值操作等能量。接口对照只强制动作，不改神经发放；实际神经读出与执行动作分别保存。",
        "", "固定输入下输出无出边，隐藏轨迹应保持原样；此项已逐步核对。闭环动作分歧后各自读取本分支观测，后续动作不同不记为错误。",
        "", "## 资源与下一步", "", "本批执行和逐分支核验合计 {:.1f} 秒，压缩轨迹 {:.3f} GiB。完整2,688分支未启动。".format(summary["execution_and_branch_audit_seconds"],summary["saved_trajectory_bytes"]/1024**3),
        "", "资源估计见 summary.json；按已测单位窗口成本外推，实际时间和存储受存活长度、压缩及最终审计影响。32个测量起点已按未干扰数据登记，校准回合整组排除。确认预算后，另建测量目录，不导入本批工程轨迹。", ""]
    (report/"report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    seal(report)
    return report


def execute(root, limit=None, confirm_measurement=False):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        if plan["kind"]=="measurement" and not confirm_measurement:
            raise ValueError("Main measurement requires --confirm-measurement and separate user approval")
        state = read_json(root/"progress.json")
        expected_status = plan["kind"]+"_completed"
        if state["status"] == expected_status:
            print(dict(already_completed=True, branches=plan["planned_branches"]), flush=True)
            return
        startup(root)
        completed = {c["id"]:complete_unit(root/"branches"/c["id"]) for c in plan["cases"]}
        previous = {k:sha256(v/"completion.json") for k,v in completed.items() if v is not None}
        session = dict(id=uuid4().hex, pid=os.getpid(), argv=sys.argv, started_at_utc=now(), new_branches=0,
                       reused_branches=len(previous), completed_before_sha256=previous)
        state["sessions"].append(session)
        state.update(status="running", error=None)
        started, outcome = time.perf_counter(), "checkpointed"
        acknowledged = set(state.get("acknowledged_pause",[]))
        try:
            for case in plan["cases"]:
                if completed[case["id"]] is not None:
                    continue
                pending = [p for p in root.glob("control_requests/pause_*.json") if p.name not in acknowledged]
                if pending:
                    acknowledged.update(p.name for p in pending); outcome="paused"; break
                if limit is not None and session["new_branches"]>=limit:
                    break
                state.update(current=case["id"], updated_at_utc=now())
                write_json(root/"progress.json",state)
                completed[case["id"]] = execute_case(root,plan,case)
                session["new_branches"] += 1
                state.update(completed_branches=sum(v is not None for v in completed.values()), current=None, updated_at_utc=now())
                write_json(root/"progress.json",state)
                if state["completed_branches"]%8==0:
                    print(dict(completed=state["completed_branches"], planned=plan["planned_branches"]),flush=True)
            if all(v is not None for v in completed.values()):
                analysis = audit_and_report(root,plan)
                state["analysis"] = analysis.relative_to(root).as_posix()
                outcome = expected_status
            for key,digest in previous.items():
                if sha256(completed[key]/"completion.json") != digest:
                    raise ValueError("Previously completed unit changed")
            state.update(status=outcome, current=None, acknowledged_pause=sorted(acknowledged))
        except Exception:
            outcome="failed";state.update(status=outcome,error=traceback.format_exc());raise
        finally:
            session.update(finished_at_utc=now(), elapsed_seconds=time.perf_counter()-started, status=outcome,
                           resumed_units_unchanged=all(sha256(completed[k]/"completion.json")==h for k,h in previous.items()))
            state["updated_at_utc"]=now();write_json(root/"progress.json",state)
        print(dict(status=outcome, completed=state["completed_branches"]),flush=True)


def verify(root):
    root=root.resolve();plan=verify_run(root);state=read_json(root/"progress.json")
    complete=sum(complete_unit(root/"branches"/c["id"]) is not None for c in plan["cases"])
    failures=list(root.glob("branches/*/attempt_*/failure.json"))
    if failures:
        raise ValueError("Failed unit requires review")
    if state["status"].endswith("_completed") and (complete!=plan["planned_branches"] or complete_unit(root/"analysis") is None):
        raise ValueError("Incomplete completion")
    result=dict(passed=True,status=state["status"],completed_branches=complete,failures=0,
        plan_sha256=sha256(root/"plan.json"),manifest_sha256=sha256(root/"manifest.json"),
        all_resumed_units_unchanged=all(s.get("resumed_units_unchanged",False) for s in state["sessions"]),checked_at_utc=now())
    unit=new_unit(root/"verification");write_json(unit/"verification.json",result);seal(unit)
    print({**result,"verification_unit":unit.relative_to(root).as_posix()},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare");p.add_argument("--kind",choices=("calibration","measurement"),default="calibration");p.add_argument("--calibration",type=Path)
    sub.add_parser("selftest")
    for name in ("execute","verify","pause"):
        p=sub.add_parser(name);p.add_argument("directory",type=Path)
        if name=="execute":p.add_argument("--limit",type=int);p.add_argument("--confirm-measurement",action="store_true")
    args=parser.parse_args()
    if args.command=="prepare":print(prepare(args.kind,args.calibration),flush=True)
    elif args.command=="selftest":raise SystemExit(subprocess.run([sys.executable,"-B","-m","unittest",*TESTS,"-v"],cwd=PROJECT).returncode)
    elif args.command=="execute":
        if args.limit is not None and args.limit<=0:parser.error("Positive --limit required")
        execute(args.directory,args.limit,args.confirm_measurement)
    elif args.command=="verify":verify(args.directory)
    else:
        path=args.directory/"control_requests"/("pause_"+uuid4().hex+".json")
        write_json(path,dict(requested_at_utc=now(),stop_at="next complete branch"));print(path,flush=True)


if __name__=="__main__":main()
