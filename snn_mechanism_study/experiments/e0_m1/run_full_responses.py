"""Plan by default; smoke/full execution require an explicit mode."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import io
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

from .checks import build_cases, compare_results
from .full_analysis import prediction_check, preparation_check
from .full_io import PROJECT, STUDY, inside, read_json, run_lock, save_result, sha256, verify_completion, write_json
from .full_plan import Group, build_plan, digest, make_probe, probe_spec, smoke_groups
from .reference import run_reference
from .simulator import describe, run, weights


def now():
    return datetime.now(timezone.utc).isoformat()


def sources():
    files = set(Path(__file__).parent.glob("*.py"))
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if name.startswith("experiments_v2") and file and file.endswith(".py"):
            files.add(Path(file).resolve())
    for name in ("E0_M1_full_response_design_zh.md", "E0_M1_full_execution_v1_20261022.md",
                 "E0_M1_basic_checks_v1_20261021.md"):
        file = STUDY / "protocols" / name
        if not file.exists():
            raise FileNotFoundError(file)
        files.add(file)
    return sorted(files)


def archive_sources(directory):
    hashes = {}
    for file in sources():
        relative = file.relative_to(PROJECT)
        target = directory / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[relative.as_posix()] = sha256(file)
    return hashes


def check_sources(directory, manifest):
    for relative, expected in manifest["source_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Execution source changed; create a new run: " + relative)
        if sha256(inside(directory / "execution_sources", relative)) != expected:
            raise ValueError("Archived source changed: " + relative)


def execute_trajectory(directory, item):
    group = Group(**item["representative_group"])
    probe = make_probe(group, item["branch"])
    payload = describe(probe)
    payload.pop("name")
    if digest(payload) != item["content_sha256"] or probe_spec(probe) != item["probe"]:
        raise ValueError("Generated input no longer matches frozen plan")
    folder = directory / "trajectories" / item["id"] / ("attempt_" + uuid4().hex[:10])
    folder.mkdir(parents=True)
    write_json(folder / "input_spec.json", item)
    np.savez_compressed(folder / "input_arrays.npz", adjacency=probe.adjacency,
                        neuron_types=probe.neuron_types, initial_v=probe.initial_v,
                        effective_weights=weights(probe))
    started = time.perf_counter()
    checks = {"quality_passed": False, "prediction": {"passed": False}}
    try:
        measured, reference = run(probe), run_reference(probe)
        unrecorded = run(probe, record=False)
        save_result(folder / "measured.npz", measured)
        save_result(folder / "scalar_reference.npz", reference)
        save_result(folder / "unrecorded.npz", unrecorded)
        comparison = compare_results(measured, reference)
        toggle = compare_results(replace(measured, trace=None), unrecorded, atol=0)
        preparation = preparation_check(group, measured)
        requested = np.zeros((probe.n_steps, 8), dtype=bool)
        for step, nodes in probe.input_events.items():
            requested[step-1, list(nodes)] = True
        inputs_ok = (np.array_equal(requested, measured.trace["requested_input_events"])
                     and np.array_equal(requested, measured.trace["spikes"][:, :8])
                     and not measured.trace["external_increment"].any())
        finite = all(np.isfinite(a).all() for a in measured.trace.values())
        checks.update(reference_comparison=comparison, recording_toggle=toggle,
                      preparation=preparation, prescribed_inputs_match=inputs_ok,
                      all_trace_values_finite=finite,
                      quality_passed=bool(comparison["passed"] and toggle["passed"]
                                          and preparation["passed"] and inputs_ok and finite),
                      prediction=prediction_check(group, measured, item["prediction"]))
    except Exception:
        checks["error"] = traceback.format_exc()
    checks["elapsed_seconds"] = time.perf_counter() - started
    write_json(folder / "checks.json", checks)
    if not checks["quality_passed"] or not checks["prediction"]["passed"]:
        note = ("# 完整响应偏差记录\n\n"
                f"轨迹：{item['id']}。\n\n"
                f"质量核验：{'通过' if checks['quality_passed'] else '未通过'}；"
                f"解析预测：{'符合' if checks['prediction']['passed'] else '不符或无法判断'}。\n\n"
                "## 事前预期\n\n见 input_spec.json 的 prediction；原始预测保留。\n\n"
                "## 实际记录\n\n见 checks.json、measured.npz 及 scalar_reference.npz。\n\n"
                "## 原因调查\n\n原因待查。按方向/符号、事件延迟、准备历史、复位、边界和解析推导依次核对，"
                "记录最早分歧及证据。不能把参考一致单独当作科学解释。\n")
        (folder / "deviation_report_zh.md").write_text(note, encoding="utf-8")
    for artifact in folder.iterdir():
        if artifact.is_file():
            with artifact.open("r+b") as stream:
                stream.flush()
                os.fsync(stream.fileno())
    completion = {"trajectory_id": item["id"], "content_sha256": item["content_sha256"],
                  "execution_plan_sha256": sha256(directory / "plan.json") if (directory / "plan.json").exists() else None,
                  "quality_passed": checks["quality_passed"], "prediction_supported": checks["prediction"]["passed"],
                  "finished_at_utc": now(),
                  "artifact_sha256": {p.name: sha256(p) for p in folder.iterdir() if p.is_file()}}
    write_json(folder / "completion.json", completion)
    return {"path": folder.relative_to(directory).as_posix(),
            "completion_sha256": sha256(folder / "completion.json"),
            "quality_passed": checks["quality_passed"]}, checks


def preflight(directory):
    from . import test_e0_m1, test_full_e0
    from .run_basic_checks import run_case

    folder = directory / "preflight" / ("attempt_" + uuid4().hex[:8])
    folder.mkdir(parents=True)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(module)
                               for module in (test_e0_m1, test_full_e0))
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (folder / "unit_tests.txt").write_text(log.getvalue(), encoding="utf-8")
    cases = []
    if result.wasSuccessful():
        cases = [run_case(case, folder / case.probe.name) for case in build_cases()]
    summary = {"unit_tests": result.testsRun, "unit_tests_passed": result.wasSuccessful(),
               "basic_conditions": len(cases), "basic_conditions_passed": sum(c["passed"] for c in cases),
               "passed": result.wasSuccessful() and len(cases) == 19 and all(c["passed"] for c in cases)}
    write_json(folder / "summary.json", summary)
    return {**summary, "path": folder.relative_to(directory).as_posix()}


def new_run(mode, date, root):
    datetime.strptime(date, "%Y-%m-%d")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / (f"E0_M1_{mode}_{date.replace('-', '')}_" +
                        datetime.now(timezone.utc).strftime("%H%M%S") + "_" + uuid4().hex[:6])
    directory.mkdir()
    plan = build_plan(smoke_groups() if mode == "smoke" else None)
    write_json(directory / "plan.json", plan)
    manifest = {"schema": plan["schema"], "mode": mode, "study_date": date,
                "started_at_utc": now(), "status": "planned" if mode == "plan" else "running",
                "command": sys.argv, "cwd": str(Path.cwd()), "python": sys.version,
                "numpy": np.__version__, "executable": sys.executable, "platform": platform.platform(),
                "thread_environment": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                "plan_sha256": sha256(directory / "plan.json"),
                "source_sha256": archive_sources(directory),
                "independent_validation": False,
                "study_date_note": "Client study date; UTC timestamps are actual host clock."}
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "state.json", {"trajectories": {}})
    return directory, plan, manifest


def resume_run(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    if manifest["mode"] not in ("smoke", "full"):
        raise ValueError("Plan-only output cannot be resumed as an execution")
    if manifest["python"] != sys.version or manifest["numpy"] != np.__version__:
        raise ValueError("Runtime changed; create a new run")
    if sha256(directory / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Plan hash mismatch")
    check_sources(directory, manifest)
    plan = read_json(directory / "plan.json")
    expected = build_plan(smoke_groups() if manifest["mode"] == "smoke" else None)
    if plan != expected:
        raise ValueError("Plan does not match the frozen implementation")
    for tid,entry in read_json(directory / "state.json")["trajectories"].items():
        if tid not in plan["trajectories"]:
            raise ValueError("Unknown trajectory in progress")
        _,completion=verify_completion(directory,entry)
        if completion["trajectory_id"] != tid or completion["content_sha256"] != plan["trajectories"][tid]["content_sha256"]:
            raise ValueError("Progress trajectory identity mismatch")
    return directory, plan, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "smoke", "full"), default="plan")
    parser.add_argument("--study-date")
    parser.add_argument("--output-root", type=Path, default=STUDY / "results")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not args.resume and not args.study_date:
        parser.error("A new run requires --study-date YYYY-MM-DD")
    if args.resume and (args.study_date or args.mode != "plan"):
        parser.error("Resume uses the original mode and date; do not override them")
    directory, plan, manifest = (resume_run(args.resume) if args.resume
                                 else new_run(args.mode, args.study_date, args.output_root))
    print("Run directory:", directory, flush=True)
    print(f"Plan: {plan['group_count']} groups; {plan['branch_record_count']} branch records; "
          f"{plan['unique_trajectory_count']} executions", flush=True)
    if manifest["mode"] == "plan":
        return 0
    with run_lock(directory):
        return execute_locked(directory,plan,manifest,bool(args.resume))


def execute_locked(directory,plan,manifest,resuming):
    if resuming:
        manifest.setdefault("resume_history",[]).append({"started_at_utc":now(),
            "previous_status":manifest["status"],"previous_error":manifest.pop("error",None)})
        manifest["status"]="running"
        write_json(directory/"manifest.json",manifest)
    state = read_json(directory / "state.json")
    try:
        gate = preflight(directory)
        manifest["preflight"] = gate
        if not gate["passed"]:
            raise RuntimeError("Preflight failed; response execution blocked")
        reused = 0
        for tid, item in plan["trajectories"].items():
            prior = state["trajectories"].get(tid)
            if prior:
                _, completion = verify_completion(directory, prior)
                if completion["trajectory_id"] != tid or completion["content_sha256"] != item["content_sha256"]:
                    raise ValueError("Completed trajectory identity mismatch")
                if completion["quality_passed"]:
                    reused += 1
                    continue
            entry, checks = execute_trajectory(directory, item)
            state["trajectories"][tid] = entry
            write_json(directory / "state.json", state)
            print(tid, "QUALITY_PASS" if checks["quality_passed"] else "QUALITY_FAIL",
                  "prediction=" + str(checks["prediction"]["passed"]), flush=True)
            if not checks["quality_passed"]:
                raise RuntimeError("Quality failure; remaining trajectories not run")
        check_sources(directory, manifest)
        from .analyze_full_responses import analyze
        output, summary = analyze(directory)
        if summary["sham_quality_failures"]:
            raise RuntimeError("Sham/full-state equality failed; inspect paired_differences.json")
        manifest.update(status="development_completed" if manifest["mode"] == "smoke" else "completed",
                        analysis_directory=output.relative_to(directory).as_posix(),
                        reused_trajectories=reused, summary=summary)
    except KeyboardInterrupt:
        manifest.update(status="interrupted", error="Interrupted; completed validated trajectories retained.")
        return_code = 130
    except Exception:
        manifest.update(status="failed", error=traceback.format_exc())
        print(manifest["error"], flush=True)
        return_code = 1
    else:
        return_code = 0
    manifest["finished_at_utc"] = now()
    write_json(directory / "manifest.json", manifest)
    print("Status:", manifest["status"], flush=True)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
