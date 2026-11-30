"""Immutable, resumable checks of existing records, not new simulations."""

import argparse
from functools import lru_cache
import io
import os
from pathlib import Path
import shutil
import sys
import unittest
from uuid import uuid4
from ..e3d_fine_output.storage import (PROJECT, STUDY, np, gym, read, sha, complete,
    arrays, receipt, save_unit, write_json, now, space, verify as verify_upstream,
    full_context, ledger)
from ..e0_m1.full_io import run_lock
from ..e6_prediction_pilot.storage import check_ref
from .maths import ATOL, command, full_absolute, difference_forms, scan_equations, membership

UPSTREAM = STUDY / "results/E3D_M1_fine_output_20261029T063448_f5c2ab"
DELIVERY = "25b987602d302fe9e51b0a4dffd05534709eeac3e1a08dc6f87583d1e6de7c54"
SUPPLEMENT = STUDY / "whitepaper/prediction_formula_supplement_v2_zh.md"
DESIGN = STUDY / "docs/plans/2026-10-29-formula-supplement-v2-design.md"
V1 = STUDY / "whitepaper/prediction_formula_v1_zh.md"
TOKEN = uuid4().hex
FULL_FIELDS = ("actions", "counts", "start_v", "window_final_v", "dense_v_pre", "dense_v_post", "dense_spikes",
    "dense_synaptic", "output_delta", "requested_delta", "observations", "environment_state_after", "terminated", "truncated")


def tests():
    names = ("formula_supplement_v2.test_supplement", "e3d_fine_output.test_fine", "e3c_output_cross.test_cross",
             "e3_a_boundary.test_boundary", "e3_b_pilot.test_pilot", "e3_b_closed_loop.test_closed_loop")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments." + n) for n in names)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    return {"passed": True, "count": result.testsRun, "output": stream.getvalue()}


def prepare():
    if list((STUDY / "results").glob("E3D_M1_formula_supplement_v2_*/manifest.json")):
        raise AssertionError("Resume the existing supplement audit")
    passed = tests()
    verify_upstream(UPSTREAM, historical=True)
    assert sha(complete(UPSTREAM / "delivery") / "completion.json") == DELIVERY
    source_manifest = read(UPSTREAM / "manifest.json")
    phases, fixed_files = {}, {}
    root_delivery = read(complete(UPSTREAM / "delivery") / "verification.json")
    for phase, expected in (("scan", 10320), ("closed", 1040)):
        delivery = check_ref(UPSTREAM, root_delivery["phases"][phase])
        numeric = check_ref(UPSTREAM, read(delivery / "verification.json")["analysis"])
        for unit in (delivery, numeric):
            fixed_files[str(unit / "completion.json")] = sha(unit / "completion.json")
            for name, digest in read(unit / "completion.json")["files"].items():
                fixed_files[str(unit / name)] = digest
        p = read(UPSTREAM / "scan/plan.json") if phase == "scan" else read(complete(UPSTREAM / "selection") / "plan.json")
        gate = read(complete(UPSTREAM / phase / "branch_gate") / "gate.json")
        index = {e["id"]: e for e in gate["entries"]}
        assert len(p["cases"]) == len(index) == expected
        phases[phase] = [{**c, "source_ref": index[c["id"]]} for c in p["cases"]]
        for c in phases[phase]:
            assert sha(UPSTREAM / c["source_ref"]["unit"] / "completion.json") == c["source_ref"]["completion_sha256"]
    stamp = now().replace("-", "").replace(":", "").split(".")[0]
    root = STUDY / "results" / ("E3D_M1_formula_supplement_v2_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    write_json(root / "plan.json", {"phases": phases, "new_simulation_records": 0, "new_predictions": 0, "atol": ATOL,
        "purpose": "full-record formula consistency regression on seen data; not independent prediction"})
    sources = {PROJECT / rel for rel in source_manifest["source_sha256"]}
    sources.update(Path(__file__).parent.glob("*.py"))
    sources.update((SUPPLEMENT, DESIGN, V1))
    hashes = {}
    for path in sorted(sources):
        rel = path.relative_to(PROJECT).as_posix()
        dst = root / "execution_sources" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        hashes[rel] = sha(path)
    for phase in phases:
        (root / phase).mkdir()
    write_json(root / "manifest.json", {"registered_files": {"plan.json": sha(root / "plan.json")},
        "source_sha256": hashes, "upstream_fixed_files": fixed_files,
        "upstream_manifest_sha256": sha(UPSTREAM / "manifest.json"), "upstream_delivery": DELIVERY,
        "python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": passed})
    for phase in phases:
        progress(root, phase, 0, "prepared")
    return root


def verify(root):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    assert sha(UPSTREAM / "manifest.json") == m["upstream_manifest_sha256"]
    for rel, digest in m["registered_files"].items():
        assert sha(root / rel) == digest, rel
    for rel, digest in m["source_sha256"].items():
        assert sha(PROJECT / rel) == digest and sha(root / "execution_sources" / rel) == digest, rel
    for file, digest in m["upstream_fixed_files"].items():
        assert sha(file) == digest, file


@lru_cache(maxsize=2)
def plan(root):
    return read(root / "plan.json")


def completed(stage):
    return len(list((stage / "units").glob("*/attempt_*/completion.json")))


def progress(root, phase, n, status, **extra):
    write_json(root / phase / "progress.json", {"phase": phase, "status": status, "verified_records": n,
        "planned_records": len(plan(root)["phases"][phase]), "pid": os.getpid(), "updated_utc": now(), **extra})


def source_unit(c):
    unit = check_ref(UPSTREAM, c["source_ref"])
    expected = {k: v for k, v in c.items() if k != "source_ref"}
    assert read(unit / "record.json")["case"] == expected
    return unit


def data(c, full=False):
    unit = source_unit(c)
    if not full:
        return arrays(unit)
    with np.load(unit / "curves.npz", allow_pickle=False) as z:
        return {k: z[k] for k in FULL_FIELDS}


@lru_cache(maxsize=3)
def zero_case(root, aid, vid):
    return next(c for c in plan(root)["phases"]["closed"] if c["anchor_id"] == aid and c["variant_id"] == vid and not c["operation"]["index"])


@lru_cache(maxsize=2)
def reference(root, aid, seed):
    c = zero_case(root, aid, f"n{seed}_s00")
    d = data(c, True)
    w0, enc, _, _, _ = full_context(UPSTREAM, aid, c["variant_id"])
    from .maths import encoded
    return d, w0, encoded(enc, d["observations"]), command(len(d["actions"]), c["operation"])


@lru_cache(maxsize=8)
def own_background(root, aid, vid):
    unit = source_unit(zero_case(root, aid, vid))
    with np.load(unit / "curves.npz", allow_pickle=False) as z:
        return {k: z[k] for k in ("actions", "terminated")}


@lru_cache(maxsize=1)
def original_rows():
    return {r["case_id"]: r for r in read(complete(UPSTREAM / "closed/analysis") / "rows.json")}


def check_closed(root, c):
    d = data(c, True)
    w, enc, initial, env, _ = full_context(UPSTREAM, c["anchor_id"], c["variant_id"])
    absolute, drive = full_absolute(d, w, enc, initial, env, c["operation"])
    r, w0, drive0, q0 = reference(root, c["anchor_id"], c["network_seed"])
    difference = difference_forms(d, r, w, w0, drive, drive0, command(len(d["actions"]), c["operation"]), q0)
    label = membership(d, own_background(root, c["anchor_id"], c["variant_id"]), env, c["operation"])
    old = original_rows()[c["id"]]
    assert label["T"] == old["windows"] and label["new_failure"] == old["new_operation_failure"]
    assert label["in_measured_tolerance_set"] == (not old["physical_failure"])
    assert abs(label["operation_loss"] - old["operation_loss"]) <= ATOL
    return {"passed": True, "internal_steps": len(d["actions"]) * 20, "absolute": absolute, "difference": difference, "membership": label}


def checkpoint(root, phase):
    s = root / phase
    if complete(s / "checkpoint"):
        return
    markers = list((s / "units").glob("*/attempt_*/completion.json"))
    assert len(markers) == 8
    save_unit(s / "checkpoint", {"checkpoint.json": {"worker_tokens": sorted({read(p.parent / "review.json")["worker_token"] for p in markers}),
        "markers": {p.relative_to(s).as_posix(): sha(p) for p in markers}}})


def check_checkpoint(stage):
    u = complete(stage / "checkpoint")
    if u:
        q = read(u / "checkpoint.json")
        assert TOKEN not in q["worker_tokens"]
        for rel, digest in q["markers"].items():
            assert sha(stage / rel) == digest


def work(root, phase, limit):
    stage, n, made = root / phase, completed(root / phase), 0
    check_checkpoint(stage)
    for c in plan(root)["phases"][phase]:
        if list((stage / "units" / c["id"]).glob("attempt_*/completion.json")):
            continue
        space(root)
        try:
            if phase == "scan":
                result = scan_equations(data(c), ledger(str(UPSTREAM), c["anchor_id"], c["variant_id"]), c["operation"])
            else:
                result = check_closed(root, c)
            save_unit(stage / "units" / c["id"], {"review.json": {"case_id": c["id"], "source_ref": c["source_ref"],
                "worker_token": TOKEN, "result": result}})
        except Exception as exc:
            write_json(root / "failure.json", {"phase": phase, "case_id": c["id"], "error": repr(exc), "created_utc": now()})
            progress(root, phase, n, "stopped_on_error", failed_case=c["id"])
            raise
        n, made = n + 1, made + 1
        if made % 16 == 0 or (limit is not None and made >= limit):
            progress(root, phase, n, "checking")
            print(f"{phase} checked {n}/{len(plan(root)['phases'][phase])}", flush=True)
        if limit is not None and made >= limit:
            return
    progress(root, phase, n, "all_records_checked")


def finalize(root):
    if complete(root / "delivery"):
        return
    verified = {}
    for phase, cases in plan(root)["phases"].items():
        check_checkpoint(root / phase)
        reviews = [read(complete(root / phase / "units" / c["id"]) / "review.json") for c in cases]
        assert len(reviews) == len(cases) and all(q["result"]["passed"] for q in reviews)
        for c, q in zip(cases, reviews):
            assert q["source_ref"] == c["source_ref"]
            source_unit(c)
        verified[phase] = [q["result"] for q in reviews]
    scan, closed = verified["scan"], verified["closed"]
    affine = [q["affine"] for q in scan if q["affine"]["tested"]]
    labels = [q["membership"] for q in closed]
    summary = {"passed": True, "scan_records": len(scan), "closed_records": len(closed), "new_simulation_records": 0,
        "independent_prediction_accuracy_evaluated": False, "scan_internal_steps": sum(q["internal_steps"] for q in scan),
        "closed_internal_steps": sum(q["internal_steps"] for q in closed),
        "environment_transitions": sum(q["absolute"]["environment"]["transitions"] for q in closed),
        "scan_absolute_residual": max(q["absolute_residual"] for q in scan),
        "scan_delta_residual": max(q["S1_output_delta_residual"] for q in scan),
        "scan_reset_residual": max(q["S3_reset_residual"] for q in scan),
        "closed_absolute_residual": max(q["absolute"]["voltage_residual"] for q in closed),
        "closed_synaptic_residual": max(q["absolute"]["synaptic_residual"] for q in closed),
        "closed_S1_residual": max(q["difference"]["S1_residual"] for q in closed),
        "closed_S2_residual": max(q["difference"]["S2_residual"] for q in closed),
        "closed_form_equivalence_residual": max(q["difference"]["equivalence_residual"] for q in closed),
        "closed_reset_residual": max(q["difference"]["S3_reset_residual"] for q in closed),
        "environment_residual": max(q["absolute"]["environment"]["max_residual"] for q in closed),
        "delta_comparison_internal_steps": sum(q["difference"]["common_windows"] * 20 for q in closed),
        "tail_windows_absolute_only": sum(q["difference"]["unpaired_tail_windows"] for q in closed),
        "cases_failing_if_delta_b_omitted": sum(q["difference"]["residual_if_delta_b_omitted"] > ATOL for q in closed),
        "cases_failing_if_delta_q_omitted": sum(q["difference"]["residual_if_delta_q_omitted"] > ATOL for q in closed),
        "affine_records": len(affine), "affine_valid_prefix_steps": sum(q["valid_prefix_internal_steps"] for q in affine),
        "affine_residual": max(q["affine_residual"] for q in affine),
        "affine_records_with_first_event": sum(q["first_event_candidate"] is not None for q in affine),
        "floating_side_disagreement_records": sum(q["floating_threshold_side_disagreements"] > 0 for q in affine),
        "floating_side_disagreement_slots": sum(q["floating_threshold_side_disagreements"] for q in affine),
        "tolerance_set_samples_safe": sum(q["in_measured_tolerance_set"] for q in labels),
        "tolerance_set_samples_unsafe": sum(not q["in_measured_tolerance_set"] for q in labels),
        "new_failure_samples": sum(q["new_failure"] for q in labels),
        "physical_end_at_time_limit": sum(q["physical_end_at_time_limit"] for q in labels),
        "improved_samples": sum(q["operation_loss"] < 0 for q in labels),
        "shortened_samples": sum(q["operation_loss"] > 0 for q in labels)}
    assert summary["new_failure_samples"] == 28
    verify(root)
    verify_upstream(UPSTREAM, historical=True)
    text = ("# M1公式补充版v2：既有记录全量再核验\n\n"
        + f"10320固定输入记录与1040完整闭环记录全部通过。核验覆盖{summary['scan_internal_steps']}个双输出内部步、{summary['closed_internal_steps']}个完整网络内部步和{summary['environment_transitions']}次环境转移，无新增仿真或预测。\n\n"
        + f"闭环S1/S2残差分别为{summary['closed_S1_residual']:.6g}/{summary['closed_S2_residual']:.6g}，复位残差{summary['closed_reset_residual']:.6g}；环境残差{summary['environment_residual']:.6g}。省略输入差项会使{summary['cases_failing_if_delta_b_omitted']}条记录超容差，省略实际干预项会使{summary['cases_failing_if_delta_q_omitted']}条超容差。\n\n"
        + f"局部仿射展开核验{summary['affine_records']}条非零操作的共同历史前缀，最大残差{summary['affine_residual']:.6g}。其中{summary['floating_side_disagreement_records']}条有共{summary['floating_side_disagreement_slots']}个浮点阈值侧别差异，全部仅发生在1e-12数值边界内，原始发放未改变。不能将代数展开直接替代原生顺序报告无条件精确事件预测。\n\n"
        + f"已测任务容许集合标签：成功{summary['tolerance_set_samples_safe']}、失败{summary['tolerance_set_samples_unsafe']}，新增失败28、存活缩短{summary['shortened_samples']}、改善{summary['improved_samples']}。有{summary['physical_end_at_time_limit']}条物理终止恰逢时间上限，仍标为失败；这只是标签/定义一致性，不是预测准确率。\n\n"
        + f"差分对照覆盖实际共同长度，{summary['tail_windows_absolute_only']}个参照结束后的本分支尾窗只核验绝对更新，没有虚构原网未来。公式文档、执行源和输入回执封存；v1及E3-D/E6旧代码和结果不改。完整递推一致性与压缩模型未见条件预测分别判读。\n")
    numeric = save_unit(root / "analysis", {"summary.json": summary, "membership_samples.json": labels,
        "affine_samples.json": [{"case_id": c["id"], **q["affine"]} for c, q in zip(plan(root)["phases"]["scan"], scan)]})
    (root / "interpretation_zh.md").write_text(text, encoding="utf-8")
    result = save_unit(root / "delivery", {"verification.json": {"passed": True, "analysis": receipt(numeric, root),
        "report_sha256": sha(root / "interpretation_zh.md"), "supplement_sha256": sha(SUPPLEMENT),
        "manifest_sha256": sha(root / "manifest.json"), "new_simulation_records": 0, "created_utc": now()}})
    write_json(root / "status.json", {"status": "completed", "delivery": receipt(result, root), "finished_utc": now()})
    print(summary, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("tests", "prepare", "work", "checkpoint", "finalize", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--phase", choices=("scan", "closed"), default="scan")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.command == "tests":
        print(tests()["output"], flush=True)
        return
    if a.command == "prepare":
        print(prepare(), flush=True)
        return
    root = a.root.resolve()
    with run_lock(root):
        verify(root)
        if a.command == "work":
            work(root, a.phase, a.limit)
        elif a.command == "checkpoint":
            checkpoint(root, a.phase)
        elif a.command == "finalize":
            finalize(root)


if __name__ == "__main__":
    main()
