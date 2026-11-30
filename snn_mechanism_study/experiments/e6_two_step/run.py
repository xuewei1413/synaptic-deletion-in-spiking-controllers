"""Frozen 56-item execution, scoring, saved reconstruction and independent delivery."""

import argparse
import csv
import io
import os
from pathlib import Path
import unittest
import numpy as np
from ..e0_m1.full_io import run_lock
from ..e6_state_restoration.review import environment_check
from .storage import (PROJECT, SOURCE, read, sha, write_json, complete, save_unit, verify_unit, arrays,
    prepare, verify, progress, load, truth, now, space, TOKEN)
from .model import rollout
from .checks import check


def checkpoint(root):
    if complete(root / "checkpoint"):
        return
    markers = sorted((root / "trajectories").glob("*/attempt_*/completion.json"))
    assert len(markers) == 2
    save_unit(root / "checkpoint", {"checkpoint.json": {"process_token": TOKEN,
        "record_process_tokens": sorted({read(p.parent / "record.json")["process_token"] for p in markers}),
        "records": {p.relative_to(root).as_posix(): sha(p) for p in markers}, "created_utc": now()}})


def work(root, plan, limit):
    cp = complete(root / "checkpoint")
    if cp:
        saved = read(cp / "checkpoint.json")
        assert TOKEN != saved["process_token"] and TOKEN not in saved["record_process_tokens"]
        for name, expected in saved["records"].items():
            assert sha(root / name) == expected
    done = 0
    for entry in plan["trajectories"]:
        if complete(root / "trajectories" / entry["id"]):
            continue
        space(root)
        case = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        w0, wd, initial, encoder, env, replay = load(root, case, entry["mode"])
        data, runtime = rollout(w0, wd, initial, encoder, env, entry["variant"], entry["mode"], replay)
        assert not runtime["oracle_neural_state"]
        # Full independent reconstruction is performed after all predictions are saved.
        np.testing.assert_array_equal(data["dense_v_pre"] >= .4, data["dense_spikes"])
        np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
        save_unit(root / "trajectories" / entry["id"], {"record.json": {"entry": entry,
            "runtime": runtime, "process_token": TOKEN, "pid": os.getpid(), "created_utc": now()}}, data)
        done += 1
        progress(root, "running_predictions", last_completed=entry["id"])
        print("two-step saved " + entry["id"], flush=True)
        if limit is not None and done >= limit:
            break


def metrics(p, t, entry, case, runtime):
    pn, tn = len(p["actions"]), len(t["actions"])
    n = min(pn, tn)
    bad = p["actions"][:n] != t["actions"][:n]
    where = np.flatnonzero(bad)
    fi = np.flatnonzero(np.any(p["observations"][:n] != t["observations"][:n], axis=1))
    old = case["spec"]["first_action_window"] - 1
    es = p["dense_spikes"][:n].astype(int) - t["dense_spikes"][:n].astype(int)
    output = es[:, :, -2:]
    return {**entry, "network_seed": case["source_case"]["network_seed"],
        "whole_action_sequence_exact": pn == tn and not bool(bad.any()), "shared_action_errors": int(bad.sum()),
        "union_action_errors": int(bad.sum()) + abs(pn - tn), "true_windows": tn, "predicted_windows": pn,
        "first_action_error_window": int(where[0] + 1) if len(where) else None,
        "first_input_difference_window": int(fi[0] + 1) if len(fi) else None,
        "original_first_error_correct": bool(p["actions"][old] == t["actions"][old]) if old < n else False,
        "earlier_action_errors": int(bad[:min(old, n)].sum()),
        "output_event_fp": int((output > 0).sum()), "output_event_fn": int((output < 0).sum()),
        "hidden_event_fp": int((es[:, :, 8:126] > 0).sum()), "hidden_event_fn": int((es[:, :, 8:126] < 0).sum()),
        "output_count_mae": float(np.abs(p["counts"][:n, -2:] - t["counts"][:n, -2:]).mean()),
        "output_pre_mae": float(np.abs(p["dense_v_pre"][:n, :, -2:] - t["dense_v_pre"][:n, :, -2:]).mean()),
        "duration_error": pn - tn if entry["mode"] == "closed_loop" else None,
        "true_physical_end": bool(t["terminated"].any()) if entry["mode"] == "closed_loop" else None,
        "predicted_physical_end": bool(p["terminated"].any()) if entry["mode"] == "closed_loop" else None,
        "trigger_events": int(p["triggered"].sum()), "normal_releases": int(p["released"].sum()),
        "capacity_evictions": int(p["capacity_evicted"].sum()),
        "max_hidden_retained": runtime["max_hidden_retained"], "max_extra_hidden": runtime["max_extra_hidden"],
        "seconds_without_compression": runtime["seconds_without_compression"]}


def score(root, plan):
    if complete(root / "scores"):
        return
    if any(complete(root / "trajectories" / e["id"]) is None for e in plan["trajectories"]):
        raise AssertionError("All 56 predictions must be sealed before scoring")
    rows = []
    for e in plan["trajectories"]:
        u = complete(root / "trajectories" / e["id"])
        case = next(c for c in plan["conditions"] if c["label"] == e["label"])
        rows.append(metrics(arrays(u), truth(case), e, case, read(u / "record.json")["runtime"]))
    summary = {}
    for mode in ("fixed_input", "closed_loop"):
        summary[mode] = {}
        for v in ("capacity20", "two_step16", "two_step_protect", "target120"):
            selected = [r for r in rows if r["variant"] == v and r["mode"] == mode]
            summary[mode][v] = {"conditions": len(selected), "whole_actions_exact": sum(r["whole_action_sequence_exact"] for r in selected),
                "original_first_error_correct": sum(r["original_first_error_correct"] for r in selected),
                "shared_action_errors": sum(r["shared_action_errors"] for r in selected),
                "union_action_errors": sum(r["union_action_errors"] for r in selected),
                "earlier_action_errors": sum(r["earlier_action_errors"] for r in selected),
                "output_event_fp": sum(r["output_event_fp"] for r in selected), "output_event_fn": sum(r["output_event_fn"] for r in selected),
                "capacity_evictions": sum(r["capacity_evictions"] for r in selected)}
    main = [r for r in rows if r["variant"] == plan["primary"]]
    verdict = all(r["whole_action_sequence_exact"] and not r["earlier_action_errors"] for r in main)
    summary["primary_development_target_met"] = verdict
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (root / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    save_unit(root / "scores", {"rows.json": rows, "summary.json": summary, "exports.json": {"conditions_sha256": sha(root / "conditions.csv")}})
    progress(root, "scored_pending_review")


def report(root, plan, rows, summary):
    text = ["# E6.4 两步风险与重复保护开发结果", "", "56条新开发预测全部保存，8个已见错误条件、4母网、5边集；没有新训练或真值。主候选预定为two_step_protect，不按结果更换。B至E同母网同边集，target120只在这4起点运行。", ""]
    for mode, title in (("fixed_input", "固定输入"), ("closed_loop", "自主闭环")):
        text += ["## " + title, "", "| 版本 | 原首错纠正 | 完整动作一致 | 共同窗动作差异 | 含尾窗差异 | 更早错误 |", "| --- | --- | --- | --- | --- | --- |"]
        for v, s in summary[mode].items():
            text.append(f"| {v} | {s['original_first_error_correct']}/{s['conditions']} | {s['whole_actions_exact']}/{s['conditions']} | {s['shared_action_errors']} | {s['union_action_errors']} | {s['earlier_action_errors']} |")
        text.append("")
    text += ["## 主候选逐条件", "", "| 条件 | 模式 | 首动作差异窗 | 完整动作一致 | 动作差异含尾窗 | 输出多/漏发 | 容量淘汰 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if r["variant"] == plan["primary"]:
            text.append(f"| {r['label']} | {r['mode']} | {r['first_action_error_window']} | {r['whole_action_sequence_exact']} | {r['union_action_errors']} | {r['output_event_fp']}/{r['output_event_fn']} | {r['capacity_evictions']} |")
    text += ["", "## 判读", "", "主候选开发目标：" + ("达到" if summary["primary_development_target_met"] else "未达到") + "。目标为两种模式各8条件完整动作一致、无更早动作退步。工程复核通过不改写此目标。", "",
        "- capacity20仅提高容量；two_step16只改风险排序；two_step_protect保留旧16项基础集合、额外最多4位并在线重触发。target120整段保护是事后定位参照，不是通用公式。", 
        "- 两步探测是单状态舍弃的无再压缩短程反事实；多状态同时舍弃的相互作用、两步之外风险及未知未来输入没有被保证。", 
        "- 无风险释放需要连续两个完整两步检查，窗口末不因信息不足自动释放；容量淘汰另记，不能等同正常释放。", 
        "- 各版本为诊断统一保存两步探测，即使capacity20不使用第二步；所测时间包含这一仪器开销。不作速度优劣结论。完整原网参照、全部事件和矩阵仍存在。", 
        "- 主候选的隐藏电位最多20项，另有128长度布尔活动数组与uint8计数器共256字节管理信息；这不是总内存。额外4位不挤原16项，不能称标准K16。", 
        "- 固定输入按已记录真值刺激重放；自主闭环只取得当前观测并由自己的动作推进环境。完整动作匹配也不等于隐藏连续状态精确。", 
        "- 已见8个错误条件用于开发，不能据此称256条件全面回归或未见检验完成。原E6.2未通过判定保留，未自动追加运行。", "",
        "逐条状态、风险、触发、释放与淘汰见trajectories；评分见conditions.csv及scores；独立保存后重建与环境复算见reviews和delivery。", ""]
    (root / "interpretation_zh.md").write_text("\n".join(text), encoding="utf-8")


def review(root, plan, limit):
    if complete(root / "delivery"):
        return
    rows = read(complete(root / "scores") / "rows.json")
    done = 0
    for entry in plan["trajectories"]:
        parent = root / "reviews" / entry["id"]
        if complete(parent):
            continue
        u = complete(root / "trajectories" / entry["id"])
        p, runtime = arrays(u), read(u / "record.json")["runtime"]
        case = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        w0, wd, initial, encoder, env, _ = load(root, case, entry["mode"])
        checked = check(p, w0, wd, initial, encoder, entry["variant"])
        t = truth(case)
        n = min(len(p["actions"]), len(t["actions"]))
        wrong = [i for i in range(n) if p["actions"][i] != t["actions"][i]]
        row = next(r for r in rows if r["id"] == entry["id"])
        assert row["shared_action_errors"] == len(wrong)
        assert row["union_action_errors"] == len(wrong) + abs(len(p["actions"]) - len(t["actions"]))
        assert row["whole_action_sequence_exact"] == (not wrong and len(p["actions"]) == len(t["actions"]))
        assert row["first_action_error_window"] == (wrong[0] + 1 if wrong else None)
        if checked["max_hidden"] != runtime["max_hidden_retained"] or checked["max_extra"] != runtime["max_extra_hidden"]:
            raise AssertionError("Runtime budget differs")
        ec = environment_check(p, env) if entry["mode"] == "closed_loop" else None
        save_unit(parent, {"review.json": {"passed": True, "reconstruction": checked, "environment": ec,
            "independent_action_recount": True, "trajectory_sha256": sha(u / "completion.json")}})
        done += 1
        progress(root, "independent_review", reviewed=len(list((root / "reviews").glob("*/attempt_*/completion.json"))))
        print("two-step reviewed " + entry["id"], flush=True)
        if limit is not None and done >= limit:
            break
    if any(complete(root / "reviews" / e["id"]) is None for e in plan["trajectories"]):
        return
    verify(root, historical=True)
    cp = read(complete(root / "checkpoint") / "checkpoint.json")
    for name, expected in cp["records"].items():
        assert sha(root / name) == expected
    tokens = {read(complete(root / "trajectories" / e["id"]) / "record.json")["process_token"] for e in plan["trajectories"]}
    assert len(tokens) >= 2
    summary = read(complete(root / "scores") / "summary.json")
    report(root, plan, rows, summary)
    assert sha(root / "conditions.csv") == read(complete(root / "scores") / "exports.json")["conditions_sha256"]
    rr = [read(complete(root / "reviews" / e["id"]) / "review.json") for e in plan["trajectories"]]
    d = save_unit(root / "delivery", {"verification.json": {"passed": True, "predictions": 56, "reconstructions": 56,
        "reused_controls": 32, "ticks": sum(r["reconstruction"]["ticks"] for r in rr),
        "environment_transitions": sum(r["environment"]["transitions"] for r in rr if r["environment"]),
        "environment_max_residual": max(r["environment"]["max_residual"] for r in rr if r["environment"]),
        "checkpoint_unchanged": True, "cross_process_continuation": True,
        "primary_development_target_met": summary["primary_development_target_met"], "new_training_or_truth": False,
        "report_sha256": sha(root / "interpretation_zh.md"), "csv_sha256": sha(root / "conditions.csv"), "created_utc": now()}})
    progress(root, "completed_independently_verified", delivery_sha256=sha(d / "completion.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run", "checkpoint", "score", "review", "verify"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        from . import test_model
        from ..e6_state_restoration import test_restore
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_model, test_restore))
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise AssertionError(stream.getvalue())
        print(prepare({"passed": True, "tests": result.testsRun, "output": stream.getvalue()}), flush=True)
        return
    root = args.root.resolve()
    with run_lock(root):
        plan = verify(root)
        if args.command == "run":
            work(root, plan, args.limit)
        elif args.command == "checkpoint":
            checkpoint(root)
        elif args.command == "score":
            score(root, plan)
        elif args.command == "review":
            review(root, plan, args.limit)
        else:
            verify(root, historical=True)
            for marker in root.glob("**/completion.json"):
                verify_unit(marker.parent)
            print("All frozen sources and completed units verified", flush=True)


if __name__ == "__main__":
    main()
