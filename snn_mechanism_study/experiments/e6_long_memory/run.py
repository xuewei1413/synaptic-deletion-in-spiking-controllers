"""Execute the authorized 64 forecasts, then score and independently reconstruct."""

import argparse
import csv
import io
import os
from pathlib import Path
import unittest
import numpy as np
from ..e0_m1.full_io import run_lock
from ..e6_state_restoration.review import environment_check
from ..e6_two_step.run import metrics as previous_metrics
from .storage import (read, sha, write_json, complete, save_unit, verify_unit, arrays, load, truth,
    now, space, prepare, verify, progress, TOKEN)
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
    produced = 0
    for entry in plan["trajectories"]:
        parent = root / "trajectories" / entry["id"]
        if complete(parent):
            continue
        space(root)
        case = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        w0, wd, v, encoder, env, replay = load(root, case, entry["mode"])
        data, runtime = rollout(w0, wd, v, encoder, env, entry["variant"], entry["mode"], replay)
        assert not runtime["oracle_neural_state"]
        np.testing.assert_array_equal(data["dense_v_pre"] >= .4, data["dense_spikes"])
        np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
        assert runtime["max_hidden_information_entries"] <= (20 if entry["variant"] == "long20" else 36)
        save_unit(parent, {"record.json": {"entry": entry, "runtime": runtime,
            "process_token": TOKEN, "pid": os.getpid(), "created_utc": now()}}, data)
        produced += 1
        progress(root, "running_predictions", last_completed=entry["id"])
        print("long memory saved " + entry["id"], flush=True)
        if limit is not None and produced >= limit:
            break


def metrics(p, t, entry, case, runtime):
    row = previous_metrics(p, t, entry, case, runtime)
    row["memory_new_entries"] = row.pop("trigger_events")
    row["memory_leaving_entries"] = row.pop("normal_releases")
    row["memory_pruned_entries"] = row.pop("capacity_evictions")
    row.update(memory_invalidations=int(p["memory_invalidated"].sum()), memory_resets=int(p["memory_reset"].sum()),
        memory_transfers=int(p["memory_transferred"].sum()), max_core_entries=runtime["max_core_entries"],
        max_memory_entries=runtime["max_memory_entries"], max_hidden_information_entries=runtime["max_hidden_information_entries"])
    return row


def score(root, plan):
    if complete(root / "scores"):
        return
    if any(complete(root / "trajectories" / e["id"]) is None for e in plan["trajectories"]):
        raise AssertionError("All 64 predictions must be saved before scoring")
    rows = []
    for entry in plan["trajectories"]:
        unit = complete(root / "trajectories" / entry["id"])
        c = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        rows.append(metrics(arrays(unit), truth(c), entry, c, read(unit / "record.json")["runtime"]))
    summary = {}
    for mode in ("fixed_input", "closed_loop"):
        summary[mode] = {}
        for variant in ("long20", "memory_rank", "memory_rebuild", "long36"):
            selected = [r for r in rows if r["mode"] == mode and r["variant"] == variant]
            summary[mode][variant] = {"conditions": len(selected),
                "whole_actions_exact": sum(r["whole_action_sequence_exact"] for r in selected),
                "original_first_error_correct": sum(r["original_first_error_correct"] for r in selected),
                "shared_action_errors": sum(r["shared_action_errors"] for r in selected),
                "union_action_errors": sum(r["union_action_errors"] for r in selected),
                "earlier_action_errors": sum(r["earlier_action_errors"] for r in selected),
                "output_event_fp": sum(r["output_event_fp"] for r in selected), "output_event_fn": sum(r["output_event_fn"] for r in selected),
                "memory_invalidations": sum(r["memory_invalidations"] for r in selected),
                "physical_category_errors": sum(r["true_physical_end"] != r["predicted_physical_end"] for r in selected) if mode == "closed_loop" else None}
    summary["primary_development_target_met"] = all(r["whole_action_sequence_exact"] and not r["earlier_action_errors"] for r in rows if r["variant"] == plan["primary"])
    for c in plan["conditions"]:
        for variant in ("long20", "memory_rank", "memory_rebuild", "long36"):
            f, z = (next(r for r in rows if r["label"] == c["label"] and r["variant"] == variant and r["mode"] == m) for m in ("fixed_input", "closed_loop"))
            if f["whole_action_sequence_exact"] and not z["whole_action_sequence_exact"]:
                raise AssertionError("Fixed-exact but closed-inexact paired deterministic run")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (root / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    save_unit(root / "scores", {"rows.json": rows, "summary.json": summary,
        "exports.json": {"csv_sha256": sha(root / "conditions.csv")}})
    progress(root, "scored_pending_independent_review")


def report(root, plan, rows, summary):
    text = ["# E6.5 长时程与带符号记忆开发结果", "", "64条开发预测完成，全部使用A至H已见错误条件（4母网、5边集）；无新训练、母网或真值。主memory_rebuild预先指定，不按成绩更换。B至E来自同网同边集，不能视为4独立母网。", ""]
    for mode, title in (("fixed_input", "固定输入"), ("closed_loop", "自主闭环")):
        text += ["## " + title, "", "| 版本 | 原首错纠正 | 完整动作一致 | 共同窗动作差异 | 含尾窗差异 | 输出多/漏发 |", "| --- | --- | --- | --- | --- | --- |"]
        for v, s in summary[mode].items():
            text.append(f"| {v} | {s['original_first_error_correct']}/8 | {s['whole_actions_exact']}/8 | {s['shared_action_errors']} | {s['union_action_errors']} | {s['output_event_fp']}/{s['output_event_fn']} |")
        text.append("")
    text += ["## 主候选逐条件", "", "| 条件 | 模式 | 首动作偏差窗 | 完整动作一致 | 含尾窗动作差异 | 最多显式+记忆项 |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if r["variant"] == plan["primary"]:
            text.append(f"| {r['label']} | {r['mode']} | {r['first_action_error_window']} | {r['whole_action_sequence_exact']} | {r['union_action_errors']} | {r['max_core_entries']}+{r['max_memory_entries']} |")
    text += ["", "## 判读", "", "主开发目标：" + ("达到" if summary["primary_development_target_met"] else "未达到") + "。要求两模式各8/8完整动作一致、没有更早动作错误；独立工程复核通过不等于科学目标达到。", "",
        "- long20/long36只保留显式电位；memory_rank的16项带符号历史只影响排序、不改变本步发放；主memory_rebuild在发放前重建状态，缓存与20项显式位置互斥，最多36项隐藏电位信息。", 
        "- 主缓存是自身估计的电位修正，不是真实误差；转入显式时不重复叠加，复位后重记账。仅排序的条件历史在影子/实际发放不同时失效并清除，invalidations单列。", 
        "- 前看最多16步且不跨未知输入窗口。共享电流只用于单候选首次发放差异之前，不是后续完整反事实轨迹或多点同时舍弃的充分描述。", 
        "- 36项容量对照与主具有相同隐藏标量上限；若成绩相同，不能把改善独占归因为历史记忆。核心/缓存/索引/暂存、完整原网参照和全部事件都计成本，不称总内存仅K20或计算加速。", 
        "- 本轮仍是已见错误条件开发，不是全256旧条件回归或新样本验证。完整动作正确也不能替代输出事件、隐藏状态及连续电位准确性。", 
        "- 未自动调参、加位、延长步数或追加真值。旧E6.2/E6.4报告与主判定不改变。", "",
        "详细记录见conditions.csv、scores、trajectories、reviews及delivery。", ""]
    (root / "interpretation_zh.md").write_text("\n".join(text), encoding="utf-8")


def review(root, plan, limit):
    if complete(root / "delivery"):
        return
    rows = read(complete(root / "scores") / "rows.json")
    produced = 0
    for entry in plan["trajectories"]:
        parent = root / "reviews" / entry["id"]
        if complete(parent):
            continue
        u = complete(root / "trajectories" / entry["id"])
        p, runtime = arrays(u), read(u / "record.json")["runtime"]
        c = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        w0, wd, initial, encoder, env, _ = load(root, c, entry["mode"])
        checked = check(p, w0, wd, initial, encoder, entry["variant"])
        for name in ("max_hidden_retained", "max_extra_hidden", "max_core_entries", "max_memory_entries", "max_hidden_information_entries"):
            assert checked[name] == runtime[name]
        t, row = truth(c), next(r for r in rows if r["id"] == entry["id"])
        pn, tn = len(p["actions"]), len(t["actions"])
        n = min(pn, tn)
        bad = np.flatnonzero(p["actions"][:n] != t["actions"][:n])
        assert row["shared_action_errors"] == len(bad)
        assert row["union_action_errors"] == len(bad) + abs(pn - tn)
        assert row["whole_action_sequence_exact"] == (pn == tn and not len(bad))
        assert row["first_action_error_window"] == (int(bad[0] + 1) if len(bad) else None)
        es = p["dense_spikes"][:n].astype(int) - t["dense_spikes"][:n].astype(int)
        for name, lo, hi in (("output", 126, 128), ("hidden", 8, 126)):
            assert row[name + "_event_fp"] == int((es[:, :, lo:hi] > 0).sum())
            assert row[name + "_event_fn"] == int((es[:, :, lo:hi] < 0).sum())
        assert row["memory_invalidations"] == int(p["memory_invalidated"].sum())
        ec = environment_check(p, env) if entry["mode"] == "closed_loop" else None
        save_unit(parent, {"review.json": {"passed": True, "reconstruction": checked, "environment": ec,
            "independent_action_event_metrics": True, "trajectory_sha256": sha(u / "completion.json")}})
        produced += 1
        progress(root, "independent_review", reviewed=len(list((root / "reviews").glob("*/attempt_*/completion.json"))))
        print("long memory reviewed " + entry["id"], flush=True)
        if limit is not None and produced >= limit:
            break
    if any(complete(root / "reviews" / e["id"]) is None for e in plan["trajectories"]):
        return
    verify(root, historical=True)
    cp = read(complete(root / "checkpoint") / "checkpoint.json")
    for name, expected in cp["records"].items():
        assert sha(root / name) == expected
    assert len({read(complete(root / "trajectories" / e["id"]) / "record.json")["process_token"] for e in plan["trajectories"]}) >= 2
    summary = read(complete(root / "scores") / "summary.json")
    report(root, plan, rows, summary)
    assert sha(root / "conditions.csv") == read(complete(root / "scores") / "exports.json")["csv_sha256"]
    checks = [read(complete(root / "reviews" / e["id"]) / "review.json") for e in plan["trajectories"]]
    d = save_unit(root / "delivery", {"verification.json": {"passed": True, "predictions": 64,
        "independent_reconstructions": 64, "reused_controls": 32,
        "ticks": sum(r["reconstruction"]["ticks"] for r in checks),
        "environment_transitions": sum(r["environment"]["transitions"] for r in checks if r["environment"]),
        "environment_max_residual": max(r["environment"]["max_residual"] for r in checks if r["environment"]),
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
        from ..e6_two_step import test_model as previous_tests
        from ..e6_state_restoration import test_restore
        suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_model, previous_tests, test_restore))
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
            print("Frozen sources and all completed units verified", flush=True)


if __name__ == "__main__":
    main()
