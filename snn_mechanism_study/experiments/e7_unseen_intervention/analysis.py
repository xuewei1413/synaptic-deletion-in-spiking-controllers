"""Frozen outcome scoring, signed counterfactual increments and stratified reports."""

import csv
from functools import lru_cache
import io
from pathlib import Path
import numpy as np
from .storage import (MODELS, complete, read, sha, arrays, receipt, save_unit, now, verify,
                      validate_gate, progress)


@lru_cache(maxsize=24)
def brief(root_text, kind, cid):
    unit = complete(Path(root_text) / kind / cid)
    with np.load(unit / "curves.npz", allow_pickle=False) as z:
        result = {k: z[k] for k in ("observations", "actions")}
        result["counts"] = z["counts"][:, -2:]
        result["spikes"] = z["dense_spikes"][:, :, -2:]
        result["failure"] = bool(z["terminated"].any()) if "terminated" in z else None
    return result


def score_one(p, t):
    pn, tn = len(p["actions"]), len(t["actions"])
    n = min(pn, tn)
    wrong = np.flatnonzero(p["actions"][:n] != t["actions"][:n])
    obs_equal = np.all(p["observations"][:n] == t["observations"][:n], axis=1)
    split = np.flatnonzero(~obs_equal)
    prefix = int(split[0]) if len(split) else n
    return {"prediction_windows": pn, "truth_windows": tn, "whole_actions_exact": pn == tn and len(wrong) == 0,
        "shared_action_errors": len(wrong), "union_action_errors": len(wrong) + abs(pn - tn),
        "first_action_error": int(wrong[0] + 1) if len(wrong) else None,
        "same_input_prefix_windows": prefix, "same_input_prefix_action_errors": int(np.count_nonzero(wrong < prefix)),
        "whole_output_spikes_exact": pn == tn and np.array_equal(p["spikes"], t["spikes"]),
        "whole_output_counts_exact": pn == tn and np.array_equal(p["counts"], t["counts"]),
        "shared_output_event_errors": int(np.count_nonzero(p["spikes"][:n] != t["spikes"][:n])),
        "shared_output_count_mae": float(np.abs(p["counts"][:n] - t["counts"][:n]).mean()),
        "predicted_failure": p["failure"], "true_failure": t["failure"], "failure_class_exact": p["failure"] == t["failure"]}


def signed_events(p, p0, t, t0):
    dp = p["spikes"].astype(np.int8) - p0["spikes"].astype(np.int8)
    dt = t["spikes"].astype(np.int8) - t0["spikes"].astype(np.int8)
    correct = (dp == dt) & (dp != 0)
    return {"signed_event_tp": int(correct.sum()), "signed_event_fp": int(((dp != 0) & ~correct).sum()),
        "signed_event_fn": int(((dt != 0) & ~correct).sum()),
        "whole_signed_event_increment_exact": bool(np.array_equal(dp, dt))}


def aggregate(rows):
    assert rows
    return {"n": len(rows), "whole_actions_exact": sum(r["whole_actions_exact"] for r in rows),
        "whole_output_spikes_exact": sum(r["whole_output_spikes_exact"] for r in rows),
        "whole_output_counts_exact": sum(r["whole_output_counts_exact"] for r in rows),
        "shared_action_errors": sum(r["shared_action_errors"] for r in rows),
        "union_action_errors": sum(r["union_action_errors"] for r in rows),
        "failure_class_exact": sum(r["failure_class_exact"] for r in rows),
        "failure_true": sum(bool(r["true_failure"]) for r in rows),
        "failure_missed": sum(bool(r["true_failure"]) and not r["predicted_failure"] for r in rows),
        "failure_false_alarm": sum(not r["true_failure"] and bool(r["predicted_failure"]) for r in rows),
        "loss_mae": float(np.mean([r["loss_error"] for r in rows])) if "loss_error" in rows[0] else None}


def finalize(root, plan):
    if complete(root / "delivery"):
        return
    validate_gate(root, "prediction_gate", 1200)
    validate_gate(root, "zero_gate", 80)
    validate_gate(root, "truth_gate", 400)
    verify(root, historical=True)
    gate_time = read(complete(root / "prediction_gate") / "gate.json")["created_utc"]
    earliest_truth = min(read(complete(root / "truth" / c["id"]) / "truth.json")["created_utc"] for c in plan["cases"])
    assert gate_time < earliest_truth
    zero = {(c["anchor_id"], c["variant_id"], c["mode"]): c["id"] for c in plan["cases"] if not c["operation"]["numerator"]}
    rows = []
    for c in plan["cases"]:
        t = brief(str(root), "truth", c["id"])
        zid = zero[c["anchor_id"], c["variant_id"], c["mode"]]
        t0 = brief(str(root), "truth", zid)
        for model in MODELS:
            cid = c["id"] + "__" + model
            p = brief(str(root), "predictions", cid)
            p0 = brief(str(root), "predictions", zid + "__" + model)
            row = {"case_id": c["id"], "model": model, "network_seed": c["network_seed"],
                "anchor_id": c["anchor_id"], "variant_id": c["variant_id"], "dose": c["dose"],
                "mode": c["mode"], "nonzero": bool(c["operation"]["numerator"]), **c["operation"], **score_one(p, t)}
            # Independent direct recount of the principal whole-trajectory indicator.
            assert row["whole_actions_exact"] == (p["actions"].tolist() == t["actions"].tolist())
            if c["mode"] == "fixed_input":
                row.update(signed_events(p, p0, t, t0))
            else:
                a = next(a for a in plan["anchors"] if a["id"] == c["anchor_id"])
                h = 500 - a["completed_environment_steps"]
                tloss = (len(t0["actions"]) - len(t["actions"])) / h
                ploss = (len(p0["actions"]) - len(p["actions"])) / h
                row.update(true_operation_loss=tloss, predicted_operation_loss=ploss, loss_error=abs(ploss - tloss),
                    baseline_true_failure=t0["failure"], new_true_failure=not t0["failure"] and t["failure"],
                    new_predicted_failure=not p0["failure"] and p["failure"])
            rows.append(row)
    assert len(rows) == 1200
    summary = {"completed": True, "predictions": 1200, "truth": 400, "unseen_nonzero_truth": 320,
        "seen_zero_truth": 80, "models": {}, "prediction_gate_utc": gate_time,
        "earliest_truth_utc": earliest_truth, "all_predictions_sealed_before_truth": True,
        "full_reference_is_engineering_ceiling": True, "seen_mother_networks": 4, "new_training": 0,
        "created_utc": now()}
    for model in MODELS:
        closed = [r for r in rows if r["model"] == model and r["nonzero"] and r["dose"] > 0 and r["mode"] == "closed_loop"]
        fixed = [r for r in rows if r["model"] == model and r["nonzero"] and r["dose"] > 0 and r["mode"] == "fixed_input"]
        assert len(closed) == len(fixed) == 128
        s = aggregate(closed)
        by_parent = {str(seed): aggregate([r for r in closed if r["network_seed"] == seed]) for seed in range(261022100, 261022104)}
        tp, fp, fn = (sum(r["signed_event_" + k] for r in fixed) for k in ("tp", "fp", "fn"))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        failure_recall = 1 - s["failure_missed"] / s["failure_true"] if s["failure_true"] >= 8 else None
        passed = (s["whole_actions_exact"] >= 122 and all(v["whole_actions_exact"] >= 29 for v in by_parent.values())
            and s["failure_class_exact"] >= 122 and s["loss_mae"] <= .02
            and failure_recall is not None and failure_recall >= .9
            and precision is not None and recall is not None and precision >= .95 and recall >= .95)
        summary["models"][model] = {"primary_closed_nonzero_deleted": s, "per_parent": by_parent,
            "fixed_signed_events": {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall},
            "failure_recall": failure_recall, "failure_recall_information_insufficient": failure_recall is None,
            "prespecified_scientific_pass": passed,
            "zero_controls_closed": aggregate([r for r in rows if r["model"] == model and not r["nonzero"] and r["mode"] == "closed_loop"]),
            "all_nonzero_closed": aggregate([r for r in rows if r["model"] == model and r["nonzero"] and r["mode"] == "closed_loop"]),
            "fixed_whole_actions_exact": sum(r["whole_actions_exact"] for r in fixed)}
    text = ["# 未见干预的事前预测结果", "", "1200条预测已在400条本轮真值之前封存并独立重建；其中320条非零干预是未见组合，80条是已见零操作的重现。4母网、起点和结构均已见，没有新增训练。", "",
        "主模型为memory_rebuild；long36为同标量容量对照；full_reference只作完整状态工程参照，不用它替代主模型的科学成绩。", "",
        "## 128个非零删边闭环条件", "", "| 模型 | 完整动作 | 完整输出脉冲 | 失败分类 | 损失MAE | 固定输入带符号事件精度/召回 |", "| --- | --- | --- | --- | --- | --- |"]
    for model, m in summary["models"].items():
        s, e = m["primary_closed_nonzero_deleted"], m["fixed_signed_events"]
        text.append(f"| {model} | {s['whole_actions_exact']}/128 | {s['whole_output_spikes_exact']}/128 | {s['failure_class_exact']}/128 | {s['loss_mae']:.6g} | {e['precision']} / {e['recall']} |")
    main = summary["models"]["memory_rebuild"]
    text += ["", "## 预设判读", "", "主模型整体判定：" + ("达到本轮全部预设标准。" if main["prespecified_scientific_pass"] else "尚未达到本轮全部预设标准，或失败样本不足以评价失败召回。"), "",
        "逐网完整动作：" + "；".join(f"{seed}: {m['whole_actions_exact']}/{m['n']}" for seed, m in main["per_parent"].items()) + "。", "",
        "完整动作、输出发放及终局分类分开报告，不能用终局判对代替过程准确。背景已失败、干预新增失败及改善均保留，详细见conditions.csv。未假设幅度与行为单调，也未用本轮结果调参。", "",
        "本轮只检验这些新操作组合，不代表新母网泛化、连续干预全范围或连续隐藏电位完全准确。完整参照和全事件仍计算，不证明总状态36或计算加速。", ""]
    stream = io.StringIO(newline="")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    (root / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    (root / "completion_zh.md").write_text("\n".join(text), encoding="utf-8")
    analysis = save_unit(root / "analysis", {"rows.json": rows, "summary.json": summary,
        "independent_check.json": {"passed": True, "whole_action_indicators_directly_recounted": 1200,
            "record_gates_reverified": True, "sources_reverified": True}})
    save_unit(root / "delivery", {"delivery.json": {"passed": True, "analysis": receipt(analysis, root),
        "reports": {n: sha(root / n) for n in ("conditions.csv", "completion_zh.md")}, "created_utc": now()}})
    progress(root, "completed")
