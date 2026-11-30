"""Saved-record reconstruction, independent recount, and prespecified decisions."""

import csv
from datetime import datetime
import io
import json
from .storage import (MODELS, MODES, SOURCE, read, sha, save_unit, complete, arrays, receipt,
    now, count, space, progress, verify, permit, case_inputs, truth_unit, encoder, np)
from .run import existing, verify_checkpoint
from ..e6_long_memory.checks import check
from ..e6_sparse_increment.run import exact_record
from ..e6_state_restoration.review import environment_check
from ..e6_joint_holdout.analysis import trajectory_metrics, combine, classify
from ..e6_joint_holdout.review import recount, verify_values


def metric_view(record):
    # Frozen fixed-input forecasts have no environment arrays, unlike old truth.
    return {**record, "terminated": record.get("terminated", np.asarray([], dtype=bool))}


def decisions(plan, summary, rows):
    q, out = plan["gate"], {}
    for model in MODELS:
        f, c = (summary["by_model"][model][mode] for mode in MODES)
        closed = [r for r in rows if r["model"] == model and r["mode"] == "closed_loop"]
        failure_parents = {r["network_seed"] for r in closed if r["true_physical_end"]}
        nonfailure_parents = {r["network_seed"] for r in closed if not r["true_physical_end"]}
        coverage = c["actual_physical_failures"] >= q["actual_failures_min"] and len(failure_parents) >= q["failure_parent_networks_min"]
        coverage = coverage and c["actual_nonfailures"] >= q["actual_nonfailures_min"] and len(nonfailure_parents) >= q["nonfailure_parent_networks_min"]
        rates = [f["output_events"][r] for r in ("precision", "recall")]
        by_parent = [summary["by_network"][str(s)][model] for s in plan["network_seeds"]]
        checks = {"engineering": summary["engineering_passed"],
            "fixed_output_signed_event_precision_recall": None if any(v is None for v in rates) else all(v >= q["fixed_output_precision_recall_min"] for v in rates),
            "closed_whole_action_sequences": c["whole_action_sequence_exact_fraction"] >= q["closed_whole_actions_min"],
            "closed_normalized_loss_mae": c["loss_absolute_error"] <= q["closed_loss_mae_max"],
            "every_parent_whole_action_sequences": all(v["whole_action_sequence_exact_fraction"] >= q["per_network_whole_actions_min"] for v in by_parent),
            "every_parent_normalized_loss_mae": all(v["loss_absolute_error"] <= q["per_network_loss_mae_max"] for v in by_parent),
            "physical_failure_misses": c["physical_failure_misses"] <= q["failure_misses_max"],
            "physical_failure_false_alarms": c["physical_failure_false_alarms"] <= q["failure_false_alarms_max"],
            "failure_and_nonfailure_coverage": True if coverage else None}
        repairs = [r for r in closed if r["case_id"] in plan["required_repaired_closed_cases"]]
        if plan["phase"] == "regression" and model == plan["primary_model"]:
            assert len(repairs) == 8
            checks["eight_known_repaired_closed_sequences"] = all(r["whole_action_sequence_exact"] for r in repairs)
        out[model] = {"status": classify(checks), "checks": checks,
            "role": "primary" if model == plan["primary_model"] else "comparison",
            "failure_parent_networks": len(failure_parents), "nonfailure_parent_networks": len(nonfailure_parents),
            "worst_parent_whole_action_fraction": min(v["whole_action_sequence_exact_fraction"] for v in by_parent),
            "worst_parent_loss_mae": max(v["loss_absolute_error"] for v in by_parent)}
    return {"primary_model": plan["primary_model"], "primary_status": out[plan["primary_model"]]["status"],
        "models": out, "scope": plan["test_scope"], "phase": plan["phase"], "no_post_test_model_selection": True,
        "new_training": 0, "independent_review_still_required": False}


def report(root, phase, plan, summary, verdict):
    lines = ["# E6.6 " + ("原256条件完整回归" if phase == "regression" else "新边集与新起点检验"), "",
        "主模型memory_rebuild预先冻结，long20与long36为对照；本轮不依据结果改规则、选模型或追加训练。",
        "本阶段1728条正式预测均为重新计算；非零条件256配对（固定输入/自主闭环），另64条零删除。",
        ("真值复用E6.2全部576条，为已见条件回归；固定输入为原登记最多20窗，而非E6.5受扰闭环完整输入。" if phase == "regression" else
         "新576条真值在1728条正式预测及6条重复全部封存后才运行；32原网回合单列。新完整边集与新回合起点仍来自8个已见母网。"), "",
        "| 模型 | 闭环整条动作一致 | 共同窗动作差异 | 损失MAE | 物理失败漏报/误报 | 固定输出变化精确率/召回率 |",
        "| --- | --- | --- | --- | --- | --- |"]
    fmt = lambda v: "无分母" if v is None else f"{v:.6f}"
    for m in MODELS:
        f, c = (summary["by_model"][m][mode] for mode in MODES)
        lines.append(f"| {m} | {c['whole_action_sequence_exact_conditions']}/{c['conditions']} | {c['action_error_windows']} | "
            f"{fmt(c['loss_absolute_error'])} | {c['physical_failure_misses']}/{c['physical_failure_false_alarms']} | "
            f"{fmt(f['output_events']['precision'])}/{fmt(f['output_events']['recall'])} |")
    lines += ["", "## 预定判读", "", "主模型：" + verdict["primary_status"] + "。"]
    for name, value in verdict["models"][MODELS[0]]["checks"].items():
        lines.append(f"- {name}：{'未充分检验' if value is None else '通过' if value else '未通过'}")
    lines += ["", "## 主模型分网结果", "", "| 母网 | 完整动作一致 | 损失MAE | 失败漏报/误报 |",
              "| --- | --- | --- | --- |"]
    for seed in plan["network_seeds"]:
        c = summary["by_network"][str(seed)][MODELS[0]]
        lines.append(f"| {seed} | {c['whole_action_sequence_exact_conditions']}/{c['conditions']} | {fmt(c['loss_absolute_error'])} | {c['physical_failure_misses']}/{c['physical_failure_false_alarms']} |")
    lines += ["", "## 准确性的层次", "",
        "完整动作一致要求动作序列及终止时长同时一致；不能以失败类别正确替代过程准确。固定输入事件比较相对零删除的有符号改变，闭环事件在完整联合时长上比较实际发放；输入分离后的活动也包含环境反馈。逐条件连续电位误差、输出计数、隐藏事件与容量信息保留在conditions.csv。",
        "主模型最多20显式+16互斥带符号残留，long36匹配隐藏电位标量容量；完整原网参照、事件、矩阵、环境和诊断记录仍存在，不代表总状态仅36项、计算加速或无需递推。对照同样准确时，不能把收益独占归因于记忆。",
        "256分支是重复边集和起点，不是256独立母网络；本阶段均为8个已见M1网络，不能替代另一批母网、M2或跨任务验证。", "",
        "## 工程复核", "", "1728条保存记录均独立重建，1536行非零模型结果和768行闭环损失独立复算；零删除重现、环境转移、来源摘要和跨进程检查点已核验。工程通过与科学门槛分开判读。"]
    if phase == "regression":
        lines += ["", "下一阶段：" + ("回归主模型通过，可按冻结清单释放未见条件检验。" if verdict["primary_status"] == "passed" else
                    "主模型未全部通过，未见条件检验不释放；保存反例，不自动调参或改用对照放行。")]
    else:
        stage = root / phase
        metas = [read(complete(stage / "anchors" / a["id"]) / "anchor.json") for a in plan["anchors"]]
        lines += ["", f"起点回退{sum(m['fallback_used'] for m in metas)}/32；原网回合物理失败{sum(m['original_physical_failure'] for m in metas)}/32，全部保留，未据结果换种子。"]
    return "\n".join(lines) + "\n"


def finalize(root, phase, plan):
    stage = root / phase
    if complete(stage / "delivery"):
        return
    units = [complete(stage / "evaluations" / c["id"]) for c in plan["cases"]]
    assert all(units) and len(units) == 576
    rows = [r for u in units for r in read(u / "rows.json")]
    checks = [r for u in units for r in read(u / "checks.json")]
    assert len(rows) == 1536 and len(checks) == 1728 and all(r["passed"] for r in checks)
    summary = {"engineering_passed": True, "independent_reconstructions": len(checks),
        "by_model": {m: {mode: combine([r for r in rows if r["model"] == m and r["mode"] == mode]) for mode in MODES} for m in MODELS},
        "by_network": {str(s): {m: combine([r for r in rows if r["network_seed"] == s and r["model"] == m and r["mode"] == "closed_loop"])
                                for m in MODELS} for s in plan["network_seeds"]},
        "by_dose": {str(d): {m: {mode: combine([r for r in rows if r["dose"] == d and r["model"] == m and r["mode"] == mode])
                                    for mode in MODES} for m in MODELS} for d in (.01, .05, .1, .2)},
        "by_anchor": {a["id"]: {m: combine([r for r in rows if r["anchor_id"] == a["id"] and r["model"] == m and r["mode"] == "closed_loop"])
                                for m in MODELS} for a in plan["anchors"]}}
    verdict = decisions(plan, summary, rows)
    verify_checkpoint(stage, "predictions")
    if phase == "holdout":
        verify_checkpoint(stage, "truth")
        assert count(stage, "repeats") == 6 and count(stage, "truth") == 576
    verify(root, historical=True)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=True) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    (stage / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    score = save_unit(stage / "scores", {"rows.json": rows, "summary.json": summary, "verdicts.json": verdict})
    (stage / "interpretation_zh.md").write_text(report(root, phase, plan, summary, verdict), encoding="utf-8")
    delivery = save_unit(stage / "delivery", {"verdicts.json": verdict, "verification.json": {
        "passed": True, "formal_predictions": 1728, "independent_reconstructions": 1728,
        "independent_nonzero_model_rows": 1536, "independent_closed_loss_rows": 768,
        "reconstruction_ticks": sum(r["reconstruction"]["ticks"] for r in checks),
        "environment_transitions": sum(r["environment"]["transitions"] for r in checks if r["environment"]),
        "environment_max_residual": max(r["environment"]["max_residual"] for r in checks if r["environment"]),
        "evaluations": [{"id": c["id"], **receipt(u, stage)} for c, u in zip(plan["cases"], units)],
        "scores": receipt(score, stage), "csv_sha256": sha(stage / "conditions.csv"),
        "report_sha256": sha(stage / "interpretation_zh.md"), "created_utc": now()}})
    progress(root, phase, "completed_and_independently_verified", primary_status=verdict["primary_status"], delivery=receipt(delivery, stage))


def analyze(root, phase, plan, limit):
    permit(root, phase)
    stage = root / phase
    if complete(stage / "delivery"):
        return
    pg = complete(stage / "prediction_gate")
    assert pg is not None
    seal_time = datetime.fromisoformat(read(pg / "gate.json")["created_utc"])
    if phase == "holdout":
        assert complete(stage / "truth_gate") is not None
    zeros = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    enc, produced = encoder(root), 0
    for c in plan["cases"]:
        parent = stage / "evaluations" / c["id"]
        if existing(parent):
            continue
        space(root)
        tu = truth_unit(root, phase, c)
        t = arrays(tu)
        if phase == "holdout":
            tm = read(tu / "truth.json")
            assert tm["case"] == c and datetime.fromisoformat(tm["created_utc"]) >= seal_time
            assert tm["prediction_gate_sha256"] == sha(pg / "completion.json")
        z = zeros[c["anchor_id"], c["mode"]]
        base = arrays(truth_unit(root, phase, z))
        raw, initial, env, _ = case_inputs(root, phase, plan, c)
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        rows, verified = [], []
        for model in MODELS:
            u = complete(stage / "predictions" / (c["id"] + "__" + model))
            p, meta = arrays(u), read(u / "prediction.json")
            assert meta["case"] == c and meta["model"] == model and meta["new_truth_count_when_saved"] == 0
            assert datetime.fromisoformat(meta["created_utc"]) <= seal_time
            quality = check(p, raw["w0"], raw["wd"], initial, enc, model)
            for key in ("max_hidden_retained", "max_extra_hidden", "max_core_entries", "max_memory_entries", "max_hidden_information_entries"):
                assert quality[key] == meta["runtime"][key]
            ec = environment_check(p, env) if c["mode"] == "closed_loop" else None
            exact = True
            try:
                exact_record(p, t, c["mode"])
            except AssertionError:
                exact = False
            if not c["deletion_count"]:
                assert exact, "Zero deletion must reproduce native dynamics and environment"
            else:
                bp = arrays(complete(stage / "predictions" / (z["id"] + "__" + model)))
                exact_record(bp, base, c["mode"])
                closed = c["mode"] == "closed_loop"
                tl, pl = (len(base["actions"]) - len(t["actions"])) / horizon, (len(bp["actions"]) - len(p["actions"])) / horizon
                n = min(len(p["actions"]), len(t["actions"]))
                row = {"case_id": c["id"], "network_seed": c["network_seed"], "anchor_id": c["anchor_id"],
                    "episode_seed": c["episode_seed"], "variant_id": c["variant_id"], "mode": c["mode"], "model": model,
                    "dose": c["dose"], "deletion_count": c["deletion_count"], **trajectory_metrics(metric_view(p), t, base, c["mode"]),
                    "full_trajectory_exact": exact, "true_loss": tl if closed else None, "predicted_loss": pl if closed else None,
                    "loss_absolute_error": abs(tl - pl) if closed else None, "no_change_loss_absolute_error": abs(tl) if closed else None,
                    "TD_absolute_error": abs(len(t["actions"]) - len(p["actions"])) if closed else None, "remaining_horizon": horizon,
                    "output_pre_max_error": float(np.abs(p["dense_v_pre"][:n, :, -2:] - t["dense_v_pre"][:n, :, -2:]).max()),
                    "hidden_pre_max_error": float(np.abs(p["dense_v_pre"][:n, :, 8:126] - t["dense_v_pre"][:n, :, 8:126]).max()),
                    **meta["runtime"]}
                independent = recount(metric_view(p), t, base, c["mode"], horizon)
                verify_values(row, independent)
                rows.append(row)
            verified.append({"model": model, "passed": True, "reconstruction": quality, "environment": ec,
                "independent_action_event_recount": bool(c["deletion_count"]), "full_trajectory_exact": exact,
                "prediction": receipt(u, stage), "truth_completion_sha256": sha(tu / "completion.json")})
        save_unit(parent, {"rows.json": rows, "checks.json": verified})
        produced += 1
        progress(root, phase, "independent_reconstruction_and_scoring", last_completed=c["id"])
        print(f"{phase} reviewed {count(stage, 'evaluations')}/576", flush=True)
        if limit is not None and produced >= limit:
            return
    finalize(root, phase, plan)
