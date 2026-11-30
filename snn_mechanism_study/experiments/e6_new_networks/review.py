"""Independent saved-record recount and per-parent report."""

from snn_mechanism_study.experiments.e6_joint_holdout.review import recount, verify_values
from .storage import (MODELS, arrays, complete, read, sha, receipt, save_unit, verify_unit, progress, now)


def report(root, plan, summary, verdict):
    lines = ["# 新母网络检验结果", "", "本轮训练、选网、筛查及验证按冻结方案完成；8个新合格M1母网络未用于公式开发，编码器与预测规则未重新拟合。",
        "1728预测在验证真值0时全部封存，随后完成576真值、32原网准备回合、全部保存后重建及独立复算。", "",
        "| 模型 | 完整闭环动作一致 | 动作差异 | 损失MAE | 失败漏报/误报 | 固定输出事件P/R |",
        "| --- | --- | --- | --- | --- | --- |"]
    def rate(x):
        return "无分母" if x is None else f"{x:.6f}"
    for m, label in (("risk16", "改进K16（主）"), ("original_k16", "原K16"), ("magnitude32", "K32")):
        c, f = summary["by_model"][m]["closed_loop"], summary["by_model"][m]["fixed_input"]
        lines.append(f"| {label} | {c['whole_action_sequence_exact_conditions']}/{c['conditions']} | {c['action_error_windows']} | "
            f"{c['loss_absolute_error']:.6f} | {c['physical_failure_misses']}/{c['physical_failure_false_alarms']} | "
            f"{rate(f['output_events']['precision'])}/{rate(f['output_events']['recall'])} |")
    lines.extend(["", "主模型冻结门槛判定：" + verdict["primary_status"] + "。", "",
        "## 每个新母网络", "", "| 进化种子 | 筛查均值 | 完整动作一致 | 损失MAE | 失败漏报/误报 |",
        "| --- | --- | --- | --- | --- |"])
    for n in plan["networks"]:
        s = n["network_seed"]
        c = summary["by_network"][str(s)]["risk16"]
        lines.append(f"| {s} | {n['screen_mean']:.2f} | {c['whole_action_sequence_exact_conditions']}/{c['conditions']} | "
            f"{c['loss_absolute_error']:.6f} | {c['physical_failure_misses']}/{c['physical_failure_false_alarms']} |")
    q = verdict["models"]["risk16"]
    lo, hi = q["network_behavior_clopper_pearson_95"]
    lines.extend(["", f"符合预定每网两项行为门槛的网络为{q['networks_meeting_behavior_gate']}/8；二项95%区间[{lo:.4f}, {hi:.4f}]。母网是独立单位，删边与起点分支不是新增母网。此区间只在同一独立训练/筛查流程和固定环境条件的解释下使用，不是任意SNN适用率。", "", "## 过程与结局分开", ""])
    for mode, label in (("fixed_input", "固定输入的有符号改变"), ("closed_loop", "自主闭环的直接发放")):
        r = summary["by_model"]["risk16"][mode]
        o, h = r["output_events"], r["hidden_events"]
        lines.append(f"- {label}：输出TP/FP/FN={o['tp']}/{o['fp']}/{o['fn']}；隐藏TP/FP/FN={h['tp']}/{h['fp']}/{h['fn']}；输出阈值前电位MAE={r['output_pre_mae']:.8g}。")
    closed = summary["by_model"]["risk16"]["closed_loop"]
    lines.extend(["", f"实际物理失败{closed['actual_physical_failures']}个、未物理失败{closed['actual_nonfailures']}个。原网背景失败与起点回退保留在原始表，不将所有物理失败称为删边新增失败。",
        "闭环动作分离后的活动差异包含环境反馈；完整动作或终局一致也不自动代表全部内部电位精确。", "",
        "## 审核与范围", "", "全1728预测按冻结规则重建；独立实现复算1536非零事件/动作和768闭环损失，来源、零删除、6条重复、跨进程完成回执及导出摘要核验通过。未按预测结果换网、改模型或追加样本。",
        "本次检验同一M1架构/任务和训练流程的新合格母网络，不包含新任务、M2、不同规模SNN或整体加速证明。新数据后续若用于修订，应转为开发资料另留测试。",
        "K指额外隐藏电位修正，完整原网参照、事件、矩阵、环境及诊断仍计入成本。计时含数值与内存记录，不含随后压缩写盘。"])
    return "\n".join(lines) + "\n"


def review(root, plan, limit=None):
    scores = complete(root / "scores")
    if scores is None:
        raise AssertionError("Scores must be sealed before independent recount")
    if complete(root / "delivery"):
        return
    rows = read(scores / "rows.json")
    index = {(r["case_id"], r["model"]): r for r in rows}
    zeros = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    produced = 0
    cases = [c for c in plan["cases"] if c["deletion_count"]]
    for case in cases:
        if complete(root / "independent_cases" / case["id"]):
            continue
        actual = arrays(complete(root / "truth" / case["id"]))
        base = arrays(complete(root / "truth" / zeros[case["anchor_id"], case["mode"]]["id"]))
        env = read(complete(root / "anchors" / case["anchor_id"]) / "environment.json")
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        checks = []
        for model in MODELS:
            pred = arrays(complete(root / "predictions" / (case["id"] + "__" + model)))
            independent = recount(pred, actual, base, case["mode"], horizon)
            verify_values(index[case["id"], model], independent)
            checks.append({"model": model, "independent": independent, "passed": True})
        save_unit(root / "independent_cases" / case["id"], {"check.json": {"case_id": case["id"], "checks": checks, "passed": True}})
        produced += 1
        done = len(list((root / "independent_cases").glob("*/attempt_*/completion.json")))
        progress(root, "independent_review", independently_reviewed_cases=done)
        print(f"new-parent independent review {done}/512", flush=True)
        if limit is not None and produced >= limit and done < 512:
            return
    if len(cases) != 512:
        raise AssertionError("Independent case budget differs")
    for path in root.glob("**/completion.json"):
        if "execution_sources" not in path.parts:
            verify_unit(path.parent)
    from .run import verify_checkpoints
    verify_checkpoints(root)
    summary, verdict = read(scores / "summary.json"), read(scores / "verdicts.json")
    text = report(root, plan, summary, verdict)
    (root / "interpretation_zh.md").write_text(text, encoding="utf-8")
    unit = save_unit(root / "delivery", {"verification.json": {"passed": True, "independent_model_rows": 1536,
        "independent_closed_loss_rows": 768, "score_reference": receipt(scores, root),
        "independent_cases": [{"id": c["id"], **receipt(complete(root / "independent_cases" / c["id"]), root)} for c in cases],
        "report_sha256": sha(root / "interpretation_zh.md"), "conditions_csv_sha256": sha(root / "conditions.csv"), "created_utc": now()},
        "verdicts.json": {**verdict, "independent_review_still_required": False}})
    progress(root, "completed_and_independently_verified", primary_status=verdict["primary_status"],
             delivery=receipt(unit, root), independently_reviewed_cases=512)
