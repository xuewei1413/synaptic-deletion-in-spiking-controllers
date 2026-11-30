"""Independent saved-array event/action/lifetime recount, without simulation."""

import numpy as np
from .storage import MODELS, arrays, read, sha, receipt, save_unit, complete, verify_unit, progress, now


def recount_events(pred, truth, base, mode, sl):
    width = sl.stop - sl.start
    extent = max(len(pred["actions"]), len(truth["actions"]))
    p = np.zeros((extent, 20, width), dtype=np.int8)
    t = np.zeros_like(p)
    for value, record in ((p, pred), (t, truth)):
        length = len(record["actions"])
        value[:length] = record["dense_spikes"][:, :, sl]
        if mode == "fixed_input":
            value[:length] -= base["dense_spikes"][:length, :, sl].astype(np.int8)
    tp = int(np.count_nonzero(p * t > 0))
    pc, tc = int(np.count_nonzero(p)), int(np.count_nonzero(t))
    fp, fn = pc - tp, tc - tp
    return {"tp": tp, "fp": fp, "fn": fn, "true": tc, "predicted": pc,
        "precision": tp / pc if pc else None, "recall": tp / tc if tc else None,
        "f1": 2 * tp / (pc + tc) if pc + tc else None}


def recount(pred, truth, base, mode, horizon):
    pa, ta = pred["actions"].tolist(), truth["actions"].tolist()
    bad = [i for i, (p, t) in enumerate(zip(pa, ta)) if p != t]
    common = min(len(pa), len(ta))
    ties = sum(truth["counts"][i, 126] == truth["counts"][i, 127] for i in bad)
    result = {"action_error_windows": len(bad), "common_action_windows": common,
        "action_error": len(bad) / common, "union_action_error": (len(bad) + abs(len(pa) - len(ta))) / max(len(pa), len(ta)),
        "whole_action_sequence_exact": pa == ta, "first_action_error_window": bad[0] + 1 if bad else None,
        "missing_windows": max(0, len(ta) - len(pa)), "extra_windows": max(0, len(pa) - len(ta)),
        "action_errors_on_true_ties": int(ties), "action_errors_on_true_non_ties": len(bad) - int(ties),
        "true_physical_end": True in truth["terminated"].tolist(),
        "predicted_physical_end": True in pred["terminated"].tolist(),
        "output_events": recount_events(pred, truth, base, mode, slice(126, 128)),
        "hidden_events": recount_events(pred, truth, base, mode, slice(8, 126))}
    if mode == "closed_loop":
        result.update(true_loss=(len(base["actions"]) - len(ta)) / horizon,
            predicted_loss=(len(base["actions"]) - len(pa)) / horizon,
            loss_absolute_error=abs(len(pa) - len(ta)) / horizon, TD_absolute_error=abs(len(pa) - len(ta)))
    return result


def verify_values(actual, expected, prefix=""):
    for key, value in expected.items():
        found = actual[key]
        if isinstance(value, dict):
            verify_values(found, value, prefix + key + ".")
        elif isinstance(value, float):
            if found is None or abs(found - value) > 1e-12:
                raise AssertionError("Independent score differs: " + prefix + key)
        elif found != value:
            raise AssertionError("Independent score differs: " + prefix + key)


def report(root, summary, verdict, plan):
    lines = ["# 新边集与新起点联合检验", "", "本轮已完成544条真值、16条原网准备回合和1632条封存预测。",
        "主模型固定为改进K16；原K16与K32为对照，没有按新结果更换主模型。64个新完整删边组合、16个新回合起点仍来自4个已见母网络。", "",
        "| 模型 | 闭环整条动作一致 | 动作差异数 | 配对损失MAE | 失败漏报/误报 | 固定输出事件精确率/召回率 |",
        "| --- | --- | --- | --- | --- | --- |"]
    def rate(v):
        return "无分母" if v is None else f"{v:.6f}"
    for m, label in (("risk16", "改进K16"), ("original_k16", "原K16"), ("magnitude32", "K32")):
        c, f = summary["by_model"][m]["closed_loop"], summary["by_model"][m]["fixed_input"]
        lines.append(f"| {label} | {c['whole_action_sequence_exact_conditions']}/{c['conditions']} | {c['action_error_windows']} | "
            f"{c['loss_absolute_error']:.6f} | {c['physical_failure_misses']}/{c['physical_failure_false_alarms']} | "
            f"{rate(f['output_events']['precision'])}/{rate(f['output_events']['recall'])} |")
    lines.extend(["", "## 预定判读", "", "主模型判定：" + verdict["primary_status"] + "。此判定须结合下面各项，不以终局相同代替过程正确。"])
    for name, value in verdict["models"]["risk16"]["checks"].items():
        lines.append(f"- {name}: {'未充分检验' if value is None else '通过' if value else '未通过'}")
    c = summary["by_model"]["risk16"]["closed_loop"]
    lines.extend(["", f"真实物理失败{c['actual_physical_failures']}个，未物理失败{c['actual_nonfailures']}个。重复边集和起点分支不是独立母网络样本；类别覆盖门槛也不代表已获得窄置信区间。", "",
        "## 分网结果", "", "| 母网 | 整条动作一致 | 损失MAE | 失败漏报/误报 |", "| --- | --- | --- | --- |"])
    for seed, block in summary["by_network"].items():
        x = block["risk16"]
        lines.append(f"| {seed} | {x['whole_action_sequence_exact_conditions']}/{x['conditions']} | {x['loss_absolute_error']:.6f} | {x['physical_failure_misses']}/{x['physical_failure_false_alarms']} |")
    fallback = []
    for a in plan["anchors"]:
        v = read(complete(root / "anchors" / a["id"]) / "anchor.json")
        if v["fallback_used"]:
            fallback.append(f"{a['id']}: {a['requested_step']}→{v['actual_step']}")
    lines.extend(["", "## 覆盖与限制", "", "起点回退：" + ("；".join(fallback) if fallback else "无，16个起点均为预定时点。"),
        "固定输入事件是相对零删除的有符号改变；闭环事件为完整联合时长上的直接发放匹配。闭环动作分开后的活动差异包含环境反馈。",
        "K16/K32指额外隐藏电位修正预算，完整原网参照、事件、矩阵和环境仍需要计算，未证明整体加速。",
        "主模型通过后才讨论新母网络检验；本轮没有自动新增训练。若未通过，保留反例并定位；改版后本批成为开发资料。", "",
        "## 审核", "", "全部预测完成保存后，独立按原生规则重建；零删除、重复、跨进程回执与来源核验通过。独立实现复算1536个非零模型条件的事件/动作和768个闭环损失。原始JSON和逐条件CSV保留完整分层，不删除失败条件。"])
    return "\n".join(lines) + "\n"


def review(root, plan, limit=None):
    scoring = complete(root / "scores")
    if scoring is None:
        raise AssertionError("Scores must be sealed before independent review")
    if complete(root / "delivery"):
        return
    rows = read(scoring / "rows.json")
    index = {(r["case_id"], r["model"]): r for r in rows}
    zeros = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    produced = 0
    nonzero = [c for c in plan["cases"] if c["deletion_count"]]
    for case in nonzero:
        if complete(root / "independent_cases" / case["id"]):
            continue
        truth = arrays(complete(root / "truth" / case["id"]))
        base = arrays(complete(root / "truth" / zeros[case["anchor_id"], case["mode"]]["id"]))
        env = read(complete(root / "anchors" / case["anchor_id"]) / "environment.json")
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        verified = []
        for model in MODELS:
            pred = arrays(complete(root / "predictions" / (case["id"] + "__" + model)))
            independent = recount(pred, truth, base, case["mode"], horizon)
            verify_values(index[case["id"], model], independent)
            verified.append({"model": model, "independent_metrics": independent, "passed": True})
        save_unit(root / "independent_cases" / case["id"], {"check.json": {"case_id": case["id"], "models": verified, "passed": True}})
        produced += 1
        done = len(list((root / "independent_cases").glob("*/attempt_*/completion.json")))
        progress(root, "independent_review", independently_reviewed_cases=done)
        print(f"independent cases {done}/512", flush=True)
        if limit is not None and produced >= limit and done < 512:
            return
    refs = [{"id": c["id"], **receipt(complete(root / "independent_cases" / c["id"]), root)} for c in nonzero]
    if len(refs) != 512:
        raise AssertionError("Independent inventory differs")
    for p in root.glob("**/completion.json"):
        if "execution_sources" not in p.parts:
            verify_unit(p.parent)
    from .run import verify_checkpoint
    verify_checkpoint(root, "predictions")
    verify_checkpoint(root, "truth")
    summary, verdict = read(scoring / "summary.json"), read(scoring / "verdicts.json")
    text = report(root, summary, verdict, plan)
    (root / "interpretation_zh.md").write_text(text, encoding="utf-8")
    folder = save_unit(root / "delivery", {"verification.json": {"passed": True, "independent_cases": refs,
        "independent_nonzero_model_rows": 1536, "independent_closed_loss_rows": 768,
        "score_reference": receipt(scoring, root), "created_utc": now(), "conditions_csv_sha256": sha(root / "conditions.csv"),
        "report_sha256": sha(root / "interpretation_zh.md")},
        "verdicts.json": {**verdict, "independent_review_still_required": False}})
    progress(root, "completed_and_independently_verified", primary_status=verdict["primary_status"],
             delivery=receipt(folder, root), independently_reviewed_cases=512)
    print("Complete: " + str(root / "interpretation_zh.md"), flush=True)
