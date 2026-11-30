"""Independent saved-array review and delivery, never a new forecast or truth rollout."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
from pathlib import Path
import shutil
import numpy as np
from snn_mechanism_study.experiments.e6_risk_retention.storage import (
    Archive, SOURCE, MODELS, arrays, read, sha, save_unit, complete, verify_unit, verify_run)


def event_audit(pred, truth, wd, point):
    w, tick, j = map(int, point)
    effective = np.where(pred["correction_mask"], pred["dense_v_post"], pred["reference_post"])
    pv = pred["start_v"][w] if tick == 0 else effective[w, tick - 1]
    tv = truth["start_v"][w] if tick == 0 else truth["dense_v_post"][w, tick - 1]
    ps = np.zeros(128) if tick == 0 else pred["dense_spikes"][w, tick - 1].astype(float)
    ts = np.zeros(128) if tick == 0 else truth["dense_spikes"][w, tick - 1].astype(float)
    currents = wd[j] * (ps - ts)
    history = .8 * (pv[j] - tv[j])
    error = pred["dense_v_pre"][w, tick, j] - truth["dense_v_pre"][w, tick, j]
    assert j >= 8 and abs(error - history - currents.sum()) <= 1e-12
    result = {"window": w + 1, "tick": tick + 1, "neuron": j,
        "predicted_pre": float(pred["dense_v_pre"][w, tick, j]),
        "true_pre": float(truth["dense_v_pre"][w, tick, j]),
        "history_error": float(history), "synaptic_error": float(currents.sum()),
        "same_previous_spikes": bool(np.array_equal(ps, ts)),
        "same_current_observation": bool(np.array_equal(pred["observations"][w], truth["observations"][w])),
        "sources": [{"neuron": int(s), "current_error": float(currents[s])} for s in np.flatnonzero(currents)]}
    if tick:
        result.update(previous_raw_predicted=float(pred["dense_v_post"][w, tick - 1, j]),
                      previous_true=float(tv[j]), previous_effective_predicted=float(pv[j]),
                      previous_kept=bool(pred["correction_mask"][w, tick - 1, j]),
                      previous_flip=bool(pred["flip_risk"][w, tick - 1, j]),
                      previous_risk_after=float(pred["risk_after"][w, tick - 1, j]))
    return result


def first_event_origin(pred, truth):
    n = min(len(pred["actions"]), len(truth["actions"]))
    points = np.argwhere(pred["dense_spikes"][:n] != truth["dense_spikes"][:n])
    if not len(points):
        return None
    w, tick, j = map(int, points[0])
    effective = np.where(pred["correction_mask"][:n], pred["dense_v_post"][:n], pred["reference_post"][:n])
    errors = (effective - truth["dense_v_post"][:n])[:, :, j].ravel()
    end = w * 20 + tick
    good = np.flatnonzero(np.abs(errors[:end]) <= 1e-12)
    origin = int(good[-1] + 1) if len(good) else 0
    a, b = divmod(origin, 20)
    if origin >= end:
        return {"first_spike": [w + 1, tick + 1, j], "origin_over_tolerance_not_found": True}
    result = {"first_spike": [w + 1, tick + 1, j], "most_recent_voltage_error_origin": [a + 1, b + 1],
        "node": j, "origin_raw": float(pred["dense_v_post"][a, b, j]),
        "origin_true": float(truth["dense_v_post"][a, b, j]),
        "origin_effective": float(effective[a, b, j]), "origin_flip": bool(pred["flip_risk"][a, b, j]),
        "origin_kept": bool(pred["correction_mask"][a, b, j]),
        "origin_probe_keep": float(pred["probe_keep"][a, b, j]),
        "origin_probe_drop": float(pred["probe_drop"][a, b, j]),
        "origin_risk_after": float(pred["risk_after"][a, b, j]),
        "ticks_to_event": end - origin,
        "predicted_pre_at_event": float(pred["dense_v_pre"][w, tick, j]),
        "true_pre_at_event": float(truth["dense_v_pre"][w, tick, j]),
        "pure_decay_reconstruction_residual": abs(float(pred["dense_v_pre"][w, tick, j] -
            truth["dense_v_pre"][w, tick, j]) - float(errors[origin]) * .8 ** (end - origin))}
    if b < 19:
        result.update(next_tick_raw=float(pred["dense_v_post"][a, b + 1, j]),
                      next_tick_true=float(truth["dense_v_post"][a, b + 1, j]),
                      next_tick_kept=bool(pred["correction_mask"][a, b + 1, j]),
                      next_tick_risk_after=float(pred["risk_after"][a, b + 1, j]))
    return result


def verify(root):
    plan = verify_run(root)
    sf = complete(root / "scores")
    if sf is None:
        raise AssertionError("Score completion required")
    rows, summary = read(sf / "rows.json"), read(sf / "summary.json")
    # Runtime diagnostics differ across old/new models; preserve the union in the export.
    export = root / "conditions_complete.csv"
    if export.exists():
        raise AssertionError("Complete export already exists; verify existing review instead")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with export.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with export.open(encoding="utf-8-sig", newline="") as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == len(rows) == 256
    assert [(a["case_id"], a["model"]) for a in exported] == [(a["case_id"], a["model"]) for a in rows]
    source, event_rows, lifetime_rows, focus, memory_differences = Archive(), 0, 0, [], []
    old_rows = read(source.unit("scores") / "rows.json")
    old_bad = {r["case_id"]: r for r in old_rows if r["model"] == "k16" and
               r["mode"] == "closed_loop" and not r["whole_action_sequence_exact"]}
    zeros = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    recomputed = {name: {"errors": 0, "windows": 0, "whole": 0, "loss_errors": []}
                  for name in ("original_k16", *MODELS)}
    for case in plan["cases"]:
        truth, base = source.truth(case), source.truth(zeros[case["anchor_id"], case["mode"]])
        all_predictions = {"original_k16": source.old_prediction(case)[0]}
        for name in MODELS:
            all_predictions[name] = arrays(complete(root / "predictions" / (case["id"] + "__" + name)))
        for name, pred in all_predictions.items():
            if not case["deletion_count"]:
                continue
            row = next(r for r in rows if r["case_id"] == case["id"] and r["model"] == name)
            n = min(len(pred["actions"]), len(truth["actions"]))
            mismatch = pred["actions"][:n] != truth["actions"][:n]
            whole = len(pred["actions"]) == len(truth["actions"]) and not mismatch.any()
            assert row["whole_action_sequence_exact"] == whole
            assert row["action_error_windows"] == int(mismatch.sum())
            positions = np.flatnonzero(mismatch)
            assert row["first_action_error_window"] == (int(positions[0] + 1) if len(positions) else None)
            assert abs(row["count_mae"] - np.abs(pred["counts"][:n, -2:] - truth["counts"][:n, -2:]).mean()) < 1e-14
            nc = min(n, len(base["actions"]))
            nt = min(len(truth["actions"]), len(base["actions"]))
            for group, columns in (("hidden", slice(8, 126)), ("output", slice(126, 128))):
                p = pred["dense_spikes"][:nc, :, columns].astype(int) - base["dense_spikes"][:nc, :, columns].astype(int)
                t = truth["dense_spikes"][:nt, :, columns].astype(int) - base["dense_spikes"][:nt, :, columns].astype(int)
                tp = np.count_nonzero((p != 0) & (p == t[:nc]))
                fp = np.count_nonzero((p != 0) & (p != t[:nc]))
                fn = np.count_nonzero((t[:nc] != 0) & (p != t[:nc])) + np.count_nonzero(t[nc:])
                assert [row[group + "_events"][k] for k in ("tp", "fp", "fn")] == [tp, fp, fn]
            event_rows += 1
            if case["mode"] == "closed_loop":
                _, _, env, _ = source.inputs(case)
                horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
                true_loss = (len(base["actions"]) - len(truth["actions"])) / horizon
                pred_loss = (len(base["actions"]) - len(pred["actions"])) / horizon
                error = abs(true_loss - pred_loss)
                assert abs(row["loss_absolute_error"] - error) < 1e-14
                assert row["TD_absolute_error"] == abs(len(pred["actions"]) - len(truth["actions"]))
                total = recomputed[name]
                total["errors"] += int(mismatch.sum())
                total["windows"] += n
                total["whole"] += int(whole)
                total["loss_errors"].append(error)
                lifetime_rows += 1
                if case["id"] in old_bad:
                    old_first = old_bad[case["id"]]["first_action_error_window"] - 1
                    probe = None
                    if name in MODELS and len(pred["actions"]) > old_first:
                        probe = {"window": old_first + 1,
                            "neuron115_flip_at_tick3": bool(pred["flip_risk"][old_first, 2, 115]),
                            "neuron115_kept_at_tick3": bool(pred["correction_mask"][old_first, 2, 115]),
                            "true_counts": truth["counts"][old_first, -2:].tolist(),
                            "predicted_counts": pred["counts"][old_first, -2:].tolist()}
                    remaining = None
                    if name in MODELS and len(positions):
                        w = int(positions[0])
                        output_points = np.argwhere(pred["dense_spikes"][w, :, 126:] != truth["dense_spikes"][w, :, 126:])
                        k, j = map(int, output_points[0])
                        raw = source.inputs(case)[0]
                        node = event_audit(pred, truth, raw["wd"], (w, k, j + 126))
                        pending = [(w, k - 1, a["neuron"], 1) for a in node["sources"]] if k else []
                        parents, visited = [], set()
                        while pending and len(parents) < 24:
                            pw, pk, pj, depth = pending.pop(0)
                            if (pw, pk, pj) in visited or pj < 8:
                                continue
                            visited.add((pw, pk, pj))
                            detail = event_audit(pred, truth, raw["wd"], (pw, pk, pj))
                            parents.append(detail)
                            if pk and depth < 3:
                                pending += [(pw, pk - 1, a["neuron"], depth + 1) for a in detail["sources"]]
                        remaining = {"first_wrong_action_output": node, "parents": parents}
                    focus.append({"case_id": case["id"], "model": name, "whole_actions_match": bool(whole),
                        "action_errors": int(mismatch.sum()), "first_action_error": row["first_action_error_window"],
                        "first_spike_error": row["first_spike_error"], "old_first_action_diagnostic": probe,
                        "first_event_origin": first_event_origin(pred, truth) if name in MODELS else None,
                        "remaining_error_audit": remaining})
        if case["deletion_count"]:
            a, b = (all_predictions[m] for m in ("risk16", "risk16_memory16"))
            n = min(len(a["actions"]), len(b["actions"]))
            points = np.argwhere(a["correction_mask"][:n] != b["correction_mask"][:n])
            if points.size:
                w, tick, _ = map(int, points[0])
                memory_differences.append({"case_id": case["id"], "first_different_selection_window": w + 1,
                    "tick": tick + 1,
                    "same_pre_voltage_at_first_selection_difference": bool(np.array_equal(a["dense_v_pre"][w, tick], b["dense_v_pre"][w, tick])),
                    "same_spikes_at_first_selection_difference": bool(np.array_equal(a["dense_spikes"][w, tick], b["dense_spikes"][w, tick]))})
    assert event_rows == 256 and lifetime_rows == 128
    for name, total in recomputed.items():
        c = summary["by_model"][name]["closed_loop"]
        assert total["errors"] == c["action_error_windows"] and total["whole"] == c["whole_action_sequence_exact_conditions"]
        assert abs(np.mean(total["loss_errors"]) - c["loss_absolute_error"]) < 1e-14
    marker = complete(root / "resume_checkpoint")
    for rel, expected in read(marker / "check.json")["files"].items():
        assert sha(root / rel) == expected
    assert not list((root / "truth").glob("**/completion.json"))
    count = 0
    for p in root.glob("**/completion.json"):
        if "execution_sources" not in p.parts:
            verify_unit(p.parent)
            count += 1
    source.reverify()
    save_unit(root / "independent_validation", {"verification.json": {"passed": True,
        "event_action_rows_independently_recomputed": event_rows, "closed_loss_rows": lifetime_rows,
        "checked_complete_units": count, "first_six_resume_receipts_unchanged": True,
        "new_truth_records": 0, "not_blind_validation": True,
        "complete_union_schema_csv": "conditions_complete.csv",
        "complete_csv_sha256": sha(export)}, "focus_cases.json": focus,
        "memory_selection_differences.json": memory_differences, "sources.json": source.reverify()})
    print({"passed": True, "event_action_rows": event_rows, "lifetime_rows": lifetime_rows,
           "conditions_with_memory_selection_differences": len(memory_differences)}, flush=True)


def deliver(root):
    plan = verify_run(root)
    sf, vf = complete(root / "scores"), complete(root / "independent_validation")
    if vf is None or not read(vf / "verification.json")["passed"]:
        raise AssertionError("Independent review required")
    if complete(root / "delivery"):
        for rel, expected in read(complete(root / "delivery") / "verification.json")["files"].items():
            assert sha(root / rel) == expected
        return
    s, v, rows = read(sf / "summary.json"), read(sf / "verdicts.json"), read(sf / "rows.json")
    names = {"original_k16": "旧K16（复用）", "risk16": "阈值/路径K16",
             "risk16_memory16": "阈值/路径K16＋16项风险", "magnitude32": "原幅值K32"}
    closed, fixed, closed_events, costs, networks = [], [], [], [], []
    for name, label in names.items():
        f, c = (s["by_model"][name][m] for m in ("fixed_input", "closed_loop"))
        closed.append(f"| {label} | {c['whole_action_sequence_exact_conditions']}/32 | {c['action_error_windows']}/{c['common_action_windows']} | {100*c['action_error']:.3f}% | {c['TD_absolute_error']:.4g} | {c['physical_failure_misses']}/{c['physical_failure_false_alarms']} |")
        e, h = f["output_events"], f["hidden_events"]
        fixed.append(f"| {label} | {e['tp']}/{e['true']} | {e['fp']}/{e['fn']} | {h['precision']:.4f}/{h['recall']:.4f} | {f['action_error_windows']}/640 |")
        ce, ch = c["output_events"], c["hidden_events"]
        closed_events.append(f"| {label} | {ce['tp']}/{ce['true']} | {ce['fp']}/{ce['fn']} | {ch['precision']:.4f}/{ch['recall']:.4f} | {c['count_mae']:.6g} |")
        costs.append(f"| {label} | {max(f['max_hidden_voltage_corrections'], c['max_hidden_voltage_corrections'])} | {max(f['max_risk_entries'], c['max_risk_entries'])} | {f['probe_matvecs']+c['probe_matvecs']} | {f['unretained_flip_candidates']+c['unretained_flip_candidates']} | {c['seconds_with_dense_diagnostics_and_recording']:.3f} |")
    for seed, values in s["by_network"].items():
        networks.append("| " + seed + " | " + " | ".join(f"{values[m]['whole_action_sequence_exact_conditions']}/8" for m in names) + " |")
    focus = read(vf / "focus_cases.json")
    focus_lines = []
    for case_id in sorted({a["case_id"] for a in focus}):
        focus_lines.append("### " + ("第20步起点" if "_a020_" in case_id else "第200步起点"))
        for a in (item for item in focus if item["case_id"] == case_id):
            first = a["first_action_error"]
            focus_lines.append(f"- {names[a['model']]}：动作错误{a['action_errors']}次；首次错误窗{first if first else '无'}。")
    selected = v["recommended_candidate"]
    decision = f"按冻结开发规则，推荐候选为 **{names[selected]}**。" if selected else "两项新K16候选均未通过全部冻结开发条件，本轮不推荐进入新边集检验。"
    failures = []
    for name in ("risk16", "risk16_memory16", "magnitude32"):
        failed = [key for key, passed in v["models"][name]["checks"].items() if not passed]
        failures.append(f"- {names[name]}：" + ("全部开发条件通过。" if not failed else "未通过 " + ", ".join(failed) + "。"))
    differences = read(vf / "memory_selection_differences.json")
    recovery = read(root / "export_recovery.json") if (root / "export_recovery.json").exists() else None
    export_note = ("首次CSV导出因新旧模型诊断字段不同而中断；完整评分JSON此前已经封存，所有240条逐步重建均已完成。保留原失败记录及不完整conditions.csv，另以字段并集导出conditions_complete.csv并复核256行；没有修改数值源码或重新运行预测。详见export_recovery.json。" if recovery else "完整表格采用新旧诊断字段并集导出，结构化JSON为评分主记录。")
    delayed = []
    remaining = []
    for a in focus:
        origin = a.get("first_event_origin")
        if a["model"] == "risk16_memory16" and origin and origin.get("origin_risk_after", 0) > 0:
            ow, ot = origin["most_recent_voltage_error_origin"]
            fw, ft, j = origin["first_spike"]
            delayed.append(f"- 风险记忆组，{'第20步' if '_a020_' in a['case_id'] else '第200步'}起点：神经元{j}在第{ow}窗第{ot}步的电位{origin['origin_true']:.8g}被舍弃；保留/舍弃后的下一步探测为{origin['origin_probe_keep']:.8g}/{origin['origin_probe_drop']:.8g}，当时flip={origin['origin_flip']}，风险仍记录为{origin['origin_risk_after']:.8g}。到第{fw}窗第{ft}步，预测阈值前电位{origin['predicted_pre_at_event']:.8g}、真实{origin['true_pre_at_event']:.8g}，出现首次脉冲分歧。")
        error = a.get("remaining_error_audit")
        if error and a["model"] == "risk16":
            output = error["first_wrong_action_output"]
            chain = [str(p["neuron"]) for p in reversed(error["parents"])] + [str(output["neuron"])]
            remaining.append(f"- 无记忆新K16在第{output['window']}窗仍出现动作错误；保存数据的突触误差链为{'→'.join(chain)}，输出阈值前电位预测{output['predicted_pre']:.8g}、真实{output['true_pre']:.8g}。该窗口输入仍相同，首次错误不能归于不同环境输入。逐节点历史项与突触项见focus_cases.json。")
    text = f"""# 阈值、输出路径与舍弃风险记忆：三组开发结果

## 本轮结论

{decision} 本轮是针对已见反例的开发比较，不是新边集盲测。240条新增预测已全部封存，复用原K16的80条预测与既有80条真值；没有新增网络、训练或受扰真值。

## 改动是什么

原生电位积分、阈值复位、全部脉冲事件、计数读出和环境规则不变。新K16优先保留“舍弃后会改变下一内部步发放”的电位修正，再结合输出最短路径、阈值余量及修正幅度排序。第20内部步不探测下一窗口，不读取真实未来输入。

阈值和路径在本版联合改变，没有另设只移除路径的第四组，因此本轮只能评价联合规则与风险记忆的增量，不能拆分阈值和路径各自的独立贡献。

记忆组另存最多16项R，按0.8R+abs(本步舍弃电位修正)更新；重新保留神经元时也不直接清掉历史风险。R只影响排序，不加回电位，不是真实误差、严格上界或生理变量。容量外风险同样记录舍弃，不能将此组称为只有16项状态。

## 闭环动作与终局

| 模型 | 整条动作匹配 | 合并动作错误/共同窗口 | 各条件等权动作误差 | 存活时长MAE/步 | 失败漏报/误报 |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(closed)}

完整动作匹配同时要求长度相同。动作误差按共同前缀计算，短预测尾段另计；存活与失败类别单独评分。只有4个实际失败条件。达到时限不是永久稳定；终局匹配不等同于神经活动精确。

闭环内部与输出过程另列，避免用动作匹配代替所有活动都准确：

| 模型 | 正确输出增减/真实事件 | 输出误报/漏报 | 隐藏精确率/召回率 | 输出计数MAE |
| --- | --- | --- | --- | --- |
{chr(10).join(closed_events)}

## 固定输入20窗：隔离后续环境分离

| 模型 | 正确输出增减/真实事件 | 输出误报/漏报 | 隐藏精确率/召回率 | 动作错误 |
| --- | --- | --- | --- | --- |
{chr(10).join(fixed)}

事件要求同一节点、同一内部步及同一方向。多数不变槽位不进入事件分母，不用总体槽位准确率掩盖稀疏事件错误。各条件完整首误时点及计数MAE见scores/rows.json与conditions_complete.csv。

## 原有两组动作反例

{chr(10).join(focus_lines)}

两组是母网261022101同一名义20%边集的不同起点，不算两个独立结构复现。首次动作反例诊断见independent_validation/focus_cases.json；新模型可能仍有隐藏脉冲误差，不能以动作完全匹配代替全部神经轨迹精确。

## 剩余误差说明了什么

{chr(10).join(delayed)}

{chr(10).join(remaining)}

这些记录说明单步探测不覆盖全部多步后果，非负风险指标也不能恢复已丢失的带符号电位历史。重新保留位置不等于其电位已经恢复准确；风险R应视作排序提示，不能写成已经完整补偿误差。上述是保存值的局部分解，不是已完成的定向恢复。没有据此在本轮另加第四组或重调模型。

## 其他网络是否退步

| 母网 | 旧K16 | 新规则K16 | 新规则＋风险 | 原幅值K32 |
| --- | --- | --- | --- | --- |
{chr(10).join(networks)}

原先30条动作完全正确条件是否出现新回归，按模型逐条列在scores/verdicts.json。没有根据某一案例修好就跳过其他网络。

## 风险记忆是否起作用

两项新规则在{len(differences)}个非零条件出现过保留集合不同，首处时点及当步电位/脉冲是否相同见independent_validation/memory_selection_differences.json。这只能说明风险记忆改变了选择；是否改善由同条件动作、事件与损失比较决定，不能把“加入记忆”本身写成有效。

本批两项新K16的输出事件、计数和动作汇总相同；风险记忆组闭环隐藏事件误报8930、漏报9691，无记忆组为9078、9670，即误报减少148、漏报增加21，并非所有内部指标同时变好。它没有带来额外动作收益，不能仅凭略高的隐藏F1证明记忆机制普遍优越。

本批两项新K16未保留的单步发放风险项均为0。因此已识别的下一步风险并没有因16项上限被挤出，剩余偏差需重点检查单步之外的残留影响及已经形成的状态误差，而不只增加同一风险队列容量。

## 状态与计算成本

| 模型 | 最大隐藏电位修正数 | 最大风险条目数 | 新增探测矩阵乘法总数 | 未保留的下一步发放风险项 | 平均闭环秒/条件 |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(costs)}

K16＋16风险与K32各有32个相关数值槽位，但其索引、含义与更新开销不同；两组都不是总状态32。原网参照保留256标量，另有事件、计数、矩阵、路径缓存、临时向量和密集诊断。运行时间包含诊断和保存，旧K16时间来自旧运行，本表不能作为公平的纯内核加速比较。未保留风险计数是近似预测自身探测到的风险，不是真实错误数量。

成本表汇总64个非零条件，不包含另外16条零条件各模型的探测开销；零条件的实际成本仍保存在相应prediction.json。

## 开发条件与限制

{chr(10).join(failures)}

条件在本轮任务预测前冻结，包括固定输出/动作不退步、隐藏事件指标、闭环整条匹配超过30/32、错误少于239、原30条不回归、终局精确。没有评分后调整参数或换指标。K32为成本对照，不把其优势归于新保留机制。

全部48条零删除预测与原记录逐位一致，合成/回归33项通过；240条保存后由独立排序与风险递推重建，另独立复算256行事件/动作、128行闭环损失。首6条退出后新进程继续，回执未变；未测试真实断电或任意内部步恢复。来源与冻结执行摘要完成复核。

{export_note}

本批16个非零边集与起点均已见。即使开发门槛通过，也只建议另行冻结候选后留新边集检验；本轮没有预留或启动下一批真值，没有新母网或M2。机制贡献仍需对照和未来验证，不能以开发成绩宣称通用预测公式已完成。
"""
    (root / "interpretation_zh.md").write_text(text, encoding="utf-8")
    dest = root / "review_sources"
    dest.mkdir(exist_ok=True)
    shutil.copy2(__file__, dest / Path(__file__).name)
    files = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()
             and p.name not in (".run.lock", "progress.json") and "delivery" not in p.relative_to(root).parts}
    save_unit(root / "delivery", {"verification.json": {"passed": True, "files": files,
        "recommended_candidate": selected, "new_truth_complete": 0, "not_blind_validation": True}})
    print({"delivered": str(root / "interpretation_zh.md"), "candidate": selected}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("verify", "deliver"))
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "verify":
        verify(args.root)
    else:
        deliver(args.root)
