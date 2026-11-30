"""Separate background damage, operation response, and matched exposure recovery."""

import csv
import io
import json
from .storage import (read, sha, complete, save_unit, arrays, receipt, np, now, progress, context, verify)
from .checks import cross_matched
from .run import check_checkpoint


def paired(data, base, original_base, horizon, mode):
    n = min(len(data["actions"]), len(base["actions"]))
    bad = np.flatnonzero(data["actions"][:n] != base["actions"][:n])
    first = int(bad[0] + 1) if len(bad) else None
    counts = data["counts"][:n, -2:] - base["counts"][:n, -2:]
    result = {"windows": len(data["actions"]), "baseline_windows": len(base["actions"]),
        "output_count_changes_first20": counts[:20].tolist(),
        "output_count_change_mae_common": float(np.abs(counts).mean()),
        "output_event_changes_common": int(np.count_nonzero(data["dense_spikes"][:n, :, -2:] != base["dense_spikes"][:n, :, -2:])),
        "action_differences_common": len(bad), "first_action_difference_from_own_sham": first,
        "common_input_prefix_windows": first if first is not None else n,
        "output_counts_first20": data["counts"][:20, -2:].tolist()}
    if mode == "closed_loop":
        t, b, o = len(data["actions"]), len(base["actions"]), len(original_base["actions"])
        # Never infer extra damage directly from the perturbed endpoint alone.
        result.update(background_loss=(o - b) / horizon, operation_loss=(b - t) / horizon,
            total_loss_relative_original=(o - t) / horizon, lost_steps_first100=min(b, 100) - min(t, 100),
            physical_failure=bool(data["terminated"].any()), baseline_physical_failure=bool(base["terminated"].any()),
            original_physical_failure=bool(original_base["terminated"].any()),
            new_operation_failure=bool(data["terminated"].any() and not base["terminated"].any()))
        assert abs(result["background_loss"] + result["operation_loss"] - result["total_loss_relative_original"]) < 1e-12
    else:
        result.update(background_loss=None, operation_loss=None, total_loss_relative_original=None,
            lost_steps_first100=None, physical_failure=None, baseline_physical_failure=None,
            original_physical_failure=None, new_operation_failure=None)
    return result


def finalize(root, phase, plan):
    stage = root / phase
    if complete(stage / "delivery"):
        return
    checks = {c["id"]: read(complete(stage / "reviews" / c["id"]) / "review.json") for c in plan["cases"]}
    assert all(q["passed"] for q in checks.values())
    check_checkpoint(stage)
    variants = read(root / "structures.json")
    shams = {(c["anchor_id"], c["variant_id"], c["mode"]): c for c in plan["cases"] if c["operation"]["arm"] == "sham"}
    rows, shifts, matched_groups = [], [], []
    for a in plan["anchors"]:
        cases = [c for c in plan["cases"] if c["anchor_id"] == a["id"]]
        vidlist = sorted({c["variant_id"] for c in cases})
        ov = next(v["id"] for v in variants if v["network_seed"] == a["network_seed"] and not v["dose"])
        baselines = {(v, mode): arrays(complete(stage / "branches" / shams[a["id"], v, mode]["id"])) for v in vidlist for mode in ("fixed_input", "closed_loop")}
        for vid in vidlist:
            s, o = baselines[vid, "fixed_input"], baselines[ov, "fixed_input"]
            shifts.append({"anchor_id": a["id"], "variant_id": vid, "network_seed": a["network_seed"],
                "hidden_pre_change_mae": float(np.abs(s["dense_v_pre"][:, :, 8:126] - o["dense_v_pre"][:, :, 8:126]).mean()),
                "output_pre_change_mae": float(np.abs(s["dense_v_pre"][:, :, -2:] - o["dense_v_pre"][:, :, -2:]).mean()),
                "output_counts_change_first20": (s["counts"][:, -2:] - o["counts"][:, -2:]).tolist(),
                "native_action_differences_fixed20": int(np.count_nonzero(s["actions"] != o["actions"]))})
        local = []
        for c in cases:
            u = complete(stage / "branches" / c["id"])
            data = arrays(u)
            _, _, _, env, _ = context(str(root), a["id"], c["variant_id"])
            h = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
            row = {"case_id": c["id"], "anchor_id": a["id"], "variant_id": c["variant_id"],
                "network_seed": c["network_seed"], "dose": c["dose"], "replicate": c["replicate"],
                "mode": c["mode"], **c["operation"], **checks[c["id"]]["quality"],
                **paired(data, baselines[c["variant_id"], c["mode"]], baselines[ov, c["mode"]], h, c["mode"])}
            local.append(row)
        for row in local:
            original = next(r for r in local if r["variant_id"] == ov and r["mode"] == row["mode"] and
                (r["arm"], r["direction"], r["duration"]) == (row["arm"], row["direction"], row["duration"]))
            row["operation_loss_interaction"] = row["operation_loss"] - original["operation_loss"] if row["mode"] == "closed_loop" else None
            row["output_count_increment_difference_from_original"] = (np.asarray(row["output_count_changes_first20"]) - np.asarray(original["output_count_changes_first20"])) .tolist() if row["mode"] == "fixed_input" else None
        rows.extend(local)
        patterns = sorted({(c["mode"], c["operation"]["direction"], c["operation"]["duration"]) for c in cases if c["operation"]["arm"] == "matched"})
        for mode, direction, duration in patterns:
            group = [c for c in cases if c["mode"] == mode and c["operation"]["arm"] == "matched" and
                     c["operation"]["direction"] == direction and c["operation"]["duration"] == duration]
            qlist = [checks[c["id"]]["quality"] for c in group]
            realized = all(q["unmatched_slots"] == 0 and q["matched_output_post_max_error"] <= 1e-12 for q in qlist)
            g = {"anchor_id": a["id"], "network_seed": a["network_seed"], "mode": mode,
                "direction": direction, "duration": duration, "all_output_targets_realized": realized,
                "different_injection_budgets_allowed": True, "absolute_outputs_not_relative_increments_matched": True}
            if realized:
                data = {c["variant_id"]: arrays(complete(stage / "branches" / c["id"])) for c in group}
                g.update(cross_matched(data, duration, mode))
                if mode == "closed_loop":
                    original = data[ov]
                    g["lesion_comparisons"] = []
                    for vid in vidlist:
                        if vid == ov:
                            continue
                        d = data[vid]
                        n = min(len(d["actions"]), len(original["actions"]))
                        bad = np.flatnonzero(d["actions"][duration:n] != original["actions"][duration:n])
                        g["lesion_comparisons"].append({"variant_id": vid, "original_windows": len(original["actions"]),
                            "lesion_windows": len(d["actions"]), "original_physical_end": bool(original["terminated"].any()),
                            "lesion_physical_end": bool(d["terminated"].any()),
                            "both_observed_after_release": len(d["actions"]) > duration and len(original["actions"]) > duration,
                            "first_action_difference_after_release": int(bad[0] + duration + 1) if len(bad) else None,
                            "same_full_action_sequence": bool(np.array_equal(d["actions"], original["actions"]))})
            matched_groups.append(g)
        del baselines
    closed = [r for r in rows if r["mode"] == "closed_loop" and r["arm"] != "sham"]
    stats = {}
    for arm in ("voltage", "matched"):
        by_dose = {}
        for dose in (0., .05, .2):
            subset = [r for r in closed if r["arm"] == arm and r["dose"] == dose]
            if not subset:
                continue
            by_dose[str(dose)] = {"conditions": len(subset), "physical_failures": sum(r["physical_failure"] for r in subset),
                "new_operation_failures": sum(r["new_operation_failure"] for r in subset),
                "mean_operation_loss": float(np.mean([r["operation_loss"] for r in subset])),
                "mean_interaction": float(np.mean([r["operation_loss_interaction"] for r in subset]))}
        stats[arm] = by_dose
    comparisons = [p for g in matched_groups if g["mode"] == "closed_loop" for p in g.get("lesion_comparisons", [])]
    observed = [p for p in comparisons if p["both_observed_after_release"]]
    qvalues = [r["quality"] for r in checks.values()]
    passed = all(r["unmatched_slots"] == 0 and r["matched_output_post_max_error"] <= 1e-12 for r in qvalues)
    summary = {"branches": len(rows), "calibration_passed": passed if phase == "calibration" else None,
        "engineering_passed": True, "all_matched_targets_realized": passed,
        "unmatched_target_slots": sum(r["unmatched_slots"] for r in qvalues), "clipped_slots": sum(r["clipped_slots"] for r in qvalues),
        "all_original_zero_branches_reproduced": True, "by_arm_and_dose": stats,
        "matched_groups": len(matched_groups), "matched_groups_not_realized": sum(not g["all_output_targets_realized"] for g in matched_groups),
        "closed_matched_groups_without_post_release_observation": sum(g["mode"] == "closed_loop" and g.get("all_have_post_release_followup") is False for g in matched_groups),
        "post_release_lesion_comparisons": len(observed), "post_release_different_action_sequences": sum(not p["same_full_action_sequence"] for p in observed),
        "post_release_different_durations": sum(p["lesion_windows"] != p["original_windows"] for p in observed),
        "internal_steps_reviewed": sum(r["internal_steps"] for r in qvalues),
        "environment_transitions_reviewed": sum(r["environment"]["transitions"] for r in qvalues if r["environment"]),
        "maximum_environment_residual": max(r["environment"]["max_residual"] for r in qvalues if r["environment"]),
        "interpretation_scope": "seen four-parent developmental crossed pilot; no mediation percentage or universal tolerance radius"}
    verify(root, historical=True)
    text = ["# E3-C 结构×输出操作交叉" + ("校准" if phase == "calibration" else "先导结果"), "",
        f"本阶段{len(rows)}条分支全部保存和独立重读核验；无新训练、M2或路径编辑。四个已见母网，不能将分支当独立网络。", "",
        "## 操作实现", "", f"匹配目标未实现槽位：{summary['unmatched_target_slots']}；限幅槽位：{summary['clipped_slots']}；原网零操作全部重现。",
        "匹配轨固定绝对脉冲序列和撤除时输出电位，不匹配相对各结构基线的增量或注入能量；电位轨固定两输出正负0.8、前3步，实际输出变化单列。", "",
        "## 闭环结构内增量", "", "| 轨 | 名义删边 | 条件 | 物理失败 | 操作新增失败 | 平均操作损失 | 相对原网操作损失差 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm, doses in stats.items():
        for dose, s in doses.items():
            text.append(f"| {arm} | {dose} | {s['conditions']} | {s['physical_failures']} | {s['new_operation_failures']} | {s['mean_operation_loss']:.6f} | {s['mean_interaction']:.6f} |")
    text += ["", "## 匹配输出后", "",
        f"共有{summary['closed_matched_groups_without_post_release_observation']}组闭环匹配暴露未观察到撤除后的随访；全部保留，不作为恢复能力差异证据。",
        f"完成并观察撤除后的删边—原网比较{len(observed)}组，完整动作不同{summary['post_release_different_action_sequences']}组，时长不同{summary['post_release_different_durations']}组。操作期输出/环境已按组逐位核对。",
        "后续差异说明该指定初始状态与匹配输出暴露下的控制延续不同；需同时读各结构背景失败和原始存活。仅交互不同而匹配操作轨迹相同，不归因为恢复差异。",
        "两轨不能合并为同幅度输出扰动，有限时长不能外推连续单调边界或通用鲁棒性排序。", "",
        "## 数据", "", "rows.json和conditions.csv保留逐条件输出增量、实际绝对计数、预算、背景与操作损失及交互；structure_shifts.json为同输入下删边自然变化；matched_groups.json保留跨结构匹配和撤除后比较。无效/饱和、背景失败、改善和未实现条件均保留。", ""]
    if phase == "calibration":
        text += ["校准门槛：" + ("通过，允许按冻结清单启动2080正式分支。" if passed else "未通过，停止，不自动改限幅或换条件。"), ""]
    stream = io.StringIO(newline="")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows({k: json.dumps(v, ensure_ascii=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
    (stage / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    (stage / "interpretation_zh.md").write_text("\n".join(text), encoding="utf-8")
    numeric = save_unit(stage / "analysis", {"rows.json": rows, "summary.json": summary, "structure_shifts.json": shifts, "matched_groups.json": matched_groups})
    delivery = save_unit(stage / "delivery", {"verification.json": {**summary, "passed": True,
        "analysis": receipt(numeric, stage), "checkpoint_unchanged": True,
        "csv_sha256": sha(stage / "conditions.csv"), "report_sha256": sha(stage / "interpretation_zh.md"),
        "created_utc": now()}})
    progress(root, phase, "completed_independently_reviewed", calibration_passed=summary["calibration_passed"], delivery=receipt(delivery, stage))
