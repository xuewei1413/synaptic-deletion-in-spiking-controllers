"""Saved-record summaries, endpoint challenge and pre-truth selection sealing."""

import csv
from functools import lru_cache
import io
import json
from pathlib import Path
from .storage import (read, sha, complete, arrays, save_unit, receipt, now, np, progress,
    ledger, SOURCE, verify, plan)
from .kernel import operation, output_replay
from .checks import compare_output, replay_check
from .selection import scan_row, build_selection
from ..e3c_output_cross.analysis import paired


def endpoint_challenge(root):
    saved = complete(root / "endpoint_gate")
    if saved:
        return read(saved / "verification.json")
    p = read(SOURCE / "measurement/plan.json")
    receipts = []
    for c in p["cases"]:
        op = c["operation"]
        if c["mode"] != "fixed_input" or op["arm"] not in ("sham", "voltage") or (op["arm"] == "voltage" and op["duration"] not in (1, 3)):
            continue
        u = complete(SOURCE / "measurement/branches" / c["id"])
        data = arrays(u)
        raw = ledger(str(root), c["anchor_id"], c["variant_id"])
        newop = operation() if op["arm"] == "sham" else operation(32, op["direction"], op["duration"])
        light = output_replay(raw["initial"], raw["incoming"], newop)
        replay_check(light, raw["incoming"], raw["initial"], newop)
        compare_output(light, data)
        receipts.append({"id": c["id"], **receipt(u, SOURCE)})
    assert len(receipts) == 400
    result = {"passed": True, "old_fixed_full_records": 400, "compared_windows": 8000,
              "all_output_states_spikes_counts_actions_bitwise_equal": True, "records": receipts, "created_utc": now()}
    save_unit(root / "endpoint_gate", {"verification.json": result})
    return result


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=columns)
    w.writeheader()
    w.writerows({k: json.dumps(v, ensure_ascii=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
    path.write_text("\ufeff" + s.getvalue(), encoding="utf-8")


@lru_cache(maxsize=8)
def brief(stage_text, cid):
    u = complete(Path(stage_text) / "branches" / cid)
    with np.load(u / "curves.npz", allow_pickle=False) as z:
        return {"actions": z["actions"], "counts": z["counts"][:, -2:].copy(),
                "dense_spikes": z["dense_spikes"][:, :, -2:].copy(), "terminated": z["terminated"]}


def behavior_neighborhoods(rows):
    shams = {(r["anchor_id"], r["variant_id"]): r for r in rows if not r["index"]}
    groups = {}
    for r in rows:
        if r["index"]:
            groups.setdefault((r["anchor_id"], r["variant_id"], r["direction"], r["duration"]), []).append(r)
    result = []
    for (aid, vid, direction, duration), subset in sorted(groups.items()):
        z = shams[aid, vid]
        ordered = [z] + sorted(subset, key=lambda r: r["index"])
        brackets = [[left["index"] / 40., right["index"] / 40.]
            for left, right in zip(ordered, ordered[1:]) if right["index"] - left["index"] == 1
            and not z["physical_failure"] and not left["physical_failure"] and right["physical_failure"]]
        result.append({"anchor_id": aid, "variant_id": vid, "network_seed": z["network_seed"], "dose": z["dose"],
            "direction": direction, "duration": duration, "baseline_physical_failure": z["physical_failure"],
            "tested_indices": [r["index"] for r in ordered], "physical_failures": [r["physical_failure"] for r in ordered],
            "windows": [r["windows"] for r in ordered], "operation_losses": [r["operation_loss"] for r in ordered],
            "adjacent_new_failure_brackets": brackets,
            "new_failure_boundary_not_bracketed": not bool(brackets),
            "baseline_failed_no_new_failure_boundary": z["physical_failure"],
            "failure_return_between_tested_doses": any(left["physical_failure"] and not right["physical_failure"] for left, right in zip(ordered, ordered[1:])),
            "continuous_monotonicity_not_assumed": True})
    return result


def finalize(root, phase):
    stage, p = root / phase, plan(root, phase)
    if complete(stage / "delivery"):
        return
    qs = [read(complete(stage / "reviews" / c["id"]) / "review.json") for c in p["cases"]]
    assert all(q["passed"] for q in qs)
    rows, extra = [], {}
    summary = {"passed": True, "records": len(p["cases"]), "reviewed_records": len(qs), "new_training": 0,
        "phase": phase, "internal_steps_reviewed": sum(q["quality"]["internal_steps"] for q in qs),
        "environment_transitions_reviewed": sum(q["quality"].get("environment", {}).get("transitions", 0) for q in qs if q["quality"].get("environment")),
        "maximum_environment_residual": max([q["quality"]["environment"]["max_residual"] for q in qs if q["quality"].get("environment")] or [0.]),
        "seen_parent_networks": 4, "independent_confirmation": False}
    if phase == "calibration":
        challenge = endpoint_challenge(root)
        assert challenge["passed"]
        summary.update(full_calibration_branches=80, fixed_full_vs_light_exact=40, original_zero_reproduced=True, old_endpoint_challenges=400)
        text = "# E3-D 完整模型与输出重算校准\n\n80条完整模型记录及逐条独立审核通过；40条固定输入输出逐位重现，原网及删边零操作重现。另400条旧固定输入端点的输出电位、脉冲、计数和动作全部逐位一致，允许启动细扫。校准用于数值核验，不作为独立机制效应。\n"
    elif phase == "scan":
        for c in p["cases"]:
            d = arrays(complete(stage / "branches" / c["id"]))
            raw = ledger(str(root), c["anchor_id"], c["variant_id"])
            rows.append(scan_row(c, d, raw))
        selected, boundaries = build_selection(root, rows)
        summary.update(closed_records_selected=len(selected["cases"]), boundary_families=len(boundaries),
            original_families=64, original_no_transition=sum(b["dose"] == 0 and b["critical_index"] is None for b in boundaries),
            original_nonmonotonic=sum(b["dose"] == 0 and b["nonmonotonic_return"] for b in boundaries),
            all_structure_no_transition=sum(b["critical_index"] is None for b in boundaries))
        extra["boundaries.json"] = boundaries
        text = ("# E3-D 固定输入输出细扫\n\n10320条双输出记录全部保存并独立重建。它们使用同结构、原网固定输入下保存的上游电流，不是新闭环未来输入。\n\n"
            + f"64个原网方向—时长族中，{summary['original_no_transition']}个在网格内未出现操作期动作转换，{summary['original_nonmonotonic']}个存在转换后的反向返回；全部保留。正式闭环选择{len(selected['cases'])}条（上限1040），只按原网最小动作转换点的相邻网格或预定无转换覆盖档选择，未使用删边结果。\n\n"
            + "动作转换不是行为失败边界；0.025仅为离散幅度分辨率，不能假设连续单调性。完整逐条件见conditions.csv，选择在新闭环真值之前封存。\n")
    else:
        shams = {(c["anchor_id"], c["variant_id"]): c for c in p["cases"] if not c["operation"]["index"]}
        variants = read(root / "structures.json")
        for c, q in zip(p["cases"], qs):
            a, v = c["anchor_id"], c["variant_id"]
            ov = next(vv["id"] for vv in variants if vv["network_seed"] == c["network_seed"] and not vv["dose"])
            from .storage import full_context
            _, _, _, env, _ = full_context(root, a, v)
            horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
            data, base, original = (brief(str(stage), cid) for cid in (c["id"], shams[a, v]["id"], shams[a, ov]["id"]))
            rows.append({"case_id": c["id"], "anchor_id": a, "variant_id": v, "network_seed": c["network_seed"],
                "dose": c["dose"], "replicate": c["replicate"], **c["operation"],
                **paired(data, base, original, horizon, "closed_loop"), **q["prefix"],
                "observed_after_release": len(data["actions"]) > c["operation"]["duration"] if c["operation"]["index"] else None})
        originals = {(r["anchor_id"], r["index"], r["direction"], r["duration"]): r for r in rows if r["dose"] == 0}
        for r in rows:
            o = originals[r["anchor_id"], r["index"], r["direction"], r["duration"]]
            r["operation_loss_interaction"] = r["operation_loss"] - o["operation_loss"]
        strata = []
        for net in sorted({r["network_seed"] for r in rows}):
            for dose in (0., .05, .2):
                for failed in (False, True):
                    s = [r for r in rows if r["index"] and r["network_seed"] == net and r["dose"] == dose and r["baseline_physical_failure"] == failed]
                    if s:
                        strata.append({"network_seed": net, "dose": dose, "baseline_physical_failure": failed, "conditions": len(s),
                            "physical_failures": sum(r["physical_failure"] for r in s), "new_operation_failures": sum(r["new_operation_failure"] for r in s),
                            "improvements": sum(r["operation_loss"] < 0 for r in s), "mean_operation_loss": float(np.mean([r["operation_loss"] for r in s])),
                            "mean_interaction": float(np.mean([r["operation_loss_interaction"] for r in s]))})
        summary.update(nonzero_conditions=sum(bool(r["index"]) for r in rows), new_operation_failures=sum(r["new_operation_failure"] for r in rows),
            improved_conditions=sum(r["index"] > 0 and r["operation_loss"] < 0 for r in rows),
            damaged_conditions=sum(r["index"] > 0 and r["operation_loss"] > 0 for r in rows))
        extra["background_strata.json"] = strata
        neighborhoods = behavior_neighborhoods(rows)
        extra["behavior_neighborhoods.json"] = neighborhoods
        summary.update(behavior_families=len(neighborhoods),
            adjacent_new_failure_brackets=sum(len(r["adjacent_new_failure_brackets"]) for r in neighborhoods),
            baseline_failed_families=sum(r["baseline_failed_no_new_failure_boundary"] for r in neighborhoods),
            families_without_adjacent_new_failure_bracket=sum(r["new_failure_boundary_not_bracketed"] for r in neighborhoods))
        text = ("# E3-D 临界邻域完整闭环结果\n\n"
            + f"{len(rows)}条完整128状态轨迹及保存后独立审核完成。非零操作{summary['nonzero_conditions']}条，操作新增物理失败{summary['new_operation_failures']}条，存活缩短{summary['damaged_conditions']}条，改善{summary['improved_conditions']}条。\n\n"
            + f"只有{summary['adjacent_new_failure_brackets']}个相邻幅度对夹住了背景成功条件下的新增失败转换；其余没有夹住的条件明确标记，不补成连续边界。各族的实际幅度、失败、存活和反向转换见behavior_neighborhoods.json。\n\n"
            + "逐条件报告原始存活、背景损伤、同结构操作损失与相对原网交互；background_strata.json按母网、删除剂量和背景成功/失败分层。背景已失败条件的额外损失较小不能直接称更鲁棒。动作临界点与行为失败边界分别判读；未测幅度不插值，失败边界未被夹住时如实保留。\n\n"
            + "本轮只测弱电位命令及原网临界邻域，不重做同绝对输出匹配，不能单独把差异归因于恢复范围改变。固定输入与闭环只在原网首次动作分歧前核对共同输入；4个母网均已见，分支不是独立母网证据。\n")
    verify(root, historical=True)
    numeric = complete(stage / "analysis")
    if numeric is None:
        numeric = save_unit(stage / "analysis", {"rows.json": rows, "summary.json": summary, **extra})
    else:
        assert read(numeric / "summary.json") == summary
    if phase == "scan":
        sealed = complete(root / "selection")
        if sealed is None:
            save_unit(root / "selection", {"plan.json": selected, "boundaries.json": boundaries,
                "provenance.json": {"scan_analysis": receipt(numeric, root), "chosen_before_new_closed_truth": True,
                                    "selection_uses_lesion_outcomes": False, "created_utc": now()}})
        else:
            assert read(sealed / "plan.json") == selected
        progress(root, "closed", "selected_sealed_before_truth")
    write_csv(stage / "conditions.csv", rows)
    (stage / "interpretation_zh.md").write_text(text, encoding="utf-8")
    d = save_unit(stage / "delivery", {"verification.json": {**summary, "analysis": receipt(numeric, root),
        "checkpoint_unchanged": True, "csv_sha256": sha(stage / "conditions.csv"), "report_sha256": sha(stage / "interpretation_zh.md"),
        "created_utc": now()}})
    progress(root, phase, "completed_independently_reviewed", delivery=receipt(d, root))
