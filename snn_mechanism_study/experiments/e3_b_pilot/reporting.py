"""Re-read saved trajectories, audit fidelity and retain complete descriptive tables."""

from collections import Counter
from itertools import product

from snn_mechanism_study.experiments.e1_m1.common import (
    np, read_json, complete_unit, new_unit, seal, sha256,
)
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import CORE
from .metrics import measure
from .storage import load_context


def aggregate(rows):
    flags = ("local_event_changed", "local_event_promoted", "local_event_suppressed", "downstream_spike_changed",
             "output_spike_changed", "output_count_changed", "output_margin_changed", "action_changed", "first_window_action_changed")
    return {"n": len(rows), **{key: sum(bool(r.get(key, False)) for r in rows) for key in flags},
            "action0_to_1": sum(r["baseline_action"] == 0 and r["action"] == 1 for r in rows),
            "action1_to_0": sum(r["baseline_action"] == 1 and r["action"] == 0 for r in rows)}


def audit_and_analyze(root, plan):
    existing = complete_unit(root / "analysis")
    if existing is not None:
        return existing
    branches, rows, windows, ticks = {}, [], [], []
    response_vectors = {}
    for case in plan["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is None:
            raise ValueError("All 584 branches are required")
        with np.load(unit / "trajectory.npz", allow_pickle=False) as stored:
            data = {k: stored[k] for k in stored.files}
        network, _, _, baseline = load_context(str(root), case["anchor_id"])
        op = case["operation"]
        metrics = measure(data, baseline, network["weights"], op)
        if metrics != read_json(unit / "metrics.json"):
            raise ValueError("Saved metrics differ on re-read")
        refs = read_json(unit / "references.json")
        if not case["is_sham"]:
            sham = root / refs["matched_sham_unit"]
            if sha256(sham / "completion.json") != refs["matched_sham_sha256"]:
                raise ValueError("Matched sham changed")
            with np.load(sham / "trajectory.npz", allow_pickle=False) as saved:
                for key in CORE:
                    np.testing.assert_array_equal(saved[key], baseline[key])
        branches[case["id"]] = {"unit": unit.relative_to(root).as_posix(), "sha256": sha256(unit / "completion.json")}
        target = next((t for t in plan["target_selection"][case["anchor_id"]]["targets"] if t["neuron"] == op["target"]), {})
        row = {"case_id": case["id"], "anchor_id": case["anchor_id"], "network_seed": case["network_seed"],
               "pair_id": case["pair_id"], "is_sham": case["is_sham"], **op, **target, **metrics}
        rows.append(row)
        response_vectors[case["id"]] = (data["counts"][:, -2:] - baseline["counts"][:, -2:]).tolist()
        for wi in range(6):
            count, base = data["counts"][wi, -2:], baseline["counts"][wi, -2:]
            windows.append({"case_id": case["id"], "window": wi + 1,
                            "count0": int(count[0]), "count1": int(count[1]),
                            "baseline_count0": int(base[0]), "baseline_count1": int(base[1]),
                            "delta_margin": int((count[0] - count[1]) - (base[0] - base[1])),
                            "action": int(data["actions"][wi]), "baseline_action": int(baseline["actions"][wi])})
            for ti in range(20):
                target_index = op["target"]
                ticks.append({"case_id": case["id"], "window": wi + 1, "tick": ti + 1,
                              "target_pre": None if target_index is None else float(data["dense_v_pre"][wi, ti, target_index]),
                              "baseline_target_pre": None if target_index is None else float(baseline["dense_v_pre"][wi, ti, target_index]),
                              "target_spike": None if target_index is None else bool(data["dense_spikes"][wi, ti, target_index]),
                              "baseline_target_spike": None if target_index is None else bool(baseline["dense_spikes"][wi, ti, target_index]),
                              "output0_spike": bool(data["dense_spikes"][wi, ti, 126]),
                              "output1_spike": bool(data["dense_spikes"][wi, ti, 127]),
                              "baseline_output0_spike": bool(baseline["dense_spikes"][wi, ti, 126]),
                              "baseline_output1_spike": bool(baseline["dense_spikes"][wi, ti, 127])})
    treated = [r for r in rows if not r["is_sham"]]
    equal, aligned = [r for r in treated if r["arm"] == "equal"], [r for r in treated if r["arm"] == "aligned"]
    if (len(rows), len(equal), len(aligned)) != (584, 512, 64):
        raise ValueError("Wrong realized grid")
    if sum(r["local_event_changed"] for r in equal) != 140 or not all(r["local_event_changed"] for r in aligned):
        raise ValueError("First-event realization differs from frozen coverage")
    pairs = []
    for anchor in plan["anchors"]:
        aid = anchor["id"]
        for pair, phase in product(plan["target_selection"][aid]["pairs"], (3, 15)):
            for arm, delta in [("equal", sign * mag) for mag, sign in product((0.2, 0.8, 3.2, 12.8), (-1, 1))] + [("aligned", None)]:
                group = [r for r in treated if r["anchor_id"] == aid and r["pair_id"] == pair["pair_id"] and
                         r["phase"] == phase and r["arm"] == arm and (delta is None or r["delta_v"] == delta)]
                if len(group) != 2:
                    raise ValueError("Incomplete position pair")
                a = next(r for r in group if r["target"] == pair["direct_target"])
                b = next(r for r in group if r["target"] == pair["indirect_target"])
                pairs.append({"anchor_id": aid, "network_seed": anchor["network_seed"], "pair_id": pair["pair_id"],
                              "phase": phase, "arm": arm, "equal_delta_v": delta,
                              "direct_case": a["case_id"], "indirect_case": b["case_id"],
                              "actual_margin_gap": abs(a["threshold_margin"] - b["threshold_margin"]),
                              "baseline_local_event_same": a["baseline_local_spike"] == b["baseline_local_spike"],
                              "realized_local_event_same": a["treated_local_spike"] == b["treated_local_spike"],
                              "both_local_events_changed": a["local_event_changed"] and b["local_event_changed"],
                              "target_post_delta_gap": abs(a["target_post_delta"] - b["target_post_delta"]),
                              "output_count_response_same": response_vectors[a["case_id"]] == response_vectors[b["case_id"]],
                              "direct_output_count_changed": a["output_count_changed"], "indirect_output_count_changed": b["output_count_changed"],
                              "direct_delta_margin": a["delta_margin"], "indirect_delta_margin": b["delta_margin"],
                              "direct_action_changed": a["action_changed"], "indirect_action_changed": b["action_changed"]})
    curves = []
    for aid, target, phase, sign in product([a["id"] for a in plan["anchors"]], range(8), (3, 15), (-1, 1)):
        node = plan["target_selection"][aid]["targets"][target]["neuron"]
        group = sorted([r for r in equal if r["anchor_id"] == aid and r["target"] == node and r["phase"] == phase and
                        (r["delta_v"] > 0) == (sign > 0)], key=lambda r: abs(r["delta_v"]))
        if len(group) != 4:
            raise ValueError("Incomplete four-point curve")
        flags = [r["action_changed"] for r in group]
        curves.append({"anchor_id": aid, "target": node, "phase": phase, "sign": sign,
                       "action_change_pattern": "".join("T" if f else "F" for f in flags),
                       "nonmonotonic_action_change": any(flags[i] and not flags[i+1] for i in range(3)),
                       "delta_margins": [r["delta_margin"] for r in group]})
    audit = complete_unit(root / "audit")
    if audit is None:
        audit = new_unit(root / "audit")
        write_json(audit / "audit.json", {"passed": True, "branches": branches, "branch_count": len(rows),
                   "sham_count": 8, "equal_count": 512, "aligned_count": 64, "environment_advanced": False,
                   "max_injection_error": max(r["injection_max_error"] for r in rows),
                   "max_current_identity_error": max(r["current_identity_max_error"] for r in rows)})
        seal(audit)
    unit = new_unit(root / "analysis")
    for name, table in (("all_conditions", rows), ("readout_windows", windows), ("target_output_ticks", ticks),
                        ("position_pairs", pairs), ("four_point_curves", curves)):
        write_csv(unit / (name + ".csv"), table)
    strata = {}
    for key in ("arm", "phase", "network_seed", "type"):
        strata[key] = [{key: val, **aggregate([r for r in treated if r[key] == val])} for val in sorted({r[key] for r in treated})]
        write_csv(unit / ("by_" + key + ".csv"), strata[key])
    aligned_p3_pairs = [p for p in pairs if p["arm"] == "aligned" and p["phase"] == 3]
    summary = {"branches": 584, "shams": 8, "treated": aggregate(treated),
               "equal": aggregate(equal), "aligned": aggregate(aligned),
               "mother_networks": 4, "anchors": 4, "closed_loop_branches": 0,
               "windows_saved": len(windows), "target_output_ticks_saved": len(ticks),
               "position_pairs": len(pairs), "p3_aligned_pairs": len(aligned_p3_pairs),
               "p3_aligned_pairs_different_output_count_response": sum(not p["output_count_response_same"] for p in aligned_p3_pairs),
               "nonmonotonic_action_curves": sum(c["nonmonotonic_action_change"] for c in curves),
               "four_point_curves": len(curves), "strata": strata,
               "audit_completion_sha256": sha256(audit / "completion.json"),
               "later_windows_spikes_equal_count": sum(r["later_windows_spikes_equal"] for r in treated),
               "later_windows_actions_equal_count": sum(r["later_windows_actions_equal"] for r in treated)}
    write_json(unit / "summary.json", summary)
    t, e, a = summary["treated"], summary["equal"], summary["aligned"]
    report = ["# E3-B隐藏神经元先导完成摘要", "", "584条固定输入分支全部执行并在保存后重读核验。",
              "", f"- 零操作8条，与既有轨迹完全一致；等电位512条，阈值对齐64条。",
              f"- 等电位组当步局部发放改变{e['local_event_changed']}/512；阈值对齐组实现{a['local_event_changed']}/64。",
              f"- 576条受扰条件中，下游发放改变{t['downstream_spike_changed']}条，输出发放改变{t['output_spike_changed']}条，输出计数改变{t['output_count_changed']}条。",
              f"- 输出计数差改变{t['output_margin_changed']}条，六窗口内动作改变{t['action_changed']}条；首窗口动作改变{t['first_window_action_changed']}条。",
              f"- 首窗口0→1为{t['action0_to_1']}条，1→0为{t['action1_to_0']}条。",
              f"- 第3步16组阈值对齐位置对照中，{summary['p3_aligned_pairs_different_output_count_response']}组的六窗口输出计数增量不同。",
              f"- 128条四档操作曲线中，{summary['nonmonotonic_action_curves']}条动作改变标记非单调。",
              "", "## 怎样理解这轮结果", "",
              "局部阈值核验回答操作是否实现；传播、输出计数及动作分别报告，不把它们合成一个损伤分数。第3步配对只匹配类型、当步阈值余量与最初事件，目标后续发放、复位残留及不同位置的其他背景状态仍可能不同。位置对照需要结合完整轨迹判断，不直接证明某条路径必要。",
              "", "本轮没有推进环境，没有行为损伤、控制失败或闭环容许边界的测量；四个网络仍是已见的开发先导，不是独立验证。不能从动作变化条数给直接/间接连接排重要性。路径编辑、闭环和新网络留待另行设计。",
              "", "## 数据入口", "", "- all_conditions.csv：全部584条件及操作核验、传播和读出指标。",
              "- position_pairs.csv：全部288组位置配对，含实际余量差与局部事件是否仍可比。",
              "- readout_windows.csv / target_output_ticks.csv：每窗读出及目标、输出逐步记录。",
              "- four_point_curves.csv：全部128条曲线，保留无变化、反向和非单调。",
              "- 原始branches目录：每条完整全网轨迹、操作、来源与完成回执。", ""]
    (unit / "report_zh.md").write_text("\n".join(report), encoding="utf-8")
    seal(unit)
    return unit
