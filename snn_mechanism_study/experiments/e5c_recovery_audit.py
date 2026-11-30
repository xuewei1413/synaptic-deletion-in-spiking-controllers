"""Read-only E5-C audit: neural effects, closed-loop consequences and bounded coverage."""

import argparse
from pathlib import Path
from uuid import uuid4
import numpy as np
from .e5c_truth.storage import (STUDY, PROJECT, read, sha, complete, save_unit,
    arrays, receipt, check_ref, now, pin, verify)

SOURCE = STUDY / "results/E5C_M1_truth_20261030T070152_cd057f"


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def endpoint(data, snapshot):
    state = data["environment_state_after"][-1]
    pars = snapshot["parameters"]
    failed = bool(data["terminated"].any())
    cart = abs(state[0]) > pars["x_threshold"]
    angle = abs(state[2]) > pars["theta_threshold_radians"]
    assert not failed or cart or angle
    return {"windows": len(data["actions"]), "failure": failed,
        "failure_mode": ("both" if cart and angle else "cart" if cart else "angle") if failed else "completed",
        "state": state.tolist(), "normalized_cart_margin": float(1-abs(state[0])/pars["x_threshold"]),
        "normalized_angle_margin": float(1-abs(state[2])/pars["theta_threshold_radians"]),
        "cart_moving_outward": bool(state[0]*state[1] > 0),
        "pole_moving_outward": bool(state[2]*state[3] > 0)}


def compare(base, chosen, wd, initial, snap, op):
    n = min(len(base["actions"]), len(chosen["actions"]))
    first_action = first(base["actions"][:n] != chosen["actions"][:n])
    same = np.all(base["observations"][:n] == chosen["observations"][:n], axis=1)
    first_input = first(~same)
    if first_action is not None:
        assert same[:first_action+1].all()
        if first_action+1 < n:
            assert first_input == first_action+1
    events = chosen["dense_spikes"][:n].astype(int)-base["dense_spikes"][:n].astype(int)
    hidden = np.any(events[:, :, 8:126] != 0, axis=(1, 2))
    output = np.any(events[:, :, -2:] != 0, axis=(1, 2))
    counts = chosen["counts"][:n, -2:]-base["counts"][:n, -2:]
    shared_n = first_input if first_input is not None else n
    residual = 0.
    for w in range(shared_n):
        for t in range(20):
            post = (chosen["dense_v_post"][w, t-1]-base["dense_v_post"][w, t-1]) if t else (
                chosen["start_v"][w]-base["start_v"][w])
            previous = events[w, t-1] if t else np.zeros(128)
            q = chosen["voltage_injection"][w, t]-base["voltage_injection"][w, t]
            expected = .8*post + wd@previous + q
            actual = chosen["dense_v_pre"][w, t]-base["dense_v_pre"][w, t]
            residual = max(residual, float(np.max(np.abs(expected-actual))))
    assert residual < 1e-10
    out_first = np.argwhere(events[:shared_n, :, -2:] != 0)
    local = None
    if len(out_first):
        w, t, j = map(int, out_first[0])
        node = j+126
        previous = events[w, t-1] if t else np.zeros(128)
        sources = [{"node": int(k), "current_difference": float(wd[node, k]*previous[k])}
                   for k in np.flatnonzero(wd[node]*previous)]
        local = {"window": w, "tick": t, "node": node, "spike_difference": int(events[w, t, node]),
            "presynaptic_current_sources": sources,
            "base_pre_voltage": float(base["dense_v_pre"][w, t, node]),
            "operated_pre_voltage": float(chosen["dense_v_pre"][w, t, node])}
    return {"common_windows": n, "same_input_prefix_windows": shared_n,
        "first_hidden_change_window": first(hidden), "first_output_change_window": first(output),
        "first_action_change_window": first_action, "first_input_divergence_window": first_input,
        "common_action_changes": int(np.count_nonzero(base["actions"][:n] != chosen["actions"][:n])),
        "first_output_event_under_same_input": local, "same_input_voltage_equation_max_residual": residual,
        "output_count_difference_at_first_action": counts[first_action].tolist() if first_action is not None else None,
        "operation_window": op["window"], "baseline_endpoint": endpoint(base, snap),
        "selected_endpoint": endpoint(chosen, snap),
        "state_at_baseline_endpoint_with_operation": chosen["environment_state_after"][len(base["actions"])-1].tolist()
            if len(chosen["actions"]) >= len(base["actions"]) else None,
        "causal_scope": "Neural delta attribution only before input divergence; later comparisons are closed-loop total effects."}


def run():
    plan = verify(SOURCE, historical=True)
    delivery = read(complete(SOURCE / "delivery") / "delivery.json")
    analysis = check_ref(SOURCE, delivery["analysis"])
    decisions = read(analysis / "decisions.json")
    conditions = read(analysis / "conditions.json")
    assert len(decisions) == 16 and len(conditions) == 162
    root = STUDY / "results" / ("E5C_M1_recovery_audit_" + now().replace("-", "").replace(":", "").split(".")[0]+"_"+uuid4().hex[:6])
    root.mkdir()
    history = {str(SOURCE / "plan.json"): sha(SOURCE / "plan.json")}
    pin(analysis, history)
    pin(complete(SOURCE / "delivery"), history)
    rows = []
    for d in decisions:
        if not d["baseline"]["failure"]:
            continue
        g = next(g for g in plan["groups"] if g["id"] == d["group_id"])
        iu = check_ref(SOURCE, g["input_reference"])
        pin(iu, history)
        raw, snap = arrays(iu), read(iu / "environment.json")
        case_id = d["selected_case_id"]
        base_unit = complete(SOURCE / "truth" / (g["id"]+"__z"))
        chosen_unit = complete(SOURCE / "truth" / case_id)
        pin(base_unit, history)
        pin(chosen_unit, history)
        base, chosen = arrays(base_unit), arrays(chosen_unit)
        metrics = compare(base, chosen, raw["wd"], raw["initial_v"], snap, d["selected_operation"])
        candidates = [c for c in conditions if c["group_id"] == g["id"] and "candidate" in c["roles"]]
        rows.append({"group_id": g["id"], "network_seed": g["network_seed"], "operation": d["selected_operation"],
            "elapsed_steps": g["elapsed_steps"], "duration_gain": d["duration_gain"],
            "rescued": d["rescued"], "main_candidates": len(candidates),
            "completed_main_candidates": sum(not c["truth"]["failure"] for c in candidates),
            "controls": d["controls"], **metrics})
    assert len(rows) == 7 and sum(r["rescued"] for r in rows) == 1
    assert sum(r["operation"]["target"] is not None and not r["rescued"] for r in rows) == 5
    summary = {"failed_backgrounds": 7, "delayed_not_rescued": 5, "rescued": 1, "no_operation": 1,
        "new_simulations": 0, "new_training": 0,
        "max_same_input_equation_residual": max(r["same_input_voltage_equation_max_residual"] for r in rows)}
    lines = ["# E5-C：为什么改善后仍失败", "", "## 已核对的事实", "",
        "只读审计7个原失败背景，覆盖5个延迟失败、1个不干预和1个完成病例；没有新增仿真、拟合或训练。", "",
        "|背景|无操作→所选存活步数|原终止原因→所选终止原因|首动作变化窗（从1计）|本组主候选完成数|",
        "|---|---|---|---:|---:|"]
    zh = {"cart": "小车越界", "angle": "杆角越界", "both": "小车及杆角越界", "completed": "到时限完成"}
    for r in rows:
        b, s = r["baseline_endpoint"], r["selected_endpoint"]
        w = r["first_action_change_window"]
        lines.append(f"|{r['group_id']}|{b['windows']}→{s['windows']}|{zh[b['failure_mode']]}→{zh[s['failure_mode']]}|{w+1 if w is not None else '无'}|{r['completed_main_candidates']}/{r['main_candidates']}|")
    lines += ["", "## 如何解释", "",
        "所选操作的局部发放、输出及首次动作变化，可以在输入仍相同的前缀中逐步核对；膜电位差分式残差见summary.json。首次动作分开后，下一窗的环境观测也分开，后续神经活动差异包含环境反馈，不能再全部归因于同输入下的单一路径。", "",
        "5个延迟失败背景中，干预确实改善了闭环终止时长，但没有使本条轨迹保持到任务上限。所有主候选的真值均已测过，因此可分辨是否漏选已测完成方案；未发现本候选集内的完成方案，并不等于更晚操作、多次操作、其他位置或其他幅度均无法恢复。", "",
        "一次膜电位增量并没有恢复被删除的连接。后续状态仍由受损结构、阈值复位和动作反馈共同演化。这是候选机制解释；仅凭最终仍失败，还不能区分单次作用不足、后续再次产生任务相关偏差及候选覆盖不足。需要后续定向反事实实验才能判定各因素的必要性。", "",
        "c09原本在剩余任务最后一步发生物理失败，干预后同样442步但没有越界；这是真实终止结果改善，不是额外延长存活，也不当作从严重早期失稳中恢复的证据。", "",
        "不同失败类型逐例保留：杆角改善不能抵消小车位置越界。终点的坐标、速度、杆角、角速度和归一化剩余余量见conditions.json；端点量不替代整条轨迹的稳定性证明。", "",
        "## 对下一轮的约束", "",
        "新母网检验保持现有预测器和单次候选规则，不用本审计临时改选点或加入多次操作。先评价跨网络预测、实际收益和误选；若要开发持续或重复纠偏，另立版本与独立测试。", ""]
    report = root / "interpretation_zh.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    unit = save_unit(root / "analysis", {"conditions.json": rows, "summary.json": summary})
    source = Path(__file__).resolve()
    import shutil
    shutil.copy2(source, root / source.name)
    write = {"source_sha256": sha(source), "historical_files": history, "created_utc": now()}
    save_unit(root / "delivery", {"delivery.json": {"passed": True, "analysis": receipt(unit, root),
        "report_sha256": sha(report), **write}})
    assert all(sha(p) == h for p, h in history.items())
    verify(SOURCE, historical=True)
    return root


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    print(run(), flush=True)
