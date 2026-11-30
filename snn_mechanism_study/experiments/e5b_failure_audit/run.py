"""Audit saved forecasts; never invoke a neural or environment simulator."""

import hashlib
import shutil
from pathlib import Path
from uuid import uuid4
import numpy as np
from ..e5b_path_timing.storage import (PROJECT, STUDY, read, sha, write_json, complete, arrays,
    check_ref, receipt, save_unit, now, verify, pin, context)

SOURCE = STUDY / "results/E5B_M1_path_timing_development_20261030T032852_103eff"


def failure_type(state, parameters, terminated):
    if not terminated:
        return "completed"
    x = abs(float(state[0])) > parameters["x_threshold"]
    angle = abs(float(state[2])) > parameters["theta_threshold_radians"]
    assert x or angle, "Physical failure flag without a boundary crossing"
    return "both" if x and angle else "cart" if x else "angle"


def outcome_compare(n, failed, baseline_n, baseline_failed):
    a, b = (int(not failed), int(n)), (int(not baseline_failed), int(baseline_n))
    return "better" if a > b else "worse" if a < b else "equal"


def fingerprint(data):
    h = hashlib.sha256()
    for key in ("actions", "environment_state_after", "terminated", "truncated"):
        value = np.ascontiguousarray(data[key])
        h.update(str((value.shape, value.dtype.str)).encode("ascii"))
        h.update(value.tobytes())
    return h.hexdigest()


def first(values):
    ids = np.flatnonzero(values)
    return int(ids[0]) + 1 if len(ids) else None


def record_summary(data, base, case, snapshot):
    op, w = case["operation"], case["window"]
    n, bn = len(data["actions"]), len(base["actions"])
    common = min(n, bn)
    failed, bf = bool(data["terminated"].any()), bool(base["terminated"].any())
    for key in ("actions", "observations", "environment_state_after"):
        np.testing.assert_array_equal(data[key][:w], base[key][:w])
    np.testing.assert_array_equal(data["observations"][w], base["observations"][w])
    assert first(data["actions"][:common] != base["actions"][:common]) == w + 1
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    q = np.zeros_like(data["voltage_injection"])
    q[w, op["tick"], op["target"]] = op["delta"]
    np.testing.assert_array_equal(data["voltage_injection"], q)
    params = snapshot["parameters"]
    end = min(w + 10, common)
    return {"case_id": case["id"], "group_id": case["group_id"], "operation": op,
        "windows": n, "baseline_windows": bn, "physical_failure": failed, "baseline_failure": bf,
        "outcome": outcome_compare(n, failed, bn, bf), "duration_change": n - bn,
        "failure_type": failure_type(data["environment_state_after"][-1], params, failed),
        "baseline_failure_type": failure_type(base["environment_state_after"][-1], params, bf),
        "terminal_state": data["environment_state_after"][-1].tolist(),
        "common_windows": common, "common_action_differences": int(np.sum(data["actions"][:common] != base["actions"][:common])),
        "first_action_difference": w + 1, "baseline_counts_at_intervention": base["counts"][w, -2:].tolist(),
        "counts_at_intervention": data["counts"][w, -2:].tolist(),
        "baseline_action_at_intervention": int(base["actions"][w]), "action_at_intervention": int(data["actions"][w]),
        "next_state_difference": (data["environment_state_after"][w] - base["environment_state_after"][w]).tolist(),
        "first10_mean_abs_angle": float(np.mean(abs(data["environment_state_after"][w:end, 2]))),
        "baseline_first10_mean_abs_angle": float(np.mean(abs(base["environment_state_after"][w:end, 2]))),
        "behavior_fingerprint": fingerprint(data)}


def canceled_record(case, data, base, wd):
    w, op = case["window"], case["operation"]
    k, h = op["tick"], op["target"]
    events = np.argwhere(data["dense_spikes"][0, :, 126:] != base["dense_spikes"][w, :, 126:])
    rows = []
    for tick, oi in events:
        output = int(oi + 126)
        ds = data["dense_spikes"][0, tick-1].astype(int) - base["dense_spikes"][w, tick-1].astype(int)
        parents = [{"source": int(j), "source_spike_change": int(ds[j]), "weight_to_output": float(wd[output, j]),
            "current_change": float(wd[output, j] * ds[j]), "target_to_source_weight": float(wd[j, h])}
            for j in np.flatnonzero(ds * wd[output])]
        current = float(data["dense_synaptic"][0, tick, output] - base["dense_synaptic"][w, tick, output])
        np.testing.assert_allclose(current, sum(p["current_change"] for p in parents), rtol=0, atol=1e-12)
        rows.append({"tick_one_based": int(tick)+1, "output": output,
            "spike_change": int(data["dense_spikes"][0, tick, output])-int(base["dense_spikes"][w, tick, output]),
            "parents": parents, "current_change": current,
            "baseline_pre": float(base["dense_v_pre"][w, tick, output]), "operated_pre": float(data["dense_v_pre"][0, tick, output])})
    dc = data["counts"][0, -2:] - base["counts"][w, -2:]
    assert dc[0] == dc[1] and int(data["actions"][0]) == int(base["actions"][w])
    return {"case_id": case["id"], "operation": op, "baseline_counts": base["counts"][w, -2:].tolist(),
        "surrogate_counts": case["surrogate_counts"], "full_counts": data["counts"][0, -2:].tolist(),
        "count_change": dc.tolist(), "readout_margin_change": int(dc[1]-dc[0]), "events": rows}


def audit():
    plan = verify(SOURCE, historical=True)
    du = complete(SOURCE / "delivery")
    delivery = read(du / "delivery.json")
    au = check_ref(SOURCE, delivery["analysis"])
    su = check_ref(SOURCE, delivery["shortlist"])
    old_analysis = read(au / "analysis.json")
    selection = read(su / "shortlist.json")
    refs = {}
    for path in (SOURCE / "manifest.json", SOURCE / "plan.json", SOURCE / "development_zh.md"):
        refs[str(path)] = sha(path)
    for u in (du, au, su):
        pin(u, refs)
    rows, selected, cancellations, equivalents = [], [], [], []
    for group in plan["groups"]:
        gid = group["id"]
        _, raw, base, _, snapshot = context(SOURCE, plan, gid)
        pin(check_ref(SOURCE, group["input_reference"]), refs)
        pin(check_ref(SOURCE, group["baseline_reference"]), refs)
        decision = next(g for g in old_analysis["groups"] if g["id"] == gid)["decision"]["selected_case_id"]
        classes = {}
        for c in selection["cases"]:
            if c["group_id"] != gid:
                continue
            u = complete(SOURCE / "forecasts" / c["id"])
            pin(u, refs)
            review = complete(SOURCE / "forecast_reviews" / c["id"])
            assert read(review / "review.json")["passed"]
            pin(review, refs)
            data = arrays(u)
            row = record_summary(data, base, c, snapshot)
            rows.append(row)
            classes.setdefault(row["behavior_fingerprint"], []).append(c["id"])
            if c["id"] == decision:
                selected.append({**row, "network_seed": group["network_seed"]})
        equivalents.extend({"group_id": gid, "fingerprint": key, "case_ids": ids} for key, ids in classes.items())
        for c in plan["cases"]:
            if c["group_id"] != gid or c["role"] != "probe":
                continue
            review = complete(SOURCE / "probe_reviews" / c["id"])
            rv = read(review / "review.json")
            assert rv["passed"]
            pin(review, refs)
            if not rv["effect"]["action_changed"]:
                u = complete(SOURCE / "probes" / c["id"])
                pin(u, refs)
                cancellations.append(canceled_record(c, arrays(u), base, raw["wd"]))
    summary = {"model_forecasts": len(rows), "better": sum(r["outcome"] == "better" for r in rows),
        "worse": sum(r["outcome"] == "worse" for r in rows), "equal": sum(r["outcome"] == "equal" for r in rows),
        "physically_failed": sum(r["physical_failure"] for r in rows),
        "unique_behavior_trajectories_within_group": len(equivalents),
        "shortlisted_amplitude_magnitudes": sorted({abs(r["operation"]["delta"]) for r in rows}),
        "selected_still_failed": sum(r["physical_failure"] for r in selected),
        "selected_failure_modes": {kind: sum(r["failure_type"] == kind for r in selected) for kind in ("angle", "cart", "both")},
        "nonpreserved_local_surrogates": len(cancellations), "new_simulation": 0, "new_truth": 0}
    assert summary["model_forecasts"] == 64 and len(selected) == 6
    assert all(sha(path) == digest for path, digest in refs.items())
    verify(SOURCE, historical=True)
    return {"summary": summary, "rows": rows, "selected": selected, "local_cancellations": cancellations,
        "behavior_equivalence_classes": equivalents}, refs


def report(result):
    s = result["summary"]
    lines = ["# E5-B 失败与负面后果分析", "",
        "本报告只读复算已有64条完整模型预测、308条单窗审核及相关基线；没有新增仿真、训练或真值。这里的失败是模型所预测的控制失败，尚不能判断新操作的预测是否与完整SNN真值一致。", "",
        "## 1. 不是只有所选方案需要检查", "",
        f"64候选中，{s['better']}条预测优于本背景无操作、{s['worse']}条更差、{s['equal']}条相同；{s['physically_failed']}条仍预测物理失败。每背景内部按完整动作/环境/终止序列去重后共有{s['unique_behavior_trajectories_within_group']}种行为轨迹，64不是64个独立样本。", "",
        "## 2. 所选后仍失败的四个背景", "",
        "|背景|基线→所选预测步数|最终越界|判断|", "|---|---:|---|---|"]
    for r in result["selected"]:
        if r["physical_failure"]:
            mode = {"cart": "小车位置", "angle": "杆角", "both": "两者"}[r["failure_type"]]
            lines.append(f"|{r['group_id']}|{r['baseline_windows']}→{r['windows']}|{mode}|动作已改变，改善尚不足以完成任务|")
    lines += ["", "g02/g03/g05最终杆角分别为0.21257/0.21084/0.21523 rad，超过记录参数的0.20944 rad边界。g04小车到-2.41857，超过位置边界-2.4，而杆角仅-0.01246 rad；这是位置漂移失败，不能只用杆角或输出幅度评价控制。", "",
        "这些操作均只施加一次，连接删除及原控制规则随后不变。记录支持暂时改变轨迹、但未维持到任务结束；不能据此判定网络不可修复，也不能把仍失败当作预测公式已经算错。", "",
        "## 3. 同位置、同幅度，换时刻可转为有害", "",
        "g06的18号神经元、-0.6、内部第3步：动作窗6预测从171步延长至467步并完成；动作窗11却只存活64步。这两个操作的神经元、幅度和内部步相同，施加时的神经和环境状态不同。位置是否能传播到输出，还不足以判断动作在当时是否有益。", "",
        "g03也有24步与20步的候选，而基线为22步；g04最差131步，基线291步。换位置/换时刻的对照必须先选定再预测，不能在结果出来后挑一个最差的当对照。", "",
        "## 4. 两个单步代理遗漏了什么", "",
        "第一例g05/w04/44号：直接路径使127号输出在第2步多发一次；44→36/53→126又使126号输出在第3步多发一次。代理17:17→17:18，完整计算却为18:18，两边都增加1，计数差不变，动作仍为0。", "",
        "第二例g05/w11/84号：先使127号输出第3步少发一次；84→64→126再使126号第4步少发一次。代理17:18→17:17，完整为16:17，两边都减少1，计数差仍不变，动作仍为1。", "",
        "这不是注入没有执行，也不是完整递推缺少该变量。缺项在单步筛选近似：它只看下一步直接输出，没有纳入随后另一输出的并行传播。完整单窗计算已将两例筛出，未让其进入64条闭环短名单。", "",
        "## 5. 不宜用即时状态改善替代完整后果", "",
        "g05所选方案在操作后10窗的平均绝对杆角为0.02143 rad，高于基线0.01145 rad，但预测存活仍从39增至164步。g07同样存在短期平均杆角较大而最终预测完成的情况。短期角度变小、输出变化更大或一次动作翻转，都不能单独作为纠偏收益函数。", "",
        "## 6. 当前候选覆盖的边界", "",
        "308单窗包含四档幅度，但低代价优先的64条闭环短名单全部为|增量|=0.6。这里只比较了有限的单次操作，没有检验所有1.8幅度、重复反馈纠偏或结构修复；35种行为轨迹还提示不同位置可能产生行为等价的作用。本轮不据此增加幅度或改排序。", "",
        "下一轮应冻结当前筛选和选择规则，另留E5起点/背景组合，加入同预算位置、时刻及反方向对照；全部候选与对照预测封存之后，再授权运行真值。真实动作差异、失败时间、实际收益和误选风险分别评价。", ""]
    return "\n".join(lines)


def main():
    from .test_audit import startup_checks
    tests = startup_checks()
    result, inputs = audit()
    root = STUDY / "results" / ("E5B_M1_failure_audit_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    sources = {PROJECT / rel: digest for rel, digest in read(SOURCE / "manifest.json")["source_sha256"].items()}
    sources.update({p: sha(p) for p in Path(__file__).parent.glob("*.py")})
    for p, digest in sources.items():
        target = root / "execution_sources" / p.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        assert sha(target) == digest
    write_json(root / "manifest.json", {"source_sha256": {p.relative_to(PROJECT).as_posix(): h for p, h in sources.items()},
        "input_sha256": inputs, "source_result_root": str(SOURCE), "new_simulation": 0, "new_truth": 0, "created_utc": now()})
    u = save_unit(root / "analysis", {"analysis.json": result, "tests.json": tests})
    (root / "interpretation_zh.md").write_text(report(result), encoding="utf-8")
    assert all(sha(p) == h for p, h in inputs.items())
    assert all(sha(p) == h for p, h in sources.items())
    save_unit(root / "delivery", {"delivery.json": {"analysis": receipt(u, root), "report_sha256": sha(root / "interpretation_zh.md"),
        "passed": True, "new_simulation": 0, "new_truth": 0, "created_utc": now()}})
    print(root)
    print(result["summary"])


if __name__ == "__main__":
    main()
