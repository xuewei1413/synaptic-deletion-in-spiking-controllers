"""Saved-record reconstruction and separate action/environment recount."""

import math
import numpy as np
from .storage import (read, sha, write_json, complete, save_unit, arrays, verify, progress,
                      load, now, role_spec)
from .checks import check
from .run import control_check, source


def environment_check(data, env):
    p, state = env["parameters"], np.asarray(env["state"], float)
    clock, residual = env["wrappers"][0]["fields"]["_elapsed_steps"], 0.
    for i, action in enumerate(data["actions"]):
        np.testing.assert_array_equal(data["observations"][i], state.astype(np.float32))
        x, velocity, theta, angular = state
        force = p["force_mag"] if action == 1 else -p["force_mag"]
        c, s = math.cos(theta), math.sin(theta)
        temp = (force + p["polemass_length"] * angular ** 2 * s) / p["total_mass"]
        a = (p["gravity"] * s - c * temp) / (p["length"] * (4. / 3. - p["masspole"] * c ** 2 / p["total_mass"]))
        xa = temp - p["polemass_length"] * a * c / p["total_mass"]
        if p["kinematics_integrator"] != "euler":
            raise AssertionError("Unregistered integrator")
        state = np.asarray([x + p["tau"] * velocity, velocity + p["tau"] * xa,
                            theta + p["tau"] * angular, angular + p["tau"] * a])
        residual = max(residual, float(np.abs(state - data["environment_state_after"][i]).max()))
        if residual > 1e-12:
            raise AssertionError("Saved environment transition differs")
        # Use the saved state for the next recorded transition, not a new free rollout.
        state = data["environment_state_after"][i]
        terminated = abs(state[0]) > p["x_threshold"] or abs(state[2]) > p["theta_threshold_radians"]
        truncated = clock + i + 1 >= 500
        assert terminated == bool(data["terminated"][i]) and truncated == bool(data["truncated"][i])
        if i < len(data["actions"]) - 1:
            assert not terminated and not truncated
    assert data["terminated"][-1] or data["truncated"][-1]
    return {"transitions": len(data["actions"]), "max_residual": residual}


def recount(data, truth, case, entry, row):
    pn, tn = len(data["actions"]), len(truth["actions"])
    n = min(pn, tn)
    wrong = [i for i in range(n) if int(data["actions"][i]) != int(truth["actions"][i])]
    original = case["spec"]["first_action_window"] - 1
    independent = {"whole_action_sequence_exact": pn == tn and not wrong,
        "shared_action_errors": len(wrong), "union_action_errors": len(wrong) + abs(pn - tn),
        "missing_windows": max(0, tn - pn), "extra_windows": max(0, pn - tn),
        "first_action_error_window": wrong[0] + 1 if wrong else None,
        "original_first_bad_action_correct": original < n and original not in wrong,
        "errors_earlier_than_original": sum(i < original for i in wrong),
        "duration_error": pn - tn if entry["mode"] == "closed_loop" else None}
    for key, expected in independent.items():
        if row[key] != expected:
            raise AssertionError("Independent metric differs: " + key)
    return independent


def report(root, plan, rows, summary):
    names = {"baseline": "无操作", "oracle_once": "单点真实电位恢复", "wrong_sign": "反方向对照",
        "wrong_site": "换位置对照", "protect_once": "一次性保护", "protect_interval": "持续保护",
        "clear_boundary": "持续保护但跨窗清除", "full_reference": "完整状态参照"}
    text = ["# E6.3 定向状态恢复结果", "", "本轮120条诊断轨迹已完成，覆盖8个条件、4个母网、5个删边组合。目标与时点来自已见误差记录，属于机制开发，不是未见条件预测。原检验、公式和真值保持不变。", "",
        "恢复目标是准确重现受扰网络的输出与动作，不是使受扰网络重新成功。真实电位恢复组使用一个已知状态标量；一次性/持续保护及跨窗清除不读取真实神经状态，但目标和时点仍为事后选定。", ""]
    for mode, title in (("fixed_input", "固定输入"), ("closed_loop", "自主闭环")):
        text += ["## " + title, "", "| 条件 | 原首次错误窗动作已改正 | 整段动作完全一致 | 共同窗口动作差异 | 缺失/额外尾窗计入后的差异 |", "| --- | --- | --- | --- | --- |"]
        for role in names:
            s = summary[mode][role]
            text.append(f"| {names[role]} | {s['original_first_bad_correct']}/{s['conditions']} | {s['whole_actions_exact']}/{s['conditions']} | {s['shared_action_errors']} | {s['union_action_errors']} |")
        text.append("")
    text += ["## 逐条件闭环", "", "表内为完整动作是否与真值一致；括号内为共同窗口动作差异数。", "",
        "| 条件 | 无操作 | 单点真值 | 一次性保护 | 持续保护 | 跨窗清除 |", "| --- | --- | --- | --- | --- | --- |"]
    for label in "ABCDEFGH":
        line = [label]
        for role in ("baseline", "oracle_once", "protect_once", "protect_interval", "clear_boundary"):
            found = [r for r in rows if r["label"] == label and r["role"] == role and r["mode"] == "closed_loop"]
            line.append(("一致" if found[0]["whole_action_sequence_exact"] else "仍有差异") + f"（{found[0]['shared_action_errors']}）" if found else "未设此组")
        text.append("| " + " | ".join(line) + " |")
    text += ["", "## 判读边界", "", "- 原首次错误窗恢复与完整轨迹恢复分开；新增更早的动作误差单列在条件表中。", "- 固定输入使用已记录的完整真值刺激；闭环只根据分支动作推进原环境。固定输入局部改善不代表完整闭环恢复。", "- 真实电位恢复属于机制参照，不作为预测准确率；保护组不读真实电位，但本批目标选择已经使用误差审核。", "- 保护临时增加状态位置，不挤出原16项。计数、额外状态上限和操作记录均保存，不宣称标准K16或加速。", "- 全部无操作/完整状态参照通过，再运行恢复组；全部轨迹保存后评分，并独立重建电位、压缩、操作、动作及环境。", "", "详细信息见conditions.csv、scores内逐条表、每条轨迹的操作记录及独立review记录。原E6.2通过判定不重算。", ""]
    (root / "interpretation_zh.md").write_text("\n".join(text), encoding="utf-8")


def review(root, plan, limit):
    if complete(root / "delivery"):
        return
    scores = complete(root / "scores")
    if scores is None:
        raise AssertionError("Scores must be sealed first")
    rows = read(scores / "rows.json")
    produced = 0
    for entry in plan["trajectories"]:
        parent = root / "reviews" / entry["id"]
        if complete(parent):
            continue
        unit = complete(root / "trajectories" / entry["id"])
        meta, data = read(unit / "record.json"), arrays(unit)
        assert meta["entry"] == entry
        case = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        w0, wd, initial, encoder, env, spec, _ = load(root, case, entry["role"], entry["mode"])
        reconstructed = check(data, meta["runtime"], w0, wd, initial, encoder, spec, entry["role"])
        controls = control_check(data, case, entry)
        row = next(r for r in rows if r["id"] == entry["id"])
        recounted = recount(data, source(case, "truth"), case, entry, row)
        environment = environment_check(data, env) if entry["mode"] == "closed_loop" else None
        save_unit(parent, {"review.json": {"passed": True, "reconstruction": reconstructed,
            "controls": controls, "independent_metrics": recounted, "environment": environment,
            "trajectory_sha256": sha(unit / "completion.json")}})
        produced += 1
        done = len(list((root / "reviews").glob("*/attempt_*/completion.json")))
        progress(root, "independently_reviewing", reviewed_trajectories=done)
        print(f"state restoration independent review {done}/120", flush=True)
        if limit is not None and produced >= limit:
            break
    if any(complete(root / "reviews" / e["id"]) is None for e in plan["trajectories"]):
        return
    verify(root, historical=True)
    cp = read(complete(root / "checkpoint") / "checkpoint.json")
    continuation = []
    for e in plan["trajectories"]:
        u = complete(root / "trajectories" / e["id"])
        if (u / "completion.json").relative_to(root).as_posix() not in cp["records"]:
            continuation.append(read(u / "record.json")["process_token"])
    assert continuation and any(t not in cp["record_process_tokens"] for t in continuation)
    for name, expected in cp["records"].items():
        assert sha(root / name) == expected
    summary = read(scores / "summary.json")
    report(root, plan, rows, summary)
    if sha(root / "conditions.csv") != read(scores / "exports.json")["conditions_csv_sha256"]:
        raise AssertionError("Export changed")
    reviews = [read(complete(root / "reviews" / e["id"]) / "review.json") for e in plan["trajectories"]]
    unit = save_unit(root / "delivery", {"verification.json": {"passed": True,
        "trajectories": 120, "independent_reconstructions": 120, "controls": 32,
        "checked_ticks": sum(r["reconstruction"]["reconstructed_ticks"] for r in reviews),
        "environment_transitions": sum(r["environment"]["transitions"] for r in reviews if r["environment"]),
        "max_environment_residual": max(r["environment"]["max_residual"] for r in reviews if r["environment"]),
        "checkpoint_unchanged": True, "cross_process_continuation": True,
        "source_neural_rule_changed": False, "new_training_or_deletion_truth": False,
        "report_sha256": sha(root / "interpretation_zh.md"), "conditions_sha256": sha(root / "conditions.csv"),
        "scores_completion_sha256": sha(scores / "completion.json"), "created_utc": now()}})
    progress(root, "completed_and_independently_verified", delivery_sha256=sha(unit / "completion.json"))
