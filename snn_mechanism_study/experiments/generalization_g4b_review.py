"""Independent saved-array G4-B equations, action accounting and mechanism review."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
from .e3c_formula_audit_v2.run import save_unit, write_json
from .generalization_g1_review import read, sha, unit, arrays, env_after
from .generalization_g3_review import score, consequence, event, same
from .generalization_g3_core import edits
from .generalization_g4b_core import baseline


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY/"results/M1_generalization_G4B_20261113_v1"


def unpack(x):
    return np.unpackbits(x, count=128, axis=-1, bitorder="little").astype(bool)


def audit(data, w, enc, snapshot, initial, spec, branch, prediction, forced):
    n, pre = len(data["actions"]), data["threshold_pre"]
    s = unpack(data["spikes_packed"])
    assert n > 0 and pre.shape == (n, 20, 128) and np.isfinite(pre).all()
    np.testing.assert_array_equal(pre >= .4, s)
    post = np.where(s, 0., pre)
    effective = data["effective_v_post"] if prediction else post
    np.testing.assert_array_equal(data["start_v"][0], initial)
    np.testing.assert_array_equal(effective[:, -1], data["window_final_v"])
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(s.sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    previous = np.concatenate((np.zeros((n, 1, 128)), s[:, :-1].astype(float)), axis=1)
    previous_v = np.concatenate((data["start_v"][:, None], effective[:, :-1]), axis=1)
    current, edit = previous@w.T, np.zeros_like(pre)
    role = "N" if branch["role"] == "A" else branch["role"]
    changes = edits(w, spec, role)
    for tick in sorted({e[0] for e in changes}):
        matrix = w.copy()
        for at, j, i, value in changes:
            if at == tick:
                matrix[j, i] = value
        current[0, tick] = matrix@previous[0, tick] if previous[0, tick].any() else np.zeros(128)
        edit[0, tick] = (matrix-w)@previous[0, tick]
    calculated = .8*previous_v
    calculated += current
    calculated[:, :, :8] += data["encoded_drive"][:, None]*1.0/5.
    nr = float(abs(calculated-pre).max())
    assert nr <= 1e-12
    np.testing.assert_array_equal(edit, data["edit_current"])
    np.testing.assert_allclose(data["output_current"], current[:, :, -2:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(data["selected_output_current"], current[:, :, spec["output"]], rtol=0, atol=1e-12)
    direct = w[spec["output"], spec["target"]]*previous[:, :, spec["target"]]
    if role in ("B", "RB"):
        direct[0, spec["tick"]+1] = 0.
    np.testing.assert_array_equal(direct, data["selected_direct_current"])
    z = (data["observations"].astype(float)-np.array(enc["mu"]))/np.array(enc["sigma"])
    cl = np.clip(z, -enc["clip"], enc["clip"])
    drive = np.empty((n, 8))
    drive[:, ::2] = enc["input_gain"]*np.maximum(cl, 0)
    drive[:, 1::2] = enc["input_gain"]*np.maximum(-cl, 0)
    np.testing.assert_array_equal(z, data["preclip_z"])
    np.testing.assert_array_equal(drive, data["encoded_drive"])
    np.testing.assert_array_equal(abs(z)>enc["clip"], data["clipped_coordinate_mask"])
    if prediction:
        rs = unpack(data["reference_spikes_packed"])
        rp = np.where(rs, 0., data["reference_pre"])
        np.testing.assert_array_equal(rs, data["reference_pre"] >= .4)
        np.testing.assert_array_equal(rp, data["reference_post"])
        rv0 = np.concatenate((initial[None], rp[:-1, -1]), axis=0)
        rv = np.concatenate((rv0[:, None], rp[:, :-1]), axis=1)
        rsp = np.concatenate((np.zeros((n, 1, 128)), rs[:, :-1].astype(float)), axis=1)
        ur = .8*rv
        ur += rsp@w.T
        ur[:, :, :8] += drive[:, None]/5.
        assert abs(ur-data["reference_pre"]).max() <= 1e-12
        core = unpack(data["base_correction_mask_packed"])
        memory = unpack(data["memory_mask_packed"])
        saved = unpack(data["guard_saved_mask_packed"])
        incoming = unpack(data["guard_incoming_mask_packed"])
        assert (core[:, :, 8:126].sum(axis=2) <= 20).all()
        assert (memory[:, :, 8:126].sum(axis=2) <= 16).all()
        assert not (core & memory).any() and not memory[:, :, np.r_[0:8, 126:128]].any()
        assert not saved[:, :-1].any() and (saved.sum(axis=2) <= 1).all()
        expected_incoming = np.zeros_like(incoming)
        expected_incoming[1:, 0] = saved[:-1, -1]
        np.testing.assert_array_equal(incoming, expected_incoming)
        reconstructed = np.where(core, post, rp)+data["memory_after"]
        reconstructed = np.where(saved, post, reconstructed)
        np.testing.assert_array_equal(reconstructed, effective)
        np.testing.assert_array_equal(data["compression_injection"], effective-post)
        np.testing.assert_array_equal(data["memory_after"] != 0., memory)
        mb0 = np.concatenate((np.zeros((1, 128)), data["memory_after"][:-1, -1]), axis=0)
        mb = np.concatenate((mb0[:, None], data["memory_after"][:, :-1]), axis=1)
        np.testing.assert_array_equal(mb, data["memory_before"])
    expected_actions = data["actions"].copy()
    override = np.zeros(n, bool)
    if branch["role"] == "A":
        assert branch["mode"] == "closed_loop" and forced in (0, 1)
        expected_actions[0] = forced
        override[0] = True
        assert not data["edit_current"].any()
    else:
        assert forced is None
    np.testing.assert_array_equal(data["executed_actions"], expected_actions)
    np.testing.assert_array_equal(data["action_override"], override)
    er = 0.
    t = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if branch["mode"] == "closed_loop":
        np.testing.assert_array_equal(data["environment_states"][0], snapshot["state"])
        np.testing.assert_array_equal(data["observations"], data["environment_states"].astype(np.float32))
        np.testing.assert_array_equal(data["next_observations"], data["environment_state_after"].astype(np.float32))
        np.testing.assert_array_equal(data["environment_states"][1:], data["environment_state_after"][:-1])
        er = float(abs(env_after(data["environment_states"], expected_actions)-data["environment_state_after"]).max())
        assert er <= 1e-12
        after = data["environment_state_after"]
        physical = (abs(after[:, 0])>2.4) | (abs(after[:, 2])>12*np.pi/180)
        np.testing.assert_array_equal(data["terminated"], physical)
        np.testing.assert_array_equal(data["truncated"], np.arange(t+1, t+n+1) >= 500)
        np.testing.assert_array_equal(data["elapsed_steps"], np.arange(t, t+n))
        np.testing.assert_array_equal(data["rewards"], np.ones(n))
        np.testing.assert_array_equal(data["cart_margin"], 1-abs(after[:, 0])/2.4)
        np.testing.assert_array_equal(data["pole_margin"], 1-abs(after[:, 2])/(12*np.pi/180))
        np.testing.assert_array_equal(data["cart_outward_speed"], np.sign(after[:, 0])*after[:, 1])
        np.testing.assert_array_equal(data["pole_outward_speed"], np.sign(after[:, 2])*after[:, 3])
        assert not physical[:-1].any() and not data["truncated"][:-1].any()
        assert physical[-1] or data["truncated"][-1]
    else:
        assert n == 20 and "environment_states" not in data
    return nr, er


def prediction_score(a, d, mode):
    result = score(a, d, mode)
    result["whole_executed_actions_exact"] = bool(np.array_equal(a["executed_actions"], d["executed_actions"]))
    result["action_override_exact"] = bool(np.array_equal(a["action_override"], d["action_override"]))
    return result


def effects(d, n, mode):
    result = consequence(d, n, mode)
    common = min(len(d["actions"]), len(n["actions"]))
    result.update(first_readout_changed=bool(d["actions"][0] != n["actions"][0]),
        first_executed_changed=bool(d["executed_actions"][0] != n["executed_actions"][0]),
        executed_changed=bool(len(d["actions"]) != len(n["actions"]) or
            (d["executed_actions"][:common] != n["executed_actions"][:common]).any()),
        first_window_output_count_l1=int(abs(d["counts"][0, -2:].astype(int)-n["counts"][0, -2:].astype(int)).sum()))
    if mode == "closed_loop":
        result["duration_change"] = len(d["actions"])-len(n["actions"])
        result["failure_axis_changed"] = bool(d["terminated"][-1] and n["terminated"][-1] and
            (result["cart_crossed"] != bool(abs(n["environment_state_after"][-1, 0])>2.4) or
             result["angle_crossed"] != bool(abs(n["environment_state_after"][-1, 2])>12*np.pi/180)))
    return result


def review(root):
    from .generalization_g4b_run import verify, context, weights, expected_baseline, BranchBudget
    from .e5d_new_parents.storage import check_ref
    p = verify(root)
    gate = read(unit(root/"prediction_gate")/"record.json")
    assert gate["formal"] == 514 and unit(root/"truth_gate")
    seal_time = datetime.fromisoformat(read(unit(root/"prediction_gate")/"completion.json")["finished_at_utc"])
    source_time = datetime.fromisoformat(read(unit(root/"source_validation_gate")/"completion.json")["finished_at_utc"])
    assert read(unit(root/"source_validation_gate")/"record.json")["passed"]
    enc = read(root/"normalization/encoder.json")
    rows, interactions, opportunities, contrasts = [], [], [], []
    grouped, used = {}, {"forecasts": set(), "truth": set()}
    max_n, max_e = 0., 0.

    def mark(u, phase, require_source=True):
        r = read(u/"record.json")
        reserve = check_ref(root, r["reservation"])
        used[phase].add(str(reserve))
        if phase == "truth":
            when = datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"])
            assert when > seal_time
            if require_source:
                assert when > source_time
        return r

    for b in p["branches"]:
        meta, raw = context(root, p, b)
        nu = check_ref(Path(p["network_root"]), p["networks"][str(b["network_seed"])])
        w, _ = weights(str(nu))
        units = {phase: unit(root/phase/b["id"]) for phase in ("forecasts", "truth")}
        data = {phase: arrays(u) for phase, u in units.items()}
        forced = meta["forced_actions"][b["side"]] if b["role"] == "A" else None
        for phase, d in data.items():
            mark(units[phase], phase)
            nr, er = audit(d, w, enc, meta["snapshots"][b["side"]], raw["initial_"+b["side"]],
                meta["selection"]["spec"], b, phase == "forecasts", forced)
            max_n, max_e = max(max_n, nr), max(max_e, er)
            if b["mode"] == "fixed_input":
                np.testing.assert_array_equal(d["observations"], raw["fixed_"+b["side"]])
        n = expected_baseline(root, p, b)
        row = dict(**b, group=meta["group"], absolute_window=meta["selection"]["spec"]["absolute_window"],
            prediction_score=prediction_score(data["forecasts"], data["truth"], b["mode"]),
            actual=effects(data["truth"], n, b["mode"]), predicted=effects(data["forecasts"], n, b["mode"]),
            actual_budget=read(units["truth"]/"record.json")["metrics"],
            predicted_budget=read(units["forecasts"]/"record.json")["metrics"])
        if b["family"] == "path":
            row["actual_event"] = event(data["truth"], w, meta["selection"]["spec"])
            row["predicted_event"] = event(data["forecasts"], w, meta["selection"]["spec"])
        rows.append(row)
        grouped.setdefault((b["context"], b["side"], b["mode"]), {})[b["role"]] = row
    for phase in ("forecasts", "truth"):
        for b in p["repeats"]:
            u = unit(root/"repeat"/phase/b["id"])
            same(arrays(u), arrays(unit(root/phase/b["id"])), byte=True)
            assert read(u/"record.json")["pid"] != read(unit(root/phase/b["id"])/"record.json")["pid"]
            mark(u, phase)
    for b in p["engineering"]:
        u = unit(root/"engineering/truth"/b["id"])
        d, n = arrays(u), expected_baseline(root, p, b)
        same({k: d[k] for k in n}, n, byte=True)
        mark(u, "truth", require_source=False)
    for (cid, side, mode), g in sorted(grouped.items()):
        meta, _ = context(root, p, next(b for b in p["branches"] if b["context"] == cid))
        spec = meta["selection"]["spec"]
        nu = check_ref(Path(p["network_root"]), p["networks"][str(meta["network_seed"])])
        w, _ = weights(str(nu))
        values = {}
        for kind in ("actual", "predicted"):
            e = {role: g[role][kind+"_event"] for role in ("P", "R", "B", "RB")}
            interaction = e["R"]["output_current_next"]-e["P"]["output_current_next"]-e["RB"]["output_current_next"]+e["B"]["output_current_next"]
            direct = float(w[spec["output"], spec["target"]])*(int(e["R"]["target_fired"])-int(e["P"]["target_fired"]))
            assert abs(interaction-direct) <= 1e-12
            values[kind] = dict(interaction=interaction, direct_formula=direct, residual=interaction-direct)
        interactions.append(dict(context=cid, side=side, mode=mode, **values,
            prediction_matches=abs(values["actual"]["interaction"]-values["predicted"]["interaction"]) <= 1e-12))
        if mode == "closed_loop":
            pa, aa = g["P"]["actual"], g["A"]["actual"]
            opportunities.append(dict(context=cid, side=side, network_seed=meta["network_seed"], group=meta["group"],
                P=pa, A=aa, P_realized_first_action=pa["first_executed_changed"],
                A_duration_benefit=aa["duration_change"] > 0, P_duration_benefit=pa["duration_change"] > 0,
                A_rescue=aa["failure_to_success"], P_rescue=pa["failure_to_success"],
                interpretation="A tests one prescribed action only, not general recoverability"))
    for cid in p["contexts"]:
        g0, gc = (grouped[cid, side, "closed_loop"] for side in ("D0", "DC"))
        if "M" not in g0 or "M" not in gc:
            contrasts.append(dict(context=cid, available=False, reason="original_matched_edge_missing"))
            continue
        components = {side: {r: grouped[cid, side, "closed_loop"][r]["actual"]["loss"] for r in ("P", "M")}
                      for side in ("D0", "DC")}
        c = (components["DC"]["P"]-components["DC"]["M"])-(components["D0"]["P"]-components["D0"]["M"])
        contrasts.append(dict(context=cid, available=True, C=c, components=components,
                              network_seed=g0["P"]["network_seed"], group=g0["P"]["group"]))
    budgets = {}
    for phase in ("forecasts", "truth"):
        b = BranchBudget(root, phase)
        journals = {str(u) for u, _ in b.records}
        assert used[phase].issubset(journals)
        budgets[phase] = dict(**b.counts(), completed_records=len(used[phase]),
                             unmatched_reservations=len(journals)-len(used[phase]))
    path = [r for r in rows if r["family"] == "path"]
    action = [r for r in rows if r["family"] == "action"]
    closed = [r for r in rows if r["mode"] == "closed_loop"]
    summary = dict(stage="completed_reviewed", formal_forecasts=514, formal_truth=514,
        path_branches=472, action_controls=42, contexts=21, known_success_contexts=8,
        known_failed_contexts=13, source_references=84, registered_repeats=8, engineering_truth=16,
        path_whole_actions_exact=sum(r["prediction_score"]["whole_action_trajectory_exact"] for r in path),
        path_whole_outputs_exact=sum(r["prediction_score"]["whole_output_spikes_exact"] for r in path),
        all_readout_actions_exact=sum(r["prediction_score"]["whole_action_trajectory_exact"] for r in rows),
        all_executed_actions_exact=sum(r["prediction_score"]["whole_executed_actions_exact"] for r in rows),
        all_outputs_exact=sum(r["prediction_score"]["whole_output_spikes_exact"] for r in rows),
        closed_loop_branches=len(closed), closed_environment_exact=sum(r["prediction_score"]["environment_trajectory_exact"] for r in closed),
        closed_terminal_exact=sum(r["prediction_score"]["terminal_exact"] for r in closed),
        hidden_pre_max_abs=max(r["prediction_score"]["hidden_pre_max_abs"] for r in rows),
        path_interactions=len(interactions), path_interaction_matches=sum(r["prediction_matches"] for r in interactions),
        path_interaction_nonzero=sum(abs(r["actual"]["interaction"]) > 1e-12 for r in interactions),
        matched_contexts=sum(r["available"] for r in contrasts),
        max_neural_residual=max_n, max_environment_residual=max_e, budgets=budgets,
        new_training=0, scope="Outcome-enriched known-case mechanism development; not held-out generalization proof")
    per_role = []
    for role in ("P", "M", "L", "R", "B", "RB", "A"):
        for mode in ("fixed_input", "closed_loop"):
            subset = [r for r in rows if r["role"] == role and r["mode"] == mode]
            if not subset:
                continue
            per_role.append(dict(role=role, mode=mode, count=len(subset),
                output_changed=sum(r["actual"]["output_changed"] for r in subset),
                first_readout_changed=sum(r["actual"]["first_readout_changed"] for r in subset),
                whole_readout_changed=sum(r["actual"]["action_changed"] for r in subset),
                executed_changed=sum(r["actual"]["executed_changed"] for r in subset),
                duration_changed=sum(r["actual"].get("duration_change", 0) != 0 for r in subset),
                success_to_failure=sum(r["actual"].get("success_to_failure", False) for r in subset),
                failure_to_success=sum(r["actual"].get("failure_to_success", False) for r in subset),
                failure_axis_changed=sum(r["actual"].get("failure_axis_changed", False) for r in subset)))
    outputs = {"summary.json": summary, "branch_results.json": rows, "per_role_results.json": per_role,
        "path_interactions.json": interactions, "paired_path_contrasts.json": contrasts,
        "action_opportunity_results.json": opportunities}
    for name, value in outputs.items():
        write_json(root/name, value)
    lines = ["# G4-B较晚路径机制开发结果", "", "514正式预测及514新增真值全部完成，路径472条、单次执行动作对照42条。",
        "21个已见D0/DC配对，8个成功背景、13个失败背景；84自然后缀引用、各8重复和16自然工程重放完成。",
        "全部预测先封存，16自然暖状态重放通过后才正式受扰真值；不训练、不扩搜、不按结果换目标。", "",
        "## 过程预测", "", f"路径完整输出/动作一致分别{summary['path_whole_outputs_exact']}/472、{summary['path_whole_actions_exact']}/472。",
        f"全分支SNN读出/实际执行动作一致分别{summary['all_readout_actions_exact']}/514、{summary['all_executed_actions_exact']}/514；A不作为神经纠偏成功率。",
        f"闭环环境/终止一致分别{summary['closed_environment_exact']}/{len(closed)}、{summary['closed_terminal_exact']}/{len(closed)}。",
        f"隐藏pre最大预测误差{summary['hidden_pre_max_abs']:.6g}；自身神经递推残差{max_n:.3g}、环境{max_e:.3g}。", "",
        "## 实际后果", "", "|角色|模式|条数|首窗读出改变|全程读出改变|时长改变|完成转失败|失败转完成|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in per_role:
        lines.append(f"|{r['role']}|{r['mode']}|{r['count']}|{r['first_readout_changed']}|{r['whole_readout_changed']}|{r['duration_changed']}|{r['success_to_failure']}|{r['failure_to_success']}|")
    lines += ["", f"局部路径交互{len(interactions)}个背景-模式记录，非零{summary['path_interaction_nonzero']}，预测匹配{summary['path_interaction_matches']}；不视为独立母网。",
        f"原匹配边可用{summary['matched_contexts']}配对；缺M不补，四个C组成量逐项保留。", "",
        "## 判读范围", "", "单事件静态候选不保证整窗动作改变，抵消、反向效果及无效都保留。A只检验这个时点一次相反动作，不代表最优动作或一般可恢复性。",
        "位置风险与杆角风险分别保留，失败转移不视为恢复。改善、救回、延缓失败与原500截止完成分开判断。",
        "这些是已见结果富集的机制开发，不是自然泛化率、新条件、新母网或普适结构质量结论；同母网多背景和两个模式不能增加独立样本数。",
        "完成后不自动扩样、训练、调参或修改论文。所有逐条件结果及机会对照见对应JSON。"]
    (root/"RESULTS_ZH.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    review_parent = root/"saved_record_review"
    if not list(review_parent.glob("attempt_*/completion.json")):
        save_unit(review_parent, {"record.json": dict(passed=True, saved_arrays_only=True,
            new_model_calls=0, new_environment_steps=0, summary_sha256=sha(root/"summary.json"),
            report_sha256=sha(root/"RESULTS_ZH.md"), budgets=budgets)})
    write_json(root/"status.json", dict(**summary, updated_utc=datetime.now().astimezone().isoformat()))
    print("G4-B REVIEWED 514 formal each", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    review(ap.parse_args().root.resolve())
