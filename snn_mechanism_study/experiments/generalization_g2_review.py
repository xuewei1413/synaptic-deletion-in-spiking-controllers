"""Independent saved-array equations and paired G2 history contrasts; no rollouts."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from .generalization_g1_review import read, sha, unit, arrays, env_after
from .e3c_formula_audit_v2.run import save_unit, write_json


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY/"results/M1_generalization_G2_20261111_v1"


def equal(a, b, byte=False):
    assert set(a) == set(b)
    zeros = 0
    for k, x in a.items():
        y = b[k]
        assert x.dtype == y.dtype and x.shape == y.shape, k
        np.testing.assert_array_equal(x, y)
        if byte:
            assert x.tobytes() == y.tobytes(), k
        if x.dtype.kind == "f":
            zeros += int(((x == 0) & (y == 0) & (np.signbit(x) != np.signbit(y))).sum())
    return zeros


def unpack(data):
    return np.unpackbits(data["spikes_packed"], count=128, axis=-1, bitorder="little").astype(bool)


def audit(data, initial, w, enc, branch, snapshot):
    pre, s = data["threshold_pre"], unpack(data)
    n = len(data["actions"])
    assert pre.shape == (n, 20, 128) and n > 0 and np.isfinite(pre).all()
    np.testing.assert_array_equal(pre >= .4, s)
    post = np.where(s, 0., pre)
    prev = np.concatenate((data["start_v"][:, None, :], post[:, :-1]), axis=1)
    previous_s = np.concatenate((np.zeros((n, 1, 128)), s[:, :-1].astype(float)), axis=1)
    calculated = .8*prev
    calculated += previous_s @ w.T
    calculated[:, :, :8] += data["encoded_drive"][:, None, :]/5.
    residual = float(abs(calculated-pre).max())
    assert residual <= 1e-12
    np.testing.assert_array_equal(data["start_v"][0], initial)
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(post[:, -1], data["window_final_v"])
    np.testing.assert_array_equal(s.sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    z = (data["observations"].astype(float)-np.array(enc["mu"]))/np.array(enc["sigma"])
    cl = np.clip(z, -enc["clip"], enc["clip"])
    drive = np.empty((n, 8))
    drive[:, ::2] = enc["input_gain"]*np.maximum(cl, 0)
    drive[:, 1::2] = enc["input_gain"]*np.maximum(-cl, 0)
    np.testing.assert_array_equal(z, data["preclip_z"])
    np.testing.assert_array_equal(drive, data["encoded_drive"])
    np.testing.assert_array_equal(abs(z)>enc["clip"], data["clipped_coordinate_mask"])
    env_residual = 0.
    if branch["mode"] == "closed_loop":
        t = branch["completed_steps"]
        np.testing.assert_array_equal(data["elapsed_steps"], np.arange(t, t+n))
        np.testing.assert_array_equal(data["environment_states"][0], snapshot["state"])
        np.testing.assert_array_equal(data["observations"][0], np.array(snapshot["observation"], np.float32))
        np.testing.assert_array_equal(data["observations"], data["environment_states"].astype(np.float32))
        np.testing.assert_array_equal(data["next_observations"], data["environment_state_after"].astype(np.float32))
        np.testing.assert_array_equal(data["environment_states"][1:], data["environment_state_after"][:-1])
        env_residual = float(abs(env_after(data["environment_states"], data["actions"])-data["environment_state_after"]).max())
        assert env_residual <= 1e-12
        after = data["environment_state_after"]
        physical = (abs(after[:, 0])>2.4) | (abs(after[:, 2])>12*np.pi/180)
        np.testing.assert_array_equal(data["terminated"], physical)
        np.testing.assert_array_equal(data["truncated"], data["elapsed_steps"]+1 >= 500)
        np.testing.assert_array_equal(data["rewards"], np.ones(n))
        assert not data["terminated"][:-1].any() and not data["truncated"][:-1].any()
        assert data["terminated"][-1] or data["truncated"][-1]
        assert n <= 500-t
        np.testing.assert_array_equal(data["cart_margin"], 1-abs(after[:, 0])/2.4)
        np.testing.assert_array_equal(data["pole_margin"], 1-abs(after[:, 2])/(12*np.pi/180))
    else:
        assert n <= 20 and "environment_state_after" not in data
    return residual, env_residual


def own_initial(raw, role):
    if role in ("E0_H0", "ED_H0"):
        return raw["v0"].copy()
    result = raw["vd"].copy()
    sl = {"input_only_donor": slice(0, 8), "hidden_only_donor": slice(8, 126), "output_only_donor": slice(126, 128)}
    if role in sl:
        result[sl[role]] = raw["v0"][sl[role]]
    elif role == "negative_hidden_difference":
        result[8:126] = raw["vd"][8:126] - (raw["v0"][8:126]-raw["vd"][8:126])
    else:
        assert role in ("E0_HD", "ED_HD")
    return result


def paired(actual, baseline, branch):
    n = min(len(actual["actions"]), len(baseline["actions"]))
    a, b = unpack(actual)[:n], unpack(baseline)[:n]
    output = (a[:, :, -2:] != b[:, :, -2:]).any(axis=(1, 2))
    action = actual["actions"][:n] != baseline["actions"][:n]
    first = lambda mask: int(np.flatnonzero(mask)[0]) if mask.any() else None
    value = dict(**branch, common_windows=n,
        input_spikes_changed=bool((a[:, :, :8] != b[:, :, :8]).any()),
        hidden_spikes_changed=bool((a[:, :, 8:126] != b[:, :, 8:126]).any()),
        output_spikes_changed=bool(output.any()), output_count_l1=int(abs(actual["counts"][:n, -2:].astype(int)-baseline["counts"][:n, -2:].astype(int)).sum()),
        action_changed=bool(action.any()), action_mismatches=int(action.sum()),
        first_output_difference_window=first(output), first_action_difference_window=first(action),
        neural_pre_max_abs=float(abs(actual["threshold_pre"][:n]-baseline["threshold_pre"][:n]).max()),
        unpaired_actual_tail=len(actual["actions"])-n, unpaired_baseline_tail=len(baseline["actions"])-n)
    if branch["mode"] == "fixed_input":
        np.testing.assert_array_equal(actual["observations"], baseline["observations"])
        value.update(output_equal_last_window=bool(not output[-1]),
            last_output_difference_window=int(np.flatnonzero(output)[-1]) if output.any() else None,
            final_v_l1=float(abs(actual["window_final_v"][-1]-baseline["window_final_v"][-1]).sum()))
    else:
        ac, bc = bool(actual["truncated"][-1] and not actual["terminated"][-1]), bool(baseline["truncated"][-1] and not baseline["terminated"][-1])
        value.update(completed=ac, baseline_completed=bc, failed=bool(actual["terminated"][-1]),
            steps=len(actual["actions"]), baseline_steps=len(baseline["actions"]),
            duration_change=len(actual["actions"])-len(baseline["actions"]),
            success_to_failure=bool(bc and not ac), failure_to_success=bool(not bc and ac),
            cart_crossed=bool(abs(actual["environment_state_after"][-1, 0])>2.4),
            angle_crossed=bool(abs(actual["environment_state_after"][-1, 2])>12*np.pi/180),
            min_cart_margin=float(actual["cart_margin"].min()), min_pole_margin=float(actual["pole_margin"].min()))
    return value


def review(root):
    plan, manifest = read(root/"plan.json"), read(root/"manifest.json")
    for p, digest in manifest["pinned"].items(): assert sha(Path(p)) == digest, p
    for p, digest in manifest["root_files"].items(): assert sha(root/p) == digest, p
    punit, tunit = unit(root/"prediction_gate"), unit(root/"truth_gate")
    seal = datetime.fromisoformat(read(punit/"completion.json")["finished_at_utc"])
    encoder = read(root/"normalization/encoder.json")
    g1, nets = Path(plan["G1_source_root"]), Path(plan["network_root"])
    base_ref = read(g1/"plan.json")["initial_references"]["b00"]
    base_unit = g1/base_ref["unit"]
    assert sha(base_unit/"completion.json") == base_ref["completion_sha256"]
    bases = read(unit(base_unit.parent)/"record.json")["distributions"]
    max_neural, max_env, zero_bits = 0., 0., 0
    rows, all_used = [], {"forecasts": set(), "truth": set()}
    contexts = {}
    for cid, ref in plan["contexts"].items():
        cu = root/ref["unit"]
        assert sha(cu/"completion.json") == ref["completion_sha256"]
        unit(cu.parent)
        contexts[cid] = read(cu/"record.json"), arrays(cu)
    sources = {}
    weights = {}
    for branch in plan["branches"]:
        key = branch["id"]
        meta, raw = contexts[branch["context"]]
        side, t = branch["recipient"], branch["completed_steps"]
        source_ref = meta["sources"][side]
        su = g1/source_ref["unit"]
        if str(su) not in sources:
            assert sha(su/"completion.json") == source_ref["completion_sha256"]
            sources[str(su)] = arrays(unit(su.parent))
        sr = sources[str(su)]
        fields = tuple(sr) if branch["mode"] == "closed_loop" else (
            "observations", "encoded_drive", "preclip_z", "clipped_coordinate_mask", "start_v",
            "window_final_v", "threshold_pre", "spikes_packed", "counts", "actions")
        end = len(sr["actions"]) if branch["mode"] == "closed_loop" else min(t+20, len(sr["actions"]))
        baseline = {field: sr[field][t:end] for field in fields}
        initial = own_initial(raw, branch["role"])
        expected_context_v = sr["start_v"][t]
        np.testing.assert_array_equal(expected_context_v, raw["v0"] if side == "E0" else raw["vd"])
        cp = meta["snapshots"][side]
        reset = bases["D0" if side == "E0" else branch["distribution"]]
        for field in ("environment_rng", "action_space_rng", "observation_space_rng", "np_random_seed", "parameters"):
            assert cp[field] == reset[field]
        assert cp["wrappers"][0]["fields"]["_elapsed_steps"] == t
        assert cp["wrappers"][0]["fields"]["_max_episode_steps"] == 500
        assert cp["wrappers"][2]["fields"]["checked_step"] is True
        np.testing.assert_array_equal(cp["state"], sr["environment_states"][t])
        np.testing.assert_array_equal(np.array(cp["observation"], np.float32), sr["observations"][t])
        np.testing.assert_array_equal(raw["fixed_"+side], sr["observations"][t:t+20])
        if branch["natural"]:
            ru = unit(root/"references"/key)
            assert read(ru/"record.json")["source"] == source_ref
            actual = baseline
        else:
            tu = unit(root/"truth"/key)
            actual = arrays(tu)
            r = read(tu/"record.json")
            reserve = root/r["reservation"]["unit"]
            assert sha(reserve/"completion.json") == r["reservation"]["completion_sha256"]
            unit(reserve.parent)
            assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"]) > seal
            all_used["truth"].add(str(reserve))
        pu = unit(root/"forecasts"/key)
        prediction = arrays(pu)
        zero_bits += equal(prediction, actual)
        pr = read(pu/"record.json")
        all_used["forecasts"].add(str(root/pr["reservation"]["unit"]))
        if branch["network_seed"] not in weights:
            nu = nets/meta["network_reference"]["unit"]
            assert sha(nu/"completion.json") == meta["network_reference"]["completion_sha256"]
            with np.load(nu/"curves.npz", allow_pickle=False) as z: weights[branch["network_seed"]] = z["w0"].copy()
        nr, er = audit(actual, initial, weights[branch["network_seed"]], encoder, branch, cp)
        max_neural, max_env = max(max_neural, nr), max(max_env, er)
        row = paired(actual, baseline, branch)
        base_v = raw["v0"] if side == "E0" else raw["vd"]
        row["initial_delta_l1"] = float(abs(initial-base_v).sum())
        rows.append(row)
    byid = {b["id"]: b for b in plan["branches"]}
    for phase in ("forecasts", "truth"):
        for key in plan["repeats"]:
            ru = unit(root/"repeat"/phase/key)
            equal(arrays(ru), arrays(unit(root/phase/key)), byte=True)
            rr = read(ru/"record.json")
            reserve = root/rr["reservation"]["unit"]
            assert sha(reserve/"completion.json") == rr["reservation"]["completion_sha256"]
            unit(reserve.parent)
            all_used[phase].add(str(reserve))
            if phase == "truth":
                assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"]) > seal
    for key in plan["engineering"]:
        eu = unit(root/"engineering/truth"/key)
        er = read(eu/"record.json")
        equal(arrays(eu), arrays(unit(root/"forecasts"/key)))
        reserve = root/er["reservation"]["unit"]
        assert sha(reserve/"completion.json") == er["reservation"]["completion_sha256"]
        unit(reserve.parent)
        assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"]) > seal
        all_used["truth"].add(str(reserve))
    budgets = {}
    for phase, limits in (("forecasts", dict(primary=576, engineering=0, repeat=8, retry=8)),
                          ("truth", dict(primary=384, engineering=8, repeat=8, retry=8))):
        reservations = [unit(p) for p in sorted((root/"budget"/phase).glob("r[0-9]*"))]
        records = [read(u/"record.json") for u in reservations]
        assert [r["sequence"] for r in records] == list(range(len(records)))
        counts = {k: sum(r["category"] == k for r in records) for k in limits}
        assert all(counts[k] <= limits[k] for k in limits)
        assert set(all_used[phase]).issubset({str(u) for u in reservations})
        assert all(r["mode"] == phase and r["conservative_charge"] == 1 for r in records)
        budgets[phase] = dict(**counts, reserved=len(records), completed_records=len(all_used[phase]),
            unmatched_reservations=len(reservations)-len(all_used[phase]), cap=sum(limits.values()))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["distribution"], row["completed_steps"], row["mode"], row["role"])].append(row)
    aggregate = []
    for (dist, t, mode, role), rr in sorted(groups.items()):
        value = dict(distribution=dist, completed_steps=t, mode=mode, role=role, n=len(rr),
            input_spikes_changed=sum(r["input_spikes_changed"] for r in rr),
            hidden_spikes_changed=sum(r["hidden_spikes_changed"] for r in rr),
            output_spikes_changed=sum(r["output_spikes_changed"] for r in rr), action_changed=sum(r["action_changed"] for r in rr))
        if mode == "closed_loop":
            value.update(completed=sum(r["completed"] for r in rr), success_to_failure=sum(r["success_to_failure"] for r in rr),
                failure_to_success=sum(r["failure_to_success"] for r in rr), mean_duration_change=float(np.mean([r["duration_change"] for r in rr])))
        else:
            value["output_equal_last_window"] = sum(r["output_equal_last_window"] for r in rr)
        aggregate.append(value)
    mixed = [r for r in rows if not r["natural"]]
    closed = [r for r in mixed if r["mode"] == "closed_loop"]
    fixed = [r for r in mixed if r["mode"] == "fixed_input"]
    summary = dict(stage="completed_reviewed", formal_forecasts=len(rows), new_native_truth=len(mixed),
        natural_logical_references=plan["logical_natural_references"], unique_natural_references=plan["unique_natural_references"],
        contexts=len(contexts), missing_contexts=plan["missing"], independent_mothers=8, base_index=0,
        fixed_mixed=len(fixed), fixed_output_changed=sum(r["output_spikes_changed"] for r in fixed),
        fixed_action_changed=sum(r["action_changed"] for r in fixed),
        closed_mixed=len(closed), closed_action_changed=sum(r["action_changed"] for r in closed),
        closed_success_to_failure=sum(r["success_to_failure"] for r in closed),
        closed_failure_to_success=sum(r["failure_to_success"] for r in closed),
        all_saved_prediction_arrays_equal=True, signed_zero_bit_differences=zero_bits,
        max_neural_equation_residual=max_neural, max_physical_transition_residual=max_env,
        forecast_repeats=len(plan["repeats"]), truth_repeats=len(plan["repeats"]), engineering_replays=len(plan["engineering"]),
        budgets=budgets, new_training=0, G3_G4_started=False,
        interpretation="Same-environment artificial history interventions; G1 known; full unchanged reference forecasts, not sparse generalization evidence")
    text = ["# G2历史状态交叉：完成报告", "",
        f"正式预测{len(rows)}条；新增原生真值{len(mixed)}条。自然参照{plan['logical_natural_references']}个逻辑分支，{plan['unique_natural_references']}个唯一身份，复用G1。",
        f"8网、b00、第20/80步；有效上下文{len(contexts)}个，缺失{len(plan['missing'])}个。不新增训练，不自动启动G3/G4。", "",
        "## 汇总", "",
        f"固定输入的{len(fixed)}条混合态中，输出脉冲变化{summary['fixed_output_changed']}条、动作变化{summary['fixed_action_changed']}条。",
        f"闭环的{len(closed)}条混合态中，动作轨迹变化{summary['closed_action_changed']}条；相同环境自然历史完成转失败{summary['closed_success_to_failure']}条、失败转完成{summary['closed_failure_to_success']}条。",
        "这些是特定状态交换的配对后果，不是自然泛化概率或独立样本成功率。", "",
        "## 分组结果", "", "|条件|时点|模式|历史操作|数量|输出变化|动作变化|完成转失败|失败转完成|", "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for g in aggregate:
        if g["role"] not in ("E0_H0", "ED_HD"):
            text.append(f"|{g['distribution']}|{g['completed_steps']}|{g['mode']}|{g['role']}|{g['n']}|{g['output_spikes_changed']}|{g['action_changed']}|{g.get('success_to_failure','—')}|{g.get('failure_to_success','—')}|")
    text += ["", "## 证据边界", "", "同一受体物理状态、观测、RNG和时钟固定，只改变神经电位，故配对变化可归于规定的历史状态操作。",
        "固定输入定位神经传播与读出；闭环动作分歧后的输入差异包含环境反馈。", "不同层维数及初始电位变化量不同，不能按原始效果排名。历史替换可以有益、有害或无影响。",
        "预测器在这些同结构、同混合起点条件仍运行完整原网参照，预测一致不构成压缩状态泛化的新证据。",
        "本轮只测八网的b00和两个时点；尚不能据此认定历史积分解释全部初态泛化差异。G3路径检验和G4冻结后新组合验证尚未启动。", "",
        "## 工程审核", "", f"全部保存数组数值及dtype一致；符号零差{zero_bits}。神经方程最大残差{max_neural:.3g}，环境转移最大残差{max_env:.3g}。",
        "重复记录全数组字节一致；核验来源摘要、初态交换、原时钟、预算与先预测后新增真值。详细配对见paired_contrasts.json。"]
    out = {"summary.json": summary, "paired_contrasts.json": rows, "aggregate.json": aggregate}
    for name, value in out.items(): write_json(root/name, value)
    (root/"RESULTS_ZH.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    if not list((root/"saved_record_review").glob("attempt_*/completion.json")):
        save_unit(root/"saved_record_review", {"record.json": dict(passed=True, saved_arrays_only=True,
            no_environment_steps=True, no_controller_forward=True, summary_sha256=sha(root/"summary.json"),
            report_sha256=sha(root/"RESULTS_ZH.md"), budgets=budgets)})
    write_json(root/"status.json", dict(stage="completed_reviewed", updated_utc=datetime.now().astimezone().isoformat(), **{k: v for k, v in summary.items() if k != "stage"}))
    print("G2 REVIEWED", len(rows), len(mixed), "max residual", max_neural, max_env, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    review(p.parse_args().root.resolve())
