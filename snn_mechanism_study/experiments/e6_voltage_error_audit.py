"""Read-only explanation of E6.6 voltage errors; no rollout or model changes."""

from .e6_full_validation.storage import (
    PROJECT, STUDY, SOURCE, read, sha, write_json, save_unit, complete, verify_unit,
    verify, encoder, now, np,
)
from .e6_risk_retention.model import output_distance
from pathlib import Path
import io
import shutil
import unittest

ROOT = STUDY / "results/E6_6_M1_full_validation_20261028T091501_9d96d4"
EPS = 1e-12
FIELDS = ("dense_v_pre", "dense_v_post", "dense_spikes", "start_v", "observations", "actions")


def load(unit, names):
    with np.load(unit / "curves.npz", allow_pickle=False) as source:
        return {name: source[name] for name in names}


def previous(start, post):
    return np.concatenate((start[:, None, :], post[:, :-1, :]), axis=1)


def terms(p, t):
    if not np.array_equal(p["dense_spikes"], t["dense_spikes"]):
        raise AssertionError("Equal-event error recurrence does not apply")
    pre = p["dense_v_pre"] - t["dense_v_pre"]
    raw = p["dense_v_post"] - t["dense_v_post"]
    state = p["effective_v_post"] - t["dense_v_post"]
    injection = p["effective_v_post"] - p["dense_v_post"]
    old = previous(p["start_v"], p["effective_v_post"]) - previous(t["start_v"], t["dense_v_post"])
    return {"pre": pre, "raw": raw, "state": state, "injection": injection, "old": old,
        "pre_residual": pre - .8 * old,
        "post_residual": state - ((1 - t["dense_spikes"]) * .8 * old + injection)}


def history(injection, fired, q, node):
    """Independent scalar sum: each prior injection decays until a common reset."""
    weight, contributions = .8, []
    for k in range(q - 1, -1, -1):
        value = float(injection[k, node]) * weight
        if value != 0:
            contributions.append({"q": k, "window": k // 20 + 1, "tick": k % 20 + 1,
                "injection": float(injection[k, node]), "weight": weight, "contribution": value})
        if fired[k, node]:
            break
        weight *= .8
        if weight == 0:
            break
    return sum(c["contribution"] for c in contributions), contributions


def location(q, node):
    return {"q": int(q), "window": int(q // 20 + 1), "tick": int(q % 20 + 1), "neuron": int(node)}


def audit(p, t, drive, distance):
    np.testing.assert_array_equal(p["observations"], t["observations"])
    np.testing.assert_array_equal(p["actions"], t["actions"])
    np.testing.assert_array_equal(p["dense_v_pre"] >= .4, p["dense_spikes"])
    np.testing.assert_array_equal(t["dense_v_pre"] >= .4, t["dense_spikes"])
    for record in (p, t):
        np.testing.assert_array_equal(record["dense_v_post"], np.where(record["dense_spikes"], 0., record["dense_v_pre"]))
    np.testing.assert_array_equal(p["start_v"][0], t["start_v"][0])
    np.testing.assert_array_equal(p["start_v"][1:], p["effective_v_post"][:-1, -1])
    np.testing.assert_array_equal(t["start_v"][1:], t["dense_v_post"][:-1, -1])
    d = terms(p, t)
    expected_p = .8 * previous(p["start_v"], p["effective_v_post"]) + t["dense_synaptic"]
    expected_t = .8 * previous(t["start_v"], t["dense_v_post"]) + t["dense_synaptic"]
    expected_p[:, :, :8] += drive[:, None, :]
    expected_t[:, :, :8] += drive[:, None, :]
    p_res = float(np.abs(expected_p - p["dense_v_pre"]).max())
    t_res = float(np.abs(expected_t - t["dense_v_pre"]).max())
    assert max(p_res, t_res, np.abs(d["pre_residual"]).max(), np.abs(d["post_residual"]).max()) <= EPS
    h = {k: v.reshape(-1, 128)[:, 8:126] for k, v in d.items()}
    pre, raw, state, inj, old = (h[k] for k in ("pre", "raw", "state", "injection", "old"))
    tp = t["dense_v_pre"].reshape(-1, 128)[:, 8:126]
    pp = p["dense_v_pre"].reshape(-1, 128)[:, 8:126]
    fired = t["dense_spikes"].reshape(-1, 128)[:, 8:126]
    kept = p["correction_mask"].reshape(-1, 128)[:, 8:126]
    core = p["base_correction_mask"].reshape(-1, 128)[:, 8:126]
    cache = p["memory_mask"].reshape(-1, 128)[:, 8:126]
    assert not (core & cache).any()
    np.testing.assert_array_equal(core | cache, kept)
    np.testing.assert_array_equal(np.where(~p["correction_mask"], p["reference_post"], p["effective_v_post"]), p["effective_v_post"])
    mask, injected = np.abs(pre) > EPS, np.abs(inj) > EPS
    material = bool(mask.any())
    active = p["dense_v_post"][:, :, 8:126] != p["reference_post"][:, :, 8:126]
    need = active.sum(axis=2).reshape(-1)
    full = (core.sum(axis=1) == 20) & (cache.sum(axis=1) == 16)
    assert not (injected & kept).any(), "Significant new error inside a retained slot"
    assert not (injected & ~full[:, None]).any(), "Dropping a significant value with spare slots"
    event_margin = float(np.abs(tp[mask] - .4).min()) if material else None
    a, b = float(np.square(old).sum()), float((old * pre).sum())
    row = {"windows": len(p["actions"]), "hidden_cells": int(pre.size), "bitwise_voltage_difference_cells": int(np.count_nonzero(pre)),
        "material_voltage_error": material, "error_cells_gt_1e12": int(mask.sum()),
        "hidden_pre_absolute_error_sum": float(np.abs(pre).sum()), "hidden_pre_squared_error_sum": float(np.square(pre).sum()),
        "hidden_pre_max_error": float(np.abs(pre).max()), "state_max_error": float(np.abs(state).max()),
        "injection_cells": int(injected.sum()), "injection_absolute_sum": float(np.abs(inj).sum()),
        "injection_cells_in_retained_slots": int((injected & kept).sum()),
        "injection_cells_with_spare_capacity": int((injected & ~full[:, None]).sum()),
        "injection_at_firing_cells": int((injected & fired).sum()),
        "post_error_in_retained_cells": int(((np.abs(state) > EPS) & kept).sum()),
        "error_below_threshold": int((mask & ~fired).sum()), "error_above_threshold": int((mask & fired).sum()),
        "positive_pre_errors": int((pre > EPS).sum()), "negative_pre_errors": int((pre < -EPS).sum()),
        "error_cells_with_path_to_output": int((mask & (distance[8:126] < 129)[None]).sum()),
        "threshold_min_true_margin_among_error_cells": event_margin,
        "max_native_parameter_residual": t_res, "max_predictor_parameter_residual": p_res,
        "max_pre_error_recurrence_residual": float(np.abs(d["pre_residual"]).max()),
        "max_post_error_recurrence_residual": float(np.abs(d["post_residual"]).max()),
        "retained_injection_roundoff_max": float(np.abs(inj[kept]).max()) if kept.any() else 0.,
        "leak_fit_sum_old_squared": a, "leak_fit_sum_old_times_pre": b,
        "empirical_error_leak": b / a if a > 1e-20 else None,
        "boundary_pre_error_cells": int((np.abs(d["pre"][:, 0, 8:126]) > EPS).sum()),
        "max_boundary_pre_residual": float(np.abs(d["pre_residual"][:, 0]).max()),
        "same_full_spike_sequence": True, "same_output_pre": bool(np.array_equal(p["dense_v_pre"][:, :, -2:], t["dense_v_pre"][:, :, -2:])),
        "significant_injections_min_active_demand": int(need[injected.any(axis=1)].min()) if injected.any() else None}
    node_rows = [{"neuron": j + 8, "error_cells": int(mask[:, j].sum()), "injection_cells": int(injected[:, j].sum()),
        "absolute_error_sum": float(np.abs(pre[:, j]).sum()), "max_error": float(np.abs(pre[:, j]).max()),
        "distance_to_output": int(distance[j + 8])} for j in range(118) if mask[:, j].any() or injected[:, j].any()]
    example = None
    if material:
        q, j = np.unravel_index(np.abs(pre).argmax(), pre.shape)
        node = j + 8
        ledger, contributions = history(d["injection"].reshape(-1, 128), t["dense_spikes"].reshape(-1, 128), int(q), node)
        assert abs(ledger - pre[q, j]) <= EPS
        first = np.argwhere(injected)[0]
        fq, fj = map(int, first)
        ppflat, tpflat = p["dense_v_pre"].reshape(-1, 128), t["dense_v_pre"].reshape(-1, 128)
        eff, post = p["effective_v_post"].reshape(-1, 128), p["dense_v_post"].reshape(-1, 128)
        ref = p["reference_post"].reshape(-1, 128)
        example = {**location(q, node), "predicted_pre": float(pp[q, j]), "true_pre": float(tp[q, j]),
            "pre_error": float(pre[q, j]), "same_fired": bool(fired[q, j]), "distance_to_output": int(distance[node]),
            "history_reconstructed_error": ledger, "history_residual": abs(ledger - pre[q, j]),
            "contributions": sorted(contributions, key=lambda c: -abs(c["contribution"]))[:8],
            "contributing_nonzero_injections": len(contributions),
            "first_injection": {**location(fq, fj + 8), "raw_post": float(post[fq, fj + 8]),
                "retained_post": float(eff[fq, fj + 8]), "reference_post": float(ref[fq, fj + 8]),
                "injection": float(inj[fq, fj]), "core_slots": int(core[fq].sum()), "cache_slots": int(cache[fq].sum()),
                "active_hidden_corrections": int(need[fq])},
            "context": [{**location(k, node), "predicted_pre": float(ppflat[k, node]), "true_pre": float(tpflat[k, node]),
                "raw_post": float(post[k, node]), "effective_post": float(eff[k, node]),
                "injection": float(d["injection"].reshape(-1, 128)[k, node]), "kept": bool(kept[k, j]),
                "fired": bool(fired[k, j])} for k in range(max(0, q - 5), min(len(pre), q + 6))]}
    return row, node_rows, example


def aggregate(rows):
    counts = ("hidden_cells", "bitwise_voltage_difference_cells", "error_cells_gt_1e12", "injection_cells",
        "injection_cells_in_retained_slots", "injection_cells_with_spare_capacity", "injection_at_firing_cells",
        "post_error_in_retained_cells", "error_below_threshold", "error_above_threshold", "positive_pre_errors",
        "negative_pre_errors", "error_cells_with_path_to_output", "boundary_pre_error_cells")
    result = {"records": len(rows), "material_error_records": sum(r["material_voltage_error"] for r in rows),
        **{k: sum(r[k] for r in rows) for k in counts}}
    for k in ("hidden_pre_max_error", "max_native_parameter_residual", "max_predictor_parameter_residual",
              "max_pre_error_recurrence_residual", "max_post_error_recurrence_residual", "retained_injection_roundoff_max", "max_boundary_pre_residual"):
        result[k] = max(r[k] for r in rows)
    result["pooled_hidden_voltage_mae"] = sum(r["hidden_pre_absolute_error_sum"] for r in rows) / result["hidden_cells"]
    result["pooled_hidden_voltage_rmse"] = (sum(r["hidden_pre_squared_error_sum"] for r in rows) / result["hidden_cells"]) ** .5
    a, b = (sum(r[k] for r in rows) for k in ("leak_fit_sum_old_squared", "leak_fit_sum_old_times_pre"))
    result["empirical_error_leak"] = b / a if a else None
    result["error_cell_fraction"] = result["error_cells_gt_1e12"] / result["hidden_cells"]
    return result


def main():
    destination = ROOT / "voltage_error_audit"
    if complete(destination):
        print(complete(destination), flush=True)
        return
    verify(ROOT)
    execution = destination / "execution_sources"
    execution.mkdir(parents=True, exist_ok=True)
    own_sources = [Path(__file__).resolve(), Path(__file__).with_name("test_e6_voltage_error_audit.py").resolve()]
    for source in own_sources:
        target = execution / source.name
        if target.exists():
            assert sha(target) == sha(source), "Audit source changed after partial execution"
        else:
            shutil.copy2(source, target)
    from . import test_e6_voltage_error_audit
    stream = io.StringIO()
    outcome = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_e6_voltage_error_audit))
    assert outcome.wasSuccessful(), stream.getvalue()
    source_files = {str(p): sha(p) for p in own_sources}
    enc, rows, nodes, examples = encoder(ROOT), [], [], []
    for phase in ("regression", "holdout"):
        plan = read(ROOT / phase / "plan.json")
        base = SOURCE if phase == "regression" else ROOT / phase
        distances = {}
        for v in plan["variants"]:
            unit = base / v["reference"]["unit"]
            assert sha(unit / "completion.json") == v["reference"]["completion_sha256"]
            verify_unit(unit)
            raw = load(unit, ("wd",))
            distances[v["id"]] = output_distance(raw["wd"])
            source_files[str(unit / "completion.json")] = sha(unit / "completion.json")
            source_files[str(unit / "curves.npz")] = read(unit / "completion.json")["files"]["curves.npz"]
        case_list = [c for c in plan["cases"] if c["deletion_count"]]
        for c in case_list:
            pu = complete(ROOT / phase / "predictions" / (c["id"] + "__memory_rebuild"))
            tu = complete(base / "truth" / c["id"])
            for unit in (pu, tu):
                source_files[str(unit / "completion.json")] = sha(unit / "completion.json")
                source_files[str(unit / "curves.npz")] = read(unit / "completion.json")["files"]["curves.npz"]
            p = load(pu, FIELDS + ("effective_v_post", "correction_mask", "base_correction_mask", "memory_mask", "reference_post"))
            t = load(tu, FIELDS + ("dense_synaptic",))
            drive = np.asarray([enc.encode(o) / 5. for o in t["observations"]])
            row, nr, example = audit(p, t, drive, distances[c["variant_id"]])
            identity = {"phase": phase, "case_id": c["id"], "mode": c["mode"], "network_seed": c["network_seed"], "dose": c["dose"]}
            rows.append({**identity, **row})
            nodes.extend({**identity, **n} for n in nr)
            if example:
                examples.append({**identity, **example})
            if len(rows) % 64 == 0:
                print(f"voltage audit {len(rows)}/1024", flush=True)
            del p, t
    summary = {phase: {mode: aggregate([r for r in rows if r["phase"] == phase and r["mode"] == mode])
                       for mode in ("fixed_input", "closed_loop")} for phase in ("regression", "holdout")}
    assert len(rows) == 1024 and all(r["same_full_spike_sequence"] and r["same_output_pre"] for r in rows)
    # Source receipts were verified before reading; rehash them after all computation.
    for path, expected in source_files.items():
        assert sha(path) == expected, path
    texts = ["# E6.6 隐藏电位误差：只读审核", "", "仅复算既有1024条主模型非零记录（两阶段×两模式×256），无新仿真、预测、真值或调参。",
        "数值显著误差阈值为1e-12；逐位差异与超过该阈值的误差分开。", "",
        "| 阶段/模式 | 显著误差记录 | 隐藏电位MAE | 最大误差 | 显著误差单元比例 | 误差递推最大残差 |",
        "| --- | --- | --- | --- | --- | --- |"]
    for phase, modes in summary.items():
        for mode, s in modes.items():
            texts.append(f"| {phase}/{mode} | {s['material_error_records']}/{s['records']} | {s['pooled_hidden_voltage_mae']:.9g} | "
                f"{s['hidden_pre_max_error']:.9g} | {s['error_cell_fraction']:.9%} | {s['max_post_error_recurrence_residual']:.3g} |")
    texts += ["", "## 分解", "",
        "令e为压缩后状态相对完整真值的误差，c为本步压缩后状态减去压缩前电位。全部1024记录的输入和128个神经元发放序列相同，因此突触输入相同：",
        "", "`pre_error(t) = 0.8 * e(t-1)`", "`e(t) = (1-spike(t)) * 0.8 * e(t-1) + c(t)`", "",
        "已用保存数组核对每一步，并在每条有显著误差记录的最大误差点独立加总历史注入。跨动作窗仅清空前脉冲/计数，不清膜电位，所以误差可跨窗延续。",
        "c非零来自不在20显式+16缓存中的状态修正被参照值替代；保留位没有超过1e-12的新误差注入，但可携带此前已经累积的误差。全部显著注入时36位均占满。",
        "泄漏0.8、阈值0.4、发放后复位0与原生真值相同；逐步参数残差已核验。这里的误差是保留状态近似，不是拟合参数漂移或新增生物物理变量缺失。该结论限于这批M1同规则仿真记录。", "",
        "## 为什么动作没有改变", "",
        "电位误差没有改变任何已记录内部步的阈值判断，所以隐藏脉冲序列相同。在当前只用脉冲驱动突触的模型里，未改变的脉冲不会产生不同的下游输入；输出电位、计数和动作随之保持一致。不能据此称所有被舍弃状态永远无用，也不把有限前看排序分数当作严格误差界。", "",
        "## 最大误差实例", ""]
    for phase in ("regression", "holdout"):
        x = max((e for e in examples if e["phase"] == phase and e["mode"] == "closed_loop"), key=lambda e: abs(e["pre_error"]))
        texts += [f"- {phase}: {x['case_id']}，第{x['window']}窗第{x['tick']}内部步，神经元{x['neuron']}，预测{x['predicted_pre']:.12g}/真值{x['true_pre']:.12g}，差{x['pre_error']:.12g}，共同发放={x['same_fired']}，到输出最短有向路径{x['distance_to_output']}。",
                  f"  从之前的{ x['contributing_nonzero_injections']}项非零压缩注入按泄漏/复位累计，独立重建误差{x['history_reconstructed_error']:.12g}，残差{x['history_residual']:.3g}。"]
    texts += ["", "原始逐条件数据见rows.json，逐神经元见nodes.json；examples.json记录每个有显著误差条件的最大误差点、首次注入、历史贡献及局部前后过程。全部源文件摘要前后核验，无冻结来源修改。", ""]
    folder = save_unit(destination, {"summary.json": summary, "rows.json": rows, "nodes.json": nodes,
        "examples.json": examples, "sources.json": source_files, "verification.json": {"passed": True, "records": 1024,
            "synthetic_tests": outcome.testsRun, "tests_output": stream.getvalue(), "all_128_spike_sequences_equal": True,
            "no_new_simulation_or_refit": True, "source_files_verified_before_after": len(source_files), "created_utc": now()}})
    report = destination / "report_zh.md"
    report.write_text("\n".join(texts), encoding="utf-8")
    save_unit(destination / "report_delivery", {"report_reference.json": {"report": str(report),
        "report_sha256": sha(report), "numeric_completion_sha256": sha(folder / "completion.json")}})
    print(report, flush=True)


if __name__ == "__main__":
    main()
