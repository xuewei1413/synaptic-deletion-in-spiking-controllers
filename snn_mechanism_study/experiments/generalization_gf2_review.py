"""Saved-array GF2 process review and independent-block generalization scores."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
from .e3c_formula_audit_v2.run import save_unit, write_json
from .generalization_g1_review import unit, read, sha, arrays, audit_native
from .generalization_g3_review import score
from .generalization_gf2_scores import (tensor, score_summary, evaluation, detailed_profiles, failure_kind,
    DISTRIBUTIONS, NETWORKS)


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY/"results/M1_generalization_GF2_20261113_v1"


def verify_draws(root, p):
    from .generalization_gf2_run import state_hash
    from .e5d_new_parents.storage import check_ref
    registry = read(unit(root/"registration")/"record.json")
    raw_seen = set(registry["raw_state_hashes"])
    transformed_seen = set(registry["transformed_state_hashes"])
    criteria_time = datetime.fromisoformat(read(unit(root/"criteria_freeze")/"completion.json")["finished_at_utc"])
    prediction_time = datetime.fromisoformat(read(unit(root/"prediction_gate")/"completion.json")["finished_at_utc"])
    signs = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                      [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
    checked = []
    for block in ("A", "B"):
        ig = read(unit(root/("initial_gate_"+block))/"record.json")
        assert len(ig["records"]) == 64 and ig["environment_steps"] == 0
        for i, seed in enumerate(p["sampling_seeds"][block]):
            u = check_ref(root, ig["records"][f"b{i:02d}"])
            r = read(u/"record.json")
            assert r["block"] == block and r["base_index"] == i and r["seed"] == seed
            assert r["preparation_environment_steps"] == 0
            ru = check_ref(root, r["draw_reservation"])
            lower = criteria_time if block == "A" else prediction_time
            assert datetime.fromisoformat(read(ru/"completion.json")["finished_at_utc"]) > lower
            assert datetime.fromisoformat(read(u/"completion.json")["finished_at_utc"]) > lower
            raw = r["raw_native_snapshot"]
            assert state_hash(raw) not in raw_seen
            raw_seen.add(state_hash(raw))
            physical = np.array(raw["state"])
            assert physical.shape == (4,) and abs(physical).max() <= .05
            for d, snapshot in r["distributions"].items():
                expected = physical.copy()
                expected[1:] = signs[i % 8]*abs(physical[1:])
                for axis in dict(D0=(), Dtheta=(2,), Domega=(3,), Dv=(1,), DC=(1, 2, 3))[d]:
                    expected[axis] = signs[i % 8, axis-1]*(.06+.8*abs(physical[axis]))
                np.testing.assert_array_equal(snapshot["state"], expected)
                np.testing.assert_array_equal(np.asarray(snapshot["observation"], np.float32), expected.astype(np.float32))
                assert snapshot["wrappers"][0]["fields"]["_elapsed_steps"] == 0
                for name in ("parameters", "environment_rng", "action_space_rng", "observation_space_rng", "wrappers"):
                    assert snapshot[name] == raw[name]
                assert state_hash(snapshot) not in transformed_seen
                transformed_seen.add(state_hash(snapshot))
            checked.append(dict(block=block, base_index=i, seed=seed, before_truth_or_after_A_seal=True))
    return checked


def byte_equal(a, b):
    return bool(set(a) == set(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                and a[k].tobytes() == b[k].tobytes() for k in a))


def review(root):
    from .generalization_gf2_run import verify, weights, snapshot
    from .generalization_gf2_budget import BranchBudget
    from .e5d_new_parents.storage import check_ref
    p = verify(root)
    pu, tu = unit(root/"prediction_gate"), unit(root/"truth_gate")
    pg, tg = read(pu/"record.json"), read(tu/"record.json")
    assert pg["formal"] == 2560 and tg["formal"] == 5120
    seal_time = datetime.fromisoformat(read(pu/"completion.json")["finished_at_utc"])
    score_unit = check_ref(root, pg["A_scores"])
    assert datetime.fromisoformat(read(score_unit/"completion.json")["finished_at_utc"]) < seal_time
    assert not list((root/"forecasts").glob("B_*/attempt_*/completion.json"))
    draws = verify_draws(root, p)
    enc = read(root/"normalization/encoder.json")
    used = {"forecasts": set(), "truth": set()}
    forecasts, truth_a, truth_b, scores = [], [], [], []
    max_n, max_e, native_at_500 = 0., 0., []
    a_bytes_exact = 0

    def mark(u, phase):
        r = read(u/"record.json")
        reserve = check_ref(root, r["reservation"])
        used[phase].add(str(reserve))
        if phase == "truth":
            assert datetime.fromisoformat(read(reserve/"completion.json")["finished_at_utc"]) > seal_time
        return r

    for block in ("A", "B"):
        for b in p["branches"][block]:
            nu = check_ref(Path(p["network_root"]), p["networks"][str(b["network_seed"])])
            w = weights(str(nu))
            phases = ("forecasts", "truth") if block == "A" else ("truth",)
            values = {}
            for phase in phases:
                u = unit(root/phase/b["id"])
                rr, a = mark(u, phase), arrays(u)
                measured = audit_native(a, w, enc)
                max_n, max_e = max(max_n, measured["native_residual"]), max(max_e, measured["environment_residual"])
                np.testing.assert_array_equal(a["uncompressed_start_v"], a["start_v"])
                np.testing.assert_array_equal(a["uncompressed_final_v"], a["window_final_v"])
                np.testing.assert_array_equal(a["environment_states"][0], snapshot(root, b)["state"])
                for key in ("steps", "failed", "completed"):
                    assert rr["metrics"][key] == measured[key]
                row = dict(**b, **measured, failure_kind=failure_kind(a["environment_state_after"][-1], measured["failed"]))
                if phase == "forecasts":
                    forecasts.append(row)
                elif block == "A":
                    truth_a.append(row)
                else:
                    truth_b.append(row)
                if phase == "truth" and measured["steps"] == 500 and measured["failed"]:
                    native_at_500.append(b["id"])
                values[phase] = a
            if block == "A":
                scores.append(dict(**b, score=score(values["forecasts"], values["truth"], "closed_loop"),
                    byte_equal=byte_equal(values["forecasts"], values["truth"])))
                a_bytes_exact += int(scores[-1]["byte_equal"])
    for phase in ("forecasts", "truth"):
        for b in p["forecast_repeats"] if phase == "forecasts" else p["truth_repeats"]:
            u, reference = unit(root/"repeat"/phase/b["id"]), unit(root/phase/b["id"])
            assert byte_equal(arrays(u), arrays(reference))
            assert read(u/"record.json")["pid"] != read(reference/"record.json")["pid"]
            mark(u, phase)
    ya, la = tensor(forecasts, "A")
    yta, lta = tensor(truth_a, "A")
    yb, lb = tensor(truth_b, "B")
    sealed_arrays = arrays(score_unit)
    np.testing.assert_array_equal(ya, sealed_arrays["outcomes"])
    np.testing.assert_array_equal(la, sealed_arrays["lengths"])
    assert score_summary(ya, la) == read(score_unit/"record.json")["scores"]
    budgets = {}
    for phase in ("forecasts", "truth"):
        budget = BranchBudget(root, phase)
        all_journals = {str(u) for u, _ in budget.records}
        assert used[phase].issubset(all_journals)
        budgets[phase] = dict(**budget.counts(), completed_records=len(used[phase]),
                             unmatched_reservations=len(all_journals)-len(used[phase]))
    baselines = read(root/"baselines.json")
    analysis = evaluation(ya, yb, baselines["old_same_distribution"], prior=baselines["GF1_A"])
    detail = {"A_forecast": detailed_profiles(ya, la), "A_truth": detailed_profiles(yta, lta),
              "B_truth": detailed_profiles(yb, lb)}
    for name, rows in (("A_forecast", forecasts), ("A_truth", truth_a), ("B_truth", truth_b)):
        detail[name]["terminal_counts"] = {str(seed): {d: {kind: sum(r["network_seed"] == seed
            and r["distribution"] == d and r["failure_kind"] == kind for r in rows)
            for kind in ("horizon", "cart", "pole", "both")} for d in DISTRIBUTIONS} for seed in NETWORKS}
    same_sample = dict(completion_label_errors=int((ya != yta).sum()),
        score_mae=float(abs(ya.mean(axis=1)-yta.mean(axis=1)).mean()),
        whole_outputs_exact=sum(r["score"]["whole_output_spikes_exact"] for r in scores),
        whole_actions_exact=sum(r["score"]["whole_action_trajectory_exact"] for r in scores),
        whole_environments_exact=sum(r["score"]["environment_trajectory_exact"] for r in scores),
        terminal_exact=sum(r["score"]["terminal_exact"] for r in scores),
        byte_exact=a_bytes_exact, hidden_pre_max_abs=max(r["score"]["hidden_pre_max_abs"] for r in scores),
        original_reference_is_computed=True)
    summary = dict(stage="completed_reviewed", A_forecasts=2560, A_truth=2560, B_truth=2560,
        B_episode_forecasts=0, A_draws=64, B_draws=64, preparation_environment_steps=0,
        registered_forecast_repeats=32, registered_truth_repeats=32, same_sample=same_sample,
        primary_DC_mae=analysis["metrics"]["A_formula"]["DC_mae"],
        primary_DC_mae_bootstrap_95=analysis["metrics"]["A_formula"]["bootstrap"]["DC_mae"],
        DC_spearman=analysis["metrics"]["A_formula"]["DC_spearman"],
        combined_mae=analysis["metrics"]["A_formula"]["combined_mae"],
        combined_spearman=analysis["metrics"]["A_formula"]["combined_spearman"],
        baselines=analysis["paired_baseline_comparisons"],
        conservative_rate_radius=analysis["sampling_uncertainty"]["A_rate_conservative"]["radius"],
        unresolved_DC_pairs=sum(r["not_resolved_by_bootstrap"] for r in analysis["pairwise_DC_order"]),
        max_neural_residual=max_n, max_environment_residual=max_e,
        physical_failure_at_cap=native_at_500, budgets=budgets, new_training=0,
        no_interventions=True, scope="Two independent initial-state samples, same frozen families, eight known networks; scoring pilot, not new-network or static-structure theorem")
    outputs = {"summary.json": summary, "A_forecast_rows.json": forecasts, "A_truth_rows.json": truth_a,
        "B_truth_rows.json": truth_b, "A_process_scores.json": scores,
        "independent_score_analysis.json": analysis, "initial_state_audit.json": draws,
        "A_truth_scores.json": score_summary(yta, lta), "B_truth_scores.json": score_summary(yb, lb), "detailed_generalization_profiles.json": detail}
    for name, value in outputs.items():
        write_json(root/name, value)
    model = analysis["metrics"]["A_formula"]
    text = ["# GF2双样本组泛化评分验证", "", "A2560预测、A2560真值和B2560真值全部完成；各32登记重复完成。",
        "先冻结规则和基线，再生成A；全部A预测/评分/重复封存后才生成B及运行新真值。",
        "A/B均64基础、8符号层各8幅值，八个已见母网共享五分布。不训练、不纠偏、不按结果补样。", "",
        "## A同样本过程核验", "",
        f"标签错误{same_sample['completion_label_errors']}/2560，评分平均绝对误差{same_sample['score_mae']:.6g}。",
        f"完整输出/动作/环境/终止一致分别{same_sample['whole_outputs_exact']}/2560、{same_sample['whole_actions_exact']}/2560、{same_sample['whole_environments_exact']}/2560、{same_sample['terminal_exact']}/2560；逐字节{a_bytes_exact}/2560。",
        "这部分仍完整计算原网参照，属于同条件动力学实现核验，不是低维压缩新证明。", "",
        "## A评分预测独立B样本", "",
        f"主指标DC平均绝对误差{model['DC_mae']:.6g}，分层重抽样95%描述区间{model['bootstrap']['DC_mae']}；有符号平均误差{model['DC_bias']:.6g}。",
        f"DC排序Spearman={model['DC_spearman']}，四偏移等权综合分误差{model['combined_mae']:.6g}、排序Spearman={model['combined_spearman']}。",
        "B没有逐回合预测，不能称B全过程预测准确；此处比较的是两批独立样本的分布评分。", "",
        "|母网|A原分布完成|A组合预测完成|B组合实际完成|DC分数误差(百分点)|A综合分|B综合分|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    pa, pb = ya.mean(axis=1), yb.mean(axis=1)
    for i, seed in enumerate(NETWORKS):
        text.append(f"|{seed}|{int(ya[i,:,0].sum())}/64|{int(ya[i,:,4].sum())}/64|{int(yb[i,:,4].sum())}/64|{100*(pa[i,4]-pb[i,4]):.4g}|{pa[i,1:].mean():.6g}|{pb[i,1:].mean():.6g}|")
    text += ["", "## 固定基线对照", "", "|预测来源|DC误差|A减该基线误差|配对差值95%描述区间|",
             "|---|---:|---:|---|"]
    for name, comparison in analysis["paired_baseline_comparisons"].items():
        text.append(f"|{name}|{analysis['metrics'][name]['DC_mae']:.6g}|{comparison['DC_mae_difference']:.6g}|{comparison['difference_95']}|")
    text += ["", "差值负表示A评分误差较低；区间跨0不证明等价，也不以此扩样或调参。", "",
        "## 不确定性及范围", "",
        f"每网每分布仅64例、分辨率1.5625个百分点。28个DC网络对中{summary['unresolved_DC_pairs']}对未被两组的描述性重抽样区间同时区分。",
        f"独立有界基础样本的点态保守95%均值区间半径约{summary['conservative_rate_radius']:.4g}，不因样本全成而变为零宽。",
        "四偏移综合分以64个共享基础的均值估计，不把256个相关分布结果当256次独立抽样。固定八母网身份，A/B分别在符号层内重抽样，不推断新母网总体。",
        "公式记分一致、同条件过程一致、跨样本评分外推分别判读。本先导不证明唯一精细排序、普适静态结构指标或跨任务机制。",
        f"记录神经递推残差{max_n:.3g}、环境{max_e:.3g}；恰500步物理失败{len(native_at_500)}条均记失败。",
        "完成后不自动追加、训练、修公式或改论文。完整逐条件和保守区间见JSON。"]
    text += ["", "## 分层与组合失效", "",
        "detailed_generalization_profiles.json保留五分布八符号层完成数、每层8例分母、100/250/500步成绩、终止类别及固定16/32/64嵌套前缀。",
        "|母网|A D0成/DC败|B D0成/DC败|A三单成/DC败|B三单成/DC败|",
        "|---|---:|---:|---:|---:|"]
    for i, seed in enumerate(NETWORKS):
        ca, cb = detail["A_truth"]["combination_counts"][i], detail["B_truth"]["combination_counts"][i]
        text.append(f"|{seed}|{ca[0]}/64|{cb[0]}/64|{ca[2]}/64|{cb[2]}/64|")
    text += ["", "三单成/DC败不要求D0成功，三事件可重叠；组合失效轮廓不单独证明神经机制。",
        "分层和组合bootstrap区间见independent_score_analysis.json，零宽仍须参照保守界。",
        "DC两组28对共56差值另报总alpha=0.05的Bonferroni-Hoeffding同时保守界，逐项bootstrap区间不当同时排序证据。"]
    (root/"RESULTS_ZH.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    if not list((root/"saved_record_review").glob("attempt_*/completion.json")):
        save_unit(root/"saved_record_review", {"record.json": dict(passed=True, saved_arrays_only=True,
            new_model_calls=0, new_environment_steps=0, summary_sha256=sha(root/"summary.json"),
            report_sha256=sha(root/"RESULTS_ZH.md"), analysis_sha256=sha(root/"independent_score_analysis.json"),
            detail_sha256=sha(root/"detailed_generalization_profiles.json"), budgets=budgets)})
    write_json(root/"status.json", dict(**summary, updated_utc=datetime.now().astimezone().isoformat()))
    print("GF2 REVIEWED: 2560 forecasts, 5120 truth, independent B score test", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    review(ap.parse_args().root.resolve())

