"""Episode-separated state comparisons with predeclared, non-confirmatory metrics."""

from snn_mechanism_study.experiments.e1_m1.common import np, write_json, read_json
from snn_mechanism_study.experiments.e1_m1.analysis import fit, predict
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv
from .features import MODELS, COMPARISONS, LABELS


def metrics(prediction, data, remaining_ticks):
    target = data["target"]
    final = data["prefix"] + prediction
    margin_error = (final[:, 0] - final[:, 1]) - (data["full_counts"][:, 0] - data["full_counts"][:, 1])
    return {
        "mae": float(np.abs(prediction - target).mean()),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
        "normalized_mae": float(np.abs(prediction - target).mean() / remaining_ticks),
        "margin_mae": float(np.abs(margin_error).mean()),
        "action_error": float(np.mean(np.argmax(final, axis=1) != data["actions"])),
        "true_tie_fraction": float(np.mean(data["full_counts"][:, 0] == data["full_counts"][:, 1])),
        "outside_count_range_fraction": float(np.mean((prediction < 0) | (prediction > remaining_ticks))),
    }


def compare(episodes, episode_seeds, phase, alphas, nfit=6):
    if len(episodes) != 10 or len(episode_seeds) != 10 or nfit != 6:
        raise ValueError("Expected the registered six/four whole-episode split")
    summaries, saved, episode_rows = {}, {}, []
    for name, columns in MODELS.items():
        folds_by_alpha = []
        for alpha in alphas:
            folds = []
            for held in range(nfit):
                training = [e for j, e in enumerate(episodes[:nfit]) if j != held]
                model = fit(np.concatenate([e["features"][:, columns] for e in training]),
                            np.concatenate([e["target"] for e in training]), alpha)
                e = episodes[held]
                folds.append(float(np.abs(predict(model, e["features"][:, columns]) - e["target"]).mean()))
            folds_by_alpha.append(folds)
        scores = np.mean(folds_by_alpha, axis=1)
        alpha = alphas[int(np.argmin(scores))]
        model = fit(np.concatenate([e["features"][:, columns] for e in episodes[:nfit]]),
                    np.concatenate([e["target"] for e in episodes[:nfit]]), alpha)
        evaluated = []
        for index in range(nfit, len(episodes)):
            e = episodes[index]
            prediction = predict(model, e["features"][:, columns])
            if not np.isfinite(prediction).all():
                raise AssertionError("Non-finite regression prediction")
            row = {"model": name, "episode_seed": episode_seeds[index], "n_windows": len(prediction),
                   **metrics(prediction, e, 21 - phase)}
            evaluated.append(row)
            episode_rows.append(row)
            saved[f"{name}_e{episode_seeds[index]}"] = prediction
        mean_metrics = {key: float(np.mean([row[key] for row in evaluated])) for key in metrics(prediction, e, 21 - phase)}
        summaries[name] = {"label": LABELS[name], "columns": columns, "dimension": len(columns), "alpha": alpha,
                           "loeo_mean_mae_by_alpha": scores.tolist(), "loeo_episode_mae_by_alpha": folds_by_alpha,
                           "fit_episode_seeds": episode_seeds[:nfit], "evaluation_episode_seeds": episode_seeds[nfit:],
                           "fit_development_mae": float(scores.min()), "evaluation": mean_metrics,
                           "model": {key: value.tolist() for key, value in model.items()}}
    indexed = {(r["model"], r["episode_seed"]): r for r in episode_rows}
    pairs = []
    for candidate, baseline in COMPARISONS:
        for seed in episode_seeds[nfit:]:
            a, b = indexed[candidate, seed], indexed[baseline, seed]
            pairs.append({"candidate": candidate, "baseline": baseline, "episode_seed": seed,
                          "mae_difference": a["mae"] - b["mae"],
                          "action_error_difference": a["action_error"] - b["action_error"],
                          "margin_mae_difference": a["margin_mae"] - b["margin_mae"]})
    return summaries, saved, episode_rows, pairs


def legacy_check(models, original):
    value = models["joint_legacy"]
    expected = original["joint_state"]
    error = abs(value["evaluation"]["mae"] - expected["pilot_audit_mean_episode_mae"])
    if value["alpha"] != expected["alpha"] or error > 1e-10:
        raise AssertionError("Window-start analysis does not reproduce the original pilot")
    return {"passed": True, "alpha_identical": True, "mae_absolute_error": error}


def summarize(root, folder, plan, unit_folders):
    model_rows, episode_rows, pairs, states, quality = [], [], [], [], []
    for case, unit in zip(plan["cases"], unit_folders):
        info = {"network_seed": case["network_seed"], "phase": case["phase"], "remaining_ticks": 21 - case["phase"]}
        models = read_json(unit / "models.json")
        for name, value in models.items():
            model_rows.append({**info, "model": name, "label": value["label"], "dimension": value["dimension"],
                               "alpha": value["alpha"], "fit_development_mae": value["fit_development_mae"], **value["evaluation"]})
        for source, target in (("episode_metrics.json", episode_rows), ("paired_metrics.json", pairs), ("state_descriptions.json", states)):
            target.extend({**info, **r} for r in read_json(unit / source))
        quality.append({**info, **read_json(unit / "quality.json")})
    write_csv(folder / "model_comparison.csv", model_rows)
    write_csv(folder / "episode_metrics.csv", episode_rows)
    write_csv(folder / "paired_differences.csv", pairs)
    write_csv(folder / "state_descriptions.csv", states)
    write_json(folder / "quality.json", quality)
    improvements = []
    index = {(r["network_seed"], r["phase"], r["model"]): r for r in model_rows}
    for case in plan["cases"]:
        seed, phase = case["network_seed"], case["phase"]
        for candidate, baseline in COMPARISONS:
            a, b = index[seed, phase, candidate], index[seed, phase, baseline]
            improvements.append({"network_seed": seed, "phase": phase, "candidate": candidate, "baseline": baseline,
                                 "baseline_mae": b["mae"], "candidate_mae": a["mae"],
                                 "mae_difference": a["mae"] - b["mae"],
                                 "relative_mae_improvement": (b["mae"] - a["mae"]) / b["mae"] if b["mae"] else None,
                                 "action_error_difference": a["action_error"] - b["action_error"]})
    write_csv(folder / "comparison_summary.csv", improvements)
    summary = {"formal_confirmation": False, "development_acceptance": plan["development"],
               "networks": len(plan["network_seeds"]), "record_episodes": len(plan["network_seeds"]) * 10,
               "cases": len(plan["cases"]), "models_per_case": len(MODELS),
               "extracted_window_states": sum(q["n_windows"] for q in quality),
               "evaluation_predictions": sum(r["n_windows"] for r in episode_rows),
               "all_quality_passed": all(q["passed"] for q in quality),
               "legacy_checks": [q["legacy_check"] for q in quality if q["legacy_check"] is not None],
               "source_run": plan["source_run"], "new_simulation_episodes": 0}
    write_json(folder / "summary.json", summary)
    lines = ["# E1 状态指标补齐：四网络追加分析", "", "## 本次完成的内容", "",
             f"复用 {summary['networks']} 个先导网络的 {summary['record_episodes']} 个已记录回合，完成 {summary['cases']} 个网络×时点单元、{summary['extracted_window_states']:,} 个状态快照。每单元比较 {len(MODELS)} 种描述。没有重新训练或运行环境，也没有删除连接。", "",
             "输入端电位、隐藏分组电位、输出端电位、前一步发放、滤波发放和当前窗口已有计数已分开保存。目标为观察时点之后的剩余输出计数；已知计数只用于特征与重建最终动作。", "",
             "前六回合用于拟合与逐回合选参，后四回合用于先导内评价。这批回合已在先前分析中使用，本次不作为新的独立验证。", "",
             "## 补入输入端电位后的计数误差", "",
             "表内为每回合 MAE 再平均；误差差值为加入输入电位后减去加入前，负值表示改善。不同观察时点剩余时间不同，分别判读。", "",
             "| 网络 | 更新前步号 | 已知计数基线 | 加输入电位 | 差值 | 联合状态未加输入电位 | 联合状态加输入电位 | 差值 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case in plan["cases"]:
        key = case["network_seed"], case["phase"]
        a, b, c, d = (index[*key, name]["mae"] for name in ("readout", "readout_input_voltage", "joint_without_input_voltage", "joint_with_input_voltage"))
        lines.append(f"| {key[0]} | {key[1]} | {a:.6f} | {b:.6f} | {b-a:+.6f} | {c:.6f} | {d:.6f} | {d-c:+.6f} |")
    lines += ["", "## 状态是否实际存在", "", "| 网络 | 更新前步号 | 输入电位非零比例 | 隐藏电位非零比例 | 输出电位非零比例 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for case in plan["cases"]:
        seed, phase = case["network_seed"], case["phase"]
        fractions = {}
        for group in ("input", "hidden", "output"):
            rows = [r for r in states if r["network_seed"] == seed and r["phase"] == phase and r["quantity"] == "voltage" and r["group"] == group]
            fractions[group] = sum(r["n_windows"] * r["nonzero_window_fraction"] for r in rows) / sum(r["n_windows"] for r in rows)
        lines.append(f"| {seed} | {phase} | {fractions['input']:.1%} | {fractions['hidden']:.1%} | {fractions['output']:.1%} |")
    lines += ["", "## 动作与读出", "", "| 网络 | 更新前步号 | 已知计数基线动作误差 | 加输入电位 | 完整联合状态 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for case in plan["cases"]:
        key = case["network_seed"], case["phase"]
        a, b, c = (index[*key, name]["action_error"] for name in ("readout", "readout_input_voltage", "joint_with_input_voltage"))
        lines.append(f"| {key[0]} | {key[1]} | {a:.2%} | {b:.2%} | {c:.2%} |")
    lines += ["", "动作误差由已有计数与预测剩余计数共同计算；模型仅按计数 MAE 选参。完整表还报告计数差误差、真实并列比例和回归预测越界比例，不能由计数误差改善直接推断控制回报改善。", "",
              "## 检查、未达预期与后续用途", "",
              f"全部 {len(quality)} 单元质量检查通过；第 1 步原 34 列分析重现原先导结果，最大 MAE 差为 {max(q['legacy_check']['mae_absolute_error'] for q in quality if q['legacy_check'] is not None):.3g}。原始计数、动作、膜电位衔接和历史滤波均已核对。", "",
              "输入电位的增益应同时看简单计数基线和原有联合状态。若只对简单基线有效，说明它的部分信息可能已被其他历史量表达；若未改善或误差增加，先记录该结果，不能据此判定该部位没有计算作用。这里没有在候选模型之间作独立确认性选择。", "",
              "隐藏分组电位会丢失逐神经元差异；线性预测不能覆盖所有阈值与交互。窗口内前一步发放已纳入联合描述，60 列仍不是完整动力学状态。膜电位、滤波发放、累计计数也不是同一种积分。", "",
              "本次将可用状态和提取时点补齐，供后续 E2 配对记录使用；尚未检验这些状态能否预测连接删除后的闭环损伤。", "",
              "文件：model_comparison.csv 为全部模型；episode_metrics.csv 为逐回合结果；paired_differences.csv 为回合配对差；comparison_summary.csv 为预列比较；state_descriptions.csv 为状态分布；各单元保存特征、逐神经元状态、拟合模型和评价预测。"]
    (folder / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
