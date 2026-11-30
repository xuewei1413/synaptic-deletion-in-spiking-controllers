"""Episode-level pilot comparisons; no confirmatory significance claims."""

from .common import np, read_json, write_json, complete_unit, npz
from .dynamics import FEATURE_SETS


def fit(x, y, alpha):
    mean, scale, target_mean = x.mean(0), x.std(0), y.mean(0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    coefficient = np.linalg.solve(z.T @ z / len(z) + alpha * np.eye(z.shape[1]), z.T @ (y - target_mean) / len(z))
    return {"mean": mean, "scale": scale, "target_mean": target_mean, "coefficient": coefficient}


def predict(model, x):
    return ((x - model["mean"]) / model["scale"]) @ model["coefficient"] + model["target_mean"]


def metrics(prediction, target):
    return {"mae": float(np.abs(prediction - target).mean()), "rmse": float(np.sqrt(((prediction - target)**2).mean()))}


def compare_episodes(episodes, cfg):
    nfit = cfg["record_fit_episodes"]
    if len(episodes) != nfit + cfg["record_audit_episodes"]:
        raise ValueError("Expected complete pilot episode split")
    result, saved = {}, {}
    for name, columns in FEATURE_SETS.items():
        scores = []
        for alpha in cfg["ridge_alphas"]:
            folds = []
            for held in range(nfit):
                fit_data = [ep for i, ep in enumerate(episodes[:nfit]) if i != held]
                x = np.concatenate([ep["features"][:, columns] for ep in fit_data])
                y = np.concatenate([ep["counts"][:, -2:] for ep in fit_data])
                model = fit(x, y, alpha)
                ep = episodes[held]
                folds.append(metrics(predict(model, ep["features"][:, columns]), ep["counts"][:, -2:])["mae"])
            scores.append(float(np.mean(folds)))
        chosen = int(np.argmin(scores))
        x = np.concatenate([ep["features"][:, columns] for ep in episodes[:nfit]])
        y = np.concatenate([ep["counts"][:, -2:] for ep in episodes[:nfit]])
        model = fit(x, y, cfg["ridge_alphas"][chosen])
        per_episode = []
        for i, ep in enumerate(episodes[nfit:], nfit):
            prediction = predict(model, ep["features"][:, columns])
            per_episode.append({"episode_index": i, **metrics(prediction, ep["counts"][:, -2:])})
            saved[name + f"_episode_{i}_prediction"] = prediction
        result[name] = {"columns": columns, "alpha": cfg["ridge_alphas"][chosen], "loeo_fit_mae_by_alpha": scores,
                        "pilot_audit_mean_episode_mae": float(np.mean([v["mae"] for v in per_episode])),
                        "pilot_audit_mean_episode_rmse": float(np.mean([v["rmse"] for v in per_episode])),
                        "audit_episodes": per_episode, "model": {k: v.tolist() for k, v in model.items()}}
    baseline = result["input"]["pilot_audit_mean_episode_mae"]
    for value in result.values():
        value["mae_change_vs_input"] = value["pilot_audit_mean_episode_mae"] - baseline
    return result, saved


def analyze_network(output, attempt, cfg, seed):
    episodes, probes = [], []
    for episode_seed in cfg["record_seeds"]:
        record = complete_unit(attempt / "records" / str(episode_seed))
        with np.load(record / "trajectory.npz", allow_pickle=False) as data:
            episodes.append({key: data[key] for key in ("features", "counts")})
        probe = complete_unit(attempt / "probes" / str(episode_seed))
        meta = read_json(probe / "probe.json")
        if not meta["available"]:
            probes.append({"episode_seed": episode_seed, **meta})
            continue
        with np.load(probe / "responses.npz", allow_pickle=False) as data:
            row = {"episode_seed": episode_seed, **meta, "comparisons": {}}
            base = data["intact_counts"][:, -2:]
            for name in ("reset_all", "reset_hidden", "reset_output"):
                counts = data[name + "_counts"][:, -2:]
                rms = np.sqrt(np.mean((data[name + "_initial_v"] - data["intact_initial_v"])**2))
                row["comparisons"][name] = {"first_count_difference": (counts[0] - base[0]).tolist(),
                    "six_window_total_count_difference": (counts - base).sum(0).tolist(),
                    "action_disagreement_windows": int(np.sum(data[name + "_actions"] != data["intact_actions"])),
                    "initial_voltage_change_rms": float(rms)}
            probes.append(row)
    results, predictions = compare_episodes(episodes, cfg)
    write_json(output / "models.json", results)
    write_json(output / "history_probes.json", probes)
    npz(output / "audit_predictions.npz", **predictions)
    summary = {"evolution_seed": seed, "formal_confirmation": False, "record_episodes": len(episodes),
               "available_probe_anchors": sum(p["available"] for p in probes),
               "models": {k: {field: v[field] for field in ("alpha", "pilot_audit_mean_episode_mae", "mae_change_vs_input")} for k, v in results.items()}}
    write_json(output / "summary.json", summary)
    lines = ["# E1 M1 单网络先导报告", "", f"进化种子：{seed}。10 个记录回合均与原控制器逐步核对。",
             "前 6 回合用于拟合及按回合选择正则强度，后 4 回合用于先导内评价。", "",
             "| 状态描述 | 保留回合平均 MAE | 相对仅输入的 MAE 变化 |", "| --- | ---: | ---: |"]
    labels = {"input": "仅当前输入", "previous_readout": "输入与上一窗口计数", "output_state": "增加输出局部状态", "hidden_state": "输入与隐藏分组状态", "joint_state": "联合状态"}
    for name, value in results.items():
        lines.append(f"| {labels[name]} | {value['pilot_audit_mean_episode_mae']:.5f} | {value['mae_change_vs_input']:+.5f} |")
    lines += ["", "负的 MAE 变化表示误差下降；数值以两个输出计数为单位，先对每回合求误差再平均。",
              f"历史探测有 {summary['available_probe_anchors']}/10 个固定起点可用。原状态和三种复位均接受同一观测的 6 窗口驱动，具体配对差异见 history_probes.json。",
              "", "这份报告识别候选状态和实现问题，不作独立机制确认。复位会连带改变后续活动；缺失起点、无差异和误差未改善均保留。"]
    (output / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
