"""Post hoc readout diagnosis; no refitting or change to the frozen metrics."""

import argparse
from pathlib import Path
import shutil

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, np, read_json, write_json, complete_unit, new_unit, seal, sha256, now,
)
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv


def strata(prediction, data):
    true_margin = data["full_counts"][:, 0] - data["full_counts"][:, 1]
    final = data["prefix"] + prediction
    predicted_margin = final[:, 0] - final[:, 1]
    wrong = np.argmax(final, axis=1) != data["actions"]
    result = []
    for name, mask in (("all", np.ones(len(wrong), dtype=bool)), ("true_tie", true_margin == 0), ("true_non_tie", true_margin != 0)):
        n = int(mask.sum())
        result.append({"stratum": name, "n_windows": n, "n_action_errors": int(wrong[mask].sum()),
                       "action_error": float(wrong[mask].mean()) if n else None,
                       "margin_mae": float(np.abs(predicted_margin[mask] - true_margin[mask]).mean()) if n else None,
                       "mean_predicted_margin": float(predicted_margin[mask].mean()) if n else None,
                       "mean_absolute_predicted_margin": float(np.abs(predicted_margin[mask]).mean()) if n else None})
    return result


def diagnose(root):
    if read_json(root / "progress.json")["status"] != "completed" or not read_json(root / "completion_audit.json")["passed"]:
        raise ValueError("Diagnosis requires the completed, audited supplement")
    existing = complete_unit(root / "readout_diagnosis")
    if existing is not None:
        return existing
    plan = read_json(root / "plan.json")
    folder = new_unit(root / "readout_diagnosis")
    source = Path(__file__).resolve()
    shutil.copy2(source, folder / "execution_source.py")
    tests = source.with_name("test_readout_diagnostic.py")
    shutil.copy2(tests, folder / "test_source.py")
    inputs = {str(p.relative_to(PROJECT).as_posix()): sha256(p) for p in (root / "plan.json", root / "completion_audit.json")}
    summaries, episodes = [], []
    for case in plan["cases"]:
        unit = complete_unit(root / "units" / case["id"])
        for name in ("states.npz", "evaluation_predictions.npz", "models.json", "episode_metrics.json", "completion.json"):
            path = unit / name
            inputs[path.relative_to(PROJECT).as_posix()] = sha256(path)
        with np.load(unit / "states.npz", allow_pickle=False) as stored:
            all_data = {key: stored[key] for key in ("episode_seed", "full_counts", "prefix", "actions")}
        with np.load(unit / "evaluation_predictions.npz", allow_pickle=False) as saved:
            for model in plan["models"]:
                predictions, values = [], {key: [] for key in ("full_counts", "prefix", "actions")}
                for seed in plan["episode_seeds"][6:]:
                    mask = all_data["episode_seed"] == seed
                    data = {key: all_data[key][mask] for key in values}
                    prediction = saved[f"{model}_e{seed}"]
                    base = {"network_seed": case["network_seed"], "phase": case["phase"], "model": model}
                    episodes.extend({**base, "episode_seed": seed, **row} for row in strata(prediction, data))
                    predictions.append(prediction)
                    for key in values:
                        values[key].append(data[key])
                data = {key: np.concatenate(value) for key, value in values.items()}
                summaries.extend({**base, **row} for row in strata(np.concatenate(predictions), data))
    write_csv(folder / "episode_strata.csv", episodes)
    write_csv(folder / "pooled_descriptive_strata.csv", summaries)
    write_json(folder / "manifest.json", {"created_at_utc": now(), "post_hoc_diagnostic": True,
               "refitting": False, "readout_rule_changed": False, "formal_confirmation": False,
               "input_sha256": inputs, "source_sha256": sha256(source), "test_source_sha256": sha256(tests)})
    lines = ["# 读出诊断：计数接近为何仍可能判错动作", "",
             "本诊断在状态追加分析完成后提出，只拆分已保存预测，不重新拟合、不调整阈值、不替换原动作误差。原主要指标是回合平均；此处比例为四评价回合合并后的逐窗口描述，不作独立样本推断。", "",
             "原控制器按两个输出的整数发放计数取 argmax；真实并列时选择动作 0。回归给出连续计数，即使计数差很小，只要预测动作 1 的计数略大，仍会判为动作 1。", "",
             "## 第 5 步联合状态模型", "",
             "| 网络 | 评价窗口数 | 真实并列窗口 | 全部动作错误 | 其中来自并列 | 不并列窗口错误 | 并列窗口平均预测计数差绝对值 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for seed in plan["network_seeds"]:
        selected = {r["stratum"]: r for r in summaries if r["network_seed"] == seed and r["phase"] == 5 and r["model"] == "joint_with_input_voltage"}
        a, t, nt = (selected[name] for name in ("all", "true_tie", "true_non_tie"))
        lines.append(f"| {seed} | {a['n_windows']} | {t['n_windows']} | {a['n_action_errors']} | {t['n_action_errors']} | {nt['n_action_errors']} | {t['mean_absolute_predicted_margin']:.6f} |")
    lines += ["", "完整分层结果见 CSV；逐回合结果另存，空分层记录为缺少该类窗口，不填成零误差。", "",
              "这说明小的平均计数误差不能单独代表可靠的动作预测。后续评价需要同时看计数差、并列规则、动作和闭环后果。若开发离散计数预测或直接预测动作，应另列模型与冻结评价，不根据当前评价回合挑一个容差来修正本次分数。", "",
              "本诊断定位的是预测器与读出规则之间的误差来源，不说明原网络控制失败，也不证明某个积分变量已经解释结构损伤。"]
    (folder / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    seal(folder)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(diagnose(parser.parse_args().directory.resolve()), flush=True)


if __name__ == "__main__":
    main()
