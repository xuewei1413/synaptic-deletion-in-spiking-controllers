"""Independent held-out result checks and Chinese delivery; no model edits."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from pathlib import Path
import shutil
import numpy as np
from snn_mechanism_study.experiments.e6_sparse_holdout.storage import (
    DEV, PRIOR, MODELS, Inputs, arrays, read, sha, receipt, complete, save_unit,
    verify_unit, verify_run, inputs, write_json, now)
from snn_mechanism_study.experiments.e6_sparse_holdout.run import prediction_gate


def verify(root):
    plan = verify_run(root)
    prediction_gate(root, plan)
    sf = complete(root / "scores")
    if sf is None:
        raise AssertionError("Holdout scores are not yet complete")
    rows, summary = read(sf / "rows.json"), read(sf / "summary.json")
    if len(rows) != 128 or len(list((root / "predictions").glob("*/attempt_*/completion.json"))) != 160 or len(list((root / "truth").glob("*/attempt_*/completion.json"))) != 80:
        raise AssertionError("Final inventory count mismatch")
    for name, expected in (("predictions", 8), ("truth", 4)):
        checkpoint = complete(root / "resume_checkpoints" / name)
        check = read(checkpoint / "check.json")
        if check["count"] != expected:
            raise AssertionError("Unexpected recovery checkpoint")
        for rel, digest in check["completion_sha256"].items():
            if sha(root / rel) != digest:
                raise AssertionError("Completed checkpoint changed during resume")
    source = Inputs()
    old_by_seed = {}
    for v in source.source.plan["variants"]:
        z = arrays(source.source.unit("variants/" + v["id"]), "structure.npz")
        old_by_seed.setdefault(v["network_seed"], set()).add(tuple(sorted(map(tuple, z["selected_target_source"].tolist()))))
    for v in source.prior["variants"]:
        z = arrays(source.unit(PRIOR, "structures/" + v["id"], v["reference"]))
        old_by_seed[v["network_seed"]].add(tuple(sorted(map(tuple, z["selected"].tolist()))))
    new_sets = 0
    for v in plan["variants"]:
        local = arrays(complete(root / "structures" / v["id"]))
        previous = next(o for o in source.dev["reserved_variants"] if o["id"] == v["id"])
        reserved = arrays(source.unit(DEV, "reserved_structures/" + v["id"], previous["reference"]))
        for key in local:
            np.testing.assert_array_equal(local[key], reserved[key])
        if v["deletion_count"]:
            signature = tuple(sorted(map(tuple, local["selected"].tolist())))
            if signature in old_by_seed[v["network_seed"]]:
                raise AssertionError("Heldout edge combination was previously tested")
            new_sets += 1
    if new_sets != 16:
        raise AssertionError("Exactly 16 new nonzero combinations required")
    shams = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    cases = {c["id"]: c for c in plan["cases"]}
    recomputed = []
    for row in rows:
        case = cases[row["case_id"]]
        true = arrays(complete(root / "truth" / case["id"]))
        base = arrays(complete(root / "truth" / shams[(case["anchor_id"], case["mode"])]["id"]))
        pred = arrays(complete(root / "predictions" / (case["id"] + "__" + row["model"])))
        n = min(len(pred["actions"]), len(true["actions"]))
        errors = int(np.count_nonzero(pred["actions"][:n] != true["actions"][:n]))
        if errors != row["action_error_windows"] or abs(errors / n - row["action_error"]) > 1e-14:
            raise AssertionError("Independent action error mismatch")
        whole = len(pred["actions"]) == len(true["actions"]) and errors == 0
        if whole != row["whole_action_sequence_exact"]:
            raise AssertionError("Whole action sequence status mismatch")
        true_common = min(len(true["actions"]), len(base["actions"]))
        common = min(n, true_common)
        p = pred["dense_spikes"][:common, :, -2:].astype(int) - base["dense_spikes"][:common, :, -2:].astype(int)
        t = true["dense_spikes"][:true_common, :, -2:].astype(int) - base["dense_spikes"][:true_common, :, -2:].astype(int)
        tp = int(np.count_nonzero((p != 0) & (p == t[:common])))
        fp, fn = int(np.count_nonzero(p)) - tp, int(np.count_nonzero(t)) - tp
        if [tp, fp, fn] != [row["output_events"][k] for k in ("tp", "fp", "fn")]:
            raise AssertionError("Independent signed output event mismatch")
        item = {"case_id": case["id"], "model": row["model"], "action_errors": errors,
            "output_tp": tp, "output_fp": fp, "output_fn": fn}
        if case["mode"] == "closed_loop":
            _, _, _, env, _ = inputs(root, plan, case)
            horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
            true_loss = (len(base["actions"]) - len(true["actions"])) / horizon
            pred_loss = (len(base["actions"]) - len(pred["actions"])) / horizon
            error = abs(pred_loss - true_loss)
            if abs(error - row["loss_absolute_error"]) > 1e-14:
                raise AssertionError("Independent full lifetime loss mismatch")
            if bool(np.any(pred["terminated"])) != row["predicted_physical_end"] or bool(np.any(true["terminated"])) != row["true_physical_end"]:
                raise AssertionError("Independent termination label mismatch")
            item["loss_error"] = error
        recomputed.append(item)
    for name, _ in MODELS:
        values = [v["loss_error"] for v in recomputed if v["model"] == name and "loss_error" in v]
        if len(values) != 32 or abs(float(np.mean(values)) - summary["by_model"][name]["closed_loop"]["loss_absolute_error"]) > 1e-14:
            raise AssertionError("Independent aggregate mismatch")
    sealed = 0
    for marker in root.glob("**/completion.json"):
        if "execution_sources" not in marker.parts:
            verify_unit(marker.parent)
            sealed += 1
    folder = save_unit(root / "independent_validation", {"verification.json": {"passed": True,
        "recomputed_action_event_rows": len(recomputed), "recomputed_closed_loss_rows": 64,
        "reserved_sets_unchanged_and_new": new_sets, "predictions_checkpoint_unchanged": 8,
        "truth_checkpoint_unchanged": 4, "completed_units_checked": sealed,
        "primary_model_not_reselected": plan["primary_model"] == "k8"},
        "rows.json": recomputed, "sources.json": source.reverify()})
    print({"passed": True, "independent_validation": str(folder)}, flush=True)


def deliver(root):
    verify_run(root)
    previous = complete(root / "delivery")
    if previous:
        for rel, digest in read(previous / "verification.json")["files"].items():
            if sha(root / rel) != digest:
                raise AssertionError("Delivered file changed: " + rel)
        print("Existing heldout delivery verified", flush=True)
        return
    vf = complete(root / "independent_validation")
    if vf is None or not read(vf / "verification.json")["passed"]:
        raise AssertionError("Independent verification is required")
    sf = complete(root / "scores")
    s, verdict, rows = read(sf / "summary.json"), read(sf / "verdicts.json"), read(sf / "rows.json")
    def fmt(x, n=4):
        return "NA" if x is None else f"{x:.{n}f}"
    labels = {"passed": "通过", "not_passed": "未通过", "inconclusive": "尚未检验充分"}
    fixed_lines, closed_lines, verdict_lines, net_lines, dose_lines = [], [], [], [], []
    for name, _ in MODELS:
        f, c = s["by_model"][name]["fixed_input"], s["by_model"][name]["closed_loop"]
        e = f["output_events"]
        fixed_lines.append(f"| {name} | {e['tp']}/{e['true']} | {e['fp']} / {e['fn']} | {fmt(e['precision'])} / {fmt(e['recall'])} | {100*f['action_error']:.2f}% | {f['whole_action_sequence_exact_conditions']}/32 |")
        missing = sum(r["missing_windows"] for r in rows if r["model"] == name and r["mode"] == "closed_loop")
        closed_lines.append(f"| {name} | {100*c['action_error']:.2f}% | {c['action_error_windows']}/{c['common_action_windows']} ({100*c['pooled_action_error']:.2f}%) | {c['whole_action_sequence_exact_conditions']}/32 | {fmt(c['loss_absolute_error'])} | {c['TD_absolute_error']:.2f} | {c['physical_failure_misses']} / {c['physical_failure_false_alarms']} | {missing} |")
        v = verdict["models"][name]
        verdict_lines.append(f"| {name} | {'预设主模型' if name == 'k8' else '精度对照'} | {labels[v['original_development_gate']['status']]} | {labels[v['stricter_behavior_gate']['status']]} |")
    for seed, values in s["by_network"].items():
        net_lines.append(f"| {seed} | {fmt(values['k8']['loss_absolute_error'])} | {fmt(values['k16']['loss_absolute_error'])} | {values['k8']['physical_failure_misses']} / {values['k16']['physical_failure_misses']} |")
    for dose, values in s["by_dose"].items():
        dose_lines.append(f"| {dict(zip(('1','2','3','4'),('1%','5%','10%','20%')))[dose]} | {fmt(values['k8']['loss_absolute_error'])} | {fmt(values['k16']['loss_absolute_error'])} |")
    k8, k16 = s["by_model"]["k8"]["closed_loop"], s["by_model"]["k16"]["closed_loop"]
    illustrative = []
    for model in ("k8", "k16"):
        options = [r for r in rows if r["model"] == model and r["mode"] == "closed_loop" and
            (r["loss_absolute_error"] > 0 or not r["whole_action_sequence_exact"])]
        if options:
            r = sorted(options, key=lambda x: (-x["loss_absolute_error"], x["case_id"]))[0]
            illustrative.append(f"- {model}：`{r['case_id']}`；真实存活{r['true_windows']}步、预测{r['predicted_windows']}步，首次动作分歧相对窗口{r['first_action_error_window']}，动作不同{r['action_error_windows']}/{r['common_action_windows']}，损失绝对误差{fmt(r['loss_absolute_error'])}。")
        else:
            illustrative.append(f"- {model}：32组闭环动作序列和存活时长全部匹配。")
    baseline0 = k8["no_change_loss_absolute_error"]
    baseline_static = k8["static_loss_absolute_error"]
    conclusion = f"K8作为预设主模型，原开发门槛{labels[verdict['models']['k8']['original_development_gate']['status']]}，更严格行为标准{labels[verdict['models']['k8']['stricter_behavior_gate']['status']]}；K16对应为{labels[verdict['models']['k16']['original_development_gate']['status']]}、{labels[verdict['models']['k16']['stricter_behavior_gate']['status']]}。"
    text = rf"""# 稀疏增量公式：新边集检验结果

## 直接回答

**预测包含每个窗口的控制动作，也包含闭环存活或失败。** 公式先预测脉冲事件和输出计数，按两输出计数比较选择动作，再用预测动作推进已知CartPole环境，不读取真实受扰分支未来。

本次冻结K8/K16公式后，用已预留16个新边集完成检验：160条预测全部先封存，当时新真值为0；之后才生成80条真值。{conclusion}

32个受扰闭环中，真实物理失败{s['actual_physical_failures']}组、没有物理失败{s['actual_no_physical_failure']}组。K8损失MAE为{fmt(k8['loss_absolute_error'])}、漏报/误报{k8['physical_failure_misses']}/{k8['physical_failure_false_alarms']}；K16为{fmt(k16['loss_absolute_error'])}、{k16['physical_failure_misses']}/{k16['physical_failure_false_alarms']}。完整数值与反例见下表。

**工程稳定性通过，控制结局预测比逐步动作预测更稳定。** K16的32组存活及终止类别匹配，但整条动作序列只有30/32匹配；两组不匹配中有一组212/480个动作不同，不能把总体均值较低表述为每个条件动作都近乎正确。K8有1次失败误报，更严格标准未通过。K16通过的是预先规定的本批标准，不是零误差或普遍可靠性的证明。

## 完整公式及当前含义

\[
\widehat{{\Delta u}}_t=0.8\widetilde{{\Delta v}}_{{t-1}}-E s^r_{{t-1}}+W^D\widehat{{\Delta s}}_{{t-1}},
\]
\[
\widehat s^D_t=\mathbf1[u^r_t+\widehat{{\Delta u}}_t\ge0.4],\quad
\widehat{{\Delta s}}_t=\widehat s^D_t-s^r_t,
\]
\[
\widetilde{{\Delta v}}_t=\Pi_K[(1-\widehat s^D_t)\widehat{{\Delta u}}_t-\widehat{{\Delta s}}_t u^r_t],
\quad \widehat C_{{w,j}}=\sum_{{k=1}}^{{20}}\widehat s^D_{{w,k,j}},
\quad \widehat a_w=\mathbf1[\widehat C_{{w,1}}>\widehat C_{{w,0}}].
\]

再以已知环境F推进x，取得下一观测并继续递推到终止。ΠK只筛选隐藏电位修正，全部有符号事件另存；窗口之间保留电位、清除前步脉冲和当前计数。E=W0-WD，W[target,source]。详细定义、原网参照及独立零删除闭环的区别见[完整公式说明](E:/结构动力智能/实验1-lxw重跑/snn_mechanism_study/whitepaper/prediction_formula_v1_zh.md)。

这是“已知原网＋当前完整状态＋删边＋已知环境”的递推近似，不是无需原网计算的一步闭式解。原网参照仍有128电位和128前步脉冲；K8/K16不是总状态8/16，当前没有计算加速或物理精简的结论。

## 固定输入20窗

| 模型 | 正确输出事件/真实事件 | 误报/漏报 | 精确率/召回率 | 动作预测误差 | 完整20窗动作序列匹配 |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(fixed_lines)}

事件要求同tick、同神经元、同方向，不用多数不变槽位的准确率代替。动作预测是与原生受扰控制器比较，不是与最优策略比较。固定输入给定相同刺激，可直接评价局部响应预测；无事件分母记NA。

## 完整闭环

| 模型 | 条件等权动作误差 | 合并前缀错误/窗口 | 整条动作序列匹配 | 配对存活损失MAE | 删边存活误差/步 | 物理失败漏报/误报 | 预测早停遗漏尾窗 |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(closed_lines)}

动作误差为条件等权平均，共同前缀以较早终止者为限；整条动作匹配要求长度也相同。短前缀不替代完整回合。原网零删除支逐位一致，T0误差为0，不存在两支存活误差相减抵消。预测早停后的真脉冲事件仍计漏报。

合并前缀错误率和条件等权均值的分母不同，两者并列报告。K8提前结束共遗漏180个真实尾窗，因此不能凭它合并前缀错误率较低说它更准确。K8在1个真实失败条件中还将剩余187步预测为129步，在另1个真实保持条件中将480步预测为358步；误报类别和时长失准都保留。

同批新边集：损失恒0基线MAE={fmt(baseline0)}，旧开发数据冻结的静态基线MAE={fmt(baseline_static)}。静态参数没有在新真值上重拟合。原开发门槛和更严格标准分开报告：

| 模型 | 角色 | 原开发门槛 | 更严格行为标准 |
| --- | --- | --- | --- |
{chr(10).join(verdict_lines)}

更严格标准预先规定：闭环动作误差≤5%、损失MAE≤0.05、每网MAE≤0.10、失败漏报/误报均0，并且实际有失败样本。未通过时不修改K或门槛；K16表现不能替代K8主检验结果。

## 母网、剂量和失准案例

| 母网 | K8损失MAE | K16损失MAE | K8/K16失败漏报 |
| --- | --- | --- | --- |
{chr(10).join(net_lines)}

| 名义删边比例 | K8损失MAE | K16损失MAE |
| --- | --- | --- |
{chr(10).join(dose_lines)}

每档8组，边集不是相互嵌套，不用不同集合的比例差异证明单调剂量规律。下面仅按最大存活误差、再按编号选择说明案例，属于看结果后的描述，不参与模型或样本选择：

{chr(10).join(illustrative)}

闭环首次动作分歧后观测可能不同，后续脉冲差异含环境反馈，不能全部归因于单步传播错误。完整逐条件记录见conditions.csv及scores/rows.json。

K16的两组动作分歧都发生在最终达到时间上限的条件：一组为212/480个动作不同，另一组27/300个动作不同。存活相同说明本批功能结局匹配，不等于恢复了同一控制轨迹；任务得分上限也限制了结局的区分力。本批只有4个物理失败样本，零漏报是这4例的结果，不据此估计普遍零失败概率。

## 工程与隔离核验

- 27项启动测试通过，160条预测保存后按原生更新次序、阈值、复位、筛选、事件记忆和计数重新核对。
- 全160条预测先封存再放行真值；4条预定重复预测全部数值数组逐位一致。预测阶段没有受扰未来数组入口。
- 16条零真值全部字段逐位重现已有原生零记录；32条零预测与新零真值一致。80条真值质量检查与64配对差分审核通过，最大公式残差{s['formula_max_residual']:.3g}。
- 8条预测、4条真值完整退出后由新进程继续，回执不变；独立重算128行事件/动作和64行闭环损失，确认16新非零边集与原预留相同且未在前两批完整集合中出现。
- 所有完整单元、执行代码、来源摘要及生成时序复核通过。没有真实断电或任意内部步恢复测试，不将数值运行稳定等同于预测完全准确。

## 可支持的结论范围

本次只检验已见四母网与两已见起点上的新删边组合，不是新网络或新任务泛化。模型、阈值、筛选和K在任何新真值前固定，没有测试后再选主模型。

本批新边集与结果从此都是已见资料。若根据这些误差修订公式，下一版必须另外预留边集；不能在本批调完后仍称未见预测。新母网、M2、路径编辑和主动补偿没有开展。
"""
    (root / "interpretation_zh.md").write_text(text, encoding="utf-8")
    dest = root / "review_sources"
    dest.mkdir(exist_ok=True)
    shutil.copy2(__file__, dest / Path(__file__).name)
    files = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file() and
        "delivery" not in p.relative_to(root).parts and p.name not in ("progress.json", "execution.lock")}
    save_unit(root / "delivery", {"verification.json": {"passed": True, "files": files,
        "primary_model": "k8", "test_predictions": 160, "test_truth": 80}})
    write_json(root / "progress.json", {"status": "holdout_completed", "predictions_complete": 160,
        "truth_complete": 80, "independently_verified": True, "report": "interpretation_zh.md", "updated_utc": now()})
    print({"report": str(root / "interpretation_zh.md"), "primary_model": "k8", "verdicts": verdict}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("verify", "deliver"))
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "verify":
        verify(args.root)
    else:
        deliver(args.root)


if __name__ == "__main__":
    main()
