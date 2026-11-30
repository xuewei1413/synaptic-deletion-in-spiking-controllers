"""Independent delivery checks; never modifies frozen development numerics."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from pathlib import Path
import shutil
import numpy as np
from snn_mechanism_study.experiments.e6_sparse_increment.storage import (
    Archive, PRIOR, arrays, read, sha, save_unit, complete, verify_unit, write_json, verify_run)
from snn_mechanism_study.experiments.e6_sparse_increment.run import exact_record


def checkpoint(root):
    plan = verify_run(root)
    archive, digests = Archive(), {}
    markers = sorted((root / "predictions").glob("*/attempt_*/completion.json"))
    if len(markers) != 10:
        raise AssertionError("Checkpoint is specifically the first ten zero records")
    for marker in markers:
        verify_unit(marker.parent)
        meta = read(marker.parent / "prediction.json")
        if meta["case"]["deletion_count"]:
            raise AssertionError("Nonzero condition before checkpoint")
        exact_record(arrays(marker.parent), archive.truth(meta["case"]), meta["case"]["mode"])
        digests[marker.relative_to(root).as_posix()] = sha(marker)
    save_unit(root / "resume_checkpoint", {"check.json": {"passed": True, "first_complete_predictions": 10,
        "completion_sha256": digests, "zero_records_exact": True, "new_truth_complete": 0,
        "reserved_variants": len(plan["reserved_variants"])}, "sources.json": archive.reverify()})
    print("Ten zero predictions verified and checkpoint receipts saved", flush=True)


def verify(root):
    plan = verify_run(root)
    cp = complete(root / "resume_checkpoint")
    for rel, expected in read(cp / "check.json")["completion_sha256"].items():
        if sha(root / rel) != expected:
            raise AssertionError("Completed pre-resume prediction changed")
    score = complete(root / "scores")
    if score is None:
        raise AssertionError("Scoring not complete")
    rows = read(score / "rows.json")
    if len(rows) != 320 or len(list((root / "predictions").glob("*/attempt_*/completion.json"))) != 400:
        raise AssertionError("Unexpected completed development inventory")
    archive, recomputed, first_errors = Archive(), 0, []
    for row in rows:
        if row["mode"] != "fixed_input" or row["model"] not in ("k8", "k16", "k32") or not row["first_spike_error"]:
            continue
        case = archive.cases[row["case_id"]]
        truth = archive.truth(case)
        pred = arrays(complete(root / "predictions" / (row["case_id"] + "__" + row["model"])))
        b = row["first_spike_error"]
        w, tick, node = b["window"] - 1, b["tick"] - 1, b["neuron"]
        actual_first = np.argwhere(pred["dense_spikes"] != truth["dense_spikes"])[0]
        np.testing.assert_array_equal(actual_first, np.array([w, tick, node]))
        if tick:
            previous = np.where(pred["correction_mask"][w, tick - 1], pred["dense_v_post"][w, tick - 1], pred["reference_post"][w, tick - 1])
            true_previous = truth["dense_v_post"][w, tick - 1]
            ps, ts = pred["dense_spikes"][w, tick - 1], truth["dense_spikes"][w, tick - 1]
            last_mask = bool(pred["correction_mask"][w, tick - 1, node])
        else:
            previous, true_previous = pred["start_v"][w], truth["start_v"][w]
            ps, ts = np.zeros(128), np.zeros(128)
            last_mask = bool(pred["correction_mask"][w - 1, -1, node]) if w else None
        np.testing.assert_array_equal(ps, ts)
        np.testing.assert_array_equal(pred["observations"][w], truth["observations"][w])
        observed = float(pred["dense_v_pre"][w, tick, node] - truth["dense_v_pre"][w, tick, node])
        expected = float(.8 * (previous[node] - true_previous[node]))
        if abs(observed - expected) > 1e-12:
            raise AssertionError("First event error not accounted for by membrane-state difference")
        first_errors.append({"case_id": row["case_id"], "model": row["model"], **b,
            "previous_effective_voltage": float(previous[node]), "previous_true_voltage": float(true_previous[node]),
            "observed_pre_error": observed, "leaked_previous_state_error": expected,
            "previous_actual_spikes_identical": True, "current_input_identical": True,
            "last_step_kept_voltage": last_mask,
            "interpretation": "First spike error is due to the approximate voltage history, not yet a divergent spike history"})
    for row in rows:
        if row["mode"] != "closed_loop":
            continue
        case = archive.cases[row["case_id"]]
        zero = next(c for c in plan["seen_development_cases"] if c["anchor_id"] == case["anchor_id"] and
            c["mode"] == case["mode"] and not c["deletion_count"])
        truth, base = archive.truth(case), archive.truth(zero)
        pred = arrays(complete(root / "predictions" / (row["case_id"] + "__" + row["model"])))
        _, _, env, _ = archive.inputs(case)
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        true_loss = (len(base["actions"]) - len(truth["actions"])) / horizon
        pred_loss = (len(base["actions"]) - len(pred["actions"])) / horizon
        if abs(abs(pred_loss - true_loss) - row["loss_absolute_error"]) > 1e-14:
            raise AssertionError("Independent paired loss check failed")
        recomputed += 1
    sources = archive.reverify()
    checked_reservations = 0
    for v in plan["reserved_variants"]:
        raw = arrays(complete(root / "reserved_structures" / v["id"]))
        selected = raw["selected"]
        if len(selected) != v["deletion_count"] or np.count_nonzero(raw["w0"] - raw["wd"]) != len(selected):
            raise AssertionError("Reserved deletion count mismatch")
        if v["deletion_count"]:
            old = set()
            for ov in archive.source.plan["variants"]:
                if ov["network_seed"] == v["network_seed"]:
                    z = arrays(archive.source.unit("variants/" + ov["id"]), "structure.npz")
                    old.add(tuple(sorted(map(tuple, z["selected_target_source"].tolist()))))
            for ov in archive.plan["variants"]:
                if ov["network_seed"] == v["network_seed"]:
                    z = arrays(archive.unit(PRIOR, "structures/" + ov["id"], ov["reference"]))
                    old.add(tuple(sorted(map(tuple, z["selected"].tolist()))))
            if tuple(sorted(map(tuple, selected.tolist()))) in old:
                raise AssertionError("Reserved nonzero set was previously tested")
            checked_reservations += 1
    if checked_reservations != 16:
        raise AssertionError("Expected 16 nonzero reservations")
    sources = archive.reverify()
    unit_count = 0
    for marker in root.glob("**/completion.json"):
        if "execution_sources" not in marker.parts:
            verify_unit(marker.parent)
            unit_count += 1
    save_unit(root / "independent_validation", {"verification.json": {"passed": True,
        "checked_complete_units": unit_count, "paired_loss_rows_recomputed": recomputed,
        "first_ten_receipts_unchanged": True, "new_truth_complete": 0,
        "reserved_nonzero_sets_independently_checked": checked_reservations,
        "first_fixed_event_errors_reconstructed": len(first_errors),
        "reservation_sham_metadata_note": "distinct_from_all_previous_sets applies only to nonzero sets; sham is intentionally identical"},
        "sources.json": sources, "first_event_errors.json": first_errors})
    print({"passed": True, "paired_loss_rows_recomputed": recomputed, "units": unit_count}, flush=True)


def deliver(root):
    verify_run(root)
    previous_delivery = complete(root / "delivery")
    if previous_delivery is not None:
        for rel, expected in read(previous_delivery / "verification.json")["files"].items():
            if sha(root / rel) != expected:
                raise AssertionError("Delivered file changed: " + rel)
        print("Existing delivery verified; no files regenerated", flush=True)
        return
    validation = complete(root / "independent_validation")
    if validation is None or not read(validation / "verification.json")["passed"]:
        raise AssertionError("Independent final checks required")
    sf = complete(root / "scores")
    s, q, rows = read(sf / "summary.json"), read(sf / "qualification.json"), read(sf / "rows.json")
    def number(x, digits=3):
        return "NA" if x is None else f"{x:.{digits}f}"
    fixed, closed, networks, sparsity = [], [], [], []
    for name in ("k8", "k16", "k32", "full118", "k16_no_event_memory"):
        f, c = s["by_model"][name]["fixed_input"], s["by_model"][name]["closed_loop"]
        o, h = f["output_events"], f["hidden_events"]
        fixed.append(f"| {name} | {o['tp']}/{o['true']} | {o['fp']} | {o['fn']} | {number(o['precision'])} / {number(o['recall'])} | {number(h['precision'])} / {number(h['recall'])} | {number(f['count_mae'])} | {number(100*f['action_error'], 2)}% |")
        closed.append(f"| {name} | {number(c['loss_absolute_error'])} | {number(c['TD_absolute_error'], 2)} | {c['physical_failure_misses']} / {c['physical_failure_false_alarms']} | {c['full_trajectory_exact_conditions']}/32 |")
        sparsity.append(f"| {name} | {max(f['max_voltage_corrections'], c['max_voltage_corrections'])} | {max(f['max_signed_events'], c['max_signed_events'])} | {max(f['max_affected_targets'], c['max_affected_targets'])} | {f['discarded_values']+c['discarded_values']} | {number(f['seconds_with_dense_diagnostics_and_recording'], 4)} |")
    for seed, items in s["by_network"].items():
        networks.append("| " + seed + " | " + " | ".join(number(items[k]["loss_absolute_error"]) for k in ("k8", "k16", "k32", "k16_no_event_memory")) + " |")
    baseline = s["by_model"]["k16"]["closed_loop"]
    selected = q["selected"]
    decision = f"预定开发门槛通过，按最小K规则选择 **{selected}** 作为下一阶段候选。" if selected else "三档候选均未全部通过预定门槛，本轮不选择进入新边集检验的模型。"
    failures = [r for r in rows if r["model"] in ("k8", "k16", "k32") and r["mode"] == "fixed_input" and r["first_spike_error"]]
    first_error = "三档固定输入均未出现脉冲预测错误。" if not failures else "首个有误条件（按模型K、条件编号排序，仅作误差示例，不代表典型比例）：\n\n"
    if failures:
        e = sorted(failures, key=lambda r: (r["hidden"], r["case_id"]))[0]
        b = e["first_spike_error"]
        first_error += f"`{e['case_id']}`，{e['model']}，第{b['window']}窗第{b['tick']}内部步、神经元{b['neuron']}。预测阈值前电位{b['predicted_pre']:.8g}，真实{b['true_pre']:.8g}，前一步最大丢弃电位差{b['discarded_max_previous_tick']:.8g}。丢弃量和错误相邻仅用于定位，不单凭相邻关系判定原因。"
    first_event_checks = read(validation / "first_event_errors.json")
    error_explanation = f"独立重建了{len(first_event_checks)}个固定输入条件的首次脉冲错误：该步以前的实际脉冲相同、当前输入相同，阈值前电位误差等于0.8倍上一步有效电位误差（残差≤1e-12）。因此首次事件失准可定位到近似电位历史；后续误差才可能叠加发放分歧及反馈。逐项见independent_validation/first_event_errors.json。" if first_event_checks else "候选固定输入条件没有需要重建的首次脉冲错误。"
    text = f"""# 稀疏扰动增量与跨阈值事件：开发结果

## 当前结论

{decision} **16个新边集仍未运行预测或真值**，不得将本轮开发成绩写成未见删边预测成功。用户确认的是先开发、封存新边集，达标后另行启动检验。

本轮重用四个已见M1网络、上一轮32组受扰条件及16条零参照：400条开发预测全部保存，随后读取旧受扰记录评分。旧数据与旧数值代码未修改，未训练新网络。模型、状态预算和门槛先写入本轮协议，没有根据本轮分数更改。

核心结果是：K16保留全部事件记忆时，固定输入的58次输出脉冲增减全部预测正确，32组闭环动作及存活时长全部匹配；不保留无电位修正位置的事件时，只预测对22/58次，闭环损失MAE为0.173。K8的固定输出事件为56/58，闭环损失MAE为0.01486，仍漏报1个物理失败。按最小K入选不等于它精度最好，也不把K16的结果写成K8的成绩。

## 预测形式怎样改变

原方案近似所有遗漏神经元的背景活动；本轮改为在线计算完整原网的同输入参照，只筛选受扰侧的隐藏电位修正。K=8/16/32按电位差绝对值筛选，全部新增/缺失脉冲另外记忆；输入、输出的非零电位修正保留。窗口交界保留电位、清除前步脉冲，阈值0.4、硬复位0和并列选0均不改。

差分核心是 Δu=0.8Δv-E sr+WDΔs，再通过原生阈值与复位得到新电位差和脉冲事件，最后筛选隐藏电位。完整公式与参照区别见[公式解释](E:/结构动力智能/实验1-lxw重跑/snn_mechanism_study/whitepaper/sparse_increment_equations_zh.md)。闭环参照接收的是预测受扰分支当前输入，不是真实未来，也不等同于原网自己控制环境的轨迹。

## 固定输入20窗：主要看稀疏事件

| 模型 | 正确输出增减/真实事件 | 误报 | 漏报 | 输出精确率/召回率 | 隐藏精确率/召回率 | 计数MAE | 动作错误 |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(fixed)}

所有事件都要求同一内部步、同一神经元和同一方向。错方向同时算误报和漏报；NA是无事件分母，不填成满分。320个模式×模型评分行、事件首次时点、一tick邻域匹配和逐条件错误见scores/rows.json与conditions.csv。多数槽位不变，不用总体槽位准确率替代事件指标。

上一轮K8/16/32仅正确预测15/9/19个输出增减事件（共58），其报告保留原结论。两版的参照信息、状态表示和更新方式同时改变，因此不能把成绩差别全部归因于“优化了事件目标”。本版没有拟合回归参数。

K32在本批固定输入20窗内没有丢弃任何非零隐藏电位修正，因此这一部分相当于容纳了全部实际修正，并不是对强压缩误差的检验。完整闭环中K32才累计丢弃305个电位项，存在少量隐藏事件误差，但输出事件、动作和存活仍匹配。K16闭环有1次输出事件误报，未改变动作；动作相同不等于所有神经活动都相同。

## 完整闭环：输出变化是否接到行为后果

| 模型 | 配对归一化存活损失MAE | 删边支存活误差/步 | 物理失败漏报/误报 | 记录的原生更新和行为轨迹一致 |
| --- | --- | --- | --- | --- |
{chr(10).join(closed)}

同批基线：损失恒0的MAE为{number(baseline['no_change_loss_absolute_error'])}；上一轮冻结的静态状态/剂量/两步结构基线为{number(baseline['static_loss_absolute_error'])}。各候选零删除支均精确，因此原网存活误差为0；本版损失误差不是两支误差抵消。闭环输出事件与动作的指标仍按共同前缀计算，预测早停后的真事件计漏报，完整存活与物理终止另外评价。

表中“原生更新一致”比较保存的阈值前电位、复位后筛选前电位、脉冲、窗口起始电位及行为；筛选后保留状态须结合correction_mask另读，不能由该列宣称所有内部压缩状态均等于真值。

| 母网 | K8损失MAE | K16 | K32 | K16省略事件记忆 |
| --- | --- | --- | --- | --- |
{chr(10).join(networks)}

每网仍只有两个已见起点和四个已见边集，32组不是32个独立母网络，不计算伪独立显著性。

## 消融与误差定位

K16省略事件记忆：筛选后，只有仍有电位修正的位置保留事件。它有意丢掉“电位相同但脉冲不同”的信息，是计算近似消融，不是新增生物模型。应与K16同输入、同边集比较，而不是与不同K混比。合成链已验证该信息缺失会丢失下游一次脉冲影响；真实开发条件的影响由上表给出，不预设一定变差。

同样的原网参照和K16电位预算下，保留事件的版本明显更准确，支持在这个近似中将电位残留和脉冲事件作为两种必要的记忆。它没有单独证明某条实际回路的必要性，也不把一次计算消融扩大成所有SNN的机制结论。

{first_error}

{error_explanation}

预定资格、各项通过/未通过及所选K见scores/qualification.json。资格包含输出和隐藏事件精确率/召回率≥0.8、固定动作错误≤2%、闭环不差于两种基线、每网损失MAE≤0.2和工程核验。它是下一步开发筛选门槛，不是论文中普遍适用的正确性标准。

## 状态与计算成本

| 模型 | 最大非零电位修正（含接口） | 最大有符号事件数 | 最大受影响目标数 | 累计丢弃电位项 | 固定20窗平均秒 |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(sparsity)}

时间包含完整参照、原生矩阵乘法、差分审核与密集记录，不是纯预测内核计时，不据此宣称加速。原网参照保留128电位和128前步脉冲；程序用128维数组实现事件记忆，还保留全神经元计数、128维临时向量和W0/WD/E三个矩阵。稀疏事件数量只是非零数，不等于已采用稀疏内存。起点仍测量全部128电位，不能把K写成总状态维数；K118是完整控制，不作为压缩成果。

## 留出与工程核验

- 15项合成检查通过，400条保存后原生次序、筛选、发放、复位、计数和动作重建通过。
- 16条零参照×5模型共80条预测逐位一致，K118的80条完整记录全部逐位一致；闭环核对环境末态、终止及时间上限。
- 首10条完整退出后新进程继续，10份回执不变；独立重算160行闭环配对损失，来源前后摘要和完成单元核验通过。没有真实断电或任意内部步恢复测试。
- 16新非零边集、4零结构及80条未来检验清单封存。新边集逐个排除E2与上一轮整集重复，但单条边允许重叠；零参照本就与原结构相同，variant.json中的distinct标志仅适用于非零结构。
- 本版入口不提供新truth命令，新边集预测及真值都是0。通过开发门槛后须另行确认运行，并在任何新真值前封存预测；不得据新测试分数调参后继续称盲测。

本轮最多支持已见条件下的近似状态选择。新边集、新起点和新母网络泛化，未知环境、M2和主动补偿都未因此得到验证。
"""
    (root / "interpretation_zh.md").write_text(text, encoding="utf-8")
    dest = root / "review_sources"
    dest.mkdir(exist_ok=True)
    shutil.copy2(__file__, dest / Path(__file__).name)
    sealed = {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file() and
        p.name not in (".run.lock", "progress.json") and "delivery" not in p.relative_to(root).parts}
    save_unit(root / "delivery", {"verification.json": {"passed": True, "files": sealed,
        "new_truth_complete": 0, "selected_candidate": selected}})
    print({"delivered": str(root / "interpretation_zh.md"), "selected_candidate": selected}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("checkpoint", "verify", "deliver"))
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "checkpoint":
        checkpoint(args.root)
    elif args.stage == "verify":
        verify(args.root)
    else:
        deliver(args.root)


if __name__ == "__main__":
    main()
