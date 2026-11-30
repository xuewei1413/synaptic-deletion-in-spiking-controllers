"""Read saved calibration arrays independently; no simulator imports or calls."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from snn_mechanism_study.experiments.e2_pair_analysis.analyze import read_json, save_json, sha
from snn_mechanism_study.experiments.e2_pair_analysis.figures import Figure

PROJECT = Path(__file__).resolve().parents[3]
SOURCE = PROJECT / "snn_mechanism_study/results/E3_A_M1_calibration_20261023T091004_7a9c3e"
RAYS = ["common_pos", "common_neg", "differential_pos", "differential_neg", "output0_pos", "output0_neg", "output1_pos", "output1_neg"]
LABELS = ["共同正向", "共同负向", "差分正向", "差分负向", "输出0正向", "输出0负向", "输出1正向", "输出1负向"]
MAGNITUDES = [0.2, 0.8, 3.2, 12.8]
CORE = ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters",
        "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after")


def checked_unit(unit, recorded):
    receipt = read_json(unit / "completion.json")
    for name, expected in receipt["files"].items():
        if sha(unit / name) != expected:
            raise ValueError("Unit changed: " + str(unit / name))
        recorded[(unit / name).relative_to(PROJECT).as_posix()] = expected
    recorded[(unit / "completion.json").relative_to(PROJECT).as_posix()] = sha(unit / "completion.json")
    return receipt


def figure(root, table, folder_name="figures"):
    folder = root / folder_name
    folder.mkdir()
    fig = Figure("E3-A校准：幅度与方向拉开后，输出确实能够改变动作", "四个已见网络、每网一个起点；全部256个受扰条件保留。这里只测固定输入读出，不测闭环损伤。", height=1200)
    ET.SubElement(fig.root, "title").text = "八方向四幅度校准的完整响应网格"
    ET.SubElement(fig.root, "desc").text = "左为第3内部步，右为第15内部步，各128条件。首窗口动作改变分别38和8条件。网格按四个网络及八方向排列，每格显示响应类别和计数差的变化。全部256条件中150无发放变化、60计数改变但动作不变、46动作改变。"
    palette = {"0": "#EEF1F3", "C": "#007D78", "A": "#B33F29", "S": "#4266A8"}
    for x, phase in ((300, 3), (1040, 15)):
        count = int(table[table.phase == phase].action_changed.sum())
        fig.text(x + 240, 145, f"第{phase}内部步 · 动作改变 {count}/128", 23, anchor="middle", weight="bold")
        for j, r in enumerate(MAGNITUDES):
            fig.text(x + j * 120 + 60, 192, f"r={r:g}", 19, anchor="middle")
    lookup = {(int(row.network_seed), int(row.phase), row.ray, float(row.magnitude)): row
              for row in table.itertuples(index=False)}
    for ni, network in enumerate(sorted(table.network_seed.unique())):
        group_y = 225 + ni * 190
        base = table[table.network_seed == network].iloc[0]
        fig.text(65, group_y + 21, f"网络{int(network) % 1000}", 18, weight="bold")
        fig.text(65, group_y + 51, f"原计数", 15)
        fig.text(65, group_y + 75, f"{int(base.baseline_count0)}:{int(base.baseline_count1)}", 17)
        for ri, (ray, label) in enumerate(zip(RAYS, LABELS)):
            y = group_y + ri * 22
            fig.text(180, y + 16, label, 16)
            fig.text(920, y + 16, label, 16)
            for x, phase in ((300, 3), (1040, 15)):
                for ai, r in enumerate(MAGNITUDES):
                    row = lookup[(int(network), phase, ray, r)]
                    xx = x + ai * 120
                    fig.element("rect", x=xx, y=y, width=118, height=21, fill=palette[row.state])
                    label = "0" if row.state == "0" else f"{row.state} {int(row.delta_margin):+d}"
                    fig.text(xx + 59, y + 16, label, 15, anchor="middle",
                             style="fill:white" if row.state != "0" else "fill:#26333D")
        fig.element("line", x1=60, x2=1520, y1=group_y + 181, y2=group_y + 181, stroke="#A5B0B6")
    for x, state, text in ((70, "0", "0：发放与计数均不变（150）"),
                           (580, "C", "C：计数变，动作不变（60）"),
                           (1080, "A", "A：动作改变（46）")):
        fig.element("rect", x=x, y=1020, width=22, height=22, fill=palette[state])
        fig.text(x + 33, 1039, text, 18)
    fig.text(70, 1090, "单元格数字为 Δm；m=n0−n1。C +0 表示两个计数改变，但计数差未变。并列仍选择动作0。", 18)
    fig.text(70, 1130, "r为两输出电位增量的总长度；同档八方向等长。四档均为实际测试点，不插值动作边界。", 18)
    fig.text(70, 1170, "64条四点曲线全部保留；其中1条动作响应非单调。四母网络是开发样本，没有误差条或确认性检验。", 17)
    fig.save(folder / "calibration_response_grid_zh.svg")
    save_json(folder / "figure_provenance.json", {"audience": "internal Chinese calibration report", "source": "independent_conditions.csv",
              "grid_cells": 256, "imputation": 0, "interpolation": "none", "binning": "none", "uncertainty": "none",
              "skill_citation": "Kassis et al. (2026). https://doi.org/10.48550/arXiv.2609.00065"})


def analyze():
    recorded = {}
    state, plan, manifest = [read_json(SOURCE / name) for name in ("progress.json", "plan.json", "manifest.json")]
    assert state["status"] == "calibration_completed" and state["completed_branches"] == 264
    assert plan["closed_loop_branches"] == 0 and sha(SOURCE / "plan.json") == manifest["plan_sha256"]
    assert len(state["sessions"]) == 2 and state["sessions"][1]["reused_complete_branches"] == 8
    assert all(s["resumed_units_unchanged"] for s in state["sessions"])
    for relative, expected in manifest["source_sha256"].items():
        assert sha(PROJECT / relative) == expected
        assert sha(SOURCE / "execution_sources" / relative) == expected
        recorded[relative] = expected
    for relative, expected in manifest["source_input_sha256"].items():
        assert sha(PROJECT / relative) == expected and sha(SOURCE / "execution_inputs" / relative) == expected
        recorded[relative] = expected
        recorded[(SOURCE / "execution_inputs" / relative).relative_to(PROJECT).as_posix()] = expected
    for name in ("manifest.json", "plan.json", "progress.json"):
        recorded[(SOURCE / name).relative_to(PROJECT).as_posix()] = sha(SOURCE / name)
    audit_unit, summary_unit = SOURCE / state["audit"], SOURCE / state["analysis"]
    checked_unit(audit_unit, recorded)
    checked_unit(summary_unit, recorded)
    audit, summary = read_json(audit_unit / "audit.json"), read_json(summary_unit / "summary.json")
    assert audit["passed"] and sha(audit_unit / "completion.json") == summary["audit_completion_sha256"]
    actual, cache = [], {}
    for case in plan["cases"]:
        entry = audit["branches"][case["id"]]
        unit = SOURCE / entry["unit"]
        checked_unit(unit, recorded)
        assert sha(unit / "completion.json") == entry["completion_sha256"]
        assert read_json(unit / "case.json") == case
        op = next(o for o in plan["operations"] if o["id"] == case["operation_id"])
        if case["anchor_id"] not in cache:
            link = plan["input_links"][case["anchor_id"]]
            with np.load(SOURCE / "execution_inputs" / link["baseline"] / "trajectory.npz", allow_pickle=False) as saved:
                cache[case["anchor_id"]] = {k: saved[k].copy() for k in CORE}
        baseline = cache[case["anchor_id"]]
        with np.load(unit / "trajectory.npz", allow_pickle=False) as saved:
            data = {k: saved[k] for k in saved.files}
        np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
        np.testing.assert_array_equal(data["actions"], np.where(data["counts"][:, -2] >= data["counts"][:, -1], 0, 1))
        np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(data["dense_spikes"], axis=1))
        assert len(data["observations"]) == 6 and len(data["injection_tick"]) == 1
        np.testing.assert_array_equal(data["observations"], baseline["observations"])
        np.testing.assert_array_equal(data["start_v"][0], baseline["start_v"][0])
        for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "dense_counts_after"):
            np.testing.assert_array_equal(data[key][..., :-2], baseline[key][..., :-2])
            np.testing.assert_array_equal(data[key][0, :op["phase"] - 1], baseline[key][0, :op["phase"] - 1])
            np.testing.assert_array_equal(data[key][1:], baseline[key][1:])
        np.testing.assert_array_equal(data["actions"][1:], baseline["actions"][1:])
        if case["is_sham"]:
            for key in CORE:
                np.testing.assert_array_equal(data[key], baseline[key])
        delta = data["injection_actual_delta"][0]
        np.testing.assert_allclose(delta[-2:], op["delta_output"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(delta[:-2], 0)
        np.testing.assert_allclose(np.linalg.norm(delta), op["magnitude"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(data["injection_after_leak"], data["injection_after"] * 0.8)
        diff_spike = np.any(data["dense_spikes"][..., -2:] != baseline["dense_spikes"][..., -2:])
        diff_count = np.any(data["counts"][:, -2:] != baseline["counts"][:, -2:])
        diff_action = np.any(data["actions"] != baseline["actions"])
        response = "A" if diff_action else "C" if diff_count else "S" if diff_spike else "0"
        promoted = int((data["dense_spikes"][..., -2:] & ~baseline["dense_spikes"][..., -2:]).sum())
        suppressed = int((~data["dense_spikes"][..., -2:] & baseline["dense_spikes"][..., -2:]).sum())
        post_gap = np.max(np.abs(data["dense_v_post"][..., -2:] - baseline["dense_v_post"][..., -2:]), axis=2).reshape(-1)
        recovery = next((i + 1 - op["phase"] for i in range(op["phase"] - 1, 120) if np.all(post_gap[i:] == 0)), None)
        row = {**case, "phase": op["phase"], "ray": op["ray"], "magnitude": op["magnitude"], "state": response,
               "spike_changed": bool(diff_spike), "count_changed": bool(diff_count), "action_changed": bool(diff_action),
               "count0": int(data["counts"][0, -2]), "count1": int(data["counts"][0, -1]),
               "baseline_count0": int(baseline["counts"][0, -2]), "baseline_count1": int(baseline["counts"][0, -1]),
               "action": int(data["actions"][0]), "baseline_action": int(baseline["actions"][0]),
               "promoted_spikes": promoted, "suppressed_spikes": suppressed,
               "post_voltage_recovery_elapsed": recovery,
               "later_windows_exact_core_equal": True}
        row["delta_margin"] = row["count0"] - row["count1"] - row["baseline_count0"] + row["baseline_count1"]
        metrics = read_json(unit / "metrics.json")
        for key in ("state", "spike_changed", "count_changed", "action_changed", "count0", "count1", "action", "delta_margin", "promoted_spikes", "suppressed_spikes"):
            assert row[key] == metrics[key], (case["id"], key)
        actual.append(row)
    table = pd.DataFrame(actual)
    treated = table[~table.is_sham].copy()
    assert len(actual) == 264 and len(treated) == 256
    assert treated.state.value_counts().to_dict() == summary["states"]
    nonmonotonic = []
    for key, group in treated.groupby(["network_seed", "phase", "ray"]):
        flags = group.sort_values("magnitude").action_changed.to_numpy()
        if np.any(np.diff(flags.astype(int)) < 0):
            nonmonotonic.append({"network_seed": int(key[0]), "phase": int(key[1]), "ray": key[2],
                                 "pattern": "".join("T" if f else "F" for f in flags)})
    root = PROJECT / "snn_mechanism_study/results" / ("E3_A_M1_calibration_analysis_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    table.to_csv(root / "independent_conditions.csv", index=False, encoding="utf-8-sig")
    save_json(root / "checks.json", {"passed": True, "branches_checked": 264, "zero_branches": 8,
              "treated_states": treated.state.value_counts().to_dict(), "later_windows_core_equal": 264,
              "recovery_elapsed_counts": treated.post_voltage_recovery_elapsed.value_counts().sort_index().to_dict(),
              "nonmonotonic_action_curves": nonmonotonic, "source_files_checked": len(recorded),
              "resumed_branches": 8, "resumed_branches_unchanged": True,
              "new_simulations": 0, "source_run": SOURCE.relative_to(PROJECT).as_posix(), "read_source_sha256": recorded})
    save_json(root / "summary.json", summary)
    figure(root, treated)
    archive = root / "analysis_sources"
    archive.mkdir()
    for path in list(Path(__file__).parent.glob("*.*")) + [Path(__file__).parents[1] / "e2_pair_analysis/analyze.py", Path(__file__).parents[1] / "e2_pair_analysis/figures.py"]:
        if path.is_file():
            target = archive / path.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    print(root, flush=True)


def seal(root, verify=False):
    receipt = root / "completion.json"
    checks = read_json(root / "checks.json")
    for relative, expected in checks["read_source_sha256"].items():
        assert sha(PROJECT / relative) == expected, relative
    if verify:
        value = read_json(receipt)
        assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == set(value["files"]) | {"completion.json"}
        for relative, expected in value["files"].items():
            assert sha(root / relative) == expected, relative
    else:
        if receipt.exists():
            raise FileExistsError(receipt)
        assert (root / "interpretation_zh.md").exists() and (root / "figures_v2/calibration_response_grid_zh.png").exists()
        final_sources = root / "analysis_sources_final"
        final_sources.mkdir()
        for source in Path(__file__).parent.glob("*.*"):
            if source.is_file():
                shutil.copy2(source, final_sources / source.name)
        save_json(receipt, {"finished_at_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
                  "files": {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()}})
    print({"passed": True, "verified" if verify else "sealed": True, "receipt_sha256": sha(receipt)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.seal or args.verify:
        seal((args.verify or args.seal).resolve(), verify=args.verify is not None)
    else:
        analyze()
