"""Analyze sealed E3 data without importing a neural or environment simulator."""

import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import platform
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

from snn_mechanism_study.experiments.e2_pair_analysis.analyze import read_json, save_json, sha

PROJECT = Path(__file__).resolve().parents[3]
STUDY = PROJECT / "snn_mechanism_study"
SOURCE = STUDY / "results/E3_A_M1_development_prepared_20261023T065950_59bcad"
PROTOCOL = STUDY / "protocols/E3_A_M1_direction_analysis_v1_20261023.md"
KEY = ["network_seed", "episode_seed", "anchor", "phase", "length", "direction", "sign", "amplitude"]
RAY = KEY[:-1]
AMPLITUDES = [0.1, 0.4, 1.0, 2.0]
FACTORS = {"direction": ("common", "differential"), "sign": (-1, 1), "phase": (5, 15), "length": (1, 5)}


def verified(path, receipt, recorded):
    path = Path(path)
    if path.name not in receipt["files"] or sha(path) != receipt["files"][path.name]:
        raise ValueError("Changed input: " + str(path))
    recorded[path.relative_to(PROJECT).as_posix()] = receipt["files"][path.name]
    return path


def read_npz(unit, name, recorded):
    marker = read_json(unit / "completion.json")
    return np.load(verified(unit / name, marker, recorded), allow_pickle=False)


def first(values):
    indices = np.flatnonzero(values)
    return int(indices[0]) + 1 if len(indices) else None


def classify(row):
    if row["lost100"] > 0:
        return "F"
    if row["lost_remaining"] > 0:
        return "L"
    if row["closed_action_changed"]:
        return "A"
    if row["fixed_count_changed"]:
        return "C"
    return "0"


def ray_summary(group):
    g = group.sort_values("amplitude")
    if list(g.amplitude) != AMPLITUDES:
        raise ValueError("Incomplete or duplicate amplitude grid")
    result = {k: g.iloc[0][k] for k in RAY}
    result.update(n_tested=4, n_fixed_count_changed=int(g.fixed_count_changed.sum()),
                  n_closed_action_changed=int(g.closed_action_changed.sum()),
                  state_pattern="".join(g.state),
                  actual_pre_voltage_peaks=g.fixed_voltage_pre_peak.tolist())
    for label, column in (("complete100", "treated_completed100"), ("relative5", "relative5"),
                          ("remaining", "remaining_not_shortened")):
        mask = g[column].to_numpy(dtype=bool)
        failed = np.flatnonzero(~mask)
        prefix = int(failed[0]) if len(failed) else 4
        result.update({label + "_pattern": "".join("T" if x else "F" for x in mask),
                       label + "_first_tested_failure_a": None if not len(failed) else float(g.amplitude.iloc[failed[0]]),
                       label + "_largest_tested_pass_a": float(g.amplitude[mask].max()) if mask.any() else None,
                       label + "_prefix_pass_points": prefix,
                       label + "_all_tested_pass": bool(mask.all()),
                       label + "_nonmonotonic": bool(len(failed) and mask[failed[0] + 1:].any())})
    return result


def aggregates(rows, group_keys):
    result = []
    for values, g in rows.groupby(group_keys, dropna=False, sort=True):
        if not isinstance(values, tuple):
            values = (values,)
        item = dict(zip(group_keys, values))
        item.update(n=len(g), mother_networks=g.network_seed.nunique(),
                    count_changed=int(g.fixed_count_changed.sum()), spike_changed=int(g.fixed_spike_changed.sum()),
                    action_changed=int(g.closed_action_changed.sum()), damage100=int((g.lost100 > 0).sum()),
                    damage_remaining=int((g.lost_remaining > 0).sum()), improved_remaining=int((g.lost_remaining < 0).sum()),
                    delayed_loss=int(((g.lost100 == 0) & (g.lost_remaining > 0)).sum()),
                    mean_lost100=float(g.lost100.mean()), mean_lost_remaining=float(g.lost_remaining.mean()),
                    min_lost100=float(g.lost100.min()), max_lost100=float(g.lost100.max()),
                    max_lost_remaining=float(g.lost_remaining.max()))
        result.append(item)
    return pd.DataFrame(result)


def paired_factors(rows):
    result = []
    metrics = ["lost100", "lost_remaining", "fixed_count_abs_delta", "fixed_voltage_pre_peak", "fixed_voltage_post_peak"]
    for factor, (left, right) in FACTORS.items():
        keys = [k for k in KEY if k != factor]
        a = rows[rows[factor] == left]
        b = rows[rows[factor] == right]
        joined = a.merge(b, on=keys, suffixes=("_left", "_right"), validate="one_to_one")
        if len(joined) != 512:
            raise ValueError("Missing factor pairs")
        for _, row in joined.iterrows():
            entry = {k: row[k] for k in keys}
            entry.update(factor=factor, left=left, right=right,
                         left_case=row.id_closed_left, right_case=row.id_closed_right)
            for metric in metrics:
                entry[metric + "_left"] = row[metric + "_left"]
                entry[metric + "_right"] = row[metric + "_right"]
                entry[metric + "_right_minus_left"] = row[metric + "_right"] - row[metric + "_left"]
            entry.update(action_left=bool(row.closed_action_changed_left), action_right=bool(row.closed_action_changed_right))
            result.append(entry)
    return pd.DataFrame(result)


def analyze():
    root = STUDY / "results" / ("E3_A_M1_direction_analysis_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    recorded = {}
    state = read_json(SOURCE / "progress.json")
    if state["status"] != "development_completed" or state["completed_branches"] != 2176:
        raise ValueError("Complete E3-A source required")
    audited, base = SOURCE / state["audit"], SOURCE / state["analysis"]
    audit_receipt, analysis_receipt = read_json(audited / "completion.json"), read_json(base / "completion.json")
    audit = read_json(verified(audited / "audit.json", audit_receipt, recorded))
    source_summary = read_json(verified(base / "summary.json", analysis_receipt, recorded))
    if not audit["passed"] or source_summary["audit_completion_sha256"] != sha(audited / "completion.json"):
        raise ValueError("Invalid source audit")
    csv_path = verified(base / "all_branches.csv", analysis_receipt, recorded)
    data = pd.read_csv(csv_path, true_values=["True"], false_values=["False"])
    plan = read_json(SOURCE / "plan.json")
    manifest = read_json(SOURCE / "manifest.json")
    if sha(SOURCE / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Changed source plan")
    anchors = {a["id"]: a for a in plan["anchors"]}
    data["anchor"] = data.anchor_id.map(lambda x: anchors[x]["completed_environment_steps"])
    if len(data) != 2176 or data.id.duplicated().any() or int(data.is_sham.sum()) != 128:
        raise ValueError("Unexpected branch inventory")
    units = {}
    for relative, expected in audit["completed_units_sha256"].items():
        if sha(SOURCE / relative / "completion.json") != expected:
            raise ValueError("Changed audited marker")
        if relative.startswith("branches/"):
            units[Path(relative).parts[1]] = SOURCE / relative
    fixed = data[(data["mode"] == "fixed_input") & ~data.is_sham].copy()
    closed = data[(data["mode"] == "closed_loop") & ~data.is_sham].copy()
    if len(fixed) != 1024 or len(closed) != 1024:
        raise ValueError("Incomplete treatment conditions")
    for table in (fixed, closed):
        if table.duplicated(KEY).any():
            raise ValueError("Duplicate condition key")
    rows = closed.merge(fixed, on=KEY + ["anchor_id", "operation_id", "budget"], suffixes=("_closed", "_fixed"), validate="one_to_one")
    extras, windows = [], []
    for source_row in rows.itertuples(index=False):
        unit = units[source_row.id_fixed]
        with read_npz(unit, "paired_curves.npz", recorded) as saved:
            c, b = saved["output_counts"].copy(), saved["baseline_output_counts"].copy()
            vp = saved["output_voltage_pre_delta_threshold_units"].copy()
            vo = saved["output_voltage_post_delta_threshold_units"].copy()
        with read_npz(unit, "trajectory.npz", recorded) as saved:
            spike = saved["dense_spikes"][..., -2:].copy()
            injection_before = saved["injection_before"][:, -2:].copy()
            injection_after = saved["injection_after"][:, -2:].copy()
        refs = read_json(verified(unit / "references.json", read_json(unit / "completion.json"), recorded))
        baseline_unit = SOURCE / refs["baseline"]["unit"]
        with read_npz(baseline_unit, "trajectory.npz", recorded) as saved:
            baseline_spike = saved["dense_spikes"][..., -2:].copy()
        metrics = read_json(verified(unit / "metrics.json", read_json(unit / "completion.json"), recorded))
        if c.shape != (6, 2) or b.shape != c.shape or spike.shape != (6, 20, 2):
            raise ValueError("Bad fixed-input dimensions")
        np.testing.assert_array_equal(c, spike.sum(axis=1))
        np.testing.assert_array_equal(b, baseline_spike.sum(axis=1))
        np.testing.assert_array_equal(c, np.floor(c))
        np.testing.assert_array_equal(b, np.floor(b))
        margin, base_margin = c[:, 0] - c[:, 1], b[:, 0] - b[:, 1]
        act, base_act = np.argmax(c, axis=1), np.argmax(b, axis=1)
        np.testing.assert_array_equal(act, np.where(margin >= 0, 0, 1))
        change = bool(np.any(c != b))
        spike_change = bool(np.any(spike != baseline_spike))
        fixed_first = first(act != base_act)
        closed_first = source_row.first_action_difference_window_1based_closed
        expected_first = None if pd.isna(closed_first) or closed_first > 6 else int(closed_first)
        if fixed_first != expected_first:
            raise ValueError("Fixed/closed action prefix differs")
        recovery = metrics["output_recovery"]
        extras.append({"id_fixed": source_row.id_fixed, "fixed_count_changed": change,
                       "fixed_spike_changed": spike_change, "spike_only": spike_change and not change,
                       "fixed_action_changed": bool(np.any(act != base_act)), "fixed_first_action": fixed_first,
                       "fixed_count_abs_delta": float(np.abs(c - b).mean()),
                       "first_window_delta_count0": float(c[0, 0] - b[0, 0]),
                       "first_window_delta_count1": float(c[0, 1] - b[0, 1]),
                       "first_window_margin0": float(base_margin[0]), "first_window_margin": float(margin[0]),
                       "fixed_voltage_pre_peak": float(np.sqrt(np.mean(vp**2, axis=1)).max()),
                       "fixed_voltage_post_peak": float(np.sqrt(np.mean(vo**2, axis=1)).max()),
                       "injection_before_mean0": float(injection_before[:, 0].mean()),
                       "injection_before_mean1": float(injection_before[:, 1].mean()),
                       "recovery_first_tick": recovery["first_tick_1based"],
                       "recovery_elapsed_ticks": recovery["ticks_since_last_injection"],
                       "recovery_censored": recovery["right_censored"], "recovery_reseparated": recovery["later_separated"]})
        for w in range(6):
            windows.append({**{k: getattr(source_row, k) for k in KEY}, "window": w + 1,
                            "count0": c[w, 0], "count1": c[w, 1], "baseline_count0": b[w, 0], "baseline_count1": b[w, 1],
                            "margin": margin[w], "baseline_margin": base_margin[w], "action": act[w], "baseline_action": base_act[w],
                            "count_changed": bool(np.any(c[w] != b[w])), "spike_changed": bool(np.any(spike[w] != baseline_spike[w])),
                            "action_changed": bool(act[w] != base_act[w])})
    rows = rows.merge(pd.DataFrame(extras), on="id_fixed", validate="one_to_one")
    rows["lost100"] = rows.reward_shortfall_first100_closed
    rows["lost_remaining"] = -rows.survival_steps_difference_closed
    np.testing.assert_allclose(rows.lost100, 100 * rows.d100_closed, rtol=0, atol=1e-12)
    rows["closed_action_changed"] = rows.first_action_difference_window_1based_closed.notna()
    rows["treated_completed100"] = rows.treated_completed100_closed.astype(bool)
    rows["relative5"] = rows.lost100 <= 5
    rows["remaining_not_shortened"] = rows.lost_remaining <= 0
    rows["state"] = rows.apply(classify, axis=1)
    rays = pd.DataFrame([ray_summary(g) for _, g in rows.groupby(RAY, sort=True)])
    if len(rays) != 256:
        raise ValueError("Wrong ray inventory")
    pairs = paired_factors(rows)
    pair_summary = []
    for (factor, network), group in pairs.groupby(["factor", "network_seed"], sort=True):
        item = {"factor": factor, "network_seed": network, "n_pairs": len(group)}
        for metric in ("lost100", "lost_remaining", "fixed_count_abs_delta"):
            delta = group[metric + "_right_minus_left"]
            item.update({metric + "_mean_delta": float(delta.mean()), metric + "_right_worse": int((delta > 0).sum()),
                         metric + "_right_better": int((delta < 0).sum()), metric + "_tied": int((delta == 0).sum())})
        pair_summary.append(item)
    outputs = {"all_conditions": rows, "fixed_readout_windows": pd.DataFrame(windows), "tolerance_rays": rays,
               "factor_pairs": pairs, "factor_pair_summary": pd.DataFrame(pair_summary),
               "by_network": aggregates(rows, ["network_seed"]),
               "by_ray": aggregates(rows, ["direction", "sign"]),
               "by_phase_duration": aggregates(rows, ["phase", "length"]),
               "condition_grid": aggregates(rows, ["phase", "length", "direction", "sign", "amplitude"]),
               "by_network_factor_grid": aggregates(rows, ["network_seed", "phase", "length", "direction", "sign", "amplitude"])}
    for name, table in outputs.items():
        table.to_csv(root / (name + ".csv"), index=False, encoding="utf-8-sig")
    selected = pairs[pairs.factor == "phase"].copy()
    selected["abs_remaining_gap"] = selected.lost_remaining_right_minus_left.abs()
    selected = selected.sort_values(["abs_remaining_gap", "network_seed", "episode_seed", "anchor", "direction", "sign", "amplitude", "length"],
                                   ascending=[False, True, True, True, True, True, True, True])
    example = selected.iloc[0].to_dict()
    save_json(root / "selected_example.json", example)
    summary = {"conditions": len(rows), "mother_networks": 4, "anchors": 16,
               "fixed_count_changed": int(rows.fixed_count_changed.sum()), "fixed_spike_changed": int(rows.fixed_spike_changed.sum()),
               "spike_only": int(rows.spike_only.sum()), "fixed_action_changed": int(rows.fixed_action_changed.sum()),
               "closed_action_changed": int(rows.closed_action_changed.sum()), "states": rows.state.value_counts().to_dict(),
               "damage100": int((rows.lost100 > 0).sum()), "damage_remaining": int((rows.lost_remaining > 0).sum()),
               "delayed_remaining_loss": int(((rows.lost100 == 0) & (rows.lost_remaining > 0)).sum()),
               "baseline_y100_values": sorted(rows.baseline_y100_closed.unique().tolist()),
               "baseline_remaining_reward_values": sorted(rows.baseline_remaining_reward_closed.unique().tolist()),
               "recovery_censored": int(rows.recovery_censored.sum()), "recovery_reseparated": int(rows.recovery_reseparated.fillna(False).sum()),
               "recovery_elapsed_min": float(rows.recovery_elapsed_ticks.min()), "recovery_elapsed_median": float(rows.recovery_elapsed_ticks.median()),
               "recovery_elapsed_max": float(rows.recovery_elapsed_ticks.max()),
               "rays": {criterion: {"all_tested_pass": int(rays[criterion + "_all_tested_pass"].sum()),
                                      "nonmonotonic": int(rays[criterion + "_nonmonotonic"].sum()),
                                      "first_tested_failure_counts": rays[criterion + "_first_tested_failure_a"].value_counts().sort_index().to_dict()}
                        for criterion in ("complete100", "relative5", "remaining")}}
    save_json(root / "summary.json", summary)
    sources = root / "analysis_sources"
    sources.mkdir()
    for file in Path(__file__).parent.glob("*.py"):
        shutil.copy2(file, sources / file.name)
    shutil.copy2(PROTOCOL, sources / PROTOCOL.name)
    save_json(root / "provenance.json", {"source_run": SOURCE.relative_to(PROJECT).as_posix(),
              "manifest_sha256": sha(SOURCE / "manifest.json"), "audit_completion_sha256": sha(audited / "completion.json"),
              "analysis_completion_sha256": sha(base / "completion.json"), "read_source_sha256": recorded,
              "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
              "source_units": {key: unit.relative_to(SOURCE).as_posix() for key, unit in units.items()},
              "new_simulations": 0, "confirmatory_tests": 0, "predictors_fitted": 0})
    print(str(root), flush=True)
    return root


if __name__ == "__main__":
    analyze()
