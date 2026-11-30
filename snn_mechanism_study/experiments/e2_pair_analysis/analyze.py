"""Describe activity/readout/damage links without modifying frozen E2 outputs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
STUDY = PROJECT / "snn_mechanism_study"
DEFAULT_RUN = STUDY / "results/E2_M1_lesion_pilot_prepared_20261023T015614_f020ad"
PROTOCOL = STUDY / "protocols/E2_M1_paired_analysis_v1_20261023.md"
KEY = ["network_seed", "episode_seed", "anchor", "variant_id"]
STRATUM = ["network_seed", "nominal_fraction", "episode_seed", "anchor"]
METRICS = [
    "hidden_voltage_post_mean", "hidden_voltage_pre_mean", "hidden_spike_disagreement_mean",
    "hidden_filter_tau5_rms_mean", "hidden_filter_tau20_rms_mean",
    "output_voltage_post_mean", "output_voltage_pre_mean", "output_spike_disagreement_mean",
    "output_filter_tau5_rms_mean", "output_filter_tau20_rms_mean",
    "output_count_abs_delta_common_mean", "output_margin_abs_delta_mean",
    "action_disagreement_fraction_common",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path, value):
    Path(path).write_text(json.dumps(json_clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rank_correlation(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[valid], np.asarray(y)[valid]
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def timing_group(first):
    if pd.isna(first):
        return "not_observed_before_endpoint"
    if first <= 6:
        return "windows_1_to_6"
    if first <= 100:
        return "windows_7_to_100"
    return "after_window_100"


def unit_index(run, audit):
    index = {}
    for relative, expected in audit["completed_units_sha256"].items():
        unit = run / relative
        if sha(unit / "completion.json") != expected:
            raise ValueError("Audited unit marker changed: " + relative)
        parts = Path(relative).parts
        if parts[0] == "branches":
            if parts[1] in index:
                raise ValueError("Duplicate saved branch")
            index[parts[1]] = unit
    return index


def curves_for(unit):
    marker = read_json(unit / "completion.json")
    path = unit / "paired_curves.npz"
    if sha(path) != marker["files"][path.name]:
        raise ValueError("Paired curves changed")
    return np.load(path, allow_pickle=False)


def prepare_rows(run, base, units):
    original = pd.read_csv(base / "all_branches.csv", true_values=["True"], false_values=["False"])
    fixed = original[(original["mode"] == "fixed_input") & (original["deletion_count"] > 0)].copy()
    closed = original[(original["mode"] == "closed_loop") & (original["deletion_count"] > 0)].copy()
    if len(original) != 3360 or len(fixed) != 1600 or len(closed) != 1600:
        raise ValueError("Unexpected complete-case inventory")
    if fixed.duplicated(KEY).any() or closed.duplicated(KEY).any():
        raise ValueError("Duplicate paired key")
    readout_rows = []
    for row in fixed.itertuples(index=False):
        with curves_for(units[row.id]) as saved:
            counts = saved["output_counts"].copy()
            baseline = saved["baseline_output_counts"].copy()
            delta = saved["output_count_delta_common"]
            margin_delta = saved["output_margin_delta_common"]
        if counts.shape != (6, 2) or baseline.shape != counts.shape:
            raise ValueError("Wrong fixed-input readout coverage")
        np.testing.assert_array_equal(counts - baseline, delta)
        np.testing.assert_array_equal(counts, np.floor(counts))
        margin, margin0 = counts[:, 0] - counts[:, 1], baseline[:, 0] - baseline[:, 1]
        np.testing.assert_array_equal(margin - margin0, margin_delta)
        actions, actions0 = np.argmax(counts, axis=1), np.argmax(baseline, axis=1)
        np.testing.assert_array_equal(actions, np.where(margin >= 0, 0, 1))
        for j in range(6):
            readout_rows.append({"case_id": row.id, "network_seed": row.network_seed,
                "nominal_fraction": row.nominal_fraction, "window": j + 1,
                "count0": counts[j, 0], "count1": counts[j, 1], "baseline_count0": baseline[j, 0],
                "baseline_count1": baseline[j, 1], "margin": margin[j], "baseline_margin": margin0[j],
                "margin_delta": margin_delta[j], "counts_changed": bool(np.any(delta[j] != 0)),
                "margin_changed": bool(margin_delta[j] != 0), "baseline_tied": bool(margin0[j] == 0),
                "action_changed": bool(actions[j] != actions0[j])})
        fixed.loc[fixed["id"] == row.id, "output_margin_abs_delta_mean"] = float(np.abs(margin_delta).mean())
    readouts = pd.DataFrame(readout_rows)
    rows = fixed.merge(closed, on=KEY, suffixes=("_fixed", "_closed"), validate="one_to_one")
    if not np.array_equal(rows["nominal_fraction_fixed"], rows["nominal_fraction_closed"]):
        raise ValueError("Paired doses differ")
    rows["nominal_fraction"] = rows["nominal_fraction_fixed"]
    rows["d100"] = rows["d100_closed"]
    rows["hidden_change_detected"] = rows["hidden_first_voltage_pre_difference_internal_step_1based_fixed"].notna() | (rows["hidden_spike_disagreement_mean_fixed"] > 0)
    rows["output_counts_changed_fixed"] = rows["output_count_abs_delta_common_mean_fixed"] > 0
    rows["fixed_action_changed"] = rows["first_action_difference_window_1based_fixed"].notna()
    rows["closed_action_timing"] = rows["first_action_difference_window_1based_closed"].map(timing_group)
    rows["damage"] = rows["d100"] > 0
    rows["improvement"] = rows["d100"] < 0
    rows["zero_damage"] = rows["d100"] == 0
    rows["later_survival_loss"] = rows["survival_steps_difference_closed"] < 0
    rows["fixed_first_action"] = rows["first_action_difference_window_1based_fixed"]
    rows["closed_first_action"] = rows["first_action_difference_window_1based_closed"]
    rows["closed_within6"] = rows["closed_first_action"].le(6)
    if not np.array_equal(rows["fixed_action_changed"], rows["closed_within6"]):
        raise AssertionError("First six-window action comparison differs between modes")
    changed = rows["fixed_action_changed"]
    np.testing.assert_array_equal(rows.loc[changed, "fixed_first_action"], rows.loc[changed, "closed_first_action"])
    if not rows.loc[rows["damage"] | rows["improvement"], "closed_first_action"].le(100).all():
        raise AssertionError("Reward difference without an earlier action difference")
    original_pairs = pd.read_csv(base / "all_paired_conditions.csv")
    joined = rows.merge(original_pairs[KEY + ["d100"]], on=KEY, suffixes=("", "_original"), validate="one_to_one")
    np.testing.assert_array_equal(joined["d100"], joined["d100_original"])
    for metric in METRICS:
        if metric + "_fixed" in rows:
            rows[metric] = rows[metric + "_fixed"]
    return original, rows.sort_values(KEY), readouts


def group_summary(rows, columns):
    result = []
    for key, group in rows.groupby(columns, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        result.append({**dict(zip(columns, key)), "conditions": len(group),
            "mean_d100": group["d100"].mean(), "damage_conditions": int(group["damage"].sum()),
            "zero_damage_conditions": int(group["zero_damage"].sum()), "improvement_conditions": int(group["improvement"].sum()),
            "fixed_counts_changed": int(group["output_counts_changed_fixed"].sum()),
            "fixed_actions_changed": int(group["fixed_action_changed"].sum()),
            "closed_actions_observed": int(group["closed_first_action"].notna().sum()),
            "later_survival_loss": int(group["later_survival_loss"].sum()),
            "hidden_voltage_post_mean": group["hidden_voltage_post_mean"].mean(),
            "output_count_abs_delta_mean": group["output_count_abs_delta_common_mean"].mean()})
    return pd.DataFrame(result)


def correlations(rows):
    results = []
    groupings = [("pooled_descriptive_only", (), rows)]
    groupings += [("network", (network,), g) for network, g in rows.groupby("network_seed")]
    groupings += [("network_dose", key, g) for key, g in rows.groupby(["network_seed", "nominal_fraction"])]
    for scope, key, group in groupings:
        for metric in METRICS:
            value = rank_correlation(group[metric].to_numpy(), group["d100"].to_numpy())
            results.append({"scope": scope, "network_seed": key[0] if key else None,
                "nominal_fraction": key[1] if len(key) > 1 else None, "metric": metric,
                "conditions_not_independent_networks": len(group), "spearman_rho": value,
                "reason_if_unavailable": "constant activity or D100 / insufficient observations" if value is None else ""})
    return pd.DataFrame(results)


def matched_comparisons(rows):
    results, comparable = [], []
    for key, group in rows.groupby(STRATUM):
        if len(group) != 5:
            raise ValueError("A stratum must contain all five registered edge sets")
        records = group.sort_values("variant_id").to_dict("records")
        for left, right in combinations(records, 2):
            delta_d = right["d100"] - left["d100"]
            for metric in METRICS:
                delta_x = right[metric] - left[metric]
                status = "damage_tied" if delta_d == 0 else "activity_tied" if delta_x == 0 else "concordant" if delta_d * delta_x > 0 else "discordant"
                results.append({**dict(zip(STRATUM, key)), "variant_a": left["variant_id"],
                    "variant_b": right["variant_id"], "metric": metric,
                    "activity_a": left[metric], "activity_b": right[metric],
                    "d100_a": left["d100"], "d100_b": right["d100"], "ordering": status})
                if metric == "hidden_voltage_post_mean" and status == "discordant":
                    comparable.append((abs(delta_d), left, right))
    table = pd.DataFrame(results)
    summaries = []
    for key, group in table.groupby(["network_seed", "metric"]):
        counts = Counter(group["ordering"])
        informative = counts["concordant"] + counts["discordant"]
        summaries.append({"network_seed": key[0], "metric": key[1], "all_pairs": len(group),
            **{k: counts[k] for k in ("damage_tied", "activity_tied", "concordant", "discordant")},
            "discordant_fraction_among_pairs_with_both_untied": counts["discordant"] / informative if informative else None})
    selected = None
    if comparable:
        comparable.sort(key=lambda item: (-item[0], tuple(str(item[1][k]) for k in KEY), tuple(str(item[2][k]) for k in KEY)))
        gap, left, right = comparable[0]
        selected = {"rule": "maximum D100 gap among same-condition hidden-voltage discordant pairs; lexical tie break",
                    "d100_gap": gap, "left": left, "right": right}
    return table, pd.DataFrame(summaries), selected


def logical_counts(rows, readouts):
    timing = group_summary(rows, ["closed_action_timing"])
    count_changed = rows["output_counts_changed_fixed"]
    action_changed = rows["fixed_action_changed"]
    no_early_action = rows["closed_first_action"].isna() | (rows["closed_first_action"] > 100)
    late = rows[rows["damage"] & ~rows["fixed_action_changed"]].sort_values(["closed_first_action"] + KEY)
    return {
        "conditions": len(rows), "mother_networks": rows["network_seed"].nunique(),
        "damage": int(rows["damage"].sum()), "zero_damage": int(rows["zero_damage"].sum()), "improvement": int(rows["improvement"].sum()),
        "hidden_change_detected": int(rows["hidden_change_detected"].sum()),
        "hidden_change_but_counts_unchanged_fixed": int((rows["hidden_change_detected"] & ~count_changed).sum()),
        "counts_changed_fixed": int(count_changed.sum()),
        "counts_changed_but_action_unchanged_fixed": int((count_changed & ~action_changed).sum()),
        "actions_changed_fixed": int(action_changed.sum()),
        "fixed_action_changed_and_damage": int((action_changed & rows["damage"]).sum()),
        "fixed_action_changed_without_damage": int((action_changed & ~rows["damage"]).sum()),
        "damage_but_no_fixed_action_change": len(late),
        "damage_with_no_early_closed_action_change": int((rows["damage"] & no_early_action).sum()),
        "zero_d100_but_remaining_survival_loss": int((rows["zero_damage"] & rows["later_survival_loss"]).sum()),
        "fixed_window_observations": len(readouts),
        "fixed_windows_counts_changed": int(readouts["counts_changed"].sum()),
        "fixed_windows_counts_changed_action_same": int((readouts["counts_changed"] & ~readouts["action_changed"]).sum()),
        "fixed_windows_actions_changed": int(readouts["action_changed"].sum()),
        "fixed_windows_changed_counts_same_margin": int((readouts["counts_changed"] & ~readouts["margin_changed"]).sum()),
        "fixed_windows_baseline_tied": int(readouts["baseline_tied"].sum()),
        "fixed_windows_baseline_tied_actions_changed": int((readouts["baseline_tied"] & readouts["action_changed"]).sum()),
        "timing": timing.to_dict("records"),
        "delayed_damage_example": late.iloc[0].to_dict() if len(late) else None,
    }


def run_analysis(source):
    source = source.resolve()
    state = read_json(source / "progress.json")
    if state["status"] != "pilot_completed":
        raise ValueError("The complete audited pilot is required")
    audited, base = source / state["audit"], source / state["analysis"]
    for folder in (audited, base):
        for name, expected in read_json(folder / "completion.json")["files"].items():
            if sha(folder / name) != expected:
                raise ValueError("Sealed source analysis changed")
    inputs = [source / "plan.json", source / "manifest.json", source / "completion_check.json",
              audited / "completion.json", base / "completion.json", PROTOCOL,
              STUDY / "protocols/E2_M1_pilot_v1_20261023.md",
              STUDY / "protocols/E2_M1_pilot_v1_20261023.json",
              STUDY / "protocols/E2_M1_pilot_v1_20261023.freeze.json"]
    inputs += [base / name for name in ("all_branches.csv", "all_paired_conditions.csv", "within_network_dose.csv")]
    before = {path.relative_to(PROJECT).as_posix(): sha(path) for path in inputs}
    root = STUDY / "results" / ("E2_M1_pair_analysis_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    (root / "execution_sources").mkdir()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        shutil.copy2(path, root / "execution_sources" / path.name)
    shutil.copy2(PROTOCOL, root / "execution_sources" / PROTOCOL.name)
    manifest = {"schema": "E2-paired-descriptive-analysis-v1", "source_run": source.relative_to(PROJECT).as_posix(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "input_sha256": before,
        "code_sha256": {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "simulation_run": False, "new_predictor_fitted": False, "confirmatory_pvalues": False,
        "new_analyses_registered_before_seeing_outcomes": False, "raw_data_modified": False}
    save_json(root / "manifest.json", manifest)
    units = unit_index(source, read_json(audited / "audit.json"))
    original, rows, readouts = prepare_rows(source, base, units)
    corr = correlations(rows)
    pairwise, ordering, example = matched_comparisons(rows)
    summary = logical_counts(rows, readouts)
    summary["matched_inverse_example"] = example
    summary["all_matched_pairs_per_metric"] = len(pairwise) // len(METRICS)
    summary["exact_same_condition_strata"] = rows.groupby(STRATUM).ngroups
    outputs = {"paired_analysis_rows.csv": rows, "fixed_readout_windows.csv": readouts,
        "network_dose_summary.csv": group_summary(rows, ["network_seed", "nominal_fraction"]),
        "network_anchor_summary.csv": group_summary(rows, ["network_seed", "nominal_fraction", "anchor"]),
        "action_timing_summary.csv": group_summary(rows, ["closed_action_timing"]),
        "descriptive_rank_correlations.csv": corr,
        "all_same_condition_orderings.csv": pairwise, "same_condition_ordering_summary.csv": ordering}
    for name, table in outputs.items():
        table.to_csv(root / name, index=False, encoding="utf-8-sig")
    save_json(root / "summary.json", summary)
    if before != {path.relative_to(PROJECT).as_posix(): sha(path) for path in inputs}:
        raise AssertionError("A frozen input changed during analysis")
    save_json(root / "checks.json", {"passed": True, "complete_conditions": len(rows),
        "original_pair_D100_exact": True, "six_window_first_action_mode_agreement_exact": True,
        "all_reward_changes_have_action_difference_by100": True,
        "fixed_readout_formula_exact_all_windows": True, "source_inputs_unchanged": True,
        "audit_marker_links_verified": len(read_json(audited / "audit.json")["completed_units_sha256"])})
    print(json.dumps({"analysis_directory": str(root), "summary": {k: v for k, v in summary.items() if not isinstance(v, (dict, list))}}, ensure_ascii=True, indent=2))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_RUN)
    run_analysis(parser.parse_args().source)
