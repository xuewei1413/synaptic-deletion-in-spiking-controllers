"""Additional exact readout and horizon diagnostics for the completed analysis."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .analyze import PROJECT, KEY, read_json, save_json, sha


def diagnose(root):
    rows = pd.read_csv(root / "paired_analysis_rows.csv")
    readouts = pd.read_csv(root / "fixed_readout_windows.csv")
    ordering = pd.read_csv(root / "same_condition_ordering_summary.csv")
    summary = read_json(root / "summary.json")
    manifest = read_json(root / "manifest.json")
    source = PROJECT / manifest["source_run"]
    plan = read_json(source / "plan.json")
    state = read_json(source / "progress.json")
    audit = read_json(source / state["audit"] / "audit.json")
    variants = []
    for variant in plan["variants"]:
        if not variant["deletion_count"]:
            continue
        relative = next(k for k in audit["completed_units_sha256"] if k.startswith("variants/" + variant["id"] + "/"))
        unit = source / relative
        marker = read_json(unit / "completion.json")
        if sha(unit / "edit.json") != marker["files"]["edit.json"]:
            raise ValueError("Variant metadata changed")
        q = read_json(unit / "edit.json")["quality"]
        group = rows[rows["variant_id"] == variant["id"]]
        variants.append({"network_seed": variant["network_seed"], "variant_id": variant["id"],
            "nominal_fraction": variant["nominal_fraction"], "deletion_count": variant["deletion_count"],
            "hh_denominator": q["hh_denominator"], "actual_fraction": q["actual_fraction"],
            "excitatory_removed": q["excitatory_sources_removed"], "inhibitory_removed": q["inhibitory_sources_removed"],
            "mean_d100_over20anchors": group["d100"].mean(), "damage_conditions": int(group["damage"].sum()),
            "later_survival_loss": int(group["later_survival_loss"].sum())})
    pd.DataFrame(variants).to_csv(root / "variant_composition_and_damage.csv", index=False, encoding="utf-8-sig")
    anchors = rows.pivot(index=["network_seed", "episode_seed", "variant_id", "nominal_fraction"], columns="anchor", values="d100")
    if len(anchors) != 800 or anchors.isna().any().any():
        raise AssertionError("Missing paired anchor")
    anchors = anchors.rename(columns={20: "d100_at20", 200: "d100_at200"}).reset_index()
    anchors["d100_diff_at200_minus20"] = anchors["d100_at200"] - anchors["d100_at20"]
    anchors.to_csv(root / "same_structure_two_anchors.csv", index=False, encoding="utf-8-sig")
    groups = []
    for key, g in readouts.groupby(["network_seed", "baseline_tied"]):
        groups.append({"network_seed": key[0], "baseline_tied": key[1], "fixed_windows": len(g),
            "counts_changed": int(g["counts_changed"].sum()), "action_changed": int(g["action_changed"].sum()),
            "counts_changed_action_same": int((g["counts_changed"] & ~g["action_changed"]).sum())})
    pd.DataFrame(groups).to_csv(root / "readout_tie_groups.csv", index=False, encoding="utf-8-sig")
    # Retain ties explicitly; different metrics have different informative denominators.
    orders = ordering.groupby("metric", as_index=False)[["all_pairs", "damage_tied", "activity_tied", "concordant", "discordant"]].sum()
    orders["informative_pairs"] = orders["concordant"] + orders["discordant"]
    orders["discordant_fraction_when_both_untied"] = orders["discordant"] / orders["informative_pairs"].replace(0, np.nan)
    orders.to_csv(root / "ordering_all_networks_with_ties.csv", index=False, encoding="utf-8-sig")
    htime = rows["hidden_first_voltage_pre_difference_internal_step_1based_fixed"]
    otime = rows["output_first_voltage_pre_difference_internal_step_1based_fixed"]
    stime = rows["output_first_spike_difference_internal_step_1based_fixed"]
    bad_h_o = int(((htime > otime) & otime.notna()).sum())
    bad_o_s = int(((otime > stime) & stime.notna()).sum())
    if bad_h_o or bad_o_s:
        raise AssertionError("Unexpected first-response ordering")
    diagnostics = {
        "conditions": len(rows), "baseline_y100_below1_conditions": int((rows["baseline_y100_closed"] < 1).sum()),
        "d100_zero_but_both_fail_before100": int(((rows["d100"] == 0) & (rows["baseline_y100_closed"] < 1)).sum()),
        "d100_zero_and_both_complete100": int(((rows["d100"] == 0) & (rows["baseline_y100_closed"] == 1)).sum()),
        "six_window_output_spike_changes_without_count_changes": int(((rows["output_spike_disagreement_mean"] > 0) & ~rows["output_counts_changed_fixed"]).sum()),
        "both_hidden_to_output_and_output_to_spike_time_order_violations": bad_h_o + bad_o_s,
        "same_structure_episode_anchor_pairs": len(anchors),
        "same_structure_different_D100_at_two_anchors": int((anchors["d100_diff_at200_minus20"] != 0).sum()),
        "remaining_survival_loss_conditions": int(rows["later_survival_loss"].sum()),
        "improvements": rows.loc[rows["improvement"], KEY + ["d100", "survival_steps_difference_closed"]].to_dict("records"),
        "network_totals": rows.groupby("network_seed").agg(conditions=("d100", "size"), damage=("damage", "sum"),
             zero_damage=("zero_damage", "sum"), improvement=("improvement", "sum"),
             later_survival_loss=("later_survival_loss", "sum"), fixed_actions_changed=("fixed_action_changed", "sum")).reset_index().to_dict("records"),
        "ordering_all_networks": orders.to_dict("records"),
        "new_predictor_fitted": False,
    }
    save_json(root / "diagnostics.json", diagnostics)
    (root / "interpretation_sources").mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), root / "interpretation_sources" / Path(__file__).name)
    save_json(root / "diagnostics_manifest.json", {"at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha(Path(__file__)), "input_sha256": {p.name: sha(p) for p in
             (root / "paired_analysis_rows.csv", root / "fixed_readout_windows.csv", root / "same_condition_ordering_summary.csv")},
        "raw_simulation_modified": False, "postrun_descriptive_diagnostics": True})
    print({k: v for k, v in diagnostics.items() if not isinstance(v, list)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    diagnose(parser.parse_args().directory)
