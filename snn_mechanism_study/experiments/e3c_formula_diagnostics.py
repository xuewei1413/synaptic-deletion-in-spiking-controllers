"""Descriptive cross-check after the read-only audit, without fitting or simulation."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import (
    STUDY, complete, read, sha, save_unit, verify_analysis, write_json,
)


def analyze(root):
    verify_analysis(root)
    full = complete(root / "full_audit")
    if full is None or not read(full / "summary.json")["passed"]:
        raise AssertionError("Full formula audit has not passed")
    plan = read(root / "plan.json")
    old_root = STUDY / "results/E2_M1_pair_analysis_20261023T055609_207911"
    old_path = old_root / "paired_analysis_rows.csv"
    old_expected = read(old_root / "analysis_completion.json")["files_sha256"][old_path.name]
    if sha(old_path) != old_expected:
        raise AssertionError("Earlier paired analysis changed")
    with old_path.open(encoding="utf-8-sig") as f:
        old = {r["anchor_id_fixed"] + "_" + r["variant_id"]: r for r in csv.DictReader(f)}
    counts, first_direct, chains, term_totals, examples = {}, {}, [], {}, []
    checks = 0
    common_dense = []
    for mode in ("fixed_input", "closed_loop"):
        counts[mode] = Counter()
        first_direct[mode] = Counter()
        term_totals[mode] = np.zeros((3, 5, 5))
    for key in plan["all_pairs"]:
        unit = complete(root / "pairs" / key)
        audits, identity = read(unit / "audit.json"), read(unit / "identity.json")
        previous = old[key]
        fixed, closed = audits["fixed_input"], audits["closed_loop"]
        expected = {
            "fixed_counts": previous["output_counts_changed_fixed"] == "True",
            "fixed_actions": previous["fixed_action_changed"] == "True",
            "closed_first_action": None if not previous["closed_first_action"] else int(float(previous["closed_first_action"])),
            "loss": -int(float(previous["survival_steps_difference_closed"])),
            "D100_loss": int(float(previous["reward_shortfall_first100_closed"])),
            "original_windows": int(float(previous["baseline_remaining_reward_closed"])),
            "deleted_windows": int(float(previous["remaining_reward_closed"])),
        }
        actual = {"fixed_counts": fixed["output_count_changed"], "fixed_actions": fixed["action_changed"],
            "closed_first_action": None if closed["events"]["action"] is None else closed["events"]["action"]["window"],
            "loss": closed["remaining_step_loss"], "D100_loss": closed["D100_step_loss"],
            "original_windows": closed["original_windows"], "deleted_windows": closed["deleted_windows"]}
        if actual != expected:
            raise AssertionError("Independent earlier-summary mismatch: " + key + str((expected, actual)))
        checks += len(actual)
        common_dense.append(closed["common_dense_windows"])
        with np.load(unit / "curves.npz", allow_pickle=False) as z:
            for mode, a in audits.items():
                c, events = counts[mode], a["events"]
                for event, value in events.items():
                    c[event] += value is not None
                c["net_input_changed_no_output_spike"] += events["output_net_input"] is not None and events["output_spike"] is None
                c["spike_changed_no_output_count_in_common_record"] += events["output_spike"] is not None and not a["output_count_changed"]
                c["count_changed_no_action"] += a["output_count_changed"] and not a["action_changed"]
                c["action_changed_no_survival_loss"] += a["action_changed"] and a["remaining_step_loss"] == 0
                c["action_changed_with_survival_loss"] += a["action_changed"] and (a["remaining_step_loss"] or 0) > 0
                c["action_changed_with_improvement"] += a["action_changed"] and (a["remaining_step_loss"] or 0) < 0
                c["loss_but_D100_zero"] += (a["remaining_step_loss"] or 0) > 0 and a["D100_step_loss"] == 0
                c["loss_but_no_first6_action"] += (a["remaining_step_loss"] or 0) > 0 and not a["action_changed_first6"]
                c["first6_counts_unchanged_but_later_loss"] += (a["remaining_step_loss"] or 0) > 0 and not a["output_count_changed_first6"]
                c["cancellation_present"] += a["cancellation_absolute_mass"] > 1e-12
                first = a["first_hidden_spike_detail"]
                if first:
                    post0 = 0. if first["original_spike"] else first["original_u"]
                    postd = 0. if first["deleted_spike"] else first["deleted_u"]
                    c["first_hidden_spike_changed_with_equal_post_voltage"] += post0 == postd
                    c["first_hidden_spike_added"] += first["deleted_spike"]
                    c["first_hidden_spike_removed"] += first["original_spike"]
                direct = events["direct_input"]
                first_direct[mode]["none" if direct is None else str((direct["window"], direct["tick"]))] += 1
                ts = z[mode + "__term_statistics"]
                term_totals[mode] += ts.sum(axis=0)
                for it, label in enumerate(("history", "direct", "redistributed", "feedback", "reset")):
                    c[label + "_term_present"] += bool(np.max(ts[:, :, it, 4]) > 1e-12)
                count0 = z[mode + "__output_count_original"]
                countd = z[mode + "__output_count_deleted"]
                changed = np.any(count0 != countd, axis=1)
                c["changed_count_windows"] += int(changed.sum())
                same_m = count0[:, 1] - count0[:, 0] == countd[:, 1] - countd[:, 0]
                c["changed_count_same_margin_windows"] += int((changed & same_m).sum())
                action0, actiond = z[mode + "__action_original"], z[mode + "__action_deleted"]
                c["changed_count_same_action_windows"] += int((changed & (action0 == actiond)).sum())
                action_event = events["action"]
                timing = "none" if action_event is None else ("1_to_6" if action_event["window"] <= 6 else
                    "7_to_100" if action_event["window"] <= 100 else "after_100")
                c["action_timing_" + timing] += 1
                chains.append({"pair_id": key, "mode": mode, "network_seed": identity["network_seed"],
                    "events": events, "first_hidden_spike_detail": a["first_hidden_spike_detail"]})
                if key in plan["small_pairs"]:
                    examples.append(chains[-1])
    if len(old) != len(plan["all_pairs"]) or sha(old_path) != old_expected:
        raise AssertionError("Earlier comparison table changed or has wrong coverage")
    summary = {"passed": True, "description": "Post-audit descriptive analysis of already-seen development records",
        "pairs": len(plan["all_pairs"]), "earlier_table_checks": checks,
        "earlier_table": str(old_path), "earlier_table_sha256": old_expected,
        "counts": counts, "first_direct_window_tick": first_direct,
        "closed_common_dense_windows_min_max": [min(common_dense), max(common_dense)],
        "closed_prefix_shorter_than100_conditions": sum(n < 100 for n in common_dense),
        "term_totals": {k: v.tolist() for k, v in term_totals.items()},
        "term_totals_axes": ["group:input,hidden,output", "H,J,P,B,reset_difference", "positive,negative,L1,RMS,max"],
        "term_totals_note": "Sums of recorded per-window summaries, not causal percentages or normalized cross-mode comparisons",
        "new_simulations": 0, "prediction_fitting": False}
    folder = save_unit(root / "descriptive_checks", {"summary.json": summary, "small_gate_examples.json": examples,
        "event_chains.json": chains})
    target = root / "interpretation_sources" / Path(__file__).name
    target.parent.mkdir(exist_ok=True)
    if target.exists() and sha(target) != sha(__file__):
        raise AssertionError("Refusing to overwrite diagnostic source")
    shutil.copy2(__file__, target)
    print(folder, flush=True)
    print({"earlier_table_checks": checks, "counts": counts,
        "closed_common_dense_windows_min_max": summary["closed_common_dense_windows_min_max"]}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    analyze(p.parse_args().root)
