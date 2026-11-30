"""Read-only synthesis of audited records; no simulator or model imports."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
RESULT = STUDY / "results/M1_stability_tolerance_recovery_synthesis_20261111_v1"
CROSS = "E3C_M1_structure_output_cross_20261029T011659_e892fd/measurement/analysis/attempt_dfe92ad14cb94ee1aca76ca2245ae404"
FINE = "E3D_M1_fine_output_20261029T063448_f5c2ab/boundary_audit/attempt_ec1ce80c446049c9987ff97803c1d9ed"
ROOTS = {
    "e2": "M1_robustness_mechanism_synthesis_20261106_v1",
    "boundary": "E3_A_M1_boundary_analysis_20261026T060928_b1a00d",
    "state": "M1_structure_state_cross_20261106_v1",
    "layer": "M1_layer_rule_holdout_20261108_v1",
    "distribution": "M1_shared_mechanism_cross_20261109_v1",
    "final": "M1_final_mechanism_new_parents_20261110_v1",
}
FILES = {
    **{k + "_summary": "snn_mechanism_study/results/" + v + "/summary.json" for k, v in ROOTS.items()},
    "e2_rows": "snn_mechanism_study/results/" + ROOTS["e2"] + "/rows.json",
    "boundary_derived": "snn_mechanism_study/results/" + ROOTS["boundary"] + "/derived.json",
    **{k: "snn_mechanism_study/results/" + CROSS + "/" + f for k, f in {
        "cross_rows": "rows.json", "cross_groups": "matched_groups.json",
        "cross_shifts": "structure_shifts.json", "cross_summary": "summary.json"}.items()},
    **{k: "snn_mechanism_study/results/" + FINE + "/" + f for k, f in {
        "fine_brackets": "brackets.json", "fine_contrasts": "structure_contrasts.json",
        "fine_summary": "summary.json"}.items()},
    "recovery_definition": "snn_mechanism_study/experiments/e3_boundary_analysis/run.py",
    "formula": "snn_mechanism_study/whitepaper/prediction_formula_supplement_v2_zh.md",
    "inventory": "snn_mechanism_study/whitepaper/experiment_inventory_and_hypotheses_zh.md",
    "metrics": "snn_mechanism_study/protocols/M1_shared_mechanism_metrics_v1_20261109.md",
    "e0_report": "snn_mechanism_study/results/E0_M1_full_20261022_025252_bbacdf/progress_zh.md",
    "e1_report": "snn_mechanism_study/results/E1_state_metrics_full_20261023T003404_088821/interpretation_zh.md",
    "e4_report": "snn_mechanism_study/results/E4_M1_pathway_20261030T003932_84a6cb/interpretation_zh.md",
    "old_paper": "submission_algorithms_20261015/01_manuscript/manuscript.tex",
    "handover": "snn_mechanism_study/docs/handover/2026-11-09_stage_handover_zh.md",
    "final_report": "snn_mechanism_study/results/M1_final_mechanism_new_parents_20261110_v1/COMPLETION_ZH.md",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    pins, data = {}, {}
    for key, relative in FILES.items():
        path = PROJECT / relative
        pins[key] = {"path": relative, "sha256": digest(path), "bytes": path.stat().st_size}
        if path.suffix == ".json":
            data[key] = json.loads(path.read_text(encoding="utf-8-sig"))
    return pins, data


def check_sources(pins):
    for item in pins.values():
        if digest(PROJECT / item["path"]) != item["sha256"]:
            raise ValueError("Source changed: " + item["path"])


def outcome(row):
    if row["original_failed"]:
        return "background_failure"
    return "new_failure" if row["deleted_failed"] else "held"


def e2_analysis(rows):
    stages = defaultdict(Counter)
    mothers = defaultdict(Counter)
    joint = Counter()
    for row in rows:
        label = outcome(row)
        stages[row["fixed_stage"]][label] += 1
        mothers[str(row["network_seed"])][label] += 1
        joint[(label, bool(row["closed_action_changed"]))] += 1
    return {
        "conditions": len(rows), "mothers": len(mothers),
        "by_stage": {k: dict(v) for k, v in sorted(stages.items())},
        "by_mother": dict(mothers),
        "held_despite_closed_action_change": joint[("held", True)],
        "new_failure_without_first6_count_change": sum(outcome(r) == "new_failure" and not r["closed_output_count_first6"] for r in rows),
        "new_failure_without_first6_action_change": sum(outcome(r) == "new_failure" and (r["closed_first_action"] is None or r["closed_first_action"] > 6) for r in rows),
    }


def boundary_analysis(derived):
    rows = [r for r in derived["conditions"] if r["arm"] == "aligned"]
    clean = [r for r in rows if r["baseline_cap"]]
    duration = {}
    for d in (1, 3, 10):
        part = [r for r in clean if r["duration"] == d]
        duration[str(d)] = {"n": len(part), "held": sum(r["strict_preserved"] for r in part),
            "new_failure": sum(r["extra_failure"] for r in part)}
    recovery = Counter(("held" if r["strict_preserved"] else "new_failure", r["fixed_recovered"]) for r in clean)
    return {
        "conditions": len(rows), "original_success_conditions": len(clean),
        "background_failure_conditions": len(rows) - len(clean),
        "fixed_full_core_recovered": sum(r["fixed_recovered"] for r in rows),
        "all_recover_first_release_window": all(r["fixed_recovery_window"] == r["duration"] + 1 for r in rows),
        "recovery_observation_last_window": 20,
        "recovered_but_closed_new_failure": recovery[("new_failure", True)],
        "recovered_and_closed_held": recovery[("held", True)],
        "held_with_closed_action_change": sum(r["strict_preserved"] and r["closed_action_changed"] for r in clean),
        "new_failures_after_release": sum(r["extra_failure"] and r["remaining_steps"] > r["duration"] for r in clean),
        "new_failures_D100_zero": sum(r["extra_failure"] and r["D100"] == 0 for r in clean),
        "by_duration": duration,
        "duration_patterns": dict(Counter(r["pattern"] for r in derived["duration_curves"] if r["baseline_cap"])),
        "joint_table": [{"outcome": k[0], "fixed_core_recovered": k[1], "n": v} for k, v in sorted(recovery.items())],
    }


def l1(values):
    return sum(abs(v) for pair in values for v in pair)


def magnitude_relation(a, b):
    return "smaller" if a < b else "larger" if a > b else "equal"


def cross_analysis(rows, groups, shifts):
    lookup = {(r["anchor_id"], r["variant_id"], r["mode"], r["arm"], r["direction"], r["duration"]): r for r in rows}
    voltage_pairs, matched_pairs = [], []
    for r in rows:
        if r["mode"] != "fixed_input" or r["arm"] != "voltage" or not r["dose"]:
            continue
        original_id = "n" + str(r["network_seed"]) + "_s00"
        orig = lookup[(r["anchor_id"], original_id, r["mode"], r["arm"], r["direction"], r["duration"])]
        change = r["output_count_changes_first20"][:r["duration"]]
        ref_change = orig["output_count_changes_first20"][:r["duration"]]
        voltage_pairs.append({"case_id": r["case_id"], "anchor_id": r["anchor_id"],
            "network_seed": r["network_seed"], "dose": r["dose"], "duration": r["duration"], "direction": r["direction"],
            "delta_count_L1_lesion": l1(change), "delta_count_L1_original": l1(ref_change),
            "magnitude_relation": magnitude_relation(l1(change), l1(ref_change)),
            "same_relative_count_trace": change == ref_change,
            "output_counts_return_after_release_through20": all(v == 0 for pair in r["output_count_changes_first20"][r["duration"]:] for v in pair)})
    for group in groups:
        if group["mode"] != "closed_loop":
            continue
        original_id = "n" + str(group["network_seed"]) + "_s00"
        orig = lookup[(group["anchor_id"], original_id, "closed_loop", "matched", group["direction"], group["duration"])]
        for pair in group["lesion_comparisons"]:
            lesion = lookup[(group["anchor_id"], pair["variant_id"], "closed_loop", "matched", group["direction"], group["duration"])]
            matched_pairs.append({"anchor_id": group["anchor_id"], "network_seed": group["network_seed"],
                "variant_id": pair["variant_id"], "duration": group["duration"], "direction": group["direction"],
                "original_case": orig["case_id"], "lesion_case": lesion["case_id"],
                "both_baselines_successful": not orig["baseline_physical_failure"] and not lesion["baseline_physical_failure"],
                "post_release_observed_both": pair["both_observed_after_release"],
                "same_full_actions": pair["same_full_action_sequence"],
                "same_duration": pair["original_windows"] == pair["lesion_windows"],
                "original_operation_success": not pair["original_physical_end"],
                "lesion_operation_success": not pair["lesion_physical_end"],
                "first_post_release_action_difference": pair["first_action_difference_after_release"]})
    observed = [p for p in matched_pairs if p["post_release_observed_both"]]
    clean = [p for p in observed if p["both_baselines_successful"]]
    natural = [s for s in shifts if not s["variant_id"].endswith("s00")]
    natural_counts_same = [s for s in natural if l1(s["output_counts_change_first20"]) == 0]
    summary = {
        "formal_branches": len(rows), "matched_closed_pairs": len(matched_pairs),
        "pairs_observed_after_release": len(observed),
        "pairs_without_post_release_observation": len(matched_pairs) - len(observed),
        "post_release_actions_different": sum(not p["same_full_actions"] for p in observed),
        "post_release_duration_different": sum(not p["same_duration"] for p in observed),
        "clean_post_release_pairs": len(clean),
        "clean_original_holds_lesion_fails": sum(p["original_operation_success"] and not p["lesion_operation_success"] for p in clean),
        "clean_original_fails_lesion_holds": sum(not p["original_operation_success"] and p["lesion_operation_success"] for p in clean),
        "equal_voltage_fixed_input_pairs": len(voltage_pairs),
        "same_voltage_count_magnitude": dict(Counter(p["magnitude_relation"] for p in voltage_pairs)),
        "same_voltage_relative_count_trace_different": sum(not p["same_relative_count_trace"] for p in voltage_pairs),
        "counts_return_after_release_through20": sum(p["output_counts_return_after_release_through20"] for p in voltage_pairs),
        "natural_structure_pairs_fixed20": len(natural),
        "natural_counts_unchanged": len(natural_counts_same),
        "natural_counts_unchanged_but_hidden_pre_changed": sum(s["hidden_pre_change_mae"] > 1e-12 for s in natural_counts_same),
        "natural_counts_unchanged_but_output_pre_changed": sum(s["output_pre_change_mae"] > 1e-12 for s in natural_counts_same),
    }
    return summary, voltage_pairs, matched_pairs


def final_analysis(data):
    comps = data["comparisons"]
    restoration = []
    for key, mechanism in data["mechanisms"].items():
        if not mechanism["eligible"] or not key.endswith("_closed_loop"):
            continue
        background = key.removesuffix("_closed_loop")
        b = comps[background + "_B_closed_loop"]["actual_metrics"]
        r = comps[background + "_R_closed_loop"]["actual_metrics"]
        restoration.append({"background": background, "B_steps": b["steps"], "R_steps": r["steps"],
            "B_failed": b["failed"], "R_failed": r["failed"], "duration_relation": magnitude_relation(r["steps"], b["steps"])})
    eligible = [m for m in data["mechanisms"].values() if m["eligible"]]
    return {
        "network_count": data["network_count"], "available_cases": data["available_cases"],
        "eligible_backgrounds": data["eligible_backgrounds"],
        "eligible_mothers": len({r["background"].split("_")[0] for r in restoration}),
        "exact_counts": data["exact_counts"], "closed_cases": data["closed_cases"],
        "closed_environment_exact": data["closed_environment_exact"], "closed_end_exact": data["closed_end_exact"],
        "local_interactions": len(eligible),
        "local_interactions_nonzero": sum(abs(m["truth"]["output_current_interaction"]) > 1e-12 for m in eligible),
        "restoration_duration": dict(Counter(r["duration_relation"] for r in restoration)),
        "new_control_rescues": sum(r["B_failed"] and not r["R_failed"] for r in restoration),
        "restoration_conditions": restoration,
    }


def calculate(data):
    cross, voltage, matched = cross_analysis(data["cross_rows"], data["cross_groups"], data["cross_shifts"])
    summary = {"schema": "M1-SLR-readonly-1", "new_simulations": 0, "new_training": 0, "new_fitting": 0,
        "analysis_status": "posthoc_existing_audited_tables_not_new_holdout",
        "e2": e2_analysis(data["e2_rows"]), "boundary": boundary_analysis(data["boundary_derived"]),
        "cross": cross, "fine": data["fine_summary"], "final": final_analysis(data["final_summary"]),
        "distribution": {k: data["distribution_summary"][k] for k in ("condition_outcomes", "process_exact_counts", "mechanism_exact_counts")}}
    if summary["e2"]["conditions"] != data["e2_summary"]["total"]["conditions"]:
        raise ValueError("E2 count mismatch")
    if summary["boundary"]["recovered_but_closed_new_failure"] != data["boundary_summary"]["extra_failure"]:
        raise ValueError("Recovery/outcome mismatch")
    if cross["post_release_actions_different"] != data["cross_summary"]["post_release_different_action_sequences"]:
        raise ValueError("Matched comparison mismatch")
    if cross["post_release_duration_different"] != data["cross_summary"]["post_release_different_durations"]:
        raise ValueError("Matched duration mismatch")
    if len(data["fine_brackets"]) != summary["fine"]["brackets"]:
        raise ValueError("Bracket count mismatch")
    equal_exposure_failures = sum(
        r["both_backgrounds_successful"] and not r["original_physical_failure"]
        and r["lesion_physical_failure"] and r["same_exposure_output_spikes"]
        and r["same_exposure_actions"] and r["same_exposure_environment"]
        and r["same_release_output_state"] for r in data["fine_contrasts"])
    if equal_exposure_failures != summary["fine"]["same_exposure_but_original_survives_lesion_fails"]:
        raise ValueError("Fine contrast mismatch")
    return summary, voltage, matched


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    pins, data = load_inputs()
    summary, voltage, matched = calculate(data)
    check_sources(pins)
    if args.verify:
        previous = json.loads((RESULT / "summary.json").read_text(encoding="utf-8"))
        if previous != summary or json.loads((RESULT / "sources.json").read_text(encoding="utf-8")) != pins:
            raise ValueError("Recorded analysis differs")
        print("Existing synthesis and all input hashes verified; no simulation or writes.")
        return
    if RESULT.exists():
        raise FileExistsError("Use --verify; do not overwrite the archived synthesis")
    RESULT.mkdir(parents=True)
    write_json(RESULT / "sources.json", pins)
    write_json(RESULT / "summary.json", summary)
    write_csv(RESULT / "equal_voltage_pairs.csv", voltage)
    write_csv(RESULT / "matched_output_pairs.csv", matched)
    write_csv(RESULT / "recovery_outcome_table.csv", summary["boundary"]["joint_table"])
    write_json(RESULT / "completion.json", {"inputs_unchanged": True, "source_files": len(pins),
        "summary_sha256": digest(RESULT / "summary.json"), "new_simulations": 0,
        "scope": "Reaggregation of audited derived records; raw trajectories not rerun or all reread."})
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
