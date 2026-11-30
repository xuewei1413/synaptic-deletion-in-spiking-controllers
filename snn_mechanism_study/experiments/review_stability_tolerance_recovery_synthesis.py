"""Separate table-level review and evidence-source registry; never simulates."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY / "results/M1_stability_tolerance_recovery_synthesis_20261111_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    pins, summary = read(ROOT / "sources.json"), read(ROOT / "summary.json")
    checks = {}
    checks["all_analysis_sources_unchanged"] = len(pins) == 25 and all(sha(PROJECT / p["path"]) == p["sha256"] for p in pins.values())
    source = lambda name: read(PROJECT / pins[name]["path"])
    e2 = source("e2_rows")
    clean = [r for r in e2 if not r["original_failed"]]
    checks["e2_denominators"] = len(e2) == 1600 and len(clean) == 1520 and sum(r["deleted_failed"] for r in clean) == 339
    checks["e2_changed_actions_can_hold"] = sum(not r["deleted_failed"] and r["closed_action_changed"] for r in clean) == summary["e2"]["held_despite_closed_action_change"] == 509
    stages = Counter((r["fixed_stage"], bool(r["deleted_failed"])) for r in clean)
    checks["e2_stage_cross_table"] = all(stages[(k, False)] == v.get("held", 0) and stages[(k, True)] == v.get("new_failure", 0) for k, v in summary["e2"]["by_stage"].items())
    boundary = [r for r in source("boundary_derived")["conditions"] if r["arm"] == "aligned"]
    clean = [r for r in boundary if r["baseline_cap"]]
    checks["recovery_does_not_imply_success"] = len(clean) == 1116 and all(r["fixed_recovered"] for r in boundary) and sum(r["extra_failure"] for r in clean) == 454
    checks["recovery_definition_is_saved_core_suffix_not_continuous_pre"] = '("counts","actions","window_final_v","dense_spikes")' in (PROJECT / pins["recovery_definition"]["path"]).read_text(encoding="utf-8")
    checks["post_release_failure_180"] = sum(r["extra_failure"] and r["remaining_steps"] > r["duration"] for r in clean) == summary["boundary"]["new_failures_after_release"] == 180
    checks["retained_action_changes_394"] = sum(r["strict_preserved"] and r["closed_action_changed"] for r in clean) == 394
    groups = [r for r in source("cross_groups") if r["mode"] == "closed_loop"]
    observed = [p for g in groups for p in g["lesion_comparisons"] if p["both_observed_after_release"]]
    checks["matched_pair_denominator_not_group_denominator"] = len(groups) == 96 and len(observed) == 280 and len(groups) * 4 - len(observed) == summary["cross"]["pairs_without_post_release_observation"] == 104
    checks["matched_post_release_differences"] = sum(not p["same_full_action_sequence"] for p in observed) == 159 and sum(p["original_windows"] != p["lesion_windows"] for p in observed) == 112
    cross_rows = source("cross_rows")
    totals, different = Counter(), 0
    for r in cross_rows:
        if r["arm"] != "voltage" or r["mode"] != "fixed_input" or r["dose"] == 0:
            continue
        original = next(x for x in cross_rows if x["anchor_id"] == r["anchor_id"] and x["dose"] == 0 and x["arm"] == r["arm"] and x["mode"] == r["mode"] and x["duration"] == r["duration"] and x["direction"] == r["direction"])
        left = r["output_count_changes_first20"][:r["duration"]]
        right = original["output_count_changes_first20"][:r["duration"]]
        a, b = [sum(abs(v) for pair in values for v in pair) for values in (left, right)]
        totals["smaller" if a < b else "larger" if a > b else "equal"] += 1
        different += left != right
    checks["equal_voltage_response_not_equal_exposure"] = dict(totals) == {"equal": 266, "smaller": 58, "larger": 60} and different == 129
    operation_rows = {(r["anchor_id"], r["variant_id"], r["direction"], r["duration"]): r for r in cross_rows if r["mode"] == "closed_loop" and r["arm"] == "matched"}
    clean_pairs = []
    for g in groups:
        o = operation_rows[(g["anchor_id"], "n" + str(g["network_seed"]) + "_s00", g["direction"], g["duration"])]
        for p in g["lesion_comparisons"]:
            d = operation_rows[(g["anchor_id"], p["variant_id"], g["direction"], g["duration"])]
            if p["both_observed_after_release"] and not o["baseline_physical_failure"] and not d["baseline_physical_failure"]:
                clean_pairs.append(p)
    checks["matched_clean_background_subset"] = len(clean_pairs) == 141 and sum(not p["original_physical_end"] and p["lesion_physical_end"] for p in clean_pairs) == 7 and sum(p["original_physical_end"] and not p["lesion_physical_end"] for p in clean_pairs) == 2
    brackets = source("fine_brackets")
    checks["finite_brackets_not_14_independent_networks"] = len(brackets) == 14 and len({r["network_seed"] for r in brackets}) == 4 and len({r["anchor_id"] for r in brackets}) == 5
    contrasts = source("fine_contrasts")
    selected = [r for r in contrasts if r["both_backgrounds_successful"] and not r["original_physical_failure"] and r["lesion_physical_failure"] and all(r[k] for k in ("same_exposure_output_spikes", "same_exposure_actions", "same_exposure_environment", "same_release_output_state"))]
    checks["five_equal_exposure_counterexamples"] = len(contrasts) == 11 and len(selected) == 5
    final = source("final_summary")
    checks["final_prediction_counts"] = all(final["exact_counts"][k] == 138 for k in ("actions_whole_exact", "output_counts_whole_exact", "output_spikes_whole_exact")) and final["closed_environment_exact"] == 77
    mechanisms = [m for k, m in final["mechanisms"].items() if k.endswith("closed_loop") and m["eligible"]]
    effects = Counter()
    rescues = 0
    for k, m in final["mechanisms"].items():
        if not k.endswith("closed_loop") or not m["eligible"]:
            continue
        bg = k.removesuffix("_closed_loop")
        b = final["comparisons"][bg + "_B_closed_loop"]["actual_metrics"]
        r = final["comparisons"][bg + "_R_closed_loop"]["actual_metrics"]
        effects["smaller" if r["steps"] < b["steps"] else "larger" if r["steps"] > b["steps"] else "equal"] += 1
        rescues += b["failed"] and not r["failed"]
    checks["local_causality_not_control_rescue"] = len(mechanisms) == 9 and rescues == summary["final"]["new_control_rescues"] == 0 and dict(effects) == summary["final"]["restoration_duration"] == {"smaller": 1, "equal": 8}
    module = STUDY / "experiments/stability_tolerance_recovery_synthesis.py"
    tree = ast.parse(module.read_text(encoding="utf-8"))
    imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    checks["analysis_only_standard_library_no_model_environment_fit"] = all(i.split(".")[0] in {"argparse", "collections", "csv", "hashlib", "json", "pathlib"} for i in imports)
    if not all(checks.values()):
        raise AssertionError(checks)
    registry = [
        ("P0", "Historical association; original submission, not recomputed here", "submission_algorithms_20261015/01_manuscript/manuscript.tex"),
        ("E0", "Controlled single-event and combination verification", "snn_mechanism_study/results/E0_M1_full_20261022_025252_bbacdf/analysis_20261022T025403_19ffe2/report_zh.md"),
        ("E1", "Developmental state descriptors, not causal proof", "snn_mechanism_study/results/E1_state_metrics_full_20261023T003404_088821/interpretation_zh.md"),
        ("E2", "Existing four-parent deletion synthesis", "snn_mechanism_study/results/M1_robustness_mechanism_synthesis_20261106_v1/RESULTS_ZH.md"),
        ("E3A", "Output manipulation and finite recovery", "snn_mechanism_study/results/E3_A_M1_boundary_analysis_20261026T060928_b1a00d/interpretation_zh.md"),
        ("E3C", "Structure and output crossed manipulation", "snn_mechanism_study/results/E3C_M1_structure_output_cross_20261029T011659_e892fd/measurement/interpretation_zh.md"),
        ("E3D", "Selected finite local failure brackets", "snn_mechanism_study/results/E3D_M1_fine_output_20261029T063448_f5c2ab/local_failure_boundaries_zh.md"),
        ("E4", "Four preselected causal chains; development", "snn_mechanism_study/results/E4_M1_pathway_20261030T003932_84a6cb/interpretation_zh.md"),
        ("E6-old", "Earlier failed primary model retained", "snn_mechanism_study/results/E6_2_M1_new_networks_20261027T113211_a8ad38/interpretation_zh.md"),
        ("E6.6", "New edges and starts in known parents", "snn_mechanism_study/results/E6_6_M1_full_validation_20261028T091501_9d96d4/completion_zh.md"),
        ("E5D", "Finite candidate correction in new parents", "snn_mechanism_study/results/E5D_M1_new_parents_20261030T101447_337f88/interpretation_zh.md"),
        ("E5E", "Portfolio held-out conditions and v04 counterexample", "snn_mechanism_study/results/E5E_M1_portfolio_validation_20261104_v1/RESULTS_ZH.md"),
        ("AUTO", "Automatic protection in new parents; no extra control benefit shown", "snn_mechanism_study/results/E5E_M1_automatic_new_parents_20261105_v1/RESULTS_ZH.md"),
        ("STATE", "Structure by hidden historical state causal cross", "snn_mechanism_study/results/M1_structure_state_cross_20261106_v1/RESULTS_ZH.md"),
        ("RULE", "Frozen early risk versus full dynamics", "snn_mechanism_study/results/M1_layer_rule_holdout_20261108_v1/RESULTS_ZH.md"),
        ("LATE", "Posthoc diagnosis of delayed response", "snn_mechanism_study/results/M1_late_response_synthesis_20261109_v1/RESULTS_ZH.md"),
        ("DIST", "Structure by native/doubled initial distribution", "snn_mechanism_study/results/M1_shared_mechanism_cross_20261109_v1/RESULTS_ZH.md"),
        ("FINAL", "Frozen mechanism intervention in fresh parents", "snn_mechanism_study/results/M1_final_mechanism_new_parents_20261110_v1/COMPLETION_ZH.md"),
    ]
    entries = [{"id": k, "scope": scope, "path": p, "sha256": sha(PROJECT / p)} for k, scope, p in registry]
    report = {"review_level": "separate_implementation_derived_table_review_not_blinded_external_peer_review",
              "checks": checks, "passed": True, "raw_trajectories_all_reread": False,
              "new_simulations": 0, "prior_engineering_note": "Initial pre-output check incorrectly compared all 11 fine contrasts to the selected 5; corrected selection before any result was written."}
    for name, value in (("review_final.json", report), ("evidence_sources.json", entries)):
        path = ROOT / name
        if path.exists():
            if read(path) != value:
                raise ValueError("Existing review differs: " + name)
        else:
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(str(len(checks)) + " separate review checks passed; " + str(len(entries)) + " evidence sources pinned.")


if __name__ == "__main__":
    main()
