"""Check numerical design and archived sources without running a controller."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from importlib.metadata import version

import numpy as np


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
STEM = "M1_generalization_initial_composition_v1_20261111"
PARAMS = STUDY / "protocols" / (STEM + ".params.json")
PROTOCOL = STUDY / "protocols" / (STEM + ".md")
REVIEW = STUDY / "docs/plans" / (STEM + ".design_review.json")
INDEX = STUDY / "docs/plans" / (STEM + ".design_sources.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seeds(value, key=""):
    if isinstance(value, dict):
        return set().union(*(seeds(v, k) for k, v in value.items())) if value else set()
    if isinstance(value, list):
        return set().union(*(seeds(v, key) for v in value)) if value else set()
    return {value} if "seed" in key.lower() and isinstance(value, int) and not isinstance(value, bool) else set()


def check():
    p, checks, pins = read(PARAMS), {}, {}

    def pin(path):
        path = path.resolve()
        pins[path.relative_to(PROJECT).as_posix()] = sha(path)

    for path in (PARAMS, PROTOCOL, Path(__file__)):
        pin(path)
    checks["design_is_not_execution_authorization"] = not p["execution_authorized"] and not p["new_training_authorized"] and p["new_simulations_executed"] == 0
    checks["known_mothers_not_new_training"] = p["network_seeds"] == list(range(261300100, 261300108))
    model = p["model"]
    checks["model_dimensions"] = model["input_neurons"] + model["hidden_neurons"] + model["output_neurons"] == model["total_neurons"] == 128
    checks["lif_parameters"] = model["leak"] == 1 - model["dt"] / model["tau"] == .8 and model["threshold"] == .4 and model["internal_ticks_per_window"] == 20
    checks["fixed_prediction_rules_and_reference_disclosure"] = p["prediction"]["variant"] == "automatic" and p["prediction"]["full_original_reference_still_computed"] and not p["prediction"]["rules_retuned"]

    root = PROJECT / p["network_source_root"]
    inventory = root / p["inventory_unit"] / "inventory.json"
    pin(inventory)
    pin(root / p["inventory_unit"] / "completion.json")
    for name, digest in read(root / p["inventory_unit"] / "completion.json")["files"].items():
        assert sha(root / p["inventory_unit"] / name) == digest
    entries = read(inventory)["networks"]
    checks["inventory_seeds_exact"] = [v["network_seed"] for v in entries] == p["network_seeds"]
    archive_ok, graphs_ok = True, True
    for item in entries:
        unit = root / item["reference"]["unit"]
        archive_ok &= sha(unit / "completion.json") == item["reference"]["completion_sha256"]
        pin(unit / "completion.json")
        for name, digest in read(unit / "completion.json")["files"].items():
            archive_ok &= sha(unit / name) == digest
            pin(unit / name)
        with np.load(unit / "curves.npz", allow_pickle=False) as z:
            w = z["w0"]
            graphs_ok &= w.shape == (128, 128) and np.count_nonzero(w) == model["edges_per_original_network"]
            graphs_ok &= not np.diag(w).any() and bool(np.all(np.abs(w[w != 0]) == model["synaptic_magnitude"]))
    checks["eight_archives_receipts_and_files"] = bool(archive_ok)
    checks["eight_archived_weight_dimensions_counts_sign_magnitudes"] = bool(graphs_ok)
    enc_path = root / p["encoder"]["relative_path"]
    pin(enc_path)
    enc = read(enc_path)
    checks["encoder_hash_and_values"] = sha(enc_path) == p["encoder"]["file_sha256"] and all(enc[k] == p["encoder"][k] for k in ("stats_hash", "mu", "sigma", "clip", "input_gain"))
    for relative in ("code/experiments_v2/core/encoder.py", "snn_mechanism_study/experiments/e1_m1/dynamics.py"):
        frozen, current = root / "execution_sources" / relative, PROJECT / relative
        pin(frozen)
        pin(current)
        checks["frozen_current_equal_" + Path(relative).stem] = sha(frozen) == sha(current)
    for relative in ("code/experiments_v2/core/controller.py", "snn_mechanism_study/experiments/e1_m1/search.py", p["prediction"]["primary_class_file"]):
        pin(PROJECT / relative)
    env_file = PROJECT / ".venv_local_replication/Lib/site-packages/gymnasium/envs/classic_control/cartpole.py"
    pin(env_file)
    checks["native_reset_source_bounds"] = "options, -0.05, 0.05" in env_file.read_text(encoding="utf-8")
    checks["installed_runtime_versions"] = all(version(k) == p["environment"][k + "_version"] for k in ("gymnasium", "numpy", "scipy"))
    checks["native_training_reset_without_custom_options"] = "obs, _ = env.reset(seed=seed)" in (PROJECT / "code/experiments_v2/core/controller.py").read_text(encoding="utf-8")

    sampling = p["sampling"]
    pattern = sampling["sign_patterns"]
    checks["eight_unique_balanced_sign_strata"] = len({tuple(v) for v in pattern}) == 8 and all(sum(v[k] == 1 for v in pattern) == 4 for k in range(3))
    checks["outer_shell_strictly_outside_reset_support"] = p["environment"]["native_reset_high"] < sampling["shifted_abs_low"] <= sampling["shifted_abs_high"] < p["environment"]["pole_threshold_degrees"] * math.pi / 180
    checks["outer_shell_mapping_bounds"] = .06 + .8 * 0 == sampling["shifted_abs_low"] and math.isclose(.06 + .8 * .05, sampling["shifted_abs_high"], rel_tol=0, abs_tol=1e-15)
    dev, hold = sampling["development_episode_seeds"], sampling["holdout_episode_seeds"]
    checks["new_seed_ranges_separate"] = len(set(dev)) == len(set(hold)) == 16 and not set(dev) & set(hold)
    checks["combination_not_in_development"] = p["G1"]["distributions"] == ["D0", "Dtheta", "Domega", "Dv"] and not p["distributions"]["DC"]["development"] and p["distributions"]["DC"]["shift_indices"] == [1, 2, 3]
    checks["holdout_not_sampled_before_freeze"] = not sampling["holdout_realized_states_generated_before_G3_freeze"]

    history = set()
    for glob in ("*/plan.json", "*/config.json", "*/context_plan.json", "*/collection_plan/attempt_*/plan.json", "*/test_plan/attempt_*/plan.json", "*/validation_inventory/attempt_*/plan.json", "*/validation_manifest/attempt_*/plan.json"):
        history.update((STUDY / "results").glob(glob))
    history.update((STUDY / "docs/plans").glob("*.json"))
    history.update((STUDY / "protocols").glob("*.json"))
    history.difference_update((PARAMS, REVIEW, INDEX))
    seen = set()
    for path in sorted(history):
        seen.update(seeds(read(path)))
        pin(path)
    proposed = set(dev) | set(hold) | {sampling["bootstrap_seed"]}
    checks["new_seeds_clear_of_recorded_design_registry"] = not (proposed & seen)

    g1, g2, g3, g4 = [p[k] for k in ("G1", "G2", "G3", "G4")]
    checks["G1_primary_counts"] = 8 * 16 * 4 == g1["primary_forecast_limit"] == g1["primary_new_truth_limit"]
    checks["G2_cross_and_localization_counts"] = 8 * 3 * 2 * 4 * 2 == g2["cross_logical_branch_limit"] and 8 * 3 * 4 * 2 == g2["localization_branch_limit"] and 384 + 192 == g2["primary_forecast_limit"] and 384 - 192 + 192 == g2["primary_new_truth_limit"]
    checks["G3_counts_and_reuse"] = 8 * 3 * 2 * 7 * 2 == g3["logical_branch_limit"] and g3["logical_branch_limit"] - g3["no_edit_N_reused_logical_branches"] == g3["primary_forecast_limit"] == g3["primary_new_truth_limit"]
    checks["G3_tick_ranges_stay_in_one_window"] = g3["candidate_tick_zero_based_inclusive"] == [1, 13] and 13 + 6 >= 16 and 16 + 2 < model["internal_ticks_per_window"]
    checks["G3_seven_roles_include_full_restoration_block_factorial"] = set(g3["roles"]) == {"N", "P", "M", "L", "R", "B", "RB"}
    checks["G4_natural_and_path_counts"] = 8 * 16 * 5 == g4["natural_truth_limit"] == g4["natural_forecast_limit"] and 8 * 2 * 2 * 6 * 2 == g4["mechanism_new_branch_limit"]
    checks["G4_history_counts_and_reuse"] = 8 * (4 + 4) * 2 == g4["history_logical_branches"] and g4["history_logical_branches"] - g4["history_natural_truth_references_reused"] == g4["history_new_truth_limit"] == 96
    checks["G4_total_primary_counts"] = 640 + 384 + 128 == g4["primary_forecast_limit"] and 640 + 384 + 96 == g4["primary_new_truth_limit"]
    for name in ("G1", "G2", "G3", "G4"):
        stage = p[name]
        checks[name + "_forecast_attempt_reservations"] = stage["primary_forecast_limit"] + stage["forecast_repeats"] + stage["forecast_retry_attempts"] == stage["maximum_forecast_attempts"]
        checks[name + "_truth_attempt_reservations"] = stage["primary_new_truth_limit"] + stage.get("natural_engineering_truth_replays", 0) + stage["truth_repeats"] + stage["truth_retry_attempts"] == stage["maximum_truth_attempts"]
    caps = p["all_stage_proposed_attempt_caps"]
    checks["all_stage_sums"] = all(sum(p[k][stage_key] for k in ("G1", "G2", "G3", "G4")) == caps[total_key] for stage_key, total_key in (
        ("primary_forecast_limit", "new_primary_forecasts_max"), ("primary_new_truth_limit", "new_primary_truth_max"),
        ("maximum_forecast_attempts", "forecast_attempts_including_repeats_and_retries_max"),
        ("maximum_truth_attempts", "truth_attempts_including_engineering_repeats_and_retries_max")))
    checks["conservative_environment_cap"] = caps["truth_attempts_including_engineering_repeats_and_retries_max"] * p["environment"]["episode_cap"] == caps["native_environment_steps_conservative_max"]
    checks["no_auto_stage_transition"] = not p["stages_automatically_chained"] and p["execution_limits_proposed"]["stage_transition_requires_separate_authorization"] and not p["execution_limits_proposed"]["auto_start_after_design_review"]
    checks["positive_storage_reserve"] = p["execution_limits_proposed"]["initial_free_disk_GiB_min"] >= p["execution_limits_proposed"]["new_files_per_stage_GiB_max"] + p["execution_limits_proposed"]["stop_free_disk_GiB"]
    links = re.findall(r"\]\(([^)]+)\)", PROTOCOL.read_text(encoding="utf-8"))
    checks["protocol_local_links_exist"] = all(Path(target).exists() for target in links)
    checks["sources_unchanged_during_read"] = all(sha(PROJECT / relative) == digest for relative, digest in pins.items())
    if not all(checks.values()):
        raise AssertionError({k: v for k, v in checks.items() if not v})
    return {"type": "numerical_design_parameter_and_source_check_not_experiment",
        "checks": checks, "passed": True, "network_receipts_checked": 8,
        "seed_registry_files_checked": len(history), "proposed_seed_values_checked": len(proposed),
        "all_raw_historical_trajectories_reaudited": False,
        "new_random_states_generated": 0, "new_environment_steps": 0, "new_rollouts": 0,
        "execution_authorized": False, "experimental_implementation_tested": False}, pins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-review", action="store_true")
    args = parser.parse_args()
    report, pins = check()
    if args.write_review:
        for path, value in ((REVIEW, report), (INDEX, pins)):
            if path.exists():
                if read(path) != value:
                    raise ValueError("Design review changed; preserve the earlier record")
            else:
                path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "checks": len(report["checks"]),
        "registry_files": report["seed_registry_files_checked"], "source_files": len(pins),
        "new_rollouts": 0, "execution_authorized": False}, ensure_ascii=True))


if __name__ == "__main__":
    main()
