"""Select the approved follow-up using only sealed fixed-input results."""

from collections import Counter
from snn_mechanism_study.experiments.e1_m1.common import np

CORE = ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters",
        "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after")
ENV = ("next_observations", "environment_states", "environment_state_after", "elapsed_steps",
       "rewards", "terminated", "truncated")


def select_cases(prior, metrics):
    by_id = {c["id"]: c for c in prior["cases"]}
    chosen = {c["id"] for c in prior["cases"] if c["is_sham"] or c["operation"]["arm"] == "aligned"}
    equal_effects, counterparts = [], []
    for case in prior["cases"]:
        if case["operation"]["arm"] != "equal" or not metrics[case["id"]]["output_count_changed"]:
            continue
        equal_effects.append(case["id"])
        pair = next(p for p in prior["target_selection"][case["anchor_id"]]["pairs"] if p["pair_id"] == case["pair_id"])
        op = case["operation"]
        other = pair["indirect_target"] if op["target"] == pair["direct_target"] else pair["direct_target"]
        matches = [c for c in prior["cases"] if c["anchor_id"] == case["anchor_id"] and c["pair_id"] == case["pair_id"] and
                   c["operation"]["arm"] == "equal" and c["operation"]["target"] == other and
                   c["operation"]["phase"] == op["phase"] and c["operation"]["delta_v"] == op["delta_v"]]
        if len(matches) != 1:
            raise ValueError("Missing unique position counterpart")
        counterparts.append(matches[0]["id"])
        chosen.update((case["id"], matches[0]["id"]))
    if (len(equal_effects), len(set(counterparts)), len(chosen)) != (16, 16, 104):
        raise ValueError("Selection differs from the approved 104 branches")
    if Counter(by_id[k]["network_seed"] for k in chosen) != {261022100:30,261022101:30,261022102:26,261022103:18}:
        raise ValueError("Wrong per-network budget")
    if any(k not in chosen for k, m in metrics.items() if m["output_count_changed"] or m["action_changed"]):
        raise ValueError("Not all fixed-input response conditions are covered")
    result = []
    for case in prior["cases"]:
        if case["id"] in chosen:
            reason = "sham" if case["is_sham"] else "all_aligned" if case["operation"]["arm"] == "aligned" else (
                "equal_output_effect" if case["id"] in equal_effects else "equal_position_counterpart")
            result.append({**case, "selection_reason": reason})
    return sorted(result, key=lambda c: not c["is_sham"])


def original_reference(record, anchor):
    start = anchor["completed_environment_steps"]
    result = {key: record[key][start:].copy() for key in ("observations", "start_v", "counts", "actions", *ENV)}
    result.update({"dense_" + key: record[key][start:].copy() for key in ("v_pre", "v_post", "synaptic", "spikes")})
    result["dense_counts_after"] = np.cumsum(result["dense_spikes"], axis=1).astype(np.uint8)
    result["window_final_v"] = result["dense_v_post"][:, -1].copy()
    if len(result["actions"]) != 480 or result["terminated"].any() or not result["truncated"][-1]:
        raise ValueError("Original reference is not the approved complete 480-step suffix")
    return result
