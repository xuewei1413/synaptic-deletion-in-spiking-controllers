"""Finite candidate generation and outcome-only, truth-blind decision rules."""

import numpy as np
from .model import operation
from ..e6_risk_retention.model import output_distance


def types(w0):
    answer = np.zeros(128, int)
    for j in range(128):
        values = w0[:, j][w0[:, j] != 0]
        if len(values):
            signs = np.unique(np.sign(values))
            if len(signs) != 1:
                raise ValueError("M1 source type must have one sign")
            answer[j] = int(signs[0])
    return answer


def targets(w0, wd, first_pre):
    if first_pre.shape != (20, 128) or not np.isfinite(first_pre).all():
        raise ValueError("Only a model-generated current-window pre-voltage trace is accepted")
    signs, distance = types(w0), output_distance(wd)
    result = []
    for sign in (1, -1):
        pool = [j for j in range(8, 126) if signs[j] == sign and distance[j] < 129]
        pool.sort(key=lambda j: (min(abs(float(first_pre[2, j]) - .4), abs(float(first_pre[14, j]) - .4)),
                                 int(distance[j]), j))
        if not pool:
            raise ValueError("Missing task-reachable source type; no post-outcome replacement")
        j = pool[0]
        result.append({"node": j, "type": sign, "distance": int(distance[j]),
            "gap_tick3": abs(float(first_pre[2, j]) - .4), "gap_tick15": abs(float(first_pre[14, j]) - .4)})
    return result


def candidates(chosen):
    ops = [operation()] + [operation(t["node"], delta, tick) for t in chosen
        for delta in (-1.8, -.6, .6, 1.8) for tick in (2, 14)]
    assert len(ops) == len({o["id"] for o in ops}) == 17
    return ops


def utility(outcome):
    if outcome["windows"] < 1:
        raise ValueError("Nonpositive rollout duration")
    return int(not outcome["failure"]), int(outcome["windows"])


def choose(outcomes, baseline_id):
    by_id = {o["case_id"]: o for o in outcomes}
    assert len(by_id) == len(outcomes) and baseline_id in by_id
    ranked = sorted(outcomes, key=lambda o: (bool(o["failure"]), -int(o["windows"]), float(o["cost"]), o["case_id"]))
    winner = ranked[0]
    baseline = by_id[baseline_id]
    if utility(winner) <= utility(baseline):
        winner = baseline
    return {"selected_case_id": winner["case_id"], "ranked_case_ids": [o["case_id"] for o in ranked],
        "predicted_strict_improvement": utility(winner) > utility(baseline),
        "baseline_windows": baseline["windows"], "selected_windows": winner["windows"],
        "selected_failure": bool(winner["failure"]), "selected_cost": float(winner["cost"])}


def controls(w0, wd, chosen_targets, selected, seed):
    if selected["target"] is None:
        return [], {"not_applicable": "no operation has zero budget"}
    signs, distance = types(w0), output_distance(wd)
    excluded = {t["node"] for t in chosen_targets}
    target = selected["target"]
    pool = [j for j in range(8, 126) if j not in excluded and signs[j] == signs[target] and distance[j] < 129]
    if len(pool) < 5:
        raise ValueError("Fewer than five type-matched control positions")
    random_order = list(map(int, np.random.default_rng(seed).permutation(pool)))
    ranks = {node: index for index, node in enumerate(random_order)}
    random_order.sort(key=lambda j: (abs(int(distance[j]) - int(distance[target])), ranks[j]))
    selected_nodes = random_order[:5]
    ops = [operation(j, selected["delta"], selected["tick"]) for j in selected_nodes]
    return ops, {"seed": seed, "same_type": int(signs[target]), "selected_distance": int(distance[target]),
        "control_distances": [int(distance[j]) for j in selected_nodes], "control_nodes": selected_nodes,
        "same_scalar_amplitude_sign_tick_duration": True, "sampled_without_outcome_screening": True}
