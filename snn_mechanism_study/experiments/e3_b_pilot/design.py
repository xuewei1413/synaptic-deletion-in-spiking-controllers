"""Choose targets using unperturbed data and enumerate the approved grid."""

from collections import deque
from itertools import product

from snn_mechanism_study.experiments.e1_m1.common import np

SEEDS = tuple(range(261022100, 261022104))
PHASES = (3, 15)
MAGNITUDES = (0.2, 0.8, 3.2, 12.8)
ETA, CAP, THETA, LEAK = 0.05, 12.8, 0.4, 0.8
CORE = ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters",
        "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after")
EXPECTED_TARGETS = {
    261022100: [11, 9, 78, 83, 12, 10, 44, 8],
    261022101: [11, 15, 32, 8, 19, 14, 43, 10],
    261022102: [94, 10, 99, 8, 44, 11, 22, 9],
    261022103: [13, 109, 54, 16, 56, 14, 18, 25],
}


def distances(weights, source):
    distance = [None] * len(weights)
    distance[source] = 0
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for target in np.flatnonzero(weights[:, node]):
            if distance[target] is None:
                distance[target] = distance[node] + 1
                queue.append(int(target))
    return distance


def graph_features(weights, types, target):
    edge = weights != 0
    forward, backward = distances(weights, target), distances(weights.T, target)
    cycle = [1 + backward[j] for j in np.flatnonzero(edge[:, target]) if backward[j] is not None]
    return {
        "neuron": int(target), "type": int(types[target]),
        "direct_output0": bool(edge[126, target]), "direct_output1": bool(edge[127, target]),
        "distance_output0": forward[126], "distance_output1": forward[127],
        "in_degree": int(edge[target].sum()), "out_degree": int(edge[:, target].sum()),
        "hidden_out_degree": int(edge[8:126, target].sum()),
        "excitatory_hidden_inputs": int((edge[target, 8:126] & (types[8:126] == 1)).sum()),
        "inhibitory_hidden_inputs": int((edge[target, 8:126] & (types[8:126] == -1)).sum()),
        "shortest_return_path": min(cycle) if cycle else None,
        "reciprocal_hidden_neighbors": int((edge[target, 8:126] & edge[8:126, target]).sum()),
        "mutually_reachable_hidden": sum(forward[j] is not None and backward[j] is not None for j in range(8, 126)),
    }


def select_targets(weights, types, baseline):
    if weights.shape != (128, 128) or types.shape != (128,):
        raise ValueError("M1 shape required")
    if np.any(np.diag(weights)) or np.any(weights[:, -2:]):
        raise ValueError("Native no-self-edge/output-feedback constraints changed")
    if set(np.unique(types[8:126])) != {-1, 1}:
        raise ValueError("Unexpected hidden neuron types")
    for i in range(8, 126):
        if np.any(weights[:, i][weights[:, i] != 0] != 0.6 * types[i]):
            raise ValueError("Presynaptic sign or magnitude changed")
    v, fired = baseline["dense_v_pre"][0, 2], baseline["dense_spikes"][0, 2]
    np.testing.assert_array_equal(fired, v >= THETA)
    direct = np.any(weights[126:128] != 0, axis=0)
    targets, pairs = [], []
    for typ, spike in product((-1, 1), (False, True)):
        a = [i for i in range(8, 126) if types[i] == typ and bool(fired[i]) == spike and direct[i]]
        b = [i for i in range(8, 126) if types[i] == typ and bool(fired[i]) == spike and not direct[i]]
        if not a or not b:
            raise ValueError("Missing planned selection stratum")
        i, j = min(product(a, b), key=lambda ij: (
            abs(v[ij[0]] - v[ij[1]]), abs(THETA - v[ij[0]]) + abs(THETA - v[ij[1]]), ij))
        pair_id = f"{'I' if typ == -1 else 'E'}_{'firing' if spike else 'silent'}"
        pairs.append({"pair_id": pair_id, "type": typ, "baseline_spike_p3": spike,
                      "direct_target": i, "indirect_target": j,
                      "baseline_pre_p3": [float(v[i]), float(v[j])],
                      "margin_gap_p3": float(abs(v[i] - v[j]))})
        for node in (i, j):
            targets.append({"pair_id": pair_id, **graph_features(weights, types, node)})
    return targets, pairs


def validate_operation(op, n=128):
    if op["phase"] not in PHASES or not 0 < op["phase"] <= 20:
        raise ValueError("Unregistered phase")
    delta = op["delta_v"]
    if not np.isfinite(delta) or abs(delta) > CAP:
        raise ValueError("Invalid voltage increment")
    if op["arm"] == "sham":
        if op["target"] is not None or delta != 0:
            raise ValueError("Sham must have no target or increment")
        return
    if not isinstance(op["target"], int) or not 8 <= op["target"] < n - 2:
        raise ValueError("Single hidden-neuron target required")
    if op["arm"] == "equal":
        if abs(delta) not in MAGNITUDES:
            raise ValueError("Unregistered equal increment")
    elif op["arm"] == "aligned":
        pre = op["baseline_pre"]
        target_pre = THETA - ETA if pre >= THETA else THETA + ETA
        if op["target_pre"] != target_pre or delta != (target_pre - pre) / LEAK:
            raise ValueError("Altered threshold-aligned operation")
    else:
        raise ValueError("Unregistered operation arm")


def cases_for(anchor, targets, baseline):
    cases = []
    for phase in PHASES:
        sham_id = f"{anchor['id']}_p{phase:02d}_sham"
        cases.append({"id": sham_id, "anchor_id": anchor["id"], "network_seed": anchor["network_seed"],
                      "pair_id": None, "is_sham": True, "sham_id": sham_id,
                      "operation": {"arm": "sham", "phase": phase, "target": None, "delta_v": 0.0}})
    for target, phase in product(targets, PHASES):
        neuron = target["neuron"]
        pre = float(baseline["dense_v_pre"][0, phase - 1, neuron])
        prefix = f"{anchor['id']}_h{neuron:03d}_p{phase:02d}"
        ops = [{"arm": "equal", "phase": phase, "target": neuron, "delta_v": sign * mag}
               for mag, sign in product(MAGNITUDES, (-1, 1))]
        target_pre = THETA - ETA if pre >= THETA else THETA + ETA
        ops.append({"arm": "aligned", "phase": phase, "target": neuron,
                    "baseline_pre": pre, "target_pre": target_pre, "delta_v": (target_pre - pre) / LEAK})
        for op in ops:
            validate_operation(op)
            suffix = "aligned" if op["arm"] == "aligned" else f"equal_{'pos' if op['delta_v'] > 0 else 'neg'}_{abs(op['delta_v']):g}"
            cases.append({"id": prefix + "_" + suffix, "anchor_id": anchor["id"],
                          "network_seed": anchor["network_seed"], "pair_id": target["pair_id"],
                          "is_sham": False, "sham_id": f"{anchor['id']}_p{phase:02d}_sham", "operation": op})
    if len(cases) != 146 or len({c["id"] for c in cases}) != 146:
        raise ValueError("Each anchor requires 146 unique branches")
    return cases
