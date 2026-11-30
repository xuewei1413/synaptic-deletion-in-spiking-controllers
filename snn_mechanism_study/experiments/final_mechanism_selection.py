"""Outcome-blind route selection from already computed M1 forecasts.

Only NumPy and the standard library are used; this module cannot run a controller.
All indices are zero-based, weights are signed and indexed [receiver, source].
The frozen layout is 8 inputs, 118 hidden neurons, 2 outputs, 20 ticks/window.
"""

from collections import Counter, deque

import numpy as np


THRESHOLD = 0.4
DECAY = 0.8
EPS = 1e-12
HIDDEN = range(8, 126)
UNREACHABLE = 129


def _forecast(data, label):
    arrays = {}
    for field in ("actions", "dense_spikes", "dense_v_pre", "effective_v_post"):
        if field not in data:
            raise ValueError(f"{label} requires {field}; raw post is not a substitute")
        arrays[field] = np.asarray(data[field])
    actions = arrays["actions"]
    if actions.ndim != 1:
        raise ValueError(f"{label}.actions must have shape (windows,)")
    for field in ("dense_spikes", "dense_v_pre", "effective_v_post"):
        value = arrays[field]
        if value.shape != (len(actions), 20, 128) or not np.isfinite(value).all():
            raise ValueError(f"{label}.{field} must be finite with shape (windows, 20, 128)")
    if not np.isin(actions, (0, 1)).all():
        raise ValueError(f"{label}.actions must be binary")
    if not np.isin(arrays["dense_spikes"], (0, 1)).all():
        raise ValueError(f"{label}.dense_spikes must be binary")
    return arrays


def _sign(value):
    return 0 if abs(value) <= EPS else 1 if value > 0 else -1


def _labels(terms):
    maximum = max(map(abs, terms.values()))
    return {
        "term_signs": {key: _sign(value) for key, value in terms.items()},
        "dominant_terms": sorted(key for key, value in terms.items()
                                 if maximum > EPS and maximum - abs(value) <= EPS),
    }


def _ledger(a, b, w0, wd, w, k, target, signs):
    va = float(a["effective_v_post"][w, k - 1, target])
    vb = float(b["effective_v_post"][w, k - 1, target])
    sa = a["dense_spikes"][w, k - 1].astype(float)
    sb = b["dense_spikes"][w, k - 1].astype(float)
    deletion = -(w0[target] - wd[target]) * sa
    propagation = wd[target] * (sb - sa)
    terms = {"history": DECAY * (vb - va), "deletion": float(deletion.sum()),
             "propagation": float(propagation.sum())}
    incoming = []
    for src in np.flatnonzero((deletion != 0) | (propagation != 0)):
        src = int(src)
        parent = {"deletion": float(deletion[src]), "propagation": float(propagation[src])}
        incoming.append({"source": src, "source_sign": int(signs[src]),
                         "original_previous_spike": bool(sa[src]),
                         "deleted_previous_spike": bool(sb[src]),
                         "original_weight": float(w0[target, src]),
                         "deleted_weight": float(wd[target, src]),
                         "terms": parent, **_labels(parent),
                         "sum": float(deletion[src] + propagation[src])})
    delta = float(b["dense_v_pre"][w, k, target] - a["dense_v_pre"][w, k, target])
    return {"window": w, "tick": k, "target": target, "same_input": True,
            "difference_convention": "deleted_minus_original",
            "previous_state_field": "effective_v_post",
            "original_effective_previous": va, "deleted_effective_previous": vb,
            "original_pre": float(a["dense_v_pre"][w, k, target]),
            "deleted_pre": float(b["dense_v_pre"][w, k, target]),
            "original_spike": bool(a["dense_spikes"][w, k, target]),
            "deleted_spike": bool(b["dense_spikes"][w, k, target]),
            "h": terms["history"], "d": terms["deletion"], "p": terms["propagation"],
            "terms": terms, **_labels(terms), "parent_terms": incoming,
            "pre_delta": delta, "sum": sum(terms.values()),
            "residual": delta - sum(terms.values())}


def _output_distances(wd, output):
    # Reverse traversal: row o lists sources with directed edges into o.
    distance = [UNREACHABLE] * 128
    distance[output] = 0
    queue = deque([output])
    while queue:
        node = queue.popleft()
        for src in np.flatnonzero(wd[node]):
            src = int(src)
            if distance[src] == UNREACHABLE:
                distance[src] = distance[node] + 1
                queue.append(src)
    return distance


def _matched_control(b, wd, w0, signs, removed, spec):
    w, k, output, target = (spec[key] for key in ("anchor_window", "tick", "output", "target"))
    source = spec["restore"][1]
    distances = _output_distances(wd, output)
    indegree = np.count_nonzero(wd, axis=1)
    outdegree = np.count_nonzero(wd, axis=0)
    target_gap = float(b["dense_v_pre"][w, k, target]) - THRESHOLD
    candidates, exclusions = [], []
    for receiver, src in removed:
        hard = {"other_deleted_hh_edge": [receiver, src] != spec["restore"],
                "different_receiver": receiver != target,
                "same_receiver_type": bool(signs[receiver] == signs[target]),
                "same_source_sign": bool(signs[src] == signs[source]),
                "source_active": bool(b["dense_spikes"][w, k - 1, src])}
        if not all(hard.values()):
            exclusions.append({"edge": [receiver, src], "hard_matches": hard,
                               "reasons": [key for key, value in hard.items() if not value]})
            continue
        gap = float(b["dense_v_pre"][w, k, receiver]) - THRESHOLD
        same_source = src == source
        distance_delta = distances[receiver] - 1
        margin_delta = gap - target_gap
        in_delta = int(indegree[receiver] - indegree[target])
        out_delta = int(outdegree[receiver] - outdegree[target])
        priority = [0 if same_source else 1, abs(distance_delta), abs(margin_delta),
                    abs(in_delta) + abs(out_delta), receiver, src]
        candidates.append({"edge": [receiver, src], "hard_matches": hard,
                           "same_source": same_source, "same_source_mismatch": not same_source,
                           "receiver_type": int(signs[receiver]), "source_sign": int(signs[src]),
                           "distance": distances[receiver], "target_distance": 1,
                           "distance_difference": distance_delta,
                           "distance_mismatch": abs(distance_delta),
                           "signed_threshold_gap": gap, "target_signed_threshold_gap": target_gap,
                           "margin_difference": margin_delta, "margin_mismatch": abs(margin_delta),
                           "indegree": int(indegree[receiver]), "target_indegree": int(indegree[target]),
                           "outdegree": int(outdegree[receiver]), "target_outdegree": int(outdegree[target]),
                           "indegree_difference": in_delta, "outdegree_difference": out_delta,
                           "degree_mismatch": abs(in_delta) + abs(out_delta),
                           "restored_current": float(w0[receiver, src]), "priority": priority})
    candidates.sort(key=lambda item: tuple(item["priority"]))
    return {"available": bool(candidates),
            "reason": "selected" if candidates else "no_hard_matched_deleted_hh_edge",
            "graph": "deleted; all 128 nodes; directed nonzero weights",
            "degree_definition": "all incoming/outgoing nonzero deleted-graph edges",
            "gap_definition": "deleted_pre_minus_0.4", "unreachable_distance": UNREACHABLE,
            "candidate_count": len(candidates), "candidates": candidates,
            "selected": candidates[0] if candidates else None, "exclusions": exclusions}


def select_route(original, deleted, w0, wd, types):
    """Return JSON-ready selection metadata without modifying inputs or reading truth.

    Forecast mappings require actions (W,), dense_spikes, dense_v_pre and
    effective_v_post (W,20,128). Optional observations/environment_states must
    exist on both sides and match exactly through the anchor, inclusive.
    Malformed mandatory arrays/weights/types raise ValueError; unavailable
    routes or unequal same-input prefixes return eligible=False with a reason.

    Eligible results have spec={anchor_window,tick,output,output_tick,target,
    restore:[target,source],matched:[receiver,source] or None,late_tick or None}.
    candidate_count counts all eligible routes in the ONE anchor window;
    unselected_candidate_count excludes the chosen route. Exclusions contain
    counts and exclusion_details identify failed events/edges. matching and
    late_control disclose missing controls without changing the chosen route.
    Only baseline forecasts select targets/controls, never intervention outcomes.
    """
    a, b = _forecast(original, "original"), _forecast(deleted, "deleted")
    w0, wd = np.asarray(w0, dtype=float), np.asarray(wd, dtype=float)
    types = np.asarray(types)
    if any(w.shape != (128, 128) or not np.isfinite(w).all() for w in (w0, wd)):
        raise ValueError("w0 and wd must be finite signed (128,128) matrices")
    if types.shape != (128,) or not np.isfinite(types).all():
        raise ValueError("types must be a finite (128,) scaffold array")
    signs = np.where(types == -1, -1, 1)
    result = {"eligible": False, "reason": None, "spec": None,
              "selected_before_known_truth": True, "selection_basis": None,
              "selection_window": None, "common_windows": min(len(a["actions"]), len(b["actions"])),
              "candidate_count": 0, "unselected_candidate_count": 0,
              "unselected_candidates": [], "exclusions": {}, "exclusion_details": []}
    common = result["common_windows"]
    if not common:
        result["reason"] = "no_common_windows"
        return result
    action_diff = np.flatnonzero(a["actions"][:common] != b["actions"][:common])
    if len(action_diff):
        w = int(action_diff[0])
        result["selection_basis"] = "first_action_difference"
    else:
        output_diff = np.any(a["dense_spikes"][:common, :, 126:] !=
                             b["dense_spikes"][:common, :, 126:], axis=(1, 2))
        windows = np.flatnonzero(output_diff)
        if not len(windows):
            result["reason"] = "no_action_or_output_difference"
            return result
        w = int(windows[0])
        result["selection_basis"] = "first_output_spike_difference"
    result["selection_window"] = w
    checks = {}
    for field in ("observations", "environment_states"):
        present = [field in original, field in deleted]
        if not any(present):
            checks[field] = {"present": False, "equal": None}
            continue
        left = np.asarray(original[field]) if present[0] else None
        right = np.asarray(deleted[field]) if present[1] else None
        equal = bool(all(present) and left.ndim > 0 and right.ndim > 0 and
                     len(left) > w and len(right) > w and np.array_equal(left[:w + 1], right[:w + 1]))
        checks[field] = {"present": present, "equal": equal}
    result["same_input_checks"] = checks
    if any(check["equal"] is False for check in checks.values()):
        result["reason"] = "same_input_prefix_mismatch"
        return result

    removed = [(int(j + 8), int(src + 8)) for j, src in
               np.argwhere((w0[8:126, 8:126] != 0) & (wd[8:126, 8:126] == 0))]
    incoming = {j: [src for receiver, src in removed if receiver == j] for j in HIDDEN}
    exclusions = Counter()

    def exclude(reason, **details):
        exclusions[reason] += 1
        result["exclusion_details"].append({"reason": reason, **details})

    candidates = []
    for output_tick, column in np.argwhere(a["dense_spikes"][w, :, 126:] !=
                                         b["dense_spikes"][w, :, 126:]):
        output_tick, output = int(output_tick), int(column + 126)
        k = output_tick - 1
        event = {"window": w, "tick": k, "output": output}
        if not 1 <= k <= 18:
            exclude("restoration_tick_out_of_range", **event)
            continue
        changed = [j for j in HIDDEN if a["dense_spikes"][w, k, j] != b["dense_spikes"][w, k, j]]
        if not changed:
            exclude("no_changed_hidden_parent", **event)
        for j in changed:
            if wd[output, j] == 0:
                exclude("no_retained_output_edge", **event, target=j)
                continue
            if not incoming[j]:
                exclude("no_removed_hh_input", **event, target=j)
            for src in incoming[j]:
                if not b["dense_spikes"][w, k - 1, src]:
                    exclude("source_inactive", **event, target=j, source=src)
                    continue
                restored = float(b["dense_v_pre"][w, k, j]) + float(w0[j, src])
                original_spike = bool(a["dense_spikes"][w, k, j])
                deleted_spike = bool(b["dense_spikes"][w, k, j])
                if (restored >= THRESHOLD) != original_spike or original_spike == deleted_spike:
                    exclude("single_edge_does_not_restore_original_spike", **event, target=j, source=src)
                    continue
                candidates.append((w, k, output, j, src))
    candidates.sort()
    result.update(candidate_count=len(candidates), unselected_candidate_count=max(0, len(candidates) - 1),
                  unselected_candidates=[list(candidate) for candidate in candidates[1:]],
                  exclusions=dict(sorted(exclusions.items())))
    if not candidates:
        result["reason"] = "no_eligible_route_in_selection_window"
        return result

    w, k, output, target, src = candidates[0]
    spec = {"anchor_window": w, "tick": k, "output": output, "output_tick": k + 1,
            "target": target, "restore": [target, src], "matched": None, "late_tick": None}
    matching = _matched_control(b, wd, w0, signs, removed, spec)
    if matching["available"]:
        spec["matched"] = matching["selected"]["edge"].copy()
    late_ticks = list(range(k + 1, min(k + 4, 18) + 1))
    active = [bool(b["dense_spikes"][w, late - 1, src]) for late in late_ticks]
    spec["late_tick"] = next((late for late, fired in zip(late_ticks, active) if fired), None)
    pre = float(b["dense_v_pre"][w, k, target])
    q = float(w0[target, src])
    local = {"original_pre": float(a["dense_v_pre"][w, k, target]), "deleted_pre": pre,
             "original_spike": bool(a["dense_spikes"][w, k, target]),
             "deleted_spike": bool(b["dense_spikes"][w, k, target]),
             "restored_current": q, "restored_pre": pre + q, "restored_spike": bool(pre + q >= THRESHOLD),
             "output_edge_weight": float(wd[output, target]),
             "next_output_current_delta": float(wd[output, target]) *
                 (int(pre + q >= THRESHOLD) - int(b["dense_spikes"][w, k, target]))}
    result.update(eligible=True, reason="selected", spec=spec, matching=matching,
                  late_control={"available": spec["late_tick"] is not None,
                                "reason": "selected" if spec["late_tick"] is not None else "no_active_late_source",
                                "edge": [target, src], "searched_ticks": late_ticks,
                                "source_active": active, "tick": spec["late_tick"]},
                  local_prediction=local, target_ledger=_ledger(a, b, w0, wd, w, k, target, signs))
    return result
