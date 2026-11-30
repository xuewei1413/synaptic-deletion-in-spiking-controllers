"""Predeclared background allocation and outcome-blind matched controls."""

import hashlib
import numpy as np
from ..e5b_path_timing.model import operation
from ..e5_predictive_correction.policy import types


def reserve(anchors, old_groups):
    old = {g["source_anchor_id"] for g in old_groups}
    selected = []
    for a in sorted(anchors, key=lambda a: (a["network_seed"], a["id"])):
        variant = f"n{a['network_seed']}_s20r1" if a["id"] in old else f"n{a['network_seed']}_s20r2"
        selected.append({"id": f"c{len(selected):02d}", "network_seed": a["network_seed"],
            "source_anchor_id": a["id"], "variant_id": variant, "elapsed_steps": a["completed_environment_steps"],
            "episode_seed": a["episode_seed"], "holdout_type": "new_e5_background" if a["id"] in old else "new_e5_start",
            "targets": []})
    assert len(selected) == 16 and len(old) == 8
    assert all(not any(g["source_anchor_id"] == s["source_anchor_id"] and g["variant_id"] == s["variant_id"]
                       for g in old_groups) for s in selected)
    return selected


def tie(group_id, target):
    return hashlib.sha256(f"E5C-20261030:{group_id}:{target}".encode("ascii")).hexdigest()


def controls(group_id, wd, base, selected):
    if selected["target"] is None:
        return [], {"not_applicable": "selected_zero_budget"}
    w, k, h, delta = (selected[x] for x in ("window", "tick", "target", "delta"))
    signs = types(wd)
    gap = abs(float(base["dense_v_pre"][w, k, h]) - .4)
    pool = [j for j in range(8, 126) if j != h and signs[j] == signs[h] and np.any(wd[126:, j])]
    pool.sort(key=lambda j: (float(np.abs(wd[126:, j] - wd[126:, h]).sum()),
        abs(abs(float(base["dense_v_pre"][w, k, j]) - .4) - gap), tie(group_id, j)))
    result, metadata = [], {"selected": selected}
    if pool:
        j = pool[0]
        metadata["position"] = {"available": True, "source_type": int(signs[j]),
            "output_column_l1_difference": float(np.abs(wd[126:, j] - wd[126:, h]).sum()),
            "threshold_gap_difference": abs(abs(float(base["dense_v_pre"][w, k, j]) - .4) - gap)}
        result.append({"label": "position_control", "operation": operation(w, j, delta, k)})
    else:
        metadata["position"] = {"available": False, "reason": "no_other_same_type_direct_output_source"}
    n = min(20, len(base["actions"]))
    if n > 1:
        new_w = (w + 5) % n
        if new_w == w:
            new_w = (w + 1) % n
        result.append({"label": "timing_control", "operation": operation(new_w, h, delta, k)})
        metadata["timing"] = {"available": True, "original_window": w, "control_window": new_w}
    else:
        metadata["timing"] = {"available": False, "reason": "only_one_predicted_window"}
    result.append({"label": "reverse_control", "operation": operation(w, h, -delta, k)})
    return result, metadata


def merge_cases(cases):
    unique = {}
    for c in cases:
        if c["id"] not in unique:
            unique[c["id"]] = {**c, "roles": sorted(set(c.get("roles", [c["role"]])))}
        else:
            old = unique[c["id"]]
            assert old["operation"] == c["operation"] and old["group_id"] == c["group_id"]
            old["roles"] = sorted(set(old["roles"]) | set(c.get("roles", [c["role"]])))
    return sorted(unique.values(), key=lambda c: c["id"])
