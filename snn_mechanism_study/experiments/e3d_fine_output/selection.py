"""Discrete, nonmonotonicity-aware selection from original-network scans only."""

from .storage import np, read, complete, arrays, save_unit, receipt, now, case, SOURCE
from .kernel import operation


def neighborhood(changed):
    assert len(changed) == 33 and not changed[0]
    indices = [j for j in range(1, 33) if changed[j]]
    critical = indices[0] if indices else None
    selected = sorted({max(0, critical - 1), critical, min(32, critical + 1)} - {0}) if critical is not None else [8, 16, 32]
    return {"critical_index": critical, "critical_amplitude": critical / 40. if critical else None,
        "selected_indices": selected, "all_changed_indices": indices,
        "nonmonotonic_return": any(changed[j - 1] and not changed[j] for j in range(2, 33)),
        "no_transition_fallback": critical is None, "grid_resolution": .025,
        "unmeasured_continuous_boundary": True}


def scan_row(c, data, base):
    t = c["operation"]["duration"]
    diff = data["actions"] != base["actions"]
    delta = data["counts"] - base["counts"]
    pre = data["dense_v_pre"] - base["dense_v_pre"]
    return {"case_id": c["id"], "anchor_id": c["anchor_id"], "variant_id": c["variant_id"],
        "network_seed": c["network_seed"], "dose": c["dose"], "replicate": c["replicate"], **c["operation"],
        "exposed_action_changed": bool(diff[:t].any()), "all20_action_changed": bool(diff.any()),
        "first_action_difference": int(np.flatnonzero(diff)[0] + 1) if diff.any() else None,
        "exposed_action_signature": data["actions"][:t].tolist(), "actions_first20": data["actions"].tolist(),
        "count_increment": delta.tolist(), "counts": data["counts"].tolist(),
        "exposed_count_increment_l1": int(np.abs(delta[:t]).sum()),
        "output_pre_change_mae": float(np.abs(pre).mean()), "output_pre_change_peak": float(np.abs(pre).max()),
        "output_event_changes": int(np.count_nonzero(data["dense_spikes"] != base["dense_spikes"])),
        "output_release_v": data["window_final_v"][t - 1].tolist()}


def build_selection(root, rows):
    p = read(root / "scan/plan.json")
    variants = read(root / "structures.json")
    lookup = {(r["anchor_id"], r["variant_id"], r["direction"], r["duration"], r["index"]): r for r in rows if r["index"]}
    cases, boundaries = [], []
    for a in p["anchors"]:
        vs = [v for v in variants if v["network_seed"] == a["network_seed"]]
        zero = next(v for v in vs if not v["dose"])
        cases.extend(case(a, v, operation(), "closed_loop") for v in vs)
        for direction in (0, 1):
            for duration in (1, 3):
                original = neighborhood([False] + [lookup[a["id"], zero["id"], direction, duration, j]["exposed_action_changed"] for j in range(1, 33)])
                for v in vs:
                    local = neighborhood([False] + [lookup[a["id"], v["id"], direction, duration, j]["exposed_action_changed"] for j in range(1, 33)])
                    boundaries.append({"anchor_id": a["id"], "network_seed": a["network_seed"], "variant_id": v["id"], "dose": v["dose"],
                        "replicate": v["replicate"], "direction": direction, "duration": duration, **local,
                        "closed_selected_indices_from_original": original["selected_indices"], "selection_uses_lesion_outcomes": False})
                    cases.extend(case(a, v, operation(j, direction, duration), "closed_loop") for j in original["selected_indices"])
    cases.sort(key=lambda c: (bool(c["operation"]["index"]), c["id"]))
    assert len(cases) <= 1040 and len(cases) == len({c["id"] for c in cases})
    assert sum(c["operation"]["index"] == 0 for c in cases) == 80
    return {"phase": "closed", "anchors": p["anchors"], "cases": cases, "new_training": 0,
            "independent_confirmation": False, "source_root": str(SOURCE), "chosen_before_new_closed_truth": True}, boundaries
