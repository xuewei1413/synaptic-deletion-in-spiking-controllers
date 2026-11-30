"""Audit all saved branches and summarize the complete fixed-input grid."""

from collections import Counter, defaultdict
from itertools import product
from snn_mechanism_study.experiments.e1_m1.common import (
    np, read_json, complete_unit, new_unit, seal, sha256,
)
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import RAYS, LABELS, MAGNITUDES, PHASES
from .metrics import check_and_measure, CORE
from .storage import load_context


def aggregate(rows):
    return {"n": len(rows), "spike_changed": sum(r["spike_changed"] for r in rows),
            "count_changed": sum(r["count_changed"] for r in rows),
            "action_changed": sum(r["action_changed"] for r in rows),
            "first_window_action_changed": sum(r["first_window_action_changed"] for r in rows),
            "promoted_conditions": sum(r["promoted_spikes"] > 0 for r in rows),
            "suppressed_conditions": sum(r["suppressed_spikes"] > 0 for r in rows),
            "first_action_0_to_1": sum(r["baseline_action"] == 0 and r["action"] == 1 for r in rows),
            "first_action_1_to_0": sum(r["baseline_action"] == 1 and r["action"] == 0 for r in rows),
            "states": dict(Counter(r["state"] for r in rows)),
            "max_injection_error": max((r["injection_max_error"] for r in rows), default=0)}


def audit_and_analyze(root, plan):
    existing = complete_unit(root / "analysis")
    if existing is not None:
        return existing
    branches, summaries, windows, events = {}, [], [], []
    for case in plan["cases"]:
        unit = complete_unit(root / "branches" / case["id"])
        if unit is None:
            raise ValueError("Analysis requires all branches")
        op = next(o for o in plan["operations"] if o["id"] == case["operation_id"])
        with np.load(unit / "trajectory.npz", allow_pickle=False) as saved:
            data = {k: saved[k] for k in saved.files}
        _, _, _, original = load_context(root, case["anchor_id"])
        metrics = check_and_measure(data, original, op)
        if metrics != read_json(unit / "metrics.json"):
            raise ValueError("Saved metrics differ")
        refs = read_json(unit / "references.json")
        if not case["is_sham"]:
            target = root / refs["matched_sham_unit"]
            if sha256(target / "completion.json") != refs["matched_sham_completion_sha256"]:
                raise ValueError("Matched sham changed")
        branches[case["id"]] = {"unit": unit.relative_to(root).as_posix(), "completion_sha256": sha256(unit / "completion.json")}
        entry = {**case, "phase": op["phase"], "ray": op["ray"], "magnitude": op["magnitude"],
                 "threshold_normalized_length": op["threshold_normalized_length"], **metrics}
        summaries.append(entry)
        for wi in range(6):
            a, b = data["counts"][wi, -2:], original["counts"][wi, -2:]
            windows.append({"case_id": case["id"], "network_seed": case["network_seed"], "phase": op["phase"],
                            "ray": op["ray"], "magnitude": op["magnitude"], "window": wi + 1,
                            "count0": int(a[0]), "count1": int(a[1]), "baseline_count0": int(b[0]), "baseline_count1": int(b[1]),
                            "margin": int(a[0] - a[1]), "baseline_margin": int(b[0] - b[1]),
                            "action": int(data["actions"][wi]), "baseline_action": int(original["actions"][wi]),
                            "is_sham": case["is_sham"]})
            for ti, channel in product(range(20), range(2)):
                neuron = 126 + channel
                events.append({"case_id": case["id"], "window": wi + 1, "tick": ti + 1, "channel": channel,
                               "v_pre": float(data["dense_v_pre"][wi, ti, neuron]),
                               "baseline_v_pre": float(original["dense_v_pre"][wi, ti, neuron]),
                               "v_post": float(data["dense_v_post"][wi, ti, neuron]),
                               "baseline_v_post": float(original["dense_v_post"][wi, ti, neuron]),
                               "spike": bool(data["dense_spikes"][wi, ti, neuron]),
                               "baseline_spike": bool(original["dense_spikes"][wi, ti, neuron]),
                               "prefix_count": int(data["dense_counts_after"][wi, ti, neuron]),
                               "baseline_prefix_count": int(original["dense_counts_after"][wi, ti, neuron])})
    audit = complete_unit(root / "audit")
    if audit is None:
        audit = new_unit(root / "audit")
        write_json(audit / "audit.json", {"passed": True, "branches": branches, "branch_count": 264,
                   "shams": 8, "treatments": 256, "environment_advanced": False,
                   "max_injection_error": max(r["injection_max_error"] for r in summaries)})
        seal(audit)
    unit = new_unit(root / "analysis")
    write_csv(unit / "all_conditions.csv", summaries)
    write_csv(unit / "readout_windows.csv", windows)
    write_csv(unit / "output_ticks.csv", events)
    treated = [r for r in summaries if not r["is_sham"]]
    grids = {}
    for column, values in (("ray", RAYS), ("network_seed", sorted({r["network_seed"] for r in treated})),
                           ("phase", PHASES), ("magnitude", MAGNITUDES)):
        table = [{column: value, **aggregate([r for r in treated if r[column] == value])} for value in values]
        write_csv(unit / ("by_" + column + ".csv"), table)
        grids[column] = table
    by_condition = [{"network_seed": seed, "phase": p, "ray": ray,
                     **aggregate([r for r in treated if r["network_seed"] == seed and r["phase"] == p and r["ray"] == ray])}
                    for seed, p, ray in product(sorted({r["network_seed"] for r in treated}), PHASES, RAYS)]
    write_csv(unit / "by_network_phase_direction.csv", by_condition)
    curves = []
    for seed, p, ray in product(sorted({r["network_seed"] for r in treated}), PHASES, RAYS):
        group = sorted([r for r in treated if (r["network_seed"], r["phase"], r["ray"]) == (seed, p, ray)], key=lambda r: r["magnitude"])
        assert [r["magnitude"] for r in group] == list(MAGNITUDES)
        curves.append({"network_seed": seed, "phase": p, "ray": ray,
                       "state_pattern": "".join(r["state"] for r in group),
                       "first_window_margins": [r["count0"] - r["count1"] for r in group],
                       "delta_margins": [r["delta_margin"] for r in group],
                       "first_tested_action_change": next((r["magnitude"] for r in group if r["action_changed"]), None),
                       "action_change_pattern": "".join("T" if r["action_changed"] else "F" for r in group)})
    write_csv(unit / "four_point_curves.csv", curves)
    result = aggregate(treated)
    result.update(shams=8, branches=264, windows_saved=len(windows), output_channel_ticks_saved=len(events),
                  mother_networks=4, anchors=4, closed_loop_branches=0, predictors_fitted=0,
                  audit_completion_sha256=sha256(audit / "completion.json"),
                  by_direction=grids["ray"], by_phase=grids["phase"], by_magnitude=grids["magnitude"], by_network=grids["network_seed"])
    result["coverage"] = {"promoted": result["promoted_conditions"] > 0, "suppressed": result["suppressed_conditions"] > 0,
                          "count_changed_action_same": result["states"].get("C", 0) > 0,
                          "first_action_0_to_1": result["first_action_0_to_1"] > 0,
                          "first_action_1_to_0": result["first_action_1_to_0"] > 0}
    write_json(unit / "summary.json", result)
    seal(unit)
    return unit
