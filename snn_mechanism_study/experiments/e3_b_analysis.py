"""Read-only E3-B mechanism diagnostics, with independent raw-array checks."""

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, read_json, sha256, verify_unit, seal,
)
from snn_mechanism_study.experiments.e0_m1.full_io import write_csv
from snn_mechanism_study.experiments.e3_m1.io import write_json

SOURCE = STUDY / "results/E3_B_M1_pilot_20261026T013102_04e6c2"


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def first(mask):
    items = np.flatnonzero(np.asarray(mask).reshape(-1))
    return None if not len(items) else int(items[0]) + 1


def aggregate(rows):
    flags = ("local_first_changed", "target_any_spike_changed", "downstream_changed", "output_current_changed",
             "output_spike_changed", "output_count_changed", "action_changed", "action_tie_1_to_0")
    return {"n": len(rows), **{key: sum(r[key] for r in rows) for key in flags}}


def main():
    root = SOURCE
    state, plan, manifest = (read_json(root / name) for name in ("progress.json", "plan.json", "manifest.json"))
    if state["status"] != "pilot_completed" or state["completed_branches"] != 584:
        raise ValueError("Requires the completed pilot")
    if sha256(root / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Source plan differs")
    sources = {}

    def track(path, expected=None):
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError("Source integrity failure: " + str(path))
        sources[path.relative_to(PROJECT).as_posix()] = actual

    for name in ("progress.json", "plan.json", "manifest.json"):
        track(root / name)
    for rel, expected in manifest["source_sha256"].items():
        track(PROJECT / rel, expected)
        track(root / "execution_sources" / rel, expected)
    for rel, entry in plan["source_inputs"].items():
        track(root / rel, entry["sha256"])
        track(PROJECT / entry["source"], entry["sha256"])
    for category in ("audit", "analysis"):
        folder = root / state[category]
        receipt = verify_unit(folder)
        for name in (*receipt["files"], "completion.json"):
            track(folder / name)
    audit = read_json(root / state["audit"] / "audit.json")
    if not audit["passed"]:
        raise ValueError("Original audit failed")
    contexts = {}
    for aid, links in plan["input_links"].items():
        contexts[aid] = (arrays(root / links["baseline"] / "trajectory.npz"),
                         arrays(root / links["network"] / "network.npz")["weights"])
    rows, first_hops, late_ticks, windows = [], [], [], []
    response_vectors, local_sequences = {}, {}
    raw_by_case = {}
    max_current_error, first_hop_checks, sham_checks = 0., 0, 0
    for case in plan["cases"]:
        entry = audit["branches"][case["id"]]
        unit = root / entry["unit"]
        track(unit / "completion.json", entry["sha256"])
        receipt = verify_unit(unit)
        for name, expected in receipt["files"].items():
            track(unit / name, expected)
        if read_json(unit / "case.json") != case:
            raise ValueError("Case identity changed")
        data, metrics = arrays(unit / "trajectory.npz"), read_json(unit / "metrics.json")
        base, weights = contexts[case["anchor_id"]]
        np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
        np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
        np.testing.assert_array_equal(data["dense_spikes"], data["dense_v_pre"] >= 0.4)
        np.testing.assert_array_equal(data["observations"], base["observations"])
        spike_delta = data["dense_spikes"].astype(np.int16) - base["dense_spikes"].astype(np.int16)
        previous_delta = np.zeros_like(spike_delta)
        previous_delta[:, 1:] = spike_delta[:, :-1]
        np.testing.assert_array_equal(np.unique(np.abs(weights[weights != 0])), [0.6])
        # Count signed events exactly; floating subtraction alone can contain rounding noise.
        current_events = previous_delta @ np.sign(weights[-2:]).astype(np.int16).T
        current_delta = data["dense_synaptic"][..., -2:] - base["dense_synaptic"][..., -2:]
        current_error = float(np.max(np.abs(current_delta - 0.6 * current_events)))
        max_current_error = max(max_current_error, current_error)
        if current_error > 1e-12:
            raise ValueError("Output current accounting failed")
        if case["is_sham"]:
            for name in ("counts", "actions", "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes"):
                np.testing.assert_array_equal(data[name], base[name])
            sham_checks += 1
            continue
        op = case["operation"]
        target, phase = op["target"], op["phase"]
        target_info = next(x for x in plan["target_selection"][case["anchor_id"]]["targets"] if x["neuron"] == target)
        other = np.ones(128, dtype=bool); other[target] = False
        action_mask = data["actions"] != base["actions"]
        output_counts = data["counts"][:, -2:] - base["counts"][:, -2:]
        local_changed = bool(spike_delta[0, phase - 1, target])
        downstream = bool(np.any(spike_delta[..., other]))
        output_changed = bool(np.any(spike_delta[..., -2:]))
        count_changed = bool(np.any(output_counts))
        action_changed = bool(action_mask.any())
        for key, actual in (("local_event_changed", local_changed), ("downstream_spike_changed", downstream),
                            ("output_spike_changed", output_changed), ("output_count_changed", count_changed),
                            ("action_changed", action_changed)):
            if metrics[key] != actual:
                raise ValueError("Independent metric check failed: " + key)
        all_ties = action_changed and all(base["actions"][wi] == 1 and data["actions"][wi] == 0 and
            data["counts"][wi, -2] == data["counts"][wi, -1] for wi in np.flatnonzero(action_mask))
        row = {"case_id": case["id"], "anchor_id": case["anchor_id"], "network_seed": case["network_seed"],
               "arm": op["arm"], "phase": phase, "target": target, "type": target_info["type"],
               "pair_id": case["pair_id"], "direct": target_info["direct_output0"] or target_info["direct_output1"],
               "delta_v": op["delta_v"], "local_first_changed": local_changed,
               "target_any_spike_changed": bool(spike_delta[..., target].any()),
               "downstream_changed": downstream, "output_current_changed": bool(current_events.any()),
               "first_output_current_tick": first(current_events.any(axis=2)),
               "output_spike_changed": output_changed, "output_count_changed": count_changed,
               "output_spike_differences": int(np.count_nonzero(spike_delta[..., -2:])),
               "first_output_spike_tick": first(np.any(spike_delta[..., -2:] != 0, axis=2)),
               "action_changed": action_changed, "first_action_window": first(action_mask),
               "action_tie_1_to_0": all_ties,
               "target_later_spike_changes": int(np.count_nonzero(spike_delta.reshape(120,128)[phase:, target])),
               "output_count_delta": output_counts.tolist(),
               "baseline_pre": float(base["dense_v_pre"][0, phase-1, target]),
               "target_post_delta": float(data["dense_v_post"][0, phase-1, target] - base["dense_v_post"][0, phase-1, target])}
        rows.append(row)
        response_vectors[case["id"]] = output_counts.tolist()
        local_sequences[case["id"]] = spike_delta[..., target].tolist()
        raw_by_case[case["id"]] = row
        for wi in range(6):
            windows.append({"case_id": case["id"], "window": wi+1,
                            "baseline_counts": base["counts"][wi, -2:].tolist(), "counts": data["counts"][wi, -2:].tolist(),
                            "baseline_action": int(base["actions"][wi]), "action": int(data["actions"][wi])})
        if op["arm"] == "aligned":
            ds = int(spike_delta[0, phase-1, target])
            prediction = base["dense_v_pre"][0, phase, -2:] + weights[-2:, target] * ds
            np.testing.assert_allclose(data["dense_v_pre"][0, phase, -2:], prediction, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(data["dense_spikes"][0, phase, -2:], prediction >= 0.4)
            first_hop_checks += 2
            first_hops.append({"case_id": case["id"], "network_seed": case["network_seed"], "target": target,
                              "phase": phase, "direct": row["direct"], "type": row["type"],
                              "target_spike_delta": ds, "output_weights": weights[-2:,target].tolist(),
                              "baseline_next_pre": base["dense_v_pre"][0,phase,-2:].tolist(),
                              "predicted_next_pre": prediction.tolist(),
                              "actual_next_pre": data["dense_v_pre"][0,phase,-2:].tolist(),
                              "next_output_spike_delta": spike_delta[0,phase,-2:].tolist(),
                              "first_output_current_tick": row["first_output_current_tick"],
                              "output_count_changed": count_changed, "action_changed": action_changed})
        if phase == 15 and action_changed:
            for flat in range(14,26):
                wi, ti = divmod(flat,20)
                late_ticks.append({"case_id": case["id"], "flat_tick": flat+1, "window": wi+1, "tick": ti+1,
                                   "target_pre": float(data["dense_v_pre"][wi,ti,target]),
                                   "baseline_target_pre": float(base["dense_v_pre"][wi,ti,target]),
                                   "target_post": float(data["dense_v_post"][wi,ti,target]),
                                   "baseline_target_post": float(base["dense_v_post"][wi,ti,target]),
                                   "output_pre": data["dense_v_pre"][wi,ti,-2:].tolist(),
                                   "baseline_output_pre": base["dense_v_pre"][wi,ti,-2:].tolist(),
                                   "output_spikes": data["dense_spikes"][wi,ti,-2:].tolist(),
                                   "baseline_output_spikes": base["dense_spikes"][wi,ti,-2:].tolist()})
    pairs = []
    for aid, selection in plan["target_selection"].items():
        for pair in selection["pairs"]:
            ids = [f"{aid}_h{pair[key]:03d}_p03_aligned" for key in ("direct_target", "indirect_target")]
            a,b = [raw_by_case[key] for key in ids]
            if not (a["baseline_pre"] == b["baseline_pre"] and a["target_post_delta"] == b["target_post_delta"] and
                    a["local_first_changed"] and b["local_first_changed"]):
                raise ValueError("P3 local matching changed")
            pairs.append({"anchor_id": aid, "network_seed": a["network_seed"], "pair_id": pair["pair_id"],
                          "direct_target": a["target"], "indirect_target": b["target"],
                          "output_response_different": response_vectors[ids[0]] != response_vectors[ids[1]],
                          "target_full_spike_delta_same": local_sequences[ids[0]] == local_sequences[ids[1]],
                          "direct_output_delta": response_vectors[ids[0]], "indirect_output_delta": response_vectors[ids[1]],
                          "direct_action_changed": a["action_changed"], "indirect_action_changed": b["action_changed"]})
    aligned = [r for r in rows if r["arm"] == "aligned"]
    summary = {"scope": "posthoc descriptive diagnostics of completed development pilot; no new simulation",
               "conditions": 576, "shams_checked": sham_checks, "mother_networks": 4,
               "independent_raw_metrics_checked": len(rows), "first_hop_output_channels_checked": first_hop_checks,
               "current_identity_max_error": max_current_error, "all_conditions": aggregate(rows),
               "initial_vs_downstream": [{"local": a, "downstream": b, "n": sum(r["local_first_changed"]==a and r["downstream_changed"]==b for r in rows)} for a in (False,True) for b in (False,True)],
               "aligned_by_phase": [{"phase": ph, **aggregate([r for r in aligned if r["phase"]==ph])} for ph in (3,15)],
               "p3_position_pairs": len(pairs), "p3_different_output_pairs": sum(p["output_response_different"] for p in pairs),
               "p3_full_target_spike_sequence_equal_pairs": sum(p["target_full_spike_delta_same"] for p in pairs),
               "output_effect_unique_target_phase": len({(r["network_seed"],r["target"],r["phase"]) for r in rows if r["output_count_changed"]}),
               "all_output_changes_single_spike": all(r["output_spike_differences"]==1 for r in rows if r["output_count_changed"]),
               "all_action_changes_tie_1_to_0": all(r["action_tie_1_to_0"] for r in rows if r["action_changed"]),
               "simulation_branches": 0, "predictors_fitted": 0, "closed_loop": 0}
    out = STUDY / "results" / ("E3_B_M1_mechanism_analysis_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    out.mkdir()
    for name, table in (("all_conditions",rows),("first_hop_checks",first_hops),("p3_position_pairs",pairs),
                        ("readout_windows",windows),("late_case_ticks",late_ticks)):
        write_csv(out / (name + ".csv"), table)
    write_json(out / "summary.json", summary)
    write_json(out / "sources_before.json", sources)
    for relative, expected in sources.items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Source changed during analysis")
    write_json(out / "checks.json", {"passed": True, "source_files": len(sources), "source_unchanged": True,
               "raw_metric_checks": 576, "shams": 8, "first_hop_channel_checks": first_hop_checks,
               "source_run": root.relative_to(PROJECT).as_posix(), "source_manifest_sha256": sha256(root/"manifest.json"),
               "source_audit_sha256": sha256(root/state["audit"]/"completion.json"),
               "source_analysis_sha256": sha256(root/state["analysis"]/"completion.json"),
               "python": sys.version, "numpy": np.__version__})
    shutil.copy2(__file__, out / "analysis_source.py")
    seal(out)
    print(out.as_posix(), flush=True)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
