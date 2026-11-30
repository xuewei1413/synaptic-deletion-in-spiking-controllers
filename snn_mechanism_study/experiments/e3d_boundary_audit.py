"""Read-only ledger of E3-D failure brackets; no simulation or new truth."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import unittest
from .e3d_fine_output.storage import (np, read, sha, complete, arrays, save_unit, receipt,
    verify, pin, full_context, SOURCE, STUDY)

ROOT = STUDY / "results/E3D_M1_fine_output_20261029T063448_f5c2ab"
FIELDS = ("actions", "counts", "start_v", "dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic",
          "output_delta", "observations", "environment_state_after", "terminated")


def difference(a, b):
    n = min(len(a), len(b))
    bad = np.argwhere(a[:n] != b[:n])
    return tuple(map(int, bad[0])) if len(bad) else None


def affine_event(initial, incoming, common_spikes, sign, tick):
    intercept, slope = float(initial), 0.
    for t in range(tick + 1):
        intercept = .8 * intercept + float(incoming[t])
        slope = .8 * slope + (sign if t < 3 else 0.)
        if t < tick and common_spikes[t]:
            intercept, slope = 0., 0.
    assert slope != 0
    return intercept, slope, (.4 - intercept) / slope


def state_terms(a, b, w0, wd, wi, tick, node):
    sa = a["dense_spikes"][wi, tick - 1].astype(float) if tick else np.zeros(128)
    sb = b["dense_spikes"][wi, tick - 1].astype(float) if tick else np.zeros(128)
    va = a["dense_v_post"][wi, tick - 1, node] if tick else a["start_v"][wi, node]
    vb = b["dense_v_post"][wi, tick - 1, node] if tick else b["start_v"][wi, node]
    memory = float(.8 * (vb - va))
    activity = float(w0[node] @ (sb - sa))
    deleted = (wd[node] - w0[node]) * sb
    deletion = float(deleted.sum())
    actual = float(b["dense_v_pre"][wi, tick, node] - a["dense_v_pre"][wi, tick, node])
    assert node >= 8
    intervention = float(b["output_delta"][wi, tick, node - 126] - a["output_delta"][wi, tick, node - 126]) if node >= 126 else 0.
    residual = actual - memory - activity - deletion - intervention
    assert abs(residual) <= 1e-12
    return {"neuron": node, "window": wi + 1, "tick": tick + 1, "pre_original": float(a["dense_v_pre"][wi, tick, node]),
        "pre_lesion": float(b["dense_v_pre"][wi, tick, node]), "actual_pre_difference": actual, "memory_term": memory,
        "presynaptic_activity_term": activity, "removed_edge_term": deletion, "intervention_term": intervention,
        "residual": residual, "active_deleted_edges": [{"source": int(s), "target": node, "old_weight": float(w0[node, s]),
            "source_spikes": [int(sa[s]), int(sb[s])]} for s in np.flatnonzero(deleted)]}


def audit(root=ROOT):
    target = root / "boundary_audit"
    if complete(target):
        raise AssertionError("Boundary audit is already sealed; read its results")
    verify(root, historical=True)
    pins = {str(root / "manifest.json"): sha(root / "manifest.json"), str(Path(__file__)): sha(__file__)}
    for phase in ("calibration", "scan", "closed"):
        pin(complete(root / phase / "delivery"), pins)
    pin(complete(root / "delivery"), pins)
    closed = complete(root / "closed/analysis")
    pin(closed, pins)
    selected = complete(root / "selection")
    pin(selected, pins)
    rows = read(closed / "rows.json")
    neighborhoods = read(closed / "behavior_neighborhoods.json")
    boundaries = read(selected / "boundaries.json")
    plan = read(root / "scan/plan.json")
    pins[str(root / "scan/plan.json")] = sha(root / "scan/plan.json")
    anchors = {a["id"]: a for a in plan["anchors"]}
    lookup = {(r["anchor_id"], r["variant_id"], r["direction"], r["duration"], r["index"]): r for r in rows}

    @lru_cache(maxsize=4)
    def record(cid):
        unit = complete(root / "closed/branches" / cid)
        pin(unit, pins)
        with np.load(unit / "curves.npz", allow_pickle=False) as z:
            return {k: z[k] for k in FIELDS}

    cases, high_ids = [], set()
    for b in neighborhoods:
        for low_amp, high_amp in b["adjacent_new_failure_brackets"]:
            aid, vid, direction, duration = b["anchor_id"], b["variant_id"], b["direction"], b["duration"]
            lo, hi = round(low_amp * 40), round(high_amp * 40)
            lr, hr = (lookup[aid, vid, direction, duration, j] for j in (lo, hi))
            zr = next(r for r in rows if r["anchor_id"] == aid and r["variant_id"] == vid and not r["index"])
            low, high, zero = (record(r["case_id"]) for r in (lr, hr, zr))
            assert not lr["physical_failure"] and hr["new_operation_failure"] and not zr["physical_failure"]
            np.testing.assert_array_equal(low["actions"], zero["actions"])
            np.testing.assert_array_equal(low["environment_state_after"], zero["environment_state_after"])
            np.testing.assert_array_equal(low["dense_v_pre"][0, :, :126], high["dense_v_pre"][0, :, :126])
            event = difference(low["dense_spikes"], high["dense_spikes"])
            assert event and event[0] == 0 and event[2] in (126, 127)
            wi, tick, node = event
            np.testing.assert_array_equal(low["dense_spikes"][0, :tick], high["dense_spikes"][0, :tick])
            np.testing.assert_array_equal(low["dense_synaptic"][0], high["dense_synaptic"][0])
            sign = 1 if node == 126 + direction else -1
            intercept, slope, critical = affine_event(low["start_v"][0, node], low["dense_synaptic"][0, :, node], low["dense_spikes"][0, :, node], sign, tick)
            actual_pre = [float(d["dense_v_pre"][0, tick, node]) for d in (low, high)]
            residual = max(abs(u - (intercept + slope * amp)) for u, amp in zip(actual_pre, (low_amp, high_amp)))
            assert residual <= 1e-12 and low_amp <= critical <= high_amp
            count0, count1 = low["counts"][0, -2:], high["counts"][0, -2:]
            assert np.abs(count1 - count0).sum() == 1
            assert difference(low["actions"], high["actions"])[0] == 0
            _, _, _, env, _ = full_context(root, aid, vid)
            end = high["environment_state_after"][-1]
            cart = bool(abs(end[0]) > env["parameters"]["x_threshold"])
            pole = bool(abs(end[2]) > env["parameters"]["theta_threshold_radians"])
            assert cart or pole
            next_row = lookup.get((aid, vid, direction, duration, hi + 1))
            plateau = None
            if next_row:
                higher = record(next_row["case_id"])
                plateau = {"next_index": hi + 1, "same_full_actions": bool(np.array_equal(high["actions"], higher["actions"])),
                    "same_full_output_spikes": bool(np.array_equal(high["dense_spikes"][:, :, -2:], higher["dense_spikes"][:, :, -2:])),
                    "same_lifetime": len(high["actions"]) == len(higher["actions"])}
            original_vid = vid.split("_")[0] + "_s00"
            ob = next(q for q in boundaries if q["anchor_id"] == aid and q["variant_id"] == original_vid and q["direction"] == direction and q["duration"] == duration)
            local = next(q for q in boundaries if q["anchor_id"] == aid and q["variant_id"] == vid and q["direction"] == direction and q["duration"] == duration)
            cases.append({"anchor_id": aid, "variant_id": vid, "network_seed": b["network_seed"], "direction": direction,
                "duration": duration, "completed_environment_steps": anchors[aid]["completed_environment_steps"],
                "state": anchors[aid]["state"], "low_case": lr["case_id"], "high_case": hr["case_id"],
                "low_amplitude": low_amp, "high_amplitude": high_amp, "baseline_windows": zr["windows"],
                "low_windows": lr["windows"], "high_windows": hr["windows"], "first_spike_difference": [1, tick + 1, node],
                "pre_values": actual_pre, "spikes": [int(d["dense_spikes"][0, tick, node]) for d in (low, high)],
                "affine_intercept": intercept, "affine_slope": slope, "conditional_spike_switch_amplitude": critical,
                "affine_residual": residual, "behavior_threshold_not_inferred_from_spike_formula": True,
                "counts_first_window": [count0.tolist(), count1.tolist()], "first_actions": [int(low["actions"][0]), int(high["actions"][0])],
                "first_window_output_event_differences": int(np.count_nonzero(low["dense_spikes"][0, :, -2:] != high["dense_spikes"][0, :, -2:])),
                "lower_full_actions_and_environment_equal_sham": True, "all_failure_after_release": hr["windows"] > duration,
                "terminal_mode": "cart_and_pole" if cart and pole else "cart" if cart else "pole", "final_environment_state": end.tolist(),
                "original_action_critical_index": ob["critical_index"], "local_action_critical_index": local["critical_index"], "higher_neighbor": plateau})
            high_ids.update(r["case_id"] for r in rows if r["anchor_id"] == aid and r["variant_id"] == vid and r["direction"] == direction and r["duration"] == duration and r["new_operation_failure"])

    contrasts = {(c["anchor_id"], c["variant_id"], c["direction"], c["duration"], round(c["high_amplitude"] * 40)) for c in cases if not c["variant_id"].endswith("_s00")}
    contrasts.add(("a09", "n261022102_s05r2", 0, 3, 7))
    cross = []
    for aid, vid, direction, duration, j in sorted(contrasts):
        ov = vid.split("_")[0] + "_s00"
        original, lesion = lookup[aid, ov, direction, duration, j], lookup[aid, vid, direction, duration, j]
        a, b = record(original["case_id"]), record(lesion["case_id"])
        event = difference(a["dense_spikes"][:, :, -2:], b["dense_spikes"][:, :, -2:])
        act = difference(a["actions"], b["actions"])
        proof = {"anchor_id": aid, "variant_id": vid, "direction": direction, "duration": duration, "index": j,
            "original_windows": original["windows"], "lesion_windows": lesion["windows"],
            "original_physical_failure": original["physical_failure"], "lesion_physical_failure": lesion["physical_failure"],
            "both_backgrounds_successful": not original["baseline_physical_failure"] and not lesion["baseline_physical_failure"],
            "same_exposure_output_spikes": bool(np.array_equal(a["dense_spikes"][:duration, :, -2:], b["dense_spikes"][:duration, :, -2:])),
            "same_exposure_actions": bool(np.array_equal(a["actions"][:duration], b["actions"][:duration])),
            "same_exposure_environment": bool(np.array_equal(a["environment_state_after"][:duration], b["environment_state_after"][:duration])),
            "first_action_difference": act[0] + 1 if act else None, "first_output_spike_difference": [event[0] + 1, event[1] + 1, event[2] + 126] if event else None}
        # Output release state is available without retaining another full trace in the cache.
        with np.load(complete(root / "closed/branches" / original["case_id"]) / "curves.npz", allow_pickle=False) as za, np.load(complete(root / "closed/branches" / lesion["case_id"]) / "curves.npz", allow_pickle=False) as zb:
            proof["same_release_output_state"] = bool(np.array_equal(za["window_final_v"][duration - 1, -2:], zb["window_final_v"][duration - 1, -2:]))
        if event:
            wi, tick, channel = event
            node = 126 + channel
            w0, wd = full_context(root, aid, ov)[0], full_context(root, aid, vid)[0]
            np.testing.assert_array_equal(w0[node], wd[node])
            np.testing.assert_array_equal(a["observations"][:wi + 1], b["observations"][:wi + 1])
            sa = a["dense_spikes"][wi, tick - 1].astype(float) if tick else np.zeros(128)
            sb = b["dense_spikes"][wi, tick - 1].astype(float) if tick else np.zeros(128)
            contributors = w0[node] * (sb - sa)
            output = state_terms(a, b, w0, wd, wi, tick, node)
            output["counts"] = [a["counts"][wi, -2:].tolist(), b["counts"][wi, -2:].tolist()]
            output["actions"] = [int(a["actions"][wi]), int(b["actions"][wi])]
            output["same_observations_through_event"] = True
            output["contributors"] = [{"node": int(s), "weight_to_output": float(w0[node, s]), "delta_current": float(contributors[s]),
                "source_spikes": [int(sa[s]), int(sb[s])],
                "hidden_ledger": state_terms(a, b, w0, wd, wi, tick - 1, int(s)) if tick and 8 <= s < 126 else None} for s in np.flatnonzero(contributors)]
            proof["first_output_event_ledger"] = output
        cross.append(proof)
    expected_fails = {r["case_id"] for r in rows if r["new_operation_failure"]}
    assert high_ids == expected_fails and len(cases) == 14 and len(expected_fails) == 28
    summary = {"brackets": 14, "network_count": len({c["network_seed"] for c in cases}), "anchor_count": len({c["anchor_id"] for c in cases}),
        "anchor_direction_duration_families": len({(c["anchor_id"], c["direction"], c["duration"]) for c in cases}),
        "all_28_new_failures_covered": True, "all_first_action_changes_in_window1": True,
        "terminal_modes": dict(Counter(c["terminal_mode"] for c in cases)),
        "all_lower_full_actions_equal_sham": True, "all_first_window_count_L1_changes_equal_1": True,
        "all_first_window_event_changes_equal_1": all(c["first_window_output_event_differences"] == 1 for c in cases),
        "higher_neighbor_same_complete_actions": sum(bool(c["higher_neighbor"] and c["higher_neighbor"]["same_full_actions"]) for c in cases),
        "same_local_and_original_action_critical_indices": sum(c["local_action_critical_index"] == c["original_action_critical_index"] for c in cases),
        "maximum_affine_residual": max(c["affine_residual"] for c in cases), "new_simulation_records": 0,
        "same_exposure_but_original_survives_lesion_fails": sum(p["both_backgrounds_successful"] and p["same_exposure_output_spikes"] and p["same_exposure_environment"] and p["same_release_output_state"] and not p["original_physical_failure"] and p["lesion_physical_failure"] for p in cross)}
    verify(root, historical=True)
    for file, digest in pins.items():
        assert sha(file) == digest, file
    unit = save_unit(target, {"summary.json": summary, "brackets.json": cases, "structure_contrasts.json": cross,
        "source_hashes.json": pins, "auditor_source.json": {"source": Path(__file__).read_text(encoding="utf-8")}})
    print(summary, flush=True)
    print(receipt(unit, root), flush=True)


class AuditTests(unittest.TestCase):
    def test_affine_accumulation(self):
        i, b, critical = affine_event(0., [0., 0., .6], [False, False, True], -1, 2)
        self.assertAlmostEqual(i, .6)
        self.assertAlmostEqual(b, -2.44)
        self.assertAlmostEqual(critical, .2 / 2.44)

    def test_reset_clears_affine_history(self):
        i, b, _ = affine_event(0., [0., 0., 1.2], [False, True, False], 1, 2)
        self.assertEqual(i, 1.2)
        self.assertEqual(b, 1.)

    def test_presynaptic_decomposition(self):
        w0, wd = np.asarray([.6, -.6, .6]), np.asarray([0., -.6, 0.])
        a, b = np.asarray([1., 1., 0.]), np.asarray([1., 0., 1.])
        self.assertAlmostEqual(float(wd @ b - w0 @ a), float(w0 @ (b - a) + (wd - w0) @ b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    audit(parser.parse_args().root.resolve())
