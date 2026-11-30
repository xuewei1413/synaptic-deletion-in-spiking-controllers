"""Read-only synthesis of frozen structure, response and outcome records."""

import argparse
from collections import Counter, defaultdict, deque
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
RESULTS = STUDY / "results"
AUDIT = RESULTS / "E3C_M1_formula_audit_20261026T074929_dc066c"
LESION = RESULTS / "E2_M1_lesion_pilot_prepared_20261023T015614_f020ad"
OUTPUT = RESULTS / "M1_robustness_mechanism_synthesis_20261106_v1"
STAGES = ("no_output_current_detected", "current_without_output_spike",
          "count_without_action", "action_changed")
TOL = 1e-12
SOURCE_CSV_ENCODING = "utf-8-sig"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_unit(parent, pins):
    candidates = sorted(parent.glob("attempt_*/completion.json"))
    assert len(candidates) == 1, str(parent)
    unit = candidates[0].parent
    pin(candidates[0], pins)
    for name, expected in read(candidates[0])["files"].items():
        assert Path(name).name == name
        actual = pin(unit / name, pins)
        assert actual == expected, str(unit / name)
    return unit


def pin(path, pins):
    digest = sha(path)
    key = str(path.resolve())
    assert key not in pins or pins[key] == digest
    pins[key] = digest
    return digest


def boolean(value):
    assert value in ("True", "False")
    return value == "True"


def stage(current_changed, spike_changed, counts_changed, action_changed):
    assert not action_changed or counts_changed
    assert not counts_changed or spike_changed
    if action_changed:
        return STAGES[3]
    if counts_changed:
        return STAGES[2]
    assert not spike_changed, "Timing-only changes require a separate category"
    return STAGES[1] if current_changed else STAGES[0]


def readout_stats(original, deleted):
    original, deleted = np.asarray(original), np.asarray(deleted)
    assert original.shape == deleted.shape and original.ndim == 2 and original.shape[1] == 2
    assert np.all(original >= 0) and np.all(deleted >= 0)
    m0 = original[:, 1] - original[:, 0]
    md = deleted[:, 1] - deleted[:, 0]
    changed = np.any(deleted != original, axis=1)
    actions = (md > 0) != (m0 > 0)
    return {"windows": len(original), "count_changed_windows": int(changed.sum()),
            "action_changed_windows": int(actions.sum()),
            "count_changed_action_same_windows": int((changed & ~actions).sum()),
            "count_changed_margin_same_windows": int((changed & (md == m0)).sum()),
            "original_tie_windows": int((m0 == 0).sum()),
            "margin_distance_min": int(np.min(np.where(m0 > 0, m0, 1 - m0)))}


def graph_description(adjacency):
    a = np.asarray(adjacency, dtype=bool)
    assert a.shape == (128, 128)
    distances = np.full(128, -1, dtype=int)
    distances[-2:] = 0
    queue = deque((126, 127))
    while queue:
        target = queue.popleft()
        for source in np.flatnonzero(a[target]):
            if distances[source] < 0:
                distances[source] = distances[target] + 1
                queue.append(int(source))
    reach = a[8:126, 8:126].copy()
    np.fill_diagonal(reach, True)
    for k in range(118):
        reach |= reach[:, k, None] & reach[None, k, :]
    components = np.sum(reach & reach.T, axis=1)
    return {"total_edges": int(a.sum()), "hidden_edges": int(a[8:126, 8:126].sum()),
            "hidden_output_reachable": int(np.sum(distances[8:126] >= 0)),
            "largest_hidden_strong_component": int(components.max()),
            "hidden_max_output_distance": int(distances[8:126].max())}


def outcome(row):
    original_failed, deleted_failed = row["original_failed"], row["deleted_failed"]
    if original_failed:
        return "background_failed"
    return "new_failure" if deleted_failed else "retained"


def aggregate(rows):
    d = Counter(outcome(r) for r in rows)
    return {"conditions": len(rows), "baseline_complete": len(rows) - d["background_failed"],
            "new_failures": d["new_failure"], "retained": d["retained"],
            "background_failed": d["background_failed"],
            "deleted_complete_all": sum(not r["deleted_failed"] for r in rows),
            "less_survival": sum(r["deleted_windows"] < r["original_windows"] for r in rows),
            "same_survival": sum(r["deleted_windows"] == r["original_windows"] for r in rows),
            "more_survival": sum(r["deleted_windows"] > r["original_windows"] for r in rows),
            "closed_action_changed": sum(r["closed_action_changed"] for r in rows),
            "late_action_after_first6": sum(r["closed_first_action"] is not None and r["closed_first_action"] > 6 for r in rows),
            "stages": dict(Counter(r["fixed_stage"] for r in rows))}


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    return {"|".join(map(str, key)): aggregate(values) for key, values in sorted(groups.items())}


def mixed_groups(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        if not row["original_failed"]:
            groups[tuple(row[f] for f in fields)].append(row)
    records = []
    for key, values in sorted(groups.items()):
        n = sum(r["deleted_failed"] for r in values)
        records.append({"key": list(key), "n": len(values), "new_failures": n,
                        "retained": len(values) - n, "mixed": 0 < n < len(values)})
    return {"groups": len(records), "mixed": sum(r["mixed"] for r in records), "records": records}


def evidence_paths():
    return [
        "E3C_M1_formula_audit_20261026T074929_dc066c/interpretation_zh.md",
        "E3C_M1_structure_output_cross_20261029T011659_e892fd/measurement/interpretation_zh.md",
        "E3D_M1_fine_output_20261029T063448_f5c2ab/local_failure_boundaries_zh.md",
        "E4_M1_pathway_20261030T003932_84a6cb/interpretation_zh.md",
        "E5E_M1_boundary_protection_20261105_v1/RESULTS_ZH.md",
        "E5E_M1_automatic_new_parents_20261105_v1/RESULTS_ZH.md",
    ]


def run(output):
    if (output / "completion.json").exists():
        old = read(output / "completion.json")
        assert all(sha(output / name) == h for name, h in old["outputs"].items())
        assert all(sha(Path(p)) == h for p, h in read(output / "sources.json").items())
        print("Completed synthesis verified; no recomputation", output)
        return
    output.mkdir(parents=True, exist_ok=True)
    pins = {}
    for f in (Path(__file__), Path(__file__).with_name("test_robustness_mechanism_synthesis.py"),
              STUDY / "docs/plans/2026-11-06-robustness-mechanism-synthesis.md",
              LESION / "plan.json", AUDIT / "plan.json", AUDIT / "summary_full/summary.json",
              AUDIT / "summary_full/conditions.csv"):
        pin(f, pins)
    for rel in evidence_paths():
        pin(RESULTS / rel, pins)
    plan = read(LESION / "plan.json")
    expected = read(AUDIT / "summary_full/summary.json")
    pairs = {}
    with (AUDIT / "summary_full/conditions.csv").open(encoding=SOURCE_CSV_ENCODING, newline="") as stream:
        for row in csv.DictReader(stream):
            group = pairs.setdefault(row["pair_id"], {})
            assert row["mode"] not in group
            group[row["mode"]] = row
    assert len(pairs) == 1600 and all(set(v) == {"fixed_input", "closed_loop"} for v in pairs.values())
    originals = {}
    for n in plan["network_sources"]:
        unit = PROJECT / n["selected_unit"]
        assert checked_unit(unit.parent, pins) == unit
        with np.load(unit / "network.npz", allow_pickle=False) as z:
            originals[n["network_seed"]] = graph_description(z["adjacency"])
    structures = {}
    for variant in plan["variants"]:
        if not variant["deletion_count"]:
            continue
        unit = checked_unit(LESION / "variants" / variant["id"], pins)
        edit = read(unit / "edit.json")
        with np.load(unit / "structure.npz", allow_pickle=False) as z:
            a0, ad, edges = z["original_adjacency"], z["edited_adjacency"], z["selected_target_source"]
            assert np.all((edges >= 8) & (edges < 126))
            reconstructed = a0.copy()
            reconstructed[tuple(edges.T)] = 0
            np.testing.assert_array_equal(ad, reconstructed)
            types = z["neuron_types"]
            inhibitory = int(np.sum(types[edges[:, 1]] == -1))
            assert inhibitory == edit["quality"]["inhibitory_sources_removed"]
            desc = graph_description(ad)
        structures[variant["id"]] = {"variant_id": variant["id"], "network_seed": variant["network_seed"],
            "nominal_fraction": variant["nominal_fraction"], "deletion_count": len(edges),
            "inhibitory_sources_removed": inhibitory, "excitatory_sources_removed": len(edges) - inhibitory,
            "distinct_hidden_targets": len(set(map(int, edges[:, 0]))), **desc}
    rows, window_total = [], Counter()
    reset_equal, hidden_events = 0, 0
    for i, (pair_id, modes) in enumerate(sorted(pairs.items()), 1):
        unit = checked_unit(AUDIT / "pairs" / pair_id, pins)
        audit = read(unit / "audit.json")
        fixed, closed = audit["fixed_input"], audit["closed_loop"]
        assert fixed["passed"] and closed["passed"]
        for mode in ("fixed_input", "closed_loop"):
            for field in ("output_count_changed", "action_changed", "physical_termination_original", "physical_termination_deleted"):
                assert audit[mode][field] == boolean(modes[mode][field])
            for field in ("original_windows", "deleted_windows"):
                assert audit[mode][field] == int(modes[mode][field])
        first = fixed["first_hidden_spike_detail"]
        if first:
            assert first["original_spike"] != first["deleted_spike"]
            hidden_events += 1
            reset_equal += ((0 if first["original_spike"] else first["original_u"]) ==
                            (0 if first["deleted_spike"] else first["deleted_u"]))
        with np.load(unit / "curves.npz", allow_pickle=False) as z:
            stats = readout_stats(z["fixed_input__output_count_original"], z["fixed_input__output_count_deleted"])
            m0 = z["fixed_input__output_count_original"][:, 1] - z["fixed_input__output_count_original"][:, 0]
            md = z["fixed_input__output_count_deleted"][:, 1] - z["fixed_input__output_count_deleted"][:, 0]
            np.testing.assert_array_equal(m0 > 0, z["fixed_input__action_original"].astype(bool))
            np.testing.assert_array_equal(md > 0, z["fixed_input__action_deleted"].astype(bool))
            assert bool(stats["count_changed_windows"]) == fixed["output_count_changed"]
            assert bool(stats["action_changed_windows"]) == fixed["action_changed"]
            current = fixed["events"]["output_net_input"] is not None
            spikes = fixed["events"]["output_spike"] is not None
            label = stage(current, spikes, fixed["output_count_changed"], fixed["action_changed"])
            current_magnitude = float(np.mean(np.abs(z["fixed_input__output_net_input_difference"])))
            pre_magnitude = float(np.mean(np.abs(z["fixed_input__output_pre_difference"])))
        for key, value in stats.items():
            if key != "margin_distance_min":
                window_total[key] += value
        a = closed["events"]["action"]
        r = {"pair_id": pair_id, "network_seed": int(modes["fixed_input"]["network_seed"]),
             "episode_seed": int(modes["fixed_input"]["episode_seed"]), "anchor_id": modes["fixed_input"]["anchor_id"],
             "variant_id": modes["fixed_input"]["variant_id"],
             "nominal_fraction": float(modes["fixed_input"]["nominal_fraction"]),
             "fixed_stage": label, "first6_output_current_mean_abs_difference": current_magnitude,
             "first6_output_pre_mean_abs_difference": pre_magnitude,
             "first6_readout": stats, "first_hidden_spike": first,
             "cancellation_fraction_first6": fixed["cancellation_absolute_mass"] / fixed["total_term_absolute_mass"] if fixed["total_term_absolute_mass"] else 0.,
             "closed_action_changed": closed["action_changed"], "closed_first_action": a["window"] if a else None,
             "closed_output_count_first6": closed["output_count_changed_first6"],
             "original_failed": closed["physical_termination_original"], "deleted_failed": closed["physical_termination_deleted"],
             "original_windows": closed["original_windows"], "deleted_windows": closed["deleted_windows"]}
        assert r["variant_id"] in structures
        rows.append(r)
        if i % 200 == 0:
            print("verified recorded pairs", i, "/1600", flush=True)
    assert window_total["windows"] == 9600
    total = aggregate(rows)
    for key in ("less_survival", "more_survival"):
        expected_key = "loss_conditions" if key == "less_survival" else "improvement_conditions"
        assert total[key] == expected["closed_loop"][expected_key]
    assert total["closed_action_changed"] == expected["closed_loop"]["action_changes"]
    assert sum(r["first6_readout"]["count_changed_windows"] > 0 for r in rows) == expected["fixed_input"]["output_count_changes"]
    assert sum(r["first6_readout"]["action_changed_windows"] > 0 for r in rows) == expected["fixed_input"]["action_changes"]
    within = mixed_groups(rows, ("network_seed", "variant_id"))
    edges = mixed_groups(rows, ("network_seed", "anchor_id", "nominal_fraction"))
    conditional = {
        "late_new_failure_without_fixed_count_change": sum(outcome(r) == "new_failure" and r["fixed_stage"] in STAGES[:2] for r in rows),
        "late_new_failure_without_fixed_action_change": sum(outcome(r) == "new_failure" and r["fixed_stage"] != STAGES[3] for r in rows),
        "all_less_survival_without_fixed_count_change": sum(r["deleted_windows"] < r["original_windows"] and r["fixed_stage"] in STAGES[:2] for r in rows),
        "all_less_survival_without_fixed_action_change": sum(r["deleted_windows"] < r["original_windows"] and r["fixed_stage"] != STAGES[3] for r in rows),
    }
    result = {"schema": "M1-robustness-mechanism-posthoc-synthesis-v1", "new_simulations": 0,
              "new_training": 0, "new_truth": 0, "new_fitting": False, "independent_mothers": 4,
              "distinct_deleted_structures": len(structures), "total": total,
              "by_network": grouped(rows, ("network_seed",)),
              "by_network_and_dose": grouped(rows, ("network_seed", "nominal_fraction")),
              "by_stage": grouped(rows, ("fixed_stage",)),
              "by_network_and_stage": grouped(rows, ("network_seed", "fixed_stage")),
              "fixed_input_readout_windows": dict(window_total),
              "first_hidden_spike_conditions": hidden_events,
              "first_hidden_spike_equal_post_reset_conditions": int(reset_equal),
              "late_effects": conditional,
              "same_graph_across_states": within, "same_state_and_dose_across_edge_sets": edges,
              "original_graphs": originals,
              "all_deleted_graphs_output_reachable": all(v["hidden_output_reachable"] == 118 for v in structures.values()),
              "all_deleted_graphs_strongly_connected_hidden": all(v["largest_hidden_strong_component"] == 118 for v in structures.values())}
    assert all(sha(Path(p)) == h for p, h in pins.items())
    write(output / "rows.json", rows)
    write(output / "structures.json", list(structures.values()))
    write(output / "summary.json", result)
    write(output / "sources.json", pins)
    write(output / "completion.json", {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
          "outputs": {p.name: sha(p) for p in output.iterdir() if p.suffix == ".json" and p.name != "completion.json"},
          "new_simulations": 0, "posthoc_not_prospective_validation": True})
    print("Completed", output)
    print(json.dumps({"total": total, "readout": dict(window_total), "same_graph_mixed": (within["mixed"], within["groups"]),
                      "same_state_dose_mixed": (edges["mixed"], edges["groups"]), "late": conditional}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output.resolve())
