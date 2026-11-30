"""Separate CSV, argmax, and SciPy graph checks; no new trajectories."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from .e3c_formula_audit_v2.run import complete, read, save_unit, sha


def run():
    study = Path(__file__).resolve().parents[1]
    project = study.parent
    results = study / "results"
    root = results / "M1_robustness_mechanism_synthesis_20261106_v1"
    audit = results / "E3C_M1_formula_audit_20261026T074929_dc066c"
    lesion = results / "E2_M1_lesion_pilot_prepared_20261023T015614_f020ad"
    pins = read(root / "sources.json")
    assert all(sha(Path(p)) == h for p, h in pins.items())
    result, rows = read(root / "summary.json"), read(root / "rows.json")
    indexed = {r["pair_id"]: r for r in rows}
    raw = defaultdict(dict)
    with (audit / "summary_full/conditions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            raw[row["pair_id"]][row["mode"]] = row
    stage_counts, by_network = Counter(), defaultdict(Counter)
    graph_outcomes, dose_outcomes = defaultdict(set), defaultdict(set)
    window_counts = Counter()
    same_length_new_failures = []
    for key, modes in raw.items():
        fixed, closed = modes["fixed_input"], modes["closed_loop"]
        recorded = indexed[key]
        if fixed["action_changed"] == "True":
            label = "action_changed"
        elif fixed["output_count_changed"] == "True":
            label = "count_without_action"
        elif fixed["output_net_input_first_window"]:
            label = "current_without_output_spike"
        else:
            label = "no_output_current_detected"
        assert recorded["fixed_stage"] == label
        stage_counts[label] += 1
        n = fixed["network_seed"]
        original_passed = closed["physical_termination_original"] == "False"
        failure = original_passed and closed["physical_termination_deleted"] == "True"
        by_network[n]["baseline_complete"] += original_passed
        by_network[n]["new_failures"] += failure
        if failure and closed["original_windows"] == closed["deleted_windows"]:
            same_length_new_failures.append(key)
        if original_passed:
            graph_outcomes[(n, fixed["variant_id"])].add(failure)
            dose_outcomes[(n, fixed["anchor_id"], fixed["nominal_fraction"])].add(failure)
        unit = complete(audit / "pairs" / key)
        with np.load(unit / "curves.npz", allow_pickle=False) as z:
            c0, cd = z["fixed_input__output_count_original"], z["fixed_input__output_count_deleted"]
            acts0, actsd = np.argmax(c0, axis=1), np.argmax(cd, axis=1)
            changed = np.any(cd != c0, axis=1)
            delta_same = (cd[:, 1] - cd[:, 0]) == (c0[:, 1] - c0[:, 0])
            window_counts["windows"] += len(c0)
            window_counts["count_changed_windows"] += int(changed.sum())
            window_counts["action_changed_windows"] += int((acts0 != actsd).sum())
            window_counts["count_changed_action_same_windows"] += int((changed & (acts0 == actsd)).sum())
            window_counts["count_changed_margin_same_windows"] += int((changed & delta_same).sum())
        for field in ("original_windows", "deleted_windows"):
            assert recorded[field] == int(closed[field])
    assert dict(stage_counts) == result["total"]["stages"]
    for n, counts in by_network.items():
        for field, value in counts.items():
            assert result["by_network"][n][field] == value
    for field, value in window_counts.items():
        assert result["fixed_input_readout_windows"][field] == value
    assert sum(len(v) == 2 for v in graph_outcomes.values()) == result["same_graph_across_states"]["mixed"]
    assert sum(len(v) == 2 for v in dose_outcomes.values()) == result["same_state_and_dose_across_edge_sets"]["mixed"]
    checked_graphs = []
    for desc in read(root / "structures.json"):
        unit = complete(lesion / "variants" / desc["variant_id"])
        with np.load(unit / "structure.npz", allow_pickle=False) as z:
            a = z["edited_adjacency"].astype(bool)
            _, labels = connected_components(csr_matrix(a[8:126, 8:126].T), directed=True, connection="strong")
            maximum = int(np.bincount(labels).max())
            distances = shortest_path(csr_matrix(a.T), directed=True, indices=np.arange(8, 126), unweighted=True)
            output_distance = np.min(distances[:, 126:128], axis=1)
            reachable = int(np.isfinite(output_distance).sum())
            assert maximum == desc["largest_hidden_strong_component"]
            assert reachable == desc["hidden_output_reachable"]
            assert int(output_distance[np.isfinite(output_distance)].max()) == desc["hidden_max_output_distance"]
        checked_graphs.append(desc["variant_id"])
    assert all(sha(Path(p)) == h for p, h in pins.items())
    report = {"pairs_reviewed": len(raw), "graphs_reviewed": len(checked_graphs),
              "independent_csv_classification": dict(stage_counts), "independent_argmax_readout": dict(window_counts),
              "independent_scipy_graph_checks": True, "source_sha256_unchanged": len(pins),
              "same_length_but_new_physical_failures": same_length_new_failures,
              "new_simulations": 0, "new_training": 0, "passed": True,
              "review_source_sha256": sha(Path(__file__)), "summary_sha256": sha(root / "summary.json")}
    old = complete(root / "independent_review")
    if old:
        assert read(old / "review.json") == report
    else:
        old = save_unit(root / "independent_review", {"review.json": report})
    archive = root / "review_sources" / Path(__file__).name
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copy2(Path(__file__), archive)
    assert sha(archive) == sha(Path(__file__))
    print(report)
    print(old)


if __name__ == "__main__":
    run()
