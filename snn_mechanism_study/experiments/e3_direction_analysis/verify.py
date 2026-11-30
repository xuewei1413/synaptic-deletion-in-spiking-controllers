"""Independently check saved closed-loop trajectories; never run a simulator."""

import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np

from .analyze import PROJECT, SOURCE, read_json, save_json, sha


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(root):
    if (root / "independent_checks.json").exists():
        raise FileExistsError("Checks already saved")
    provenance = read_json(root / "provenance.json")
    diagnostics = read_json(root / "diagnostics.json")
    original = SOURCE / "analysis/attempt_61f7d469b5af48049c89400d155db9ef"
    source_rows = records(original / "all_branches.csv")
    groups = Counter((r["mode"], r["is_sham"]) for r in source_rows)
    assert len(source_rows) == 2176
    assert groups == {("fixed_input", "True"): 64, ("closed_loop", "True"): 64,
                      ("fixed_input", "False"): 1024, ("closed_loop", "False"): 1024}
    closed = [r for r in source_rows if r["mode"] == "closed_loop" and r["is_sham"] == "False"]
    analyzed = records(root / "all_conditions.csv")
    assert len(analyzed) == 1024
    assert Counter(r["state"] for r in analyzed) == {"0": 1022, "C": 2}
    assert sum(r["fixed_count_changed"] == "True" for r in analyzed) == 2
    assert all(r["closed_action_changed"] == "False" for r in analyzed)
    units = provenance["source_units"]
    hashes = dict(provenance["read_source_sha256"])
    for path, expected in diagnostics["read_source_sha256"].items():
        assert path not in hashes or hashes[path] == expected
        hashes[path] = expected

    def load(unit, name):
        marker_path = unit / "completion.json"
        marker = read_json(marker_path)
        path = unit / name
        assert sha(path) == marker["files"][name], str(path)
        hashes[path.relative_to(PROJECT).as_posix()] = marker["files"][name]
        hashes[marker_path.relative_to(PROJECT).as_posix()] = sha(marker_path)
        return path

    fields = ("actions", "observations", "next_observations", "environment_states",
              "environment_state_after", "elapsed_steps", "rewards", "terminated", "truncated")
    cached = {}
    total_steps, count_changed, margin_counts = 0, 0, Counter()
    for index, row in enumerate(closed):
        unit = SOURCE / units[row["id"]]
        refs = read_json(load(unit, "references.json"))
        baseline = SOURCE / refs["baseline"]["unit"]
        assert sha(baseline / "completion.json") == refs["baseline"]["completion_sha256"]
        key = str(baseline)
        if key not in cached:
            with np.load(load(baseline, "trajectory.npz"), allow_pickle=False) as saved:
                cached[key] = {field: saved[field].copy() for field in fields + ("counts",)}
        b = cached[key]
        with np.load(load(unit, "trajectory.npz"), allow_pickle=False) as saved:
            for field in fields:
                np.testing.assert_array_equal(saved[field], b[field], err_msg=row["id"] + ":" + field)
            counts = saved["counts"][:, -2:]
            expected = np.where(counts[:, 0] >= counts[:, 1], 0, 1)
            np.testing.assert_array_equal(saved["actions"], expected)
            count_changed += int(np.any(counts != b["counts"][:, -2:]))
            assert len(saved["actions"]) in (300, 480)
            assert float(saved["rewards"].sum()) == len(saved["actions"])
            total_steps += len(saved["actions"])
        if (index + 1) % 256 == 0:
            print("Closed-loop branches checked:", index + 1, flush=True)
    assert count_changed == 2
    windows = records(root / "fixed_readout_windows.csv")
    assert len(windows) == 6144
    for row in windows:
        for prefix in ("", "baseline_"):
            c0, c1 = float(row[prefix + "count0"]), float(row[prefix + "count1"])
            assert int(row[prefix + "action"]) == (0 if c0 >= c1 else 1)
    for row in records(root / "baseline_startup_by_anchor.csv"):
        margin_counts[int(float(row["final_margin"]))] += 1
    assert margin_counts == {-1: 7, 0: 5, 1: 4}
    pairs = records(root / "factor_pairs.csv")
    assert len(pairs) == 2048
    assert Counter(r["factor"] for r in pairs) == {k: 512 for k in ("direction", "sign", "phase", "length")}
    assert all(float(r["lost100_right_minus_left"]) == 0 and
               float(r["lost_remaining_right_minus_left"]) == 0 for r in pairs)
    assert float(read_json(root / "selected_example.json")["abs_remaining_gap"]) == 0
    assert len(records(root / "tolerance_rays.csv")) == 256
    for label in ("complete100", "relative5", "remaining"):
        assert all(r[label + "_pattern"] == "TTTT" for r in records(root / "tolerance_rays.csv"))
    assert sha(SOURCE / "manifest.json") == provenance["manifest_sha256"]
    for relative, expected in hashes.items():
        assert sha(PROJECT / relative) == expected, relative
    save_json(root / "independent_checks.json", {
        "passed": True, "independent_method": "csv.DictReader plus direct NumPy comparisons of original saved trajectories",
        "closed_loop_branches_checked": len(closed), "closed_loop_steps_checked": total_steps,
        "exact_equal_fields": list(fields), "closed_loop_count_changed_branches": count_changed,
        "fixed_readout_windows_checked": len(windows), "factor_pairs_checked": len(pairs),
        "baseline_first_window_margin_counts": dict(margin_counts),
        "source_files_rechecked": len(hashes), "read_source_sha256": hashes,
        "new_simulations": 0, "predictors_fitted": 0})
    print({"passed": True, "branches": len(closed), "steps": total_steps, "source_files": len(hashes)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory.resolve())
