"""Independent saved-array checks; no calls to prediction or simulation code."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
import io
from pathlib import Path
import shutil
import unittest

import numpy as np

from .e6_new_parent_error_review import read, write, sha, close, arrays, unit


def verify(output):
    if (output / "completion.json").exists():
        raise AssertionError("Already sealed")
    sources = read(output / "sources.json")
    for path, expected in sources.items():
        assert sha(Path(path)) == expected, path
    summary = read(output / "summary.json")
    root, truth_root = Path(summary["source_root"]), Path(summary["truth_root"])
    comparisons = read(output / "role_comparisons.json")
    recorded_windows = read(output / "same_input_output_windows.json")
    all_windows, checked_nodes, drops, max_residual = [], 0, 0, 0.
    expected = {"B": (250, 278, 120, 278, 278, 17), "C": (106, 125, 120, 125, 145, 17),
        "D": (245, 248, 32, 257, 257, 18), "E": (125, 135, 120, 135, 143, 17)}
    for path in sorted(output.glob("*_details.json")):
        info = read(path)
        label, mode, end_q = info["label"], info["mode"], info["end_q"]
        p = arrays(root, "trajectories/" + label + "__protect_interval__" + mode)
        t = arrays(truth_root, "truth/" + info["case"]["id"])
        wd = arrays(root, "inputs/" + label)["wd"]
        n = min(len(p["actions"]), len(t["actions"]))
        ps, ts = p["dense_spikes"][:n].reshape(-1, 128).astype(int), t["dense_spikes"][:n].reshape(-1, 128).astype(int)
        effective = p["effective_v_post"][:n].reshape(-1, 128)
        tv = t["dense_v_post"][:n].reshape(-1, 128)
        raw, ref = p["dense_v_post"][:n].reshape(-1, 128), p["reference_post"][:n].reshape(-1, 128)
        pu, tu = p["dense_v_pre"][:n].reshape(-1, 128), t["dense_v_pre"][:n].reshape(-1, 128)
        mask = p["correction_mask"][:n].reshape(-1, 128)
        error = effective - tv
        previous = np.vstack((p["start_v"][0] - t["start_v"][0], error[:-1]))
        event_error = ps - ts
        previous_spikes = np.vstack((np.zeros(128, dtype=int), event_error[:-1]))
        previous_spikes[::20] = 0
        np.testing.assert_array_equal(effective, np.where(mask, raw, ref))
        fa = int(np.flatnonzero(p["actions"][:n] != t["actions"][:n])[0])
        assert fa + 1 == info["first_action_window"] == expected[label][4]
        fi = np.flatnonzero(np.any(p["observations"][:n] != t["observations"][:n], axis=1))
        assert (not len(fi)) if mode == "fixed_input" else (int(fi[0]) == fa + 1)
        for key, lo, hi in (("first_hidden_after_release", 8, 126), ("first_output_after_release", 126, 128)):
            q, j = map(int, np.argwhere(event_error[end_q + 1:, lo:hi] != 0)[0])
            q, j = q + end_q + 1, j + lo
            assert (q // 20 + 1, q % 20 + 1, j) == (info[key]["window"], info[key]["tick"], info[key]["neuron"])
        assert info["first_hidden_after_release"]["window"] == expected[label][1]
        assert info["first_hidden_after_release"]["neuron"] == expected[label][2]
        assert info["first_output_after_release"]["window"] == expected[label][3]
        assert len(info["action_output_events"]) == 1
        action_graph = info["action_output_events"][0]["graph"]["nodes"]
        assert [(x["tick"], x["neuron"]) for x in action_graph] == [(5, 120), (6, 22), (7, 98), (8, 126)]
        root_drop = action_graph[0]["state_history_budget"]["projections"]
        assert len(root_drop) == 1 and root_drop[0]["hidden_rank"] == expected[label][5]
        assert not root_drop[0]["one_tick_flip_risk"]
        close(root_drop[0]["correction"], -.6)
        close(root_drop[0]["raw_error_before_projection"], 0)
        close(root_drop[0]["probe_keep"], -.48)
        close(root_drop[0]["probe_drop"], 0)
        close(action_graph[0]["predicted_pre"], .6)
        close(action_graph[0]["true_pre"], .8 ** 2 * -.6 + .6)
        np.testing.assert_array_equal(t["counts"][fa, -2:], [17, 17])
        np.testing.assert_array_equal(p["counts"][fa, -2:], [16, 17])
        assert int(t["actions"][fa]) == 0 and int(p["actions"][fa]) == 1
        groups = [info["first_hidden_after_release"], info["first_output_after_release"], *info["action_output_events"]]
        for group in groups:
            for node in group["graph"]["nodes"]:
                q, j = node["flat_tick"], node["neuron"]
                assert j >= 8 and q > end_q
                syn = wd[j] * previous_spikes[q]
                hist = .8 * previous[q, j]
                residual = abs(pu[q, j] - tu[q, j] - hist - float(syn.sum()))
                max_residual = max(max_residual, residual)
                close(residual, 0)
                close(node["history_error"], hist)
                close(node["synaptic_error"], syn.sum())
                assert {x["source"] for x in node["sources"]} == set(map(int, np.flatnonzero(syn)))
                assert ps[q, j] == int(pu[q, j] >= .4) == node["predicted_spike"]
                assert ts[q, j] == int(tu[q, j] >= .4) == node["true_spike"]
                budget = node["state_history_budget"]
                start = budget["from_flat_tick"]
                totals = {"initial": .8 ** (q - start + 1) * previous[start, j], "projection": 0., "synaptic": 0., "reset": 0., "input": 0.}
                for tick in range(start, q):
                    factor = .8 ** (q - tick)
                    totals["projection"] += factor * (effective[tick, j] - raw[tick, j])
                    totals["synaptic"] += factor * float(wd[j] @ previous_spikes[tick])
                    totals["reset"] += factor * (ts[tick, j] * tu[tick, j] - ps[tick, j] * pu[tick, j])
                for name, value in totals.items():
                    close(value, budget["terms"][name])
                close(sum(totals.values()), hist)
                for drop in budget["projections"]:
                    dq, dj = (drop["window"] - 1) * 20 + drop["tick"] - 1, drop["neuron"]
                    assert dq > end_q and not mask[dq, dj]
                    assert not p["forced_mask"].reshape(-1, 128)[dq].any()
                    delta = raw[dq] - ref[dq]
                    flip = p["flip_risk"].reshape(-1, 128)[dq]
                    score = p["priority_score"].reshape(-1, 128)[dq]
                    order = sorted([k for k in range(8, 126) if delta[k] != 0], key=lambda k: (-int(flip[k]), -float(score[k]), -abs(float(delta[k])), k))
                    assert set(order[:16]) == set(np.flatnonzero(mask[dq, 8:126]) + 8)
                    assert order.index(dj) + 1 == drop["hidden_rank"]
                    close(raw[dq, dj] - tv[dq, dj], drop["raw_error_before_projection"])
                    close((effective[dq, dj] - raw[dq, dj]) * .8 ** (q - dq), drop["weighted_pre_error"])
                    drops += 1
                checked_nodes += 1
        start_window = end_q // 20 + 1
        for c in [x for x in comparisons if x["label"] == label and x["mode"] == mode]:
            other = arrays(root, "trajectories/" + label + "__" + c["compared_role"] + "__" + mode)
            assert len(p["actions"]) == len(other["actions"]) and c["same_length"]
            for key in ("observations", "actions", "counts", "dense_spikes", "reference_post"):
                assert np.array_equal(p[key][start_window:], other[key][start_window:]) and c[key + "_equal"]
            close(np.max(np.abs(p["effective_v_post"][start_window:] - other["effective_v_post"][start_window:])), c["max_effective_voltage_difference"])
        for w in range(start_window, n if mode == "fixed_input" else fa + 1):
            changed = ps[w * 20:(w + 1) * 20] != ts[w * 20:(w + 1) * 20]
            if not changed[:, -2:].any():
                continue
            all_windows.append({"label": label, "mode": mode, "window": w + 1,
                "true_counts": t["counts"][w, -2:].astype(int).tolist(), "predicted_counts": p["counts"][w, -2:].astype(int).tolist(),
                "true_action": int(t["actions"][w]), "predicted_action": int(p["actions"][w]),
                "changed_hidden_neurons": (np.flatnonzero(changed[:, 8:126].any(axis=0)) + 8).tolist(),
                "output_event_differences": int(changed[:, -2:].sum())})
    assert sorted(all_windows, key=str) == sorted(recorded_windows, key=str)
    from . import test_e6_restoration_recurrence_audit, test_e6_new_parent_error_audit
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_e6_restoration_recurrence_audit, test_e6_new_parent_error_audit))
    stream = io.StringIO()
    tested = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    assert tested.wasSuccessful()
    for path in (Path(__file__), Path(test_e6_restoration_recurrence_audit.__file__), Path(test_e6_new_parent_error_audit.__file__)):
        sources[str(path.resolve())] = sha(path)
        shutil.copy2(path, output / path.name)
    for path, expected_sha in sources.items():
        assert sha(Path(path)) == expected_sha, path
    write(output / "sources.json", sources)
    write(output / "verification.json", {"passed": True, "primary_records": 8, "role_comparisons": 16,
        "checked_graph_nodes_with_repeats": checked_nodes, "checked_projection_terms_with_repeats": drops,
        "max_scalar_identity_residual": max_residual, "tests_passed": tested.testsRun, "test_output": stream.getvalue(),
        "source_files_unchanged": len(sources), "read_only_analysis": True,
        "fixed_input_output_difference_windows": sum(w["mode"] == "fixed_input" for w in all_windows),
        "fixed_input_action_errors_in_those_windows": sum(w["mode"] == "fixed_input" and w["true_action"] != w["predicted_action"] for w in all_windows),
        "created_utc": datetime.now(timezone.utc).isoformat()})
    print((output / "verification.json").read_text(encoding="utf-8"), flush=True)


def seal(output):
    assert not (output / "completion.json").exists()
    assert read(output / "verification.json")["passed"]
    for path, expected in read(output / "sources.json").items():
        assert sha(Path(path)) == expected, path
    assert (output / "interpretation_zh.md").exists()
    files = {p.name: sha(p) for p in output.iterdir() if p.is_file()}
    write(output / "completion.json", {"files": files, "finished_utc": datetime.now(timezone.utc).isoformat()})
    print("Sealed delivery " + sha(output / "completion.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify", "seal"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (verify if args.command == "verify" else seal)(args.root.resolve())
