"""Independent scalar checks of the saved post-hoc error graph; no controller calls."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import unittest
from datetime import datetime, timezone

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def close(a, b):
    if abs(float(a) - float(b)) > 1e-12:
        raise AssertionError((a, b))


def unit(root, name):
    matches = list((root / name).glob("attempt_*/completion.json"))
    if len(matches) != 1:
        raise AssertionError(name)
    return matches[0].parent


def arrays(root, name):
    with np.load(unit(root, name) / "curves.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def review(output):
    if (output / "completion.json").exists():
        raise AssertionError("Audit is already sealed")
    pinned = read(output / "sources.json")
    for path, expected in pinned.items():
        if sha(Path(path)) != expected:
            raise AssertionError("Pinned source differs")
    summary = read(output / "summary.json")
    root = Path(summary["source_root"])
    scored = read(unit(root, "scores") / "rows.json")
    selected = {r["case_id"] for r in scored if r["mode"] == "closed_loop" and r["model"] == "risk16" and not r["whole_action_sequence_exact"]}
    actual_ids, nodes, history_checks, local_corrections = set(), 0, 0, 0
    errors = same_input = feedback = missing = 0
    residual_max = 0.
    for file in sorted(output.glob("*_details.json")):
        case = read(file)
        cid = case["case"]["id"]
        actual_ids.add(cid)
        p, t = arrays(root, "predictions/" + cid + "__risk16"), arrays(root, "truth/" + cid)
        w = arrays(root, "structures/" + case["case"]["variant_id"])["wd"]
        n = min(len(p["actions"]), len(t["actions"]))
        bad = p["actions"][:n] != t["actions"][:n]
        changed = np.any(p["observations"][:n] != t["observations"][:n], axis=1)
        fa, fi = int(np.flatnonzero(bad)[0]), int(np.flatnonzero(changed)[0])
        assert fa + 1 == case["first_action_window"] and fi == fa + 1
        assert not changed[:fa + 1].any()
        errors += int(bad.sum())
        same_input += int(np.count_nonzero(bad & ~changed))
        feedback += int(np.count_nonzero(bad & changed))
        missing += max(0, len(t["actions"]) - len(p["actions"]))
        for data in (p, t):
            np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
            np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
            np.testing.assert_array_equal(data["dense_spikes"], data["dense_v_pre"] >= .4)
        es = p["dense_spikes"][:n].astype(int) - t["dense_spikes"][:n].astype(int)
        fp = np.argwhere(es)[0]
        hidden = case["first_hidden_event"]
        assert list(fp + [1, 1, 0]) == [hidden["window"], hidden["tick"], hidden["neuron"]]
        close(hidden["synaptic_error"], 0.)
        e = np.where(p["correction_mask"][:n], p["dense_v_post"][:n], p["reference_post"][:n]) - t["dense_v_post"][:n]
        es, e = es.reshape(-1, 128), e.reshape(-1, 128)
        pu, tu = p["dense_v_pre"].reshape(-1, 128), t["dense_v_pre"].reshape(-1, 128)
        ps, ts = p["dense_spikes"].reshape(-1, 128), t["dense_spikes"].reshape(-1, 128)
        pp, tp = p["dense_v_post"].reshape(-1, 128), t["dense_v_post"].reshape(-1, 128)
        ref, mask = p["reference_post"].reshape(-1, 128), p["correction_mask"].reshape(-1, 128)

        def prev_v(q, j):
            if q % 20 == 0:
                return p["start_v"][q // 20, j] - t["start_v"][q // 20, j]
            return e[q - 1, j]

        def syn(q, j):
            return [float(w[j, s] * es[q - 1, s]) if q % 20 else 0. for s in range(128)]

        def check_projection(d, target_q, j):
            q = (d["window"] - 1) * 20 + d["tick"] - 1
            delta = pp[q] - ref[q]
            candidates = [s for s in range(8, 126) if delta[s] != 0.]
            flip = p["flip_risk"].reshape(-1, 128)[q]
            score = p["priority_score"].reshape(-1, 128)[q]
            order = sorted(candidates, key=lambda s: (-int(flip[s]), -float(score[s]), -abs(float(delta[s])), s))
            assert d["hidden_rank"] == order.index(j) + 1
            assert set(np.flatnonzero(mask[q, 8:126]) + 8) == set(order[:16])
            assert not mask[q, j] and not d["kept"]
            close(d["correction"], delta[j])
            injection = ref[q, j] - pp[q, j]
            close(d["weighted_pre_error"], injection * .8 ** (target_q - q))
            close(d["raw_error_before_projection"], pp[q, j] - tp[q, j])
            if q % 20 < 19:
                current = sum(float(w[j, s]) * int(ps[q, s]) for s in range(128))
                pk, pd = .8 * pp[q, j] + current, .8 * ref[q, j] + current
                close(d["probe_keep"], pk)
                close(d["probe_drop"], pd)
                assert ((pk >= .4) != (pd >= .4)) == d["one_tick_flip_risk"]

        action_events = case["first_action_output_events"]
        positions = np.argwhere(es.reshape(n, 20, 128)[fa, :, 126:] != 0)
        assert len(positions) == len(action_events) == 1
        for event in action_events:
            graph = event["influence_graph"]["nodes"]
            keys = {(s["flat_tick"], s["neuron"]) for s in graph}
            for item in graph:
                q, j = item["flat_tick"], item["neuron"]
                assert q // 20 <= fa and j >= 8 and es[q, j] != 0
                h, terms = .8 * prev_v(q, j), syn(q, j)
                uerr = pu[q, j] - tu[q, j]
                residual = abs(uerr - h - sum(terms))
                residual_max = max(residual_max, residual)
                close(residual, 0.)
                close(item["history_error"], h)
                close(item["synaptic_error"], sum(terms))
                assert {s["source"] for s in item["sources"]} == {s for s, value in enumerate(terms) if value != 0}
                dependencies = set()
                for s in item["sources"]:
                    source = s["source"]
                    close(s["current_error"], terms[source])
                    toggle = bool((pu[q, j] - terms[source] >= .4) == ts[q, j])
                    assert toggle == s["correcting_only_this_current_restores_local_spike"]
                    local_corrections += 1
                    dependencies.add((q - 1, source))
                previous_zero = [r for r in range(q) if e[r, j] == 0.]
                start = previous_zero[-1] + 1 if previous_zero else 0
                budget = item["state_history_budget"]
                assert start == budget["from_flat_tick"]
                total = {"initial": float(prev_v(start, j) * .8 ** (q - start + 1)),
                    "projection": 0., "synaptic": 0., "reset": 0., "input": 0.}
                projection_keys = set()
                for r in range(start, q):
                    f = .8 ** (q - r)
                    injection = 0. if mask[r, j] else ref[r, j] - pp[r, j]
                    rs = syn(r, j)
                    reset = int(ts[r, j]) * tu[r, j] - int(ps[r, j]) * pu[r, j]
                    total["projection"] += injection * f
                    total["synaptic"] += sum(rs) * f
                    total["reset"] += reset * f
                    if abs(injection * f) > 1e-12:
                        projection_keys.add((r // 20 + 1, r % 20 + 1, j))
                    dependencies.update((r - 1, s) for s in range(128) if abs(rs[s] * f) > 1e-12)
                    if abs(reset * f) > 1e-12 and es[r, j]:
                        dependencies.add((r, j))
                for name in total:
                    close(total[name], budget["terms"][name])
                close(sum(total.values()), h)
                assert projection_keys == {(d["window"], d["tick"], d["neuron"]) for d in budget["projections"]}
                for d in budget["projections"]:
                    check_projection(d, q, j)
                assert dependencies <= keys
                nodes += 1
                history_checks += 1
    assert selected == actual_ids and len(actual_ids) == 8
    for name, value in (("shared_action_errors", errors), ("same_input_action_errors", same_input),
                        ("post_feedback_action_errors", feedback), ("missing_tail_windows", missing)):
        assert value == summary[name]
    from snn_mechanism_study.experiments import test_e6_new_parent_error_audit as tests
    stream = io.StringIO()
    outcome = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    if not outcome.wasSuccessful():
        raise AssertionError(stream.getvalue())
    for path, expected in pinned.items():
        assert sha(Path(path)) == expected
    shutil.copy2(Path(__file__), output / "review_source.py")
    shutil.copy2(Path(tests.__file__), output / "test_source.py")
    write(output / "verification.json", {"passed": True, "source_files_checked_before_and_after": len(pinned),
        "independently_checked_action_conditions": len(actual_ids), "independent_event_nodes": nodes,
        "history_budgets": history_checks, "local_current_correction_checks": local_corrections,
        "max_local_decomposition_residual": residual_max, "synthetic_tests": outcome.testsRun,
        "same_input_first_errors": same_input, "post_feedback_errors": feedback, "missing_tail_windows": missing,
        "no_new_rollout_or_fitting": True, "created_utc": datetime.now(timezone.utc).isoformat()})
    members = {p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "completion.json"}
    if "interpretation_zh.md" not in members:
        raise AssertionError("Human-readable report is required before sealing")
    write(output / "completion.json", {"status": "completed_and_independently_verified", "files": members,
        "source_delivery_sha256": summary["source_delivery_sha256"], "created_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps(read(output / "verification.json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    review(parser.parse_args().root)
