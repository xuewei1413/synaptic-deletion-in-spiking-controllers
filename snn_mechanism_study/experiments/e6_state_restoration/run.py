"""Resumable 120-trajectory mechanism experiment; each complete item is immutable."""

import argparse
import csv
import io
import os
from pathlib import Path
import sys
import unittest
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from .storage import (ORIGINAL, STUDY, read, sha, write_json, complete, save_unit, arrays,
    prepare, verify, progress, load, role_spec, now, space, TOKEN)
from .model import rollout
from .checks import check

NEURAL = ("observations", "start_v", "counts", "actions", "dense_v_pre", "dense_v_post", "dense_spikes")
ENV = ("environment_state_after", "terminated", "truncated")


def source(case, kind):
    cid = case["source_case"]["id"]
    name = "predictions/" + cid + "__risk16" if kind == "baseline" else "truth/" + cid
    return arrays(complete(ORIGINAL / name))


def control_check(data, case, entry):
    role, mode = entry["role"], entry["mode"]
    if role not in ("baseline", "full_reference"):
        return {"applicable": False}
    actual = source(case, "baseline" if role == "baseline" else "truth")
    end = case["spec"]["first_action_window"] if role == "baseline" and mode == "fixed_input" else len(actual["actions"])
    for key in NEURAL:
        np.testing.assert_array_equal(data[key][:end], actual[key][:end], err_msg=entry["id"] + " " + key)
    if mode == "closed_loop":
        assert len(data["actions"]) == len(actual["actions"])
        for key in ENV:
            np.testing.assert_array_equal(data[key], actual[key], err_msg=key)
    if role == "baseline":
        for key in data.keys() & actual.keys():
            np.testing.assert_array_equal(data[key][:end], actual[key][:end], err_msg=key)
    return {"passed": True, "compared_windows": end, "source": "sealed_risk16" if role == "baseline" else "sealed_native_truth"}


def control_gate(root, plan):
    existing = complete(root / "control_gate")
    if existing:
        return existing
    refs = []
    for entry in plan["trajectories"]:
        if not entry["control"]:
            continue
        unit = complete(root / "trajectories" / entry["id"])
        if unit is None:
            return None
        if not read(unit / "record.json")["control_check"]["passed"]:
            raise AssertionError("Control not passed")
        refs.append({"id": entry["id"], "completion_sha256": sha(unit / "completion.json")})
    assert len(refs) == 32
    return save_unit(root / "control_gate", {"gate.json": {"passed": True, "controls": refs}})


def checkpoint(root):
    if complete(root / "checkpoint"):
        return
    markers = sorted((root / "trajectories").glob("*/attempt_*/completion.json"))
    if len(markers) != 2:
        raise AssertionError("Checkpoint requires first two trajectories")
    save_unit(root / "checkpoint", {"checkpoint.json": {"process_token": TOKEN, "pid": os.getpid(),
        "record_process_tokens": sorted({read(p.parent / "record.json")["process_token"] for p in markers}),
        "records": {p.relative_to(root).as_posix(): sha(p) for p in markers}, "created_utc": now()}})


def work(root, plan, limit):
    cp = complete(root / "checkpoint")
    if cp:
        saved = read(cp / "checkpoint.json")
        if saved["process_token"] == TOKEN or TOKEN in saved["record_process_tokens"]:
            raise AssertionError("Continuation requires a different process")
        for name, expected in saved["records"].items():
            if sha(root / name) != expected:
                raise AssertionError("Checkpoint changed")
    order = sorted(plan["trajectories"], key=lambda e: not e["control"])
    produced = 0
    for entry in order:
        parent = root / "trajectories" / entry["id"]
        if complete(parent):
            continue
        if not entry["control"] and control_gate(root, plan) is None:
            raise AssertionError("All controls must pass before interventions")
        space(root)
        case = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        w0, wd, initial, encoder, env, spec, replay = load(root, case, entry["role"], entry["mode"])
        data, runtime = rollout(w0, wd, initial, encoder, env, spec, entry["role"], entry["mode"], replay)
        checked = check(data, runtime, w0, wd, initial, encoder, spec, entry["role"])
        controls = control_check(data, case, entry)
        save_unit(parent, {"record.json": {"entry": entry, "runtime": runtime, "reconstruction": checked,
            "control_check": controls, "process_token": TOKEN, "pid": os.getpid(), "created_utc": now()}}, data)
        produced += 1
        done = len(list((root / "trajectories").glob("*/attempt_*/completion.json")))
        progress(root, "running_controls" if entry["control"] else "running_restorations", last_completed=entry["id"])
        print(f"state restoration {done}/120 {entry['id']}", flush=True)
        if limit is not None and produced >= limit:
            break
    control_gate(root, plan)


def metrics(data, truth, case, entry, runtime):
    pn, tn = len(data["actions"]), len(truth["actions"])
    n, fa = min(pn, tn), case["spec"]["first_action_window"] - 1
    bad = data["actions"][:n] != truth["actions"][:n]
    pos = np.flatnonzero(bad)
    inputs_differ = np.any(data["observations"][:n] != truth["observations"][:n], axis=1)
    ipos = np.flatnonzero(inputs_differ)
    cp = data["counts"][:n, -2:]
    ct = truth["counts"][:n, -2:]
    q = case["spec"]["late"]["q"] + 1
    w, k = divmod(q, 20)
    j = case["spec"]["late"]["neuron"]
    target_reached = w < n
    return {**entry, "network_seed": case["source_case"]["network_seed"],
        "true_windows": tn, "predicted_windows": pn, "original_first_bad_window": fa + 1,
        "original_error_window_reached": fa < n,
        "original_first_bad_action_correct": bool(data["actions"][fa] == truth["actions"][fa]) if fa < n else False,
        "original_first_bad_counts_correct": bool(np.array_equal(data["counts"][fa, -2:], truth["counts"][fa, -2:])) if fa < n else False,
        "whole_action_sequence_exact": pn == tn and not bool(bad.any()), "shared_action_errors": int(bad.sum()),
        "union_action_errors": int(bad.sum()) + abs(pn - tn), "missing_windows": max(0, tn - pn), "extra_windows": max(0, pn - tn),
        "first_action_error_window": int(pos[0] + 1) if len(pos) else None,
        "errors_earlier_than_original": int(bad[:min(fa, n)].sum()),
        "first_input_difference_window": int(ipos[0] + 1) if len(ipos) else None,
        "count_mae": float(np.abs(cp - ct).mean()),
        "target_next_spike_correct": bool(data["dense_spikes"][w, k, j] == truth["dense_spikes"][w, k, j]) if target_reached else None,
        "target_next_pre_absolute_error": float(abs(data["dense_v_pre"][w, k, j] - truth["dense_v_pre"][w, k, j])) if target_reached else None,
        "true_physical_end": bool(truth["terminated"].any()) if entry["mode"] == "closed_loop" else None,
        "predicted_physical_end": bool(data["terminated"].any()) if entry["mode"] == "closed_loop" else None,
        "duration_error": pn - tn if entry["mode"] == "closed_loop" else None,
        "operations": len(runtime["operations"]), "oracle_operations": sum(o["oracle"] for o in runtime["operations"]),
        "max_hidden_retained": runtime["max_hidden_retained"], "max_extra_hidden": runtime["max_extra_hidden"],
        "seconds_without_compression": runtime["seconds_without_compression"]}


def score(root, plan, limit):
    if complete(root / "scores"):
        return
    if any(complete(root / "trajectories" / e["id"]) is None for e in plan["trajectories"]):
        raise AssertionError("All trajectories must be saved before scoring")
    produced = 0
    for entry in plan["trajectories"]:
        if complete(root / "evaluations" / entry["id"]):
            continue
        unit = complete(root / "trajectories" / entry["id"])
        case = next(c for c in plan["conditions"] if c["label"] == entry["label"])
        row = metrics(arrays(unit), source(case, "truth"), case, entry, read(unit / "record.json")["runtime"])
        save_unit(root / "evaluations" / entry["id"], {"row.json": row})
        produced += 1
        if limit is not None and produced >= limit:
            break
    if any(complete(root / "evaluations" / e["id"]) is None for e in plan["trajectories"]):
        return
    rows = [read(complete(root / "evaluations" / e["id"]) / "row.json") for e in plan["trajectories"]]
    for c in plan["conditions"]:
        for role in ROLES_WITH_BOUNDARY(c):
            f = next(r for r in rows if r["label"] == c["label"] and r["role"] == role and r["mode"] == "fixed_input")
            z = next(r for r in rows if r["label"] == c["label"] and r["role"] == role and r["mode"] == "closed_loop")
            if f["whole_action_sequence_exact"] and not z["whole_action_sequence_exact"]:
                raise AssertionError("Fixed-exact/closed-inexact violates deterministic paired control")
    summary = {}
    for mode in ("fixed_input", "closed_loop"):
        summary[mode] = {}
        for role in sorted({r["role"] for r in rows}):
            selected = [r for r in rows if r["mode"] == mode and r["role"] == role]
            summary[mode][role] = {"conditions": len(selected),
                "original_first_bad_correct": sum(r["original_first_bad_action_correct"] for r in selected),
                "whole_actions_exact": sum(r["whole_action_sequence_exact"] for r in selected),
                "shared_action_errors": sum(r["shared_action_errors"] for r in selected),
                "union_action_errors": sum(r["union_action_errors"] for r in selected),
                "earlier_action_errors": sum(r["errors_earlier_than_original"] for r in selected),
                "absolute_duration_error": sum(abs(r["duration_error"]) for r in selected) if mode == "closed_loop" else None}
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (root / "conditions.csv").write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    save_unit(root / "scores", {"rows.json": rows, "summary.json": summary,
        "exports.json": {"conditions_csv_sha256": sha(root / "conditions.csv")}})
    progress(root, "scored_pending_independent_review")


def ROLES_WITH_BOUNDARY(case):
    from .storage import ROLES
    return ROLES + (("clear_boundary",) if case["has_boundary_control"] else ())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "run", "checkpoint", "score", "review", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.command == "prepare":
        from . import test_restore
        stream = io.StringIO()
        r = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_restore))
        if not r.wasSuccessful():
            raise AssertionError(stream.getvalue())
        root = prepare({"passed": True, "tests": r.testsRun, "output": stream.getvalue()})
        print(str(root.resolve()), flush=True)
        return
    root = args.root.resolve()
    with run_lock(root):
        plan = verify(root)
        if args.command == "run":
            work(root, plan, args.limit)
        elif args.command == "checkpoint":
            checkpoint(root)
        elif args.command == "score":
            score(root, plan, args.limit)
        elif args.command == "review":
            from .review import review
            review(root, plan, args.limit)
        else:
            verify(root, historical=True)
            for marker in root.glob("**/completion.json"):
                from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import verify_unit
                verify_unit(marker.parent)
            print("Frozen sources and completed state-restoration units verified", flush=True)


if __name__ == "__main__":
    main()
