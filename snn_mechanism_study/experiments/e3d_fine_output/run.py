"""Resumable workers for calibration, output scans and sealed closed-loop cases."""

import argparse
import io
import os
from pathlib import Path
import unittest
from .storage import (TOKEN, SOURCE, np, read, sha, save_unit, complete, arrays, receipt, now,
    existing, count, space, progress, prepare, verify, permit, plan, ledger, full_context, old_sham)
from .kernel import operation, output_replay, simulate
from .checks import replay_check, full_check, compare_output, exact_native, closed_prefix, OUTPUT_FIELDS
from ..e0_m1.full_io import run_lock


def checkpoint(root, phase):
    stage = root / phase
    if complete(stage / "checkpoint"):
        return
    markers = sorted((stage / "branches").glob("*/attempt_*/completion.json"))
    assert len(markers) == 8
    save_unit(stage / "checkpoint", {"checkpoint.json": {"worker_tokens": sorted({read(p.parent / "record.json")["worker_token"] for p in markers}),
        "files": {p.relative_to(stage).as_posix(): sha(p) for p in markers}, "created_utc": now()}})


def check_checkpoint(stage):
    u = complete(stage / "checkpoint")
    if u:
        q = read(u / "checkpoint.json")
        assert TOKEN not in q["worker_tokens"], "Checkpoint requires a new worker process"
        for rel, expected in q["files"].items():
            assert sha(stage / rel) == expected


def validate_zero(root, phase, c, data):
    if c["operation"]["index"]:
        return
    if phase == "scan":
        base = ledger(str(root), c["anchor_id"], c["variant_id"])
        for key in OUTPUT_FIELDS:
            np.testing.assert_array_equal(data[key], base[key], err_msg=key)
    else:
        source_phase = "calibration" if phase == "calibration" else "measurement"
        exact_native(data, old_sham(source_phase, c["anchor_id"], c["variant_id"], c["mode"]), c["mode"])


def work(root, phase, limit):
    permit(root, phase)
    p, stage = plan(root, phase), root / phase
    if complete(stage / "branch_gate"):
        return
    check_checkpoint(stage)
    made, saved, reviewed = 0, count(stage, "branches"), count(stage, "reviews")
    for c in p["cases"]:
        if existing(stage / "branches" / c["id"]):
            continue
        space(root)
        if phase == "scan":
            raw = ledger(str(root), c["anchor_id"], c["variant_id"])
            data = output_replay(raw["initial"], raw["incoming"], c["operation"])
            q = replay_check(data, raw["incoming"], raw["initial"], c["operation"])
            runtime = {"output_states": 2, "fixed_upstream_only": True, "not_a_closed_loop_simulator": True}
        else:
            w, enc, initial, env, inputs = full_context(root, c["anchor_id"], c["variant_id"])
            data, runtime = simulate(w, enc, initial, env, inputs if c["mode"] == "fixed_input" else None, c["operation"], c["mode"])
            q = full_check(data, w, enc, initial, env, c["operation"], c["mode"])
        validate_zero(root, phase, c, data)
        save_unit(stage / "branches" / c["id"], {"record.json": {"case": c, "runtime": runtime,
            "worker_token": TOKEN, "pid": os.getpid(), "created_utc": now()}, "quality.json": q}, data)
        made, saved = made + 1, saved + 1
        if phase != "scan" or made % 16 == 0 or (limit is not None and made >= limit):
            progress(root, phase, "running", saved, reviewed, last_completed=c["id"])
            print(f"{phase} saved {saved}/{len(p['cases'])}", flush=True)
        if limit is not None and made >= limit:
            return
    entries = [{"id": c["id"], **receipt(complete(stage / "branches" / c["id"]), root)} for c in p["cases"]]
    save_unit(stage / "branch_gate", {"gate.json": {"entries": entries, "count": len(entries), "created_utc": now()}})
    progress(root, phase, "saved_pending_review")


def review(root, phase, limit):
    permit(root, phase)
    stage, p = root / phase, plan(root, phase)
    if complete(stage / "delivery"):
        return
    gate = complete(stage / "branch_gate")
    assert gate
    entries = {e["id"]: e for e in read(gate / "gate.json")["entries"]}
    assert len(entries) == len(p["cases"])
    check_checkpoint(stage)
    made, saved, reviewed = 0, count(stage, "branches"), count(stage, "reviews")
    for c in p["cases"]:
        if existing(stage / "reviews" / c["id"]):
            continue
        u = complete(stage / "branches" / c["id"])
        assert sha(u / "completion.json") == entries[c["id"]]["completion_sha256"]
        assert read(u / "record.json")["case"] == c
        data, prefix = arrays(u), {}
        raw = ledger(str(root), c["anchor_id"], c["variant_id"])
        if phase == "scan":
            q = replay_check(data, raw["incoming"], raw["initial"], c["operation"])
        else:
            w, enc, initial, env, inputs = full_context(root, c["anchor_id"], c["variant_id"])
            q = full_check(data, w, enc, initial, env, c["operation"], c["mode"])
            if c["mode"] == "fixed_input":
                light = output_replay(raw["initial"], raw["incoming"], c["operation"])
                replay_check(light, raw["incoming"], raw["initial"], c["operation"])
                compare_output(light, data)
                np.testing.assert_array_equal(data["observations"], raw["observations"])
                base = old_sham("calibration", c["anchor_id"], c["variant_id"], "fixed_input")
                for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"):
                    np.testing.assert_array_equal(data[key][:, :, :126], base[key][:, :, :126])
                prefix = {"fixed_output_replay_bitwise_equal": True}
            else:
                if phase == "calibration":
                    light = output_replay(raw["initial"], raw["incoming"], c["operation"])
                else:
                    cid = c["id"].rsplit("__", 1)[0] + "__r"
                    light = arrays(complete(root / "scan/branches" / cid))
                ov = f"n{c['network_seed']}_s00"
                original = old_sham("calibration" if phase == "calibration" else "measurement", c["anchor_id"], ov, "closed_loop")
                prefix = closed_prefix(data, original, light, raw["incoming"])
        assert q == read(u / "quality.json")
        validate_zero(root, phase, c, data)
        save_unit(stage / "reviews" / c["id"], {"review.json": {"passed": True, "quality": q, "prefix": prefix, "record": receipt(u, root)}})
        made, reviewed = made + 1, reviewed + 1
        if phase != "scan" or made % 16 == 0 or (limit is not None and made >= limit):
            progress(root, phase, "reviewing_saved_records", saved, reviewed)
            print(f"{phase} reviewed {reviewed}/{len(p['cases'])}", flush=True)
        if limit is not None and made >= limit:
            return
    from .analysis import finalize
    finalize(root, phase)


def tests():
    names = ("e3d_fine_output.test_fine", "e3c_output_cross.test_cross", "e3_a_boundary.test_boundary", "e3_b_pilot.test_pilot", "e3_b_closed_loop.test_closed_loop")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments." + n) for n in names)
    s = io.StringIO()
    result = unittest.TextTestRunner(stream=s, verbosity=2).run(suite)
    assert result.wasSuccessful(), s.getvalue()
    return {"passed": True, "tests": result.testsRun, "output": s.getvalue()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("tests", "prepare", "work", "checkpoint", "review", "verify"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--phase", choices=("calibration", "scan", "closed"), default="calibration")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    if a.command == "tests":
        print(tests()["output"], flush=True)
        return
    if a.command == "prepare":
        print(prepare(tests()), flush=True)
        return
    root = a.root.resolve()
    with run_lock(root):
        verify(root, historical=a.command == "verify")
        if a.command == "work":
            work(root, a.phase, a.limit)
        elif a.command == "checkpoint":
            checkpoint(root, a.phase)
        elif a.command == "review":
            review(root, a.phase, a.limit)


if __name__ == "__main__":
    main()
