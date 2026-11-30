"""Execute and resume the approved calibration and crossed measurement units."""

import argparse
import io
import os
from pathlib import Path
import unittest
from .storage import (PROJECT, TOKEN, read, sha, write_json, save_unit, complete, arrays, receipt,
    now, np, count, existing, space, progress, prepare, verify, permit, context, native_reference)
from .kernel import simulate
from .checks import check, exact_native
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
        c = read(u / "checkpoint.json")
        assert TOKEN not in c["worker_tokens"], "Resume in another worker process"
        for rel, expected in c["files"].items():
            assert sha(stage / rel) == expected


def work(root, phase, plan, limit):
    permit(root, phase)
    stage = root / phase
    if complete(stage / "branch_gate"):
        return
    check_checkpoint(stage)
    produced = 0
    for c in plan["cases"]:
        if existing(stage / "branches" / c["id"]):
            continue
        space(root)
        w, enc, initial, env, inputs = context(str(root), c["anchor_id"], c["variant_id"])
        data, runtime = simulate(w, enc, initial, env, inputs if c["mode"] == "fixed_input" else None, c["operation"], c["mode"])
        quality = check(data, w, enc, initial, env, c["operation"], c["mode"])
        if c["operation"]["arm"] == "sham" and c["dose"] == 0:
            exact_native(data, native_reference(root, c["anchor_id"], c["mode"]), c["mode"])
        save_unit(stage / "branches" / c["id"], {"record.json": {"case": c, "runtime": runtime,
            "worker_token": TOKEN, "pid": os.getpid(), "created_utc": now()}, "quality.json": quality}, data)
        produced += 1
        progress(root, phase, "running", last_completed=c["id"])
        print(f"{phase} branches {count(stage, 'branches')}/{len(plan['cases'])} {c['id']}", flush=True)
        if limit is not None and produced >= limit:
            return
    entries = [{"id": c["id"], **receipt(complete(stage / "branches" / c["id"]), stage)} for c in plan["cases"]]
    save_unit(stage / "branch_gate", {"gate.json": {"entries": entries, "count": len(entries), "plan_sha256": sha(stage / "plan.json"), "created_utc": now()}})
    progress(root, phase, "saved_pending_review")


def review(root, phase, plan, limit):
    permit(root, phase)
    stage = root / phase
    if complete(stage / "delivery"):
        return
    assert complete(stage / "branch_gate")
    produced = 0
    for c in plan["cases"]:
        if existing(stage / "reviews" / c["id"]):
            continue
        u = complete(stage / "branches" / c["id"])
        assert read(u / "record.json")["case"] == c
        data = arrays(u)
        w, enc, initial, env, inputs = context(str(root), c["anchor_id"], c["variant_id"])
        q = check(data, w, enc, initial, env, c["operation"], c["mode"])
        assert q == read(u / "quality.json")
        if c["operation"]["arm"] == "sham" and c["dose"] == 0:
            exact_native(data, native_reference(root, c["anchor_id"], c["mode"]), c["mode"])
        sham = next(z for z in plan["cases"] if z["anchor_id"] == c["anchor_id"] and z["variant_id"] == c["variant_id"] and z["mode"] == c["mode"] and z["operation"]["arm"] == "sham")
        base = arrays(complete(stage / "branches" / sham["id"]))
        if c["mode"] == "fixed_input":
            for key in ("dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes"):
                np.testing.assert_array_equal(data[key][:, :, :126], base[key][:, :, :126])
            np.testing.assert_array_equal(data["observations"], inputs)
        else:
            n = min(len(data["actions"]), len(base["actions"]))
            bad = np.flatnonzero(data["actions"][:n] != base["actions"][:n])
            cut = int(bad[0] + 1) if len(bad) else n
            np.testing.assert_array_equal(data["observations"][:cut], base["observations"][:cut])
            twin = next(t for t in plan["cases"] if t["anchor_id"] == c["anchor_id"] and t["variant_id"] == c["variant_id"] and t["mode"] == "fixed_input" and t["operation"] == c["operation"])
            fixed = arrays(complete(stage / "branches" / twin["id"]))
            original = native_reference(root, c["anchor_id"], "closed_loop")
            rn = min(len(data["actions"]), len(original["actions"]))
            rb = np.flatnonzero(data["actions"][:rn] != original["actions"][:rn])
            reference_cut = min(20, int(rb[0] + 1) if len(rb) else rn)
            for key in ("observations", "start_v", "counts", "actions", "dense_spikes", "dense_v_pre", "dense_v_post"):
                np.testing.assert_array_equal(data[key][:reference_cut], fixed[key][:reference_cut])
        save_unit(stage / "reviews" / c["id"], {"review.json": {"passed": True, "quality": q,
            "record": receipt(u, stage), "original_zero_exact": c["operation"]["arm"] == "sham" and c["dose"] == 0}})
        produced += 1
        progress(root, phase, "reviewing_saved_records", last_reviewed=c["id"])
        print(f"{phase} reviews {count(stage, 'reviews')}/{len(plan['cases'])}", flush=True)
        if limit is not None and produced >= limit:
            return
    from .analysis import finalize
    finalize(root, phase, plan)


def tests():
    modules = ("e3c_output_cross.test_cross", "e3_a_boundary.test_boundary", "e3_b_pilot.test_pilot", "e3_b_closed_loop.test_closed_loop")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments." + n) for n in modules)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    return {"passed": True, "tests": result.testsRun, "output": stream.getvalue()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "work", "checkpoint", "review", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--phase", choices=("calibration", "measurement"), default="calibration")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.command == "prepare":
        print(prepare(tests()), flush=True)
        return
    root = a.root.resolve()
    with run_lock(root):
        verify(root, historical=a.command == "verify")
        plan = read(root / a.phase / "plan.json")
        if a.command == "work":
            work(root, a.phase, plan, a.limit)
        elif a.command == "review":
            review(root, a.phase, plan, a.limit)
        elif a.command == "checkpoint":
            checkpoint(root, a.phase)


if __name__ == "__main__":
    main()
