"""Branch-resumable execution with a hard prediction-before-truth gate."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import io
from pathlib import Path
import sys
import unittest
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from snn_mechanism_study.experiments.e1_m1.common import gym, load_encoder
from snn_mechanism_study.experiments.e2_m1.environment import capture, clone
from snn_mechanism_study.experiments.e6_prediction_pilot.records import native_truth, check_truth
from snn_mechanism_study.experiments.e6_sparse_increment.run import exact_record
from snn_mechanism_study.experiments.e6_sparse_increment.records import rollout as old_rollout
from snn_mechanism_study.experiments.e6_risk_retention.records import rollout as risk_rollout
from .storage import (PROJECT, STUDY, MODELS, Sources, arrays, read, sha, receipt, check_ref, save_unit,
    complete, verify_unit, write_json, prepare, verify_run, now, counts, progress, space, inputs,
    zero_reference, anchor_step)


def tests():
    suite = unittest.TestSuite()
    for module in ("e6_sparse_increment.test_model", "e6_risk_retention.test_model", "e6_joint_holdout.test_joint"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments." + module))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": result.testsRun, "output": stream.getvalue()}


def encoder():
    source = Sources()
    return source.encoder


def forecast(raw, initial, enc, env, case, model, replay):
    if model == "original_k16":
        return old_rollout(raw["w0"], raw["wd"], initial, enc, env, case["mode"], 16, True, replay)
    if model not in ("risk16", "magnitude32"):
        raise ValueError("Unregistered model")
    return risk_rollout(raw["w0"], raw["wd"], initial, enc, env, case["mode"], model, replay)


def gate(root, parent, key, expected):
    folder = complete(root / parent)
    if folder is None:
        raise AssertionError("Missing mandatory gate: " + parent)
    value = read(folder / "gate.json")
    refs = value[key]
    ids = [r["id"] for r in refs]
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise AssertionError("Gate inventory differs: " + parent)
    if value["plan_sha256"] != sha(root / "plan.json"):
        raise AssertionError("Gate refers to a different plan")
    return folder, value


def original_anchors(root, plan, limit=None):
    if complete(root / "anchor_gate"):
        gate(root, "anchor_gate", "anchors", {a["id"] for a in plan["anchors"]})
        return
    enc, produced = encoder(), 0
    for original in plan["originals"]:
        folder = complete(root / "originals" / original["id"])
        v = next(v for v in plan["variants"] if v["network_seed"] == original["network_seed"] and not v["deletion_count"])
        raw = arrays(check_ref(root, v["reference"]))
        if folder is None:
            space(root)
            env = gym.make("CartPole-v1")
            try:
                obs, _ = env.reset(seed=original["episode_seed"])
                snapshot = capture(env, obs)
            finally:
                env.close()
            data, runtime = native_truth(raw["w0"], np.zeros(128), enc, snapshot, "closed_loop")
            quality = check_truth(data, raw["w0"], np.zeros(128), enc, "closed_loop")
            folder = save_unit(root / "originals" / original["id"], {
                "original.json": {**original, "runtime": runtime, "created_utc": now(), "not_perturbed_truth": True},
                "initial_environment.json": snapshot, "quality.json": quality}, data)
            produced += 1
        a = next(a for a in plan["anchors"] if a["original_id"] == original["id"])
        if complete(root / "anchors" / a["id"]) is None:
            data = arrays(folder)
            step = anchor_step(a["requested_step"], len(data["actions"]))
            env, obs = clone(read(folder / "initial_environment.json"))
            try:
                for j in range(step):
                    np.testing.assert_array_equal(obs, data["observations"][j])
                    np.testing.assert_array_equal(env.unwrapped.state, data["environment_states"][j])
                    obs, reward, terminated, truncated, _ = env.step(int(data["actions"][j]))
                    np.testing.assert_array_equal(obs, data["next_observations"][j])
                    if terminated or truncated or reward != data["rewards"][j]:
                        raise AssertionError("Anchor prefix does not reproduce original")
                np.testing.assert_array_equal(obs, data["observations"][step])
                snapshot = capture(env, obs)
            finally:
                env.close()
            stimulus = data["observations"][step:step + 20].copy()
            meta = {**a, "actual_step": step, "original_windows": len(data["actions"]),
                "fixed_windows": len(stimulus), "original_physical_failure": bool(data["terminated"].any()),
                "fallback_used": step != a["requested_step"], "original": receipt(folder, root)}
            save_unit(root / "anchors" / a["id"], {"anchor.json": meta, "environment.json": snapshot},
                {"initial_v": data["start_v"][step].copy(),
                 "previous_counts": data["counts"][step - 1].copy() if step else np.zeros(128),
                 "fixed_inputs": stimulus})
        progress(root, "preparing_new_states")
        print(f"originals {counts(root, 'originals')}/16; anchors {counts(root, 'anchors')}/16", flush=True)
        if limit is not None and produced >= limit and counts(root, "originals") < 16:
            return
    refs = [{"id": a["id"], **receipt(complete(root / "anchors" / a["id"]), root)} for a in plan["anchors"]]
    save_unit(root / "anchor_gate", {"gate.json": {"anchors": refs, "originals_count": 16,
        "truth_count": counts(root, "truth"), "plan_sha256": sha(root / "plan.json"), "created_utc": now()}})
    progress(root, "new_states_frozen")


def verify_checkpoint(root, kind):
    folder = complete(root / "checkpoints" / kind)
    if folder:
        value = read(folder / "checkpoint.json")
        for rel, expected in value["completion_sha256"].items():
            if sha(root / rel) != expected:
                raise AssertionError("Completed unit changed after process exit")
        if value["pid"] == os.getpid() or os.getpid() in value.get("data_worker_pids", []):
            raise AssertionError("Resume check requires a different process")


def checkpoint(root, kind):
    expected = 6 if kind == "predictions" else 4
    markers = sorted((root / kind).glob("*/attempt_*/completion.json"))
    if len(markers) != expected:
        raise AssertionError("Checkpoint count differs")
    if complete(root / "checkpoints" / kind):
        return
    filename = "prediction.json" if kind == "predictions" else "truth.json"
    workers = sorted({read(p.parent / filename)["pid"] for p in markers})
    save_unit(root / "checkpoints" / kind, {"checkpoint.json": {"pid": os.getpid(), "count": len(markers),
        "data_worker_pids": workers,
        "completion_sha256": {p.relative_to(root).as_posix(): sha(p) for p in markers}, "created_utc": now()}})


def predict(root, plan, limit=None):
    gate(root, "anchor_gate", "anchors", {a["id"] for a in plan["anchors"]})
    verify_checkpoint(root, "predictions")
    if complete(root / "prediction_gate"):
        return
    if counts(root, "truth"):
        raise AssertionError("New predictions cannot run after any validation truth")
    enc, entries, zeros, produced = encoder(), [], [], 0
    for case in plan["cases"]:
        if case["deletion_count"] and complete(root / "zero_prediction_gate") is None:
            if len(zeros) != 96:
                raise AssertionError("All 96 zero predictions must pass first")
            save_unit(root / "zero_prediction_gate", {"gate.json": {"entries": zeros, "passed": True,
                "plan_sha256": sha(root / "plan.json"), "comparison": "original episode slice, bitwise"}})
        loaded = None
        for model in MODELS:
            identifier = case["id"] + "__" + model
            folder = complete(root / "predictions" / identifier)
            if folder is None:
                space(root)
                if loaded is None:
                    loaded = inputs(root, plan, case)
                raw, initial, env, replay = loaded
                data, runtime = forecast(raw, initial, enc, env, case, model, replay)
                if runtime["formula_max_residual"] > 1e-12:
                    raise AssertionError("Prediction formula residual too large")
                zero = not case["deletion_count"]
                if zero:
                    exact_record(data, zero_reference(root, case), case["mode"])
                folder = save_unit(root / "predictions" / identifier, {"prediction.json": {"case": case,
                    "model": model, "runtime": runtime, "zero_exact": zero, "created_utc": now(), "pid": os.getpid(),
                    "perturbed_future_truth_reads": 0, "truth_count_when_saved": 0,
                    "plan_sha256": sha(root / "plan.json")}}, data)
                produced += 1
            ref = {"id": identifier, **receipt(folder, root)}
            entries.append(ref)
            if not case["deletion_count"]:
                if not read(folder / "prediction.json")["zero_exact"]:
                    raise AssertionError("Saved zero prediction lacks native equality check")
                zeros.append(ref)
            progress(root, "predicting", predictions=len(entries), zero_predictions_complete=len(zeros))
            if len(entries) % 12 == 0:
                print(f"predictions {len(entries)}/1632", flush=True)
            if limit is not None and produced >= limit and len(entries) < 1632:
                return
    repeat = complete(root / "repeat_check")
    if repeat is None:
        first = next(c for c in plan["cases"] if c["deletion_count"])
        cases = [c for c in plan["cases"] if c["anchor_id"] == first["anchor_id"] and c["variant_id"] == first["variant_id"]]
        rows = []
        for case in cases:
            raw, initial, env, replay = inputs(root, plan, case)
            for model in MODELS:
                folder = complete(root / "predictions" / (case["id"] + "__" + model))
                saved = arrays(folder)
                repeated, _ = forecast(raw, initial, enc, env, case, model, replay)
                if set(saved) != set(repeated):
                    raise AssertionError("Repeat schema differs")
                for key in saved:
                    np.testing.assert_array_equal(saved[key], repeated[key], err_msg=key)
                rows.append({"case_id": case["id"], "model": model, "all_arrays_identical": True})
        if len(rows) != 6 or counts(root, "truth"):
            raise AssertionError("Repeat inventory or prediction-first order differs")
        repeat = save_unit(root / "repeat_check", {"check.json": {"passed": True, "rows": rows, "truth_count": 0}})
    save_unit(root / "prediction_gate", {"gate.json": {"entries": entries, "count": 1632,
        "truth_count_at_seal": counts(root, "truth"), "repeat_check": receipt(repeat, root),
        "plan_sha256": sha(root / "plan.json"), "created_utc": now()}})
    progress(root, "all_predictions_sealed", predictions=1632, truths=0)


def prediction_gate(root, plan):
    folder, value = gate(root, "prediction_gate", "entries", {c["id"] + "__" + m for c in plan["cases"] for m in MODELS})
    if value["truth_count_at_seal"] != 0 or not read(check_ref(root, value["repeat_check"]) / "check.json")["passed"]:
        raise AssertionError("Prediction-first or repeatability gate failed")
    return folder


def truth(root, plan, limit=None):
    pg = prediction_gate(root, plan)
    verify_checkpoint(root, "truth")
    if complete(root / "truth_gate"):
        return
    enc, entries, zeros, produced = encoder(), [], [], 0
    for case in plan["cases"]:
        if case["deletion_count"] and complete(root / "zero_truth_gate") is None:
            if len(zeros) != 32:
                raise AssertionError("All 32 native zero branches must pass first")
            save_unit(root / "zero_truth_gate", {"gate.json": {"entries": zeros, "passed": True,
                "plan_sha256": sha(root / "plan.json")}})
        folder = complete(root / "truth" / case["id"])
        if folder is None:
            space(root)
            raw, initial, env, replay = inputs(root, plan, case)
            data, runtime = native_truth(raw["wd"], initial, enc, env, case["mode"], replay)
            quality = check_truth(data, raw["wd"], initial, enc, case["mode"])
            if not case["deletion_count"]:
                original = zero_reference(root, case)
                if set(original) != set(data):
                    raise AssertionError("Zero native schema differs")
                for key in data:
                    np.testing.assert_array_equal(data[key], original[key], err_msg=key)
                quality["all_original_slice_arrays_identical"] = True
            folder = save_unit(root / "truth" / case["id"], {"truth.json": {"case": case, "runtime": runtime,
                "prediction_gate": receipt(pg, root), "created_utc": now(), "pid": os.getpid()}, "quality.json": quality}, data)
            produced += 1
        ref = {"id": case["id"], **receipt(folder, root)}
        entries.append(ref)
        if not case["deletion_count"]:
            zeros.append(ref)
        progress(root, "generating_truth", truths=len(entries), zero_truth_complete=len(zeros))
        print(f"truth {len(entries)}/544", flush=True)
        if limit is not None and produced >= limit and len(entries) < 544:
            return
    save_unit(root / "truth_gate", {"gate.json": {"entries": entries, "count": 544,
        "prediction_gate": receipt(pg, root), "plan_sha256": sha(root / "plan.json"), "created_utc": now()}})
    progress(root, "all_truth_sealed", predictions=1632, truths=544)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "originals", "predict", "truth", "checkpoint", "score", "review", "verify"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--kind", choices=("predictions", "truth"))
    args = parser.parse_args()
    if args.stage == "prepare":
        print(prepare(tests()), flush=True)
        return
    if args.root is None or (args.limit is not None and args.limit < 1):
        parser.error("--root and positive --limit required")
    root = args.root.resolve()
    with run_lock(root):
        started, identifier = now(), uuid4().hex
        try:
            plan = verify_run(root)
            if args.stage == "originals":
                original_anchors(root, plan, args.limit)
            elif args.stage == "predict":
                predict(root, plan, args.limit)
            elif args.stage == "truth":
                truth(root, plan, args.limit)
            elif args.stage == "checkpoint":
                if args.kind is None:
                    parser.error("--kind required")
                checkpoint(root, args.kind)
            elif args.stage == "score":
                from .analysis import score
                score(root, plan, args.limit)
            elif args.stage == "review":
                from .review import review
                review(root, plan, args.limit)
            else:
                verify_checkpoint(root, "predictions")
                verify_checkpoint(root, "truth")
                for p in root.glob("**/completion.json"):
                    if "execution_sources" not in p.parts:
                        verify_unit(p.parent)
                print("Frozen sources and all completed units verified", flush=True)
            save_unit(root / "executions" / identifier, {"execution.json": {"argv": sys.argv, "pid": os.getpid(),
                "started_utc": started, "finished_utc": now(), "stage": args.stage, "completed_normally": True}})
        except Exception as exc:
            write_json(root / ("failure_" + uuid4().hex + ".json"), {"stage": args.stage, "error": repr(exc),
                "pid": os.getpid(), "created_utc": now()})
            raise


if __name__ == "__main__":
    main()
