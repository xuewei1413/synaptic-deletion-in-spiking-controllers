"""Training and held-out validation with explicit phase gates."""

import argparse
import io
import os
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stdout
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from snn_mechanism_study.experiments.e1_m1.common import gym
from snn_mechanism_study.experiments.e2_m1.environment import capture, clone
from snn_mechanism_study.experiments.e6_prediction_pilot.records import native_truth, check_truth
from snn_mechanism_study.experiments.e6_sparse_increment.run import exact_record
from snn_mechanism_study.experiments.e6_joint_holdout.run import forecast
from .storage import (STUDY, MODELS, PROCESS_TOKEN, read, sha, arrays, receipt, check_ref, save_unit,
    complete, verify_unit, write_json, now, prepare, verify_run, enc, count, progress, space,
    inputs, zero_reference, anchor_step, prepare_validation, validation_plan)


def tests():
    suite = unittest.TestSuite()
    for name in ("e6_sparse_increment.test_model", "e6_risk_retention.test_model", "e6_new_networks.test_new_networks",
                 "e1_m1.test_e1.RecoveryTests", "e1_m1.test_e1.RecordingTests.test_original_controller_exact",
                 "e1_m1.test_e1.RecordingTests.test_e0_native_kernel_exact"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments." + name))
    stream = io.StringIO()
    with redirect_stdout(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"passed": True, "tests": result.testsRun, "output": stream.getvalue()}


def plan_sha(root):
    return sha(complete(root / "validation_inventory") / "completion.json")


def require_gate(root, name, expected):
    folder = complete(root / name)
    if folder is None:
        raise AssertionError("Missing phase gate: " + name)
    value = read(folder / "gate.json")
    ids = [r["id"] for r in value["entries"]]
    if len(ids) != len(expected) or set(ids) != set(expected) or value["plan_sha256"] != plan_sha(root):
        raise AssertionError("Phase gate inventory differs: " + name)
    return folder, value


def save_gate(root, name, entries, **extra):
    return save_unit(root / name, {"gate.json": {"entries": entries, "count": len(entries),
        "plan_sha256": plan_sha(root), "created_utc": now(), **extra}})


def originals(root, plan, limit=None):
    if complete(root / "anchor_gate"):
        require_gate(root, "anchor_gate", {a["id"] for a in plan["anchors"]})
        return
    encoder, produced = enc(root), 0
    for o in plan["originals"]:
        unit = complete(root / "originals" / o["id"])
        v = next(v for v in plan["variants"] if v["network_seed"] == o["network_seed"] and not v["deletion_count"])
        raw = arrays(check_ref(root, v["reference"]))
        if unit is None:
            space(root)
            env = gym.make("CartPole-v1")
            try:
                obs, _ = env.reset(seed=o["episode_seed"])
                snap = capture(env, obs)
            finally:
                env.close()
            data, runtime = native_truth(raw["w0"], np.zeros(128), encoder, snap, "closed_loop")
            quality = check_truth(data, raw["w0"], np.zeros(128), encoder, "closed_loop")
            unit = save_unit(root / "originals" / o["id"], {"original.json": {**o, "runtime": runtime,
                "not_validation_truth": True, "created_utc": now()}, "initial_environment.json": snap, "quality.json": quality}, data)
            produced += 1
        a = next(a for a in plan["anchors"] if a["original_id"] == o["id"])
        if complete(root / "anchors" / a["id"]) is None:
            data = arrays(unit)
            step = anchor_step(a["requested_step"], len(data["actions"]))
            env, obs = clone(read(unit / "initial_environment.json"))
            try:
                for j in range(step):
                    np.testing.assert_array_equal(obs, data["observations"][j])
                    np.testing.assert_array_equal(env.unwrapped.state, data["environment_states"][j])
                    obs, reward, terminated, truncated, _ = env.step(int(data["actions"][j]))
                    np.testing.assert_array_equal(obs, data["next_observations"][j])
                    if terminated or truncated or reward != data["rewards"][j]:
                        raise AssertionError("Original prefix failed exact environment replay")
                np.testing.assert_array_equal(obs, data["observations"][step])
                snap = capture(env, obs)
            finally:
                env.close()
            stimulus = data["observations"][step:step + 20]
            save_unit(root / "anchors" / a["id"], {"anchor.json": {**a, "actual_step": step,
                "fixed_windows": len(stimulus), "original_windows": len(data["actions"]),
                "original_physical_failure": bool(data["terminated"].any()), "fallback_used": step != a["requested_step"],
                "original": receipt(unit, root)}, "environment.json": snap},
                {"initial_v": data["start_v"][step], "fixed_inputs": stimulus,
                 "previous_counts": data["counts"][step - 1] if step else np.zeros(128)})
        progress(root, "preparing_new_parent_states")
        print(f"new-parent originals {count(root, 'originals')}/32", flush=True)
        if limit is not None and produced >= limit and count(root, "originals") < 32:
            return
    save_gate(root, "anchor_gate", [{"id": a["id"], **receipt(complete(root / "anchors" / a["id"]), root)} for a in plan["anchors"]])
    progress(root, "all_new_parent_states_frozen")


def checkpoint(root, kind):
    if complete(root / "checkpoints" / kind):
        return
    if kind == "training":
        paths = sorted((root / "training").glob("*/generations/*/attempt_*/completion.json"))
        expected, metadata = 1, "runtime.json"
    else:
        paths = sorted((root / kind).glob("*/attempt_*/completion.json"))
        expected, metadata = (6, "prediction.json") if kind == "predictions" else (4, "truth.json")
    if len(paths) != expected:
        raise AssertionError("Prespecified checkpoint count differs")
    save_unit(root / "checkpoints" / kind, {"checkpoint.json": {"kind": kind, "count": len(paths),
        "completion_sha256": {p.relative_to(root).as_posix(): sha(p) for p in paths},
        "worker_tokens": sorted({read(p.parent / metadata)["worker_token"] for p in paths}),
        "created_utc": now()}})


def verify_checkpoints(root):
    for kind in ("training", "predictions", "truth"):
        unit = complete(root / "checkpoints" / kind)
        if unit:
            value = read(unit / "checkpoint.json")
            if PROCESS_TOKEN in value["worker_tokens"]:
                raise AssertionError("A different worker process is required after checkpoint")
            for path, expected in value["completion_sha256"].items():
                if sha(root / path) != expected:
                    raise AssertionError("Completed checkpoint changed after resume")


def predict(root, plan, limit=None):
    require_gate(root, "anchor_gate", {a["id"] for a in plan["anchors"]})
    if complete(root / "prediction_gate"):
        return
    if count(root, "truth"):
        raise AssertionError("Forecasting after validation truth is forbidden")
    encoder, entries, zeros, produced = enc(root), [], [], 0
    for case in plan["cases"]:
        if case["deletion_count"] and complete(root / "zero_prediction_gate") is None:
            if len(zeros) != 192:
                raise AssertionError("All 192 zero predictions must pass first")
            save_gate(root, "zero_prediction_gate", zeros, passed=True)
        loaded = None
        for model in MODELS:
            identifier = case["id"] + "__" + model
            unit = complete(root / "predictions" / identifier)
            if unit is None:
                space(root)
                if loaded is None:
                    loaded = inputs(root, plan, case)
                raw, initial, env, replay = loaded
                data, runtime = forecast(raw, initial, encoder, env, case, model, replay)
                if runtime["formula_max_residual"] > 1e-12:
                    raise AssertionError("Prediction difference identity exceeded tolerance")
                zero = not case["deletion_count"]
                if zero:
                    exact_record(data, zero_reference(root, case), case["mode"])
                unit = save_unit(root / "predictions" / identifier, {"prediction.json": {"case": case,
                    "model": model, "runtime": runtime, "zero_exact": zero, "truth_count_when_saved": 0,
                    "plan_sha256": plan_sha(root), "pid": os.getpid(), "worker_token": PROCESS_TOKEN,
                    "future_perturbed_state_reads": 0, "fitted_on_new_parent": False, "created_utc": now()}}, data)
                produced += 1
            ref = {"id": identifier, **receipt(unit, root)}
            entries.append(ref)
            if not case["deletion_count"]:
                if not read(unit / "prediction.json")["zero_exact"]:
                    raise AssertionError("Saved zero prediction lacks native equality")
                zeros.append(ref)
            progress(root, "predicting_frozen_rules", zero_predictions_complete=len(zeros))
            if produced and produced % 12 == 0:
                print(f"new-parent predictions {count(root, 'predictions')}/1728", flush=True)
            if limit is not None and produced >= limit and len(entries) < 1728:
                return
    repeat = complete(root / "repeat_check")
    if repeat is None:
        first = next(c for c in plan["cases"] if c["deletion_count"])
        cases = [c for c in plan["cases"] if c["anchor_id"] == first["anchor_id"] and c["variant_id"] == first["variant_id"]]
        rows = []
        for case in cases:
            raw, initial, env, replay = inputs(root, plan, case)
            for model in MODELS:
                saved = arrays(complete(root / "predictions" / (case["id"] + "__" + model)))
                actual, _ = forecast(raw, initial, encoder, env, case, model, replay)
                if set(saved) != set(actual):
                    raise AssertionError("Repeated forecast schema differs")
                for key in saved:
                    np.testing.assert_array_equal(saved[key], actual[key], err_msg=key)
                rows.append({"case_id": case["id"], "model": model, "identical": True})
        if len(rows) != 6 or count(root, "truth"):
            raise AssertionError("Repeatability or prediction-first inventory differs")
        repeat = save_unit(root / "repeat_check", {"check.json": {"passed": True, "rows": rows, "truth_count": 0}})
    save_gate(root, "prediction_gate", entries, truth_count_at_seal=count(root, "truth"), repeat_check=receipt(repeat, root))
    progress(root, "all_predictions_sealed")


def prediction_gate(root, plan):
    folder, value = require_gate(root, "prediction_gate", {c["id"] + "__" + m for c in plan["cases"] for m in MODELS})
    if value["truth_count_at_seal"] != 0 or not read(check_ref(root, value["repeat_check"]) / "check.json")["passed"]:
        raise AssertionError("Prediction-first or repeatability gate failed")
    return folder


def truth(root, plan, limit=None):
    pg = prediction_gate(root, plan)
    if complete(root / "truth_gate"):
        return
    encoder, entries, zeros, produced = enc(root), [], [], 0
    for case in plan["cases"]:
        if case["deletion_count"] and complete(root / "zero_truth_gate") is None:
            if len(zeros) != 64:
                raise AssertionError("All 64 native zero branches must pass first")
            save_gate(root, "zero_truth_gate", zeros, passed=True)
        unit = complete(root / "truth" / case["id"])
        if unit is None:
            space(root)
            raw, initial, env, replay = inputs(root, plan, case)
            data, runtime = native_truth(raw["wd"], initial, encoder, env, case["mode"], replay)
            quality = check_truth(data, raw["wd"], initial, encoder, case["mode"])
            if not case["deletion_count"]:
                old = zero_reference(root, case)
                if set(old) != set(data):
                    raise AssertionError("Zero native schema differs")
                for key in data:
                    np.testing.assert_array_equal(old[key], data[key], err_msg=key)
                quality["all_original_values_identical"] = True
            unit = save_unit(root / "truth" / case["id"], {"truth.json": {"case": case, "runtime": runtime,
                "prediction_gate": receipt(pg, root), "pid": os.getpid(), "worker_token": PROCESS_TOKEN,
                "created_utc": now()}, "quality.json": quality}, data)
            produced += 1
        ref = {"id": case["id"], **receipt(unit, root)}
        entries.append(ref)
        if not case["deletion_count"]:
            zeros.append(ref)
        progress(root, "generating_validation_truth", zero_truth_complete=len(zeros))
        if produced:
            print(f"new-parent truth {count(root, 'truth')}/576", flush=True)
        if limit is not None and produced >= limit and len(entries) < 576:
            return
    save_gate(root, "truth_gate", entries, prediction_gate=receipt(pg, root))
    progress(root, "all_validation_truth_sealed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "train", "inventory", "originals", "predict", "truth", "score", "review", "checkpoint", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--kind", choices=("training", "predictions", "truth"))
    args = p.parse_args()
    if args.stage == "prepare":
        print(prepare(tests()), flush=True)
        return
    if args.root is None or (args.limit is not None and args.limit < 1):
        p.error("--root and positive --limit required")
    root = args.root.resolve()
    with run_lock(root):
        started, run_id = now(), uuid4().hex
        try:
            cfg = verify_run(root)
            if args.stage != "checkpoint":
                verify_checkpoints(root)
            if args.stage == "train":
                from .training import train
                train(root, cfg, args.limit)
            elif args.stage == "inventory":
                prepare_validation(root, cfg)
            elif args.stage == "checkpoint":
                if args.kind is None:
                    p.error("--kind required")
                checkpoint(root, args.kind)
            elif args.stage == "verify":
                for path in root.glob("**/completion.json"):
                    if "execution_sources" not in path.parts:
                        verify_unit(path.parent)
                print("New-parent frozen sources and complete units verified", flush=True)
            else:
                plan = validation_plan(root)
                if args.stage == "originals":
                    originals(root, plan, args.limit)
                elif args.stage == "predict":
                    predict(root, plan, args.limit)
                elif args.stage == "truth":
                    truth(root, plan, args.limit)
                elif args.stage == "score":
                    from .analysis import score
                    score(root, plan, args.limit)
                else:
                    from .review import review
                    review(root, plan, args.limit)
            save_unit(root / "executions" / run_id, {"execution.json": {"stage": args.stage, "argv": sys.argv,
                "started_utc": started, "finished_utc": now(), "pid": os.getpid(), "worker_token": PROCESS_TOKEN,
                "completed_normally": True}})
        except Exception as exc:
            write_json(root / ("failure_" + run_id + ".json"), {"stage": args.stage, "error": repr(exc),
                "pid": os.getpid(), "created_utc": now()})
            raise


if __name__ == "__main__":
    main()
