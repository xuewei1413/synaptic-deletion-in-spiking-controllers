"""Resumable prediction-first execution; numerical rules are imported unchanged."""

import argparse
import io
import os
from pathlib import Path
import unittest
from .storage import (PROJECT, STUDY, SOURCE, MODELS, MODES, TOKEN, read, sha, write_json,
    save_unit, complete, verify_unit, arrays, receipt, check_ref, now, count, space, progress,
    prepare, verify, permit, case_inputs, truth_unit, encoder, zero_reference, anchor_step, gym, np)
from ..e0_m1.full_io import run_lock
from ..e6_long_memory.model import rollout
from ..e6_long_memory.checks import check
from ..e6_prediction_pilot.records import native_truth, check_truth
from ..e6_sparse_increment.run import exact_record
from ..e6_state_restoration.review import environment_check
from ..e2_m1.environment import capture, clone


def existing(parent):
    paths = list(parent.glob("attempt_*/completion.json"))
    if len(paths) > 1:
        raise AssertionError("Multiple complete units: " + str(parent))
    return paths[0].parent if paths else None


def checkpoint(root, phase, kind):
    stage = root / phase
    if complete(stage / "checkpoints" / kind):
        return
    markers = sorted((stage / kind).glob("*/attempt_*/completion.json"))
    expected, metadata = (6, "prediction.json") if kind == "predictions" else (4, "truth.json")
    assert len(markers) == expected
    save_unit(stage / "checkpoints" / kind, {"checkpoint.json": {
        "worker_tokens": sorted({read(p.parent / metadata)["worker_token"] for p in markers}),
        "files": {p.relative_to(stage).as_posix(): sha(p) for p in markers}, "created_utc": now()}})


def verify_checkpoint(stage, kind):
    unit = complete(stage / "checkpoints" / kind)
    if unit:
        cp = read(unit / "checkpoint.json")
        assert TOKEN not in cp["worker_tokens"], "Resume must use a different worker process"
        for rel, expected in cp["files"].items():
            assert sha(stage / rel) == expected, "Completed checkpoint changed"


def gate(stage, name, entries, **extra):
    return save_unit(stage / name, {"gate.json": {"entries": entries, "count": len(entries),
        "plan_sha256": sha(stage / "plan.json"), "created_utc": now(), **extra}})


def originals(root, plan, limit):
    permit(root, "holdout")
    stage = root / "holdout"
    if complete(stage / "anchor_gate"):
        return
    enc, produced = encoder(root), 0
    for o in plan["originals"]:
        unit = complete(stage / "originals" / o["id"])
        zero = next(v for v in plan["variants"] if v["network_seed"] == o["network_seed"] and not v["deletion_count"])
        raw = arrays(check_ref(stage, zero["reference"]))
        if unit is None:
            space(root)
            env = gym.make("CartPole-v1")
            try:
                obs, _ = env.reset(seed=o["episode_seed"])
                initial = capture(env, obs)
            finally:
                env.close()
            data, runtime = native_truth(raw["w0"], np.zeros(128), enc, initial, "closed_loop")
            quality = check_truth(data, raw["w0"], np.zeros(128), enc, "closed_loop")
            quality["environment"] = environment_check(data, initial)
            unit = save_unit(stage / "originals" / o["id"], {"original.json": {**o, "runtime": runtime,
                "not_validation_truth": True, "created_utc": now()}, "initial_environment.json": initial, "quality.json": quality}, data)
            produced += 1
        a = next(a for a in plan["anchors"] if a["original_id"] == o["id"])
        if complete(stage / "anchors" / a["id"]) is None:
            data = arrays(unit)
            step = anchor_step(a["requested_step"], len(data["actions"]))
            env, obs = clone(read(unit / "initial_environment.json"))
            try:
                for j in range(step):
                    np.testing.assert_array_equal(obs, data["observations"][j])
                    np.testing.assert_array_equal(env.unwrapped.state, data["environment_states"][j])
                    obs, reward, terminated, truncated, _ = env.step(int(data["actions"][j]))
                    np.testing.assert_array_equal(obs, data["next_observations"][j])
                    assert not (terminated or truncated) and reward == data["rewards"][j]
                np.testing.assert_array_equal(obs, data["observations"][step])
                snapshot = capture(env, obs)
            finally:
                env.close()
            fixed = data["observations"][step:step + 20]
            save_unit(stage / "anchors" / a["id"], {"anchor.json": {**a, "actual_step": step,
                "fixed_windows": len(fixed), "original_windows": len(data["actions"]),
                "original_physical_failure": bool(data["terminated"].any()),
                "fallback_used": step != a["requested_step"], "original": receipt(unit, stage)}, "environment.json": snapshot},
                {"initial_v": data["start_v"][step], "fixed_inputs": fixed,
                 "previous_counts": data["counts"][step - 1] if step else np.zeros(128)})
        progress(root, "holdout", "preparing_originals")
        print(f"originals {count(stage, 'originals')}/32", flush=True)
        if limit is not None and produced >= limit:
            break
    if count(stage, "anchors") == 32:
        gate(stage, "anchor_gate", [{"id": a["id"], **receipt(complete(stage / "anchors" / a["id"]), stage)} for a in plan["anchors"]])


def predict(root, phase, plan, limit):
    permit(root, phase)
    stage = root / phase
    if complete(stage / "prediction_gate"):
        return
    assert not count(stage, "truth"), "No forecasts may be added after new truth"
    if phase == "holdout":
        assert complete(stage / "anchor_gate") is not None
    verify_checkpoint(stage, "predictions")
    enc, produced = encoder(root), 0
    for c in plan["cases"]:
        if c["deletion_count"] and complete(stage / "zero_prediction_gate") is None:
            zeros = [z for z in plan["cases"] if not z["deletion_count"]]
            entries = [{"id": z["id"] + "__" + m,
                        **receipt(complete(stage / "predictions" / (z["id"] + "__" + m)), stage)} for z in zeros for m in MODELS]
            assert len(entries) == 192
            gate(stage, "zero_prediction_gate", entries, passed=True)
        loaded = None
        for model in MODELS:
            identifier = c["id"] + "__" + model
            parent = stage / "predictions" / identifier
            if existing(parent):
                continue
            space(root)
            if loaded is None:
                loaded = case_inputs(root, phase, plan, c)
            raw, initial, env, replay = loaded
            data, runtime = rollout(raw["w0"], raw["wd"], initial, enc, env, model, c["mode"], replay)
            assert not runtime["oracle_neural_state"] and runtime["post_hoc_target"] is None
            assert runtime["future_true_inputs"] == (c["mode"] == "fixed_input")
            assert runtime["max_hidden_information_entries"] <= (20 if model == "long20" else 36)
            np.testing.assert_array_equal(data["dense_v_pre"] >= .4, data["dense_spikes"])
            np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
            if not c["deletion_count"]:
                exact_record(data, zero_reference(SOURCE if phase == "regression" else stage, c), c["mode"])
            save_unit(parent, {"prediction.json": {"case": c, "model": model, "runtime": runtime,
                "worker_token": TOKEN, "pid": os.getpid(), "created_utc": now(), "new_truth_count_when_saved": 0,
                "source_truth_loaded_by_predictor": False, "phase": phase}}, data)
            produced += 1
            progress(root, phase, "predicting", last_completed=identifier)
            print(f"{phase} predictions {count(stage, 'predictions')}/1728 {identifier}", flush=True)
            if limit is not None and produced >= limit:
                return
    if count(stage, "predictions") != 1728:
        raise AssertionError("Unexpected forecast inventory")
    if phase == "regression":
        seal_predictions(root, phase, plan)
    else:
        progress(root, phase, "all_formal_predictions_saved_repeats_pending")


def repeats(root, plan, limit):
    permit(root, "holdout")
    stage = root / "holdout"
    if complete(stage / "prediction_gate"):
        return
    assert count(stage, "predictions") == 1728 and not count(stage, "truth")
    produced = 0
    for case_id in plan["repeat_cases"]:
        c = next(c for c in plan["cases"] if c["id"] == case_id)
        raw, initial, env, replay = case_inputs(root, "holdout", plan, c)
        for m in MODELS:
            identifier = case_id + "__" + m
            if complete(stage / "repeats" / identifier):
                continue
            space(root)
            data, runtime = rollout(raw["w0"], raw["wd"], initial, encoder(root), env, m, c["mode"], replay)
            old = arrays(complete(stage / "predictions" / identifier))
            assert set(data) == set(old)
            for key in data:
                np.testing.assert_array_equal(data[key], old[key], err_msg=key)
            save_unit(stage / "repeats" / identifier, {"repeat.json": {"passed": True, "runtime": runtime,
                "worker_token": TOKEN, "created_utc": now(), "all_saved_arrays_equal": True}}, data)
            produced += 1
            progress(root, "holdout", "repeating_prespecified_forecasts", repeats_complete=count(stage, "repeats"))
            if limit is not None and produced >= limit:
                return
    assert count(stage, "repeats") == 6
    seal_predictions(root, "holdout", plan)


def seal_predictions(root, phase, plan):
    stage = root / phase
    if complete(stage / "prediction_gate"):
        return
    entries = [{"id": c["id"] + "__" + m,
                **receipt(complete(stage / "predictions" / (c["id"] + "__" + m)), stage)} for c in plan["cases"] for m in MODELS]
    assert len(entries) == 1728 and not count(stage, "truth")
    repeat_refs = []
    if phase == "holdout":
        repeat_refs = [{"id": c + "__" + m, **receipt(complete(stage / "repeats" / (c + "__" + m)), stage)}
                       for c in plan["repeat_cases"] for m in MODELS]
        assert len(repeat_refs) == 6
    gate(stage, "prediction_gate", entries, all_predictions_and_repeats_sealed=True,
         repeats=repeat_refs, new_truth_count=0, phase=phase)
    progress(root, phase, "predictions_sealed")


def truth(root, plan, limit):
    permit(root, "holdout", truth=True)
    stage = root / "holdout"
    if complete(stage / "truth_gate"):
        return
    verify_checkpoint(stage, "truth")
    enc, produced = encoder(root), 0
    for c in plan["cases"]:
        if c["deletion_count"] and complete(stage / "zero_truth_gate") is None:
            zeros = [z for z in plan["cases"] if not z["deletion_count"]]
            gate(stage, "zero_truth_gate", [{"id": z["id"], **receipt(complete(stage / "truth" / z["id"]), stage)} for z in zeros], passed=True)
        if existing(stage / "truth" / c["id"]):
            continue
        space(root)
        raw, initial, env, replay = case_inputs(root, "holdout", plan, c)
        data, runtime = native_truth(raw["wd"], initial, enc, env, c["mode"], replay)
        quality = check_truth(data, raw["wd"], initial, enc, c["mode"])
        if c["mode"] == "closed_loop":
            quality["environment"] = environment_check(data, env)
        if not c["deletion_count"]:
            expected = zero_reference(stage, c)
            assert set(data) == set(expected)
            for key in data:
                np.testing.assert_array_equal(data[key], expected[key], err_msg=key)
        save_unit(stage / "truth" / c["id"], {"truth.json": {"case": c, "runtime": runtime,
            "worker_token": TOKEN, "pid": os.getpid(), "created_utc": now(),
            "prediction_gate_sha256": sha(complete(stage / "prediction_gate") / "completion.json")}, "quality.json": quality}, data)
        produced += 1
        progress(root, "holdout", "collecting_truth", last_completed=c["id"])
        print(f"holdout truth {count(stage, 'truth')}/576 {c['id']}", flush=True)
        if limit is not None and produced >= limit:
            return
    gate(stage, "truth_gate", [{"id": c["id"], **receipt(complete(stage / "truth" / c["id"]), stage)} for c in plan["cases"]])
    progress(root, "holdout", "all_truth_saved")


def startup_check(root, phase, plan):
    stage = root / phase
    if complete(stage / "startup_check"):
        return
    verify_checkpoint(stage, "predictions")
    cp = read(complete(stage / "checkpoints/predictions") / "checkpoint.json")
    rows = []
    for rel in cp["files"]:
        u = stage / rel
        p = arrays(u.parent)
        meta = read(u.parent / "prediction.json")
        c, model = meta["case"], meta["model"]
        raw, v, env, _ = case_inputs(root, phase, plan, c)
        quality = check(p, raw["w0"], raw["wd"], v, encoder(root), model)
        ec = environment_check(p, env) if c["mode"] == "closed_loop" else None
        rows.append({"id": c["id"] + "__" + model, "reconstruction": quality, "environment": ec})
    assert len(rows) == 6
    save_unit(stage / "startup_check", {"check.json": {"passed": True, "rows": rows,
        "cross_process_resume": True, "checkpoint_unchanged": True, "created_utc": now()}})


def tests():
    names = ("e6_long_memory.test_model", "e6_two_step.test_model", "e6_state_restoration.test_restore", "e6_full_validation.test_workflow")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments." + n) for n in names)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    return {"passed": True, "tests": result.testsRun, "output": stream.getvalue()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "originals", "predict", "repeats", "truth", "checkpoint", "startup-check", "analyze", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--phase", choices=("regression", "holdout"), default="regression")
    p.add_argument("--kind", choices=("predictions", "truth"), default="predictions")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.command == "prepare":
        print(prepare(tests()), flush=True)
        return
    root = a.root.resolve()
    with run_lock(root):
        verify(root, historical=a.command == "verify")
        plan = read(root / a.phase / "plan.json")
        if a.command == "originals":
            originals(root, plan, a.limit)
        elif a.command == "predict":
            predict(root, a.phase, plan, a.limit)
        elif a.command == "repeats":
            repeats(root, plan, a.limit)
        elif a.command == "truth":
            truth(root, plan, a.limit)
        elif a.command == "checkpoint":
            checkpoint(root, a.phase, a.kind)
        elif a.command == "startup-check":
            startup_check(root, a.phase, plan)
        elif a.command == "analyze":
            from .analysis import analyze
            analyze(root, a.phase, plan, a.limit)


if __name__ == "__main__":
    main()
