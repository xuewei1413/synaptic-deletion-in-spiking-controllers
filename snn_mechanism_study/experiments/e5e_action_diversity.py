"""Prediction-only timing development with fixed preparation and action deduplication."""

import argparse
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e5b_path_timing.policy import screen
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score, transfers
from .e5e_repeated import Pulse, VoltageMemory, native_window, predicted_window


OFFSETS = (-8, -4, 0, 2)
WINDOW = 32
CAP = 8


def rollout(actor, prior, env, obs, args, pulse, forced, steps=WINDOW):
    actor, env = copy(actor), deepcopy(env)
    states, actions = [], []
    try:
        for i in range(steps):
            action, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, pulse if i == 0 else None)
            action = forced.get(i, action)
            obs, _, term, trunc, _ = env.step(action)
            states.append(np.asarray(env.unwrapped.state).copy())
            actions.append(int(action))
            if term or trunc:
                break
        states = np.asarray(states)
        return {"actions": actions, "endpoint": endpoint(states, bool(term), args[-1]["parameters"]),
                "score": score(states, bool(term), args[-1]["parameters"]),
                "truncated": bool(trunc)}
    finally:
        env.close()


def candidates(trace, wd):
    pool = [c for c in screen({"targets": []}, wd, trace)["candidates"]
            if c["operation"]["cost"] == .6]
    selected, seen = [], set()
    # First cover distinct neuron/type/direction combinations; retain the original stable pool order.
    for c in pool:
        key = c["operation"]["target"], c["type"], c["direction"]
        if key not in seen:
            seen.add(key)
            selected.append(c)
    selected.extend(c for c in pool if c not in selected)
    return pool, selected[:CAP]


def analyze(raw, start, checkpoint, trial, enc, offset):
    history = raw["history"]
    stop = len(history) + offset
    assert stop >= 0
    w0, wd, initial = raw["w0"], raw["wd"], raw["initial"]
    args = w0, wd, initial, enc, start
    env, obs = clone(start)
    actor, prior, native = VoltageMemory(w0, wd, initial), None, initial.copy()
    try:
        for i in range(stop):
            action, _, _, native = native_window(native, wd, enc.encode(obs) / 5., None)
            _, _, prior, actor = predicted_window(actor, prior, w0, wd, initial, enc, obs, None)
            delivered = int(history[i]) if i < len(history) else action
            obs, _, term, trunc, _ = env.step(delivered)
            if term or trunc:
                return {"offset": offset, "skipped": "baseline ended before checkpoint"}
        if offset == 0:
            assert capture(env, obs) == checkpoint
            np.testing.assert_array_equal(native, raw["checkpoint_v"])
        horizon = start["wrappers"][0]["fields"]["_elapsed_steps"] + 1000 - env._elapsed_steps
        env._max_episode_steps = env._elapsed_steps + horizon
        forced = {i - stop: int(history[i]) for i in trial["forced"] if i >= stop}
        cp = capture(env, obs)
        action, counts, trace, _ = predicted_window(copy(actor), prior, w0, wd, initial, enc, obs, None)
        one = {k: trace[k][None] for k in ("dense_v_pre", "dense_spikes")}
        one.update(actions=np.asarray([action]), counts=counts[None])
        pool, chosen = candidates(one, wd)
        outcomes = []
        for c in [None, *chosen]:
            op = c["operation"] if c else None
            pulse = Pulse(0, op["target"], op["delta"], op["tick"]) if op else None
            result = rollout(actor, prior, env, obs, args, pulse, forced)
            result.update(pulse=vars(pulse) if pulse else None,
                          transfer=bool(outcomes and transfers(outcomes[0]["endpoint"], result["endpoint"])))
            outcomes.append(result)
        groups = {}
        for i, o in enumerate(outcomes):
            key = tuple(o["actions"]), o["endpoint"]["failed"], o["truncated"]
            if key not in groups:
                groups[key] = []
            groups[key].append(i)
        representatives = [indices[0] for indices in groups.values()]
        best = max(representatives, key=lambda i: outcomes[i]["score"])
        guarded = max((i for i in representatives if not outcomes[i]["transfer"]),
                      key=lambda i: outcomes[i]["score"])
        return {"offset": offset, "checkpoint": cp, "remaining_horizon": horizon,
                "forced_actions": forced, "surrogate_pool": len(pool), "candidates": outcomes,
                "action_groups": list(groups.values()), "representatives": representatives,
                "choices": {"none": 0, "original": best, "guarded": guarded},
                "unique_nonbaseline_trajectories": len(groups) - 1,
                "native_truth_run": False}
    finally:
        env.close()


def run(sealed, output):
    source_gate = complete(sealed / "prediction_gate") / "gate.json"
    original = read(source_gate)
    source = sealed.parent / original["plan"]["source"]
    assert sha(source / "normalization" / "encoder.json") == original["plan"]["encoder_sha256"]
    for n, digest in original["plan"]["code"].items():
        assert sha(Path(__file__).with_name(n)) == digest
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"scope": "three seen cases; prediction-only timing and candidate development",
                "source_gate_sha256": sha(source_gate), "offsets": list(OFFSETS), "window": WINDOW,
                "candidate_cap_per_checkpoint": CAP, "amplitude": .6,
                "preparation": "preserve original external action schedule in every branch",
                "deduplication": "same 32-step actions, termination and truncation; no operation wins ties",
                "code": {n: sha(Path(__file__).with_name(n)) for n in (
                    "e5e_action_diversity.py", "e5e_repeated.py", "e5e_dual_boundary.py")},
                "policy_sha256": sha(Path(__file__).parent / "e5b_path_timing/policy.py")}
        frozen = complete(output / "plan")
        if frozen:
            assert read(frozen / "plan.json") == plan
        else:
            assert not (output / "predictions").exists()
            save_unit(output / "plan", {"plan.json": plan})
        rows = []
        for case in original["selected"]:
            record = check_ref(sealed.parent / case["collection"], case["record"])
            raw = arrays(record)
            trial, start, cp = [read(record / n) for n in ("result.json", "start.json", "environment.json")]
            for offset in OFFSETS:
                dest = output / "predictions" / (case["trial"] + "_" + str(offset))
                unit = complete(dest)
                if not unit:
                    r = analyze(raw, start, cp, trial, enc, offset)
                    unit = save_unit(dest, {"result.json": r})
                r = read(unit / "result.json")
                rows.append({"trial": case["trial"], "collection": case["collection"], **r,
                             "input_record": case["record"], "prediction_record": receipt(unit, output)})
                print(case["trial"], offset, r.get("unique_nonbaseline_trajectories"), r.get("choices"), flush=True)
        seal = {"plan": plan, "results": rows, "native_truth_run": False}
        frozen = complete(output / "prediction_gate")
        if frozen:
            assert read(frozen / "gate.json") == seal
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": seal})
        write_json(output / "summary.json", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sealed", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.sealed.resolve(), a.output.resolve())
