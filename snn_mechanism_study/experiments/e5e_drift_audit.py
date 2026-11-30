"""Bounded c09 outward-velocity counterfactuals before its final pulse."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.model import restore
from .e5b_path_timing.policy import screen
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_budget_sweep import native_schedule
from .e5e_repeated import Pulse, predicted_window, replay


def branch(args, snap, actor, prior, env, obs, p, steps):
    from copy import copy, deepcopy
    env, actor = deepcopy(env), copy(actor)
    states, actions = [], []
    try:
        for i in range(steps):
            a, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p if i == 0 else None)
            obs, _, failed, truncated, _ = env.step(a)
            actions.append(a)
            states.append(np.asarray(env.unwrapped.state).copy())
            if failed or truncated:
                break
        return np.asarray(states), np.asarray(actions), bool(failed)
    finally:
        env.close()


def run(source, sweep, output):
    group = next(g for g in read(source / "plan.json")["groups"] if g["id"] == "c09")
    raw, enc, snap = context(source, group)
    args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
    old = complete(sweep / "expanded/c09")
    pulses = tuple(Pulse(**p) for p in read(old / "pulses.json"))
    assert len(pulses) == 8
    pred = replay(*args, pulses, prediction=True)
    truth = arrays(old)
    np.testing.assert_array_equal(pred["actions"], truth["actions"])
    np.testing.assert_array_equal(pred["environment_state_after"], truth["environment_state_after"])
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        x_limit = snap["parameters"]["x_threshold"]
        eligible = []
        for w in range(pulses[-3].window + 1, pulses[-1].window):
            x, v = pred["environment_state_after"][w - 1, :2]
            if x * v <= 0 or any(p.window == w for p in pulses):
                continue
            trace = {k: pred[k][w:w + 1] for k in ("actions", "counts", "dense_v_pre", "dense_spikes")}
            options = [c["operation"] for c in screen({"targets": []}, args[1], trace)["candidates"]
                       if c["operation"]["cost"] == .6][:4]
            if options:
                eligible.append((w, 1 - abs(x) / x_limit, options))
        # First candidate-bearing outward-drift window at each position-margin level.
        selected = {}
        for level in (.50, .35, .25, .15):
            item = next((t for t in eligible if t[1] <= level), None)
            if item:
                selected[item[0]] = item
        assert selected
        plan = {"code": sha(Path(__file__)), "source_plan": sha(source / "plan.json"),
                "baseline": sha(old / "completion.json"), "eligible_windows": len(eligible),
                "windows": [], "scope": "seen c09, no future pulses after fork"}
        env, obs = clone(snap)
        env._max_episode_steps = env._elapsed_steps + 1000
        try:
            for w, action in enumerate(pred["actions"]):
                if w in selected:
                    _, margin, opts = selected[w]
                    actor = restore(*args[:3], pred, w)
                    prior = {k: v[w - 1] for k, v in pred.items() if v.ndim >= 2}
                    side = float(np.sign(env.unwrapped.state[0]))
                    row = {"window": w, "margin": margin, "side": side,
                           "start_outward_velocity": side * float(env.unwrapped.state[1]), "cases": []}
                    for i, op in enumerate([None, *opts]):
                        p = Pulse(w, op["target"], op["delta"], op["tick"]) if op else None
                        states, actions, failed = branch(args, snap, actor, prior, env, obs, p, 1000 - w)
                        row["cases"].append({"id": f"w{w+1}_{i}", "pulse": vars(p) if p else None,
                                             "steps": w + len(actions), "failed": failed,
                                             "outward8": side * float(states[7, 1]) if len(states) >= 8 else None,
                                             "actions": actions.tolist()})
                    plan["windows"].append(row)
                obs, _, term, trunc, _ = env.step(int(action))
                if term or trunc:
                    break
        finally:
            env.close()
        gate = complete(output / "prediction_gate")
        if gate:
            assert read(gate / "gate.json") == plan
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": plan})
        results = []
        for row in plan["windows"]:
            w, side = row["window"], row["side"]
            prefix = tuple(p for p in pulses if p.window < w)
            cases = []
            for c in row["cases"]:
                schedule = prefix + ((Pulse(**c["pulse"]),) if c["pulse"] else ())
                dest = output / "truth" / c["id"]
                u = complete(dest)
                if not u:
                    u = save_unit(dest, {}, native_schedule(args, schedule))
                data = arrays(u)
                np.testing.assert_array_equal(data["actions"][:w], truth["actions"][:w])
                np.testing.assert_array_equal(data["environment_state_after"][:w], truth["environment_state_after"][:w])
                steps = len(data["actions"])
                cases.append({**{k: v for k, v in c.items() if k != "actions"}, "truth_steps": steps,
                              "truth_outward8": side * float(data["environment_state_after"][w + 7, 1])
                              if steps >= w + 8 else None,
                              "actions_exact": np.array_equal(c["actions"], data["actions"][w:])})
            results.append({**row, "cases": cases})
        write_json(output / "summary.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "sweep", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.sweep.resolve(), a.output.resolve())
