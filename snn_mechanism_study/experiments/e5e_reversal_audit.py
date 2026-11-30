"""Diagnose c09 reversal and test bounded follow-up pulses."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.model import restore
from .e5b_path_timing.policy import screen
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_budget_sweep import native_schedule
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import Pulse, replay


def run(source, drift, output):
    g = next(g for g in read(source / "plan.json")["groups"] if g["id"] == "c09")
    raw, enc, snap = context(source, g)
    args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
    old = complete(drift / "prediction_gate")
    ref = read(old / "gate.json")
    prefix = tuple(Pulse(**p) for p in [*ref["prefix"], ref["predictions"][1]["pulse"]])
    baseline_unit = complete(drift / "truth" / ref["predictions"][1]["id"])
    baseline = arrays(baseline_unit)
    predicted = replay(*args, prefix, prediction=True)
    for k in ("actions", "environment_state_after"):
        np.testing.assert_array_equal(predicted[k], baseline[k])
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"code": sha(Path(__file__)), "baseline": sha(baseline_unit / "completion.json"),
                "source_plan": sha(source / "plan.json"), "prefix": [vars(p) for p in prefix],
                "windows": [], "scope": "seen-case local audit; no pulse after tested addition"}
        params = snap["parameters"]
        env, obs = clone(snap)
        env._max_episode_steps = env._elapsed_steps + 1000
        windows = {483, 487, 488, 491, 495, 499, 502}
        try:
            for w, action in enumerate(predicted["actions"]):
                if w in windows:
                    actor = restore(*args[:3], predicted, w)
                    prior = {k: v[w-1] for k, v in predicted.items() if v.ndim >= 2}
                    local = {k: predicted[k][w:w+1] for k in ("actions", "counts", "dense_v_pre", "dense_spikes")}
                    direct = screen({"targets": []}, raw["wd"], local)["candidates"]
                    options = [Pulse(w, o["target"], o["delta"], o["tick"])
                               for o in [c["operation"] for c in direct if c["operation"]["cost"] == .6][:8]]
                    # Add alternatives even when the one-step output proxy finds no flip.
                    pre = predicted["dense_v_pre"][w]
                    for delta in (-.6, .6):
                        for direct_path in (True, False):
                            pool = [(abs(pre[t, j] - .4), t, j) for t in range(19) for j in range(8, 126)
                                    if bool(raw["wd"][126:, j].any()) == direct_path and raw["wd"][:, j].any()
                                    and (pre[t, j] >= .4) != (pre[t, j] + delta >= .4)]
                            extra = [Pulse(w, j, delta, t) for _, t, j in sorted(pool)]
                            options.extend([p for p in extra if p not in options][:2])
                    row = {"window": w, "state": list(env.unwrapped.state), "cases": []}
                    for i, p in enumerate([None, *options]):
                        states, actions, fail = branch(args, snap, actor, prior, env, obs, p, 1000-w)
                        m = endpoint(states, fail, params)
                        m["steps"] += w
                        row["cases"].append({"id": f"w{w+1}_{i:02d}", "pulse": vars(p) if p else None,
                                             "prediction": m, "actions": actions.tolist()})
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
        for g in plan["windows"]:
            w, cases = g["window"], []
            for c in g["cases"]:
                pulses = prefix + ((Pulse(**c["pulse"]),) if c["pulse"] else ())
                dest = output / "truth" / c["id"]
                u = complete(dest) or save_unit(dest, {}, native_schedule(args, pulses))
                data = arrays(u)
                for k in ("actions", "environment_state_after"):
                    np.testing.assert_array_equal(data[k][:w], baseline[k][:w])
                m = endpoint(data["environment_state_after"][w:], bool(data["terminated"][-1]), params)
                m["steps"] += w
                cases.append({k: v for k, v in c.items() if k != "actions"} |
                             {"truth": m, "actions_exact": np.array_equal(data["actions"][w:], c["actions"])})
            print(w + 1, len(cases), max(c["truth"]["steps"] for c in cases), flush=True)
            results.append({**g, "cases": cases})
        states = baseline["environment_state_after"]
        trace = [{"step": i + 1, "action": int(baseline["actions"][i]), "x": float(x), "v": float(v),
                  "theta": float(th), "omega": float(om),
                  "cart_margin": float(params["x_threshold"] - abs(x)),
                  "angle_margin": float(params["theta_threshold_radians"] - abs(th))}
                 for i, (x, v, th, om) in enumerate(states) if i >= 470]
        write_json(output / "summary.json", {"windows": results, "reversal_trace": trace})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "drift", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.drift.resolve(), a.output.resolve())
