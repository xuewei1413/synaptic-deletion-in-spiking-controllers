"""Trace the cart/pole tradeoff and test additional single pulses at c09 window 443."""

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
from .e5e_repeated import Pulse, replay


def endpoint(states, failed, params):
    x, _, theta, _ = states[-1]
    cart = abs(x) > params["x_threshold"]
    angle = abs(theta) > params["theta_threshold_radians"]
    assert not failed or cart or angle
    return {"steps": len(states), "failed": failed, "cart_crossed": bool(cart), "angle_crossed": bool(angle),
            "min_cart_margin": float(params["x_threshold"] - np.max(np.abs(states[:, 0]))),
            "min_angle_margin": float(params["theta_threshold_radians"] - np.max(np.abs(states[:, 2])))}


def run(source, sweep, earlier, output):
    g = next(g for g in read(source / "plan.json")["groups"] if g["id"] == "c09")
    raw, enc, snap = context(source, g)
    args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
    old = complete(sweep / "expanded/c09")
    schedule = tuple(Pulse(**p) for p in read(old / "pulses.json"))
    pred = replay(*args, schedule, prediction=True)
    truth = arrays(old)
    np.testing.assert_array_equal(pred["actions"], truth["actions"])
    w = 442
    prefix = tuple(p for p in schedule if p.window < w)
    params = snap["parameters"]
    old_base = arrays(complete(earlier / "truth/w443_0"))
    old_pulse = arrays(complete(earlier / "truth/w443_1"))
    ref, op = old_base["environment_state_after"], old_pulse["environment_state_after"]
    trace = []
    for i in range(w, len(op)):
        x, v, theta, omega = op[i]
        trace.append({"step": i + 1, "x": float(x), "outward_velocity_to_right": float(v),
                      "theta": float(theta), "angular_velocity": float(omega),
                      "cart_margin": float(params["x_threshold"] - abs(x)),
                      "pole_margin": float(params["theta_threshold_radians"] - abs(theta)),
                      "base_x": float(ref[i, 0]) if i < len(ref) else None,
                      "base_v": float(ref[i, 1]) if i < len(ref) else None,
                      "base_theta": float(ref[i, 2]) if i < len(ref) else None})
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        write_json(output / "step_trace.json", trace)
        original = {k: pred[k][w:w+1] for k in ("actions", "counts", "dense_v_pre", "dense_spikes")}
        pool = screen({"targets": []}, raw["wd"], original)["candidates"]
        direct = [Pulse(w, o["target"], o["delta"], o["tick"])
                  for o in [c["operation"] for c in pool if c["operation"]["cost"] == .6]]
        indirect = []
        pre = pred["dense_v_pre"][w]
        for tick in range(19):
            for node in range(8, 126):
                if raw["wd"][126:, node].any() or not raw["wd"][8:126, node].any():
                    continue
                for delta in (-.6, .6):
                    if (pre[tick, node] >= .4) != (pre[tick, node] + delta >= .4):
                        indirect.append((abs(pre[tick, node] - .4), Pulse(w, node, delta, tick)))
        extras = []
        for band in range(4):
            for delta in (-.6, .6):
                group = sorted((x for x in indirect if x[1].tick // 5 == band and x[1].delta == delta),
                               key=lambda x: (x[0], x[1].tick, x[1].target))
                extras.extend(p for _, p in group[:2])
        options = [None, *dict.fromkeys(direct + extras)]
        gate = {"window": w, "source": sha(old / "completion.json"), "code": sha(Path(__file__)),
                "prefix": [vars(p) for p in prefix], "direct": len(direct), "indirect": len(extras),
                "indirect_pool": len(indirect), "predictions": []}
        env, obs = clone(snap)
        env._max_episode_steps = env._elapsed_steps + 1000
        try:
            for a in pred["actions"][:w]:
                obs, _, term, trunc, _ = env.step(int(a))
                assert not (term or trunc)
            actor = restore(*args[:3], pred, w)
            prior = {k: v[w - 1] for k, v in pred.items() if v.ndim >= 2}
            for i, p in enumerate(options):
                states, actions, failed = branch(args, snap, actor, prior, env, obs, p, 1000 - w)
                value = endpoint(states, failed, params)
                value["steps"] += w
                gate["predictions"].append({"id": f"case{i:02d}", "pulse": vars(p) if p else None,
                                             "prediction": value, "actions": actions.tolist()})
        finally:
            env.close()
        u = complete(output / "prediction_gate")
        if u:
            assert read(u / "gate.json") == gate
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": gate})
        results = []
        for row in gate["predictions"]:
            p = (Pulse(**row["pulse"]),) if row["pulse"] else ()
            dest = output / "truth" / row["id"]
            u = complete(dest) or save_unit(dest, {}, native_schedule(args, prefix + p))
            data = arrays(u)
            for k in ("actions", "environment_state_after"):
                np.testing.assert_array_equal(data[k][:w], truth[k][:w])
            value = endpoint(data["environment_state_after"][w:], bool(data["terminated"][-1]), params)
            value["steps"] += w
            results.append({k: v for k, v in row.items() if k != "actions"} | {
                "truth": value, "actions_exact": np.array_equal(data["actions"][w:], row["actions"])})
        write_json(output / "summary.json", {**{k: v for k, v in gate.items() if k != "predictions"},
                                             "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "sweep", "earlier", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.sweep.resolve(), a.earlier.resolve(), a.output.resolve())
