"""Seen-case prototype for a state-based trigger in the return phase."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_budget_sweep import native_schedule
from .e5e_confirm32 import choose
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import Pulse, VoltageMemory, forecast, predicted_window


def features(state, limit):
    x, v, _, omega = state
    side = np.sign(x)
    return {"position_margin": float(limit - abs(x)), "inward_speed": float(-side * v),
            "pole_speed_toward_boundary_side": float(side * omega)}


def opens(f):
    return (0 < f["position_margin"] <= .15 and f["inward_speed"] >= .5
            and f["pole_speed_toward_boundary_side"] >= .5)


def run(source, audit, output):
    g = next(g for g in read(source / "plan.json")["groups"] if g["id"] == "c09")
    raw, enc, snap = context(source, g)
    args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
    unit = complete(audit / "prediction_gate")
    reference = read(unit / "gate.json")
    prefix = tuple(Pulse(**p) for p in reference["prefix"])
    by_window = {p.window: p for p in prefix}
    params = snap["parameters"]
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        base = arrays(complete(audit / "truth/w492_00"))
        all_checks = []
        for w in range(prefix[-1].window + 1, 500):
            f = features(base["environment_state_after"][w - 1], params["x_threshold"])
            all_checks.append({"window": w, **f, "opens": bool(opens(f))})
        first = next(c for c in all_checks if c["opens"])
        w = first["window"]
        row = next(c for c in reference["windows"] if c["window"] == w)
        env, obs = clone(snap)
        env._max_episode_steps = env._elapsed_steps + 1000
        actor, prior = VoltageMemory(*args[:3]), None
        try:
            for i in range(w):
                action, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, by_window.get(i))
                assert action == base["actions"][i]
                obs, _, term, trunc, _ = env.step(action)
                assert not (term or trunc)
            np.testing.assert_array_equal(env.unwrapped.state, base["environment_state_after"][w - 1])
            chosen, standard_log = choose(actor, prior, args, env, obs, w, 6)
            options = [Pulse(**c["pulse"]) if c["pulse"] else None for c in row["cases"]]
            scores = [forecast(actor, prior, args, env, obs, p, 32)[0] for p in options]
            widened = options[max(range(len(options)), key=lambda i: scores[i])]
            selections = {"none": None, "standard_8_32": chosen, "direct_32": widened}
            predictions = {}
            for name, p in selections.items():
                states, actions, failed = branch(args, snap, actor, prior, env, obs, p, 1000-w)
                m = endpoint(states, failed, params)
                m["steps"] += w
                predictions[name] = {"pulse": vars(p) if p else None, "endpoint": m,
                                     "actions": actions.tolist()}
        finally:
            env.close()
        plan = {"code": sha(Path(__file__)), "source_gate": sha(unit / "completion.json"),
                "thresholds": {"position_margin_max_m": .15, "inward_speed_min_m_s": .5,
                               "signed_pole_speed_min_rad_s": .5},
                "scope": "thresholds developed on c09, not independent validation",
                "first": first, "checks": all_checks, "standard_log": standard_log,
                "direct32_options": [{"pulse": vars(p) if p else None, "score": list(s)}
                                     for p, s in zip(options, scores)], "predictions": predictions}
        u = complete(output / "prediction_gate")
        if u:
            assert read(u / "gate.json") == plan
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": plan})
        results = {}
        for name, pred in predictions.items():
            pulses = prefix + ((Pulse(**pred["pulse"]),) if pred["pulse"] else ())
            dest = output / "truth" / name
            u = complete(dest) or save_unit(dest, {}, native_schedule(args, pulses))
            d = arrays(u)
            for key in ("actions", "environment_state_after"):
                np.testing.assert_array_equal(d[key][:w], base[key][:w])
            m = endpoint(d["environment_state_after"][w:], bool(d["terminated"][-1]), params)
            m["steps"] += w
            results[name] = {"pulse": pred["pulse"], **m, "prediction_steps": pred["endpoint"]["steps"],
                             "actions_exact": np.array_equal(d["actions"][w:], pred["actions"])}
        write_json(output / "summary.json", {"first": first,
                   "open_windows": [c["window"] + 1 for c in all_checks if c["opens"]],
                   "results": results, "scope": plan["scope"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "audit", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.audit.resolve(), a.output.resolve())
