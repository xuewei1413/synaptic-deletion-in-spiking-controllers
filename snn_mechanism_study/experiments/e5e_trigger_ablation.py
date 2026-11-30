"""One-factor trigger changes with unchanged 8/32 candidate selection."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.policy import screen
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import complete, context, read, save_unit, sha, write_json
from .e5e_confirm32 import choose
from .e5e_repeated import Pulse, VoltageMemory, endpoints, forecast, native_window, predicted_window, replay


def decide(actor, prior, args, env, obs, window, budget, threshold):
    if threshold == .20:
        return choose(actor, prior, args, env, obs, window, budget)
    base8, trace = forecast(actor, prior, args, env, obs, None, 8)
    if not base8[0] or base8[2] <= .20:
        return choose(actor, prior, args, env, obs, window, budget)
    if base8[2] > threshold:
        return None, None
    pool = screen({"targets": []}, args[1], trace)["candidates"]
    passed = []
    for amp in (.6, 1.8):
        if round(10 * amp) > budget:
            continue
        for c in [c for c in pool if c["operation"]["cost"] == amp][:4]:
            o = c["operation"]
            p = Pulse(window, o["target"], o["delta"], o["tick"])
            s8, _ = forecast(actor, prior, args, env, obs, p, 8)
            if s8 > base8:
                passed.append((p, s8))
    log = {"window": window, "base8": base8, "short_pass": len(passed), "compared": [], "selected": None}
    if not passed:
        return None, log
    best, _ = forecast(actor, prior, args, env, obs, None, 32)
    log["base32"] = best
    selected = None
    for p, s8 in passed:
        s32, _ = forecast(actor, prior, args, env, obs, p, 32)
        log["compared"].append({"pulse": vars(p), "score8": s8, "score32": s32})
        if s32 > best:
            best, selected = s32, p
    log["selected"] = vars(selected) if selected else None
    return selected, log


def simulate(args, interval, threshold):
    w0, wd, initial, enc, snap = args
    env, obs = clone(snap)
    env._max_episode_steps = env._elapsed_steps + 1000
    actor, prior = VoltageMemory(w0, wd, initial), None
    state, rows, ledger, pulses = initial.copy(), {}, [], []
    cost = 0
    try:
        for i in range(1000):
            p = None
            if i < 500 and i % interval == 0 and len(pulses) < 8 and cost < 48:
                p, log = decide(actor, prior, args, env, obs, i, 48 - cost, threshold)
                if log is not None:
                    ledger.append(log)
                if p:
                    pulses.append(p)
                    cost += round(10 * abs(p.delta))
            action, _, trace, state = native_window(state, wd, enc.encode(obs) / 5., p)
            _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
            obs, _, failed, truncated, _ = env.step(action)
            for k, value in {"actions": action, "environment_state_after": np.asarray(env.unwrapped.state).copy(),
                             "terminated": failed, "truncated": truncated, **trace}.items():
                rows.setdefault(k, []).append(value)
            if failed or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}, ledger, pulses


def run(source, reference, root):
    plan = sealed_request(source)
    old = read(reference / "summary.json")
    arms = {"every_step": [1, .20], "earlier_margin": [5, .30]}
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        config = {"source_plan": sha(source / "plan.json"), "reference": sha(reference / "summary.json"),
                  "code": {name: sha(Path(__file__).with_name(name)) for name in
                           ("e5e_trigger_ablation.py", "e5e_confirm32.py", "e5e_repeated.py")},
                  "arms": arms, "groups": [b["group"] for b in old]}
        path = root / "config.json"
        if path.exists():
            assert read(path) == config
        else:
            write_json(path, config)
        summaries = []
        for b in old:
            gid = b["group"]
            raw, enc, snap = context(source, next(g for g in plan["groups"] if g["id"] == gid))
            args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            for arm, settings in arms.items():
                dest = root / "cases" / (gid + "_" + arm)
                u = complete(dest)
                if not u:
                    data, ledger, pulses = simulate(args, *settings)
                    result = {"group": gid, "arm": arm, **endpoints(data, snap, 500),
                              "reference_steps": b["steps"], "reference_pulse_count": b["pulse_count"],
                              "single_steps": b["single_steps"], "first_pulse_window": pulses[0].window if pulses else None}
                    assert result["pulse_count"] == len(pulses) <= 8 and result["total_amplitude"] <= 4.8 + 1e-12
                    p = replay(*args, pulses, prediction=True)
                    result["schedule_actions_exact"] = np.array_equal(data["actions"], p["actions"])
                    result["schedule_outputs_exact"] = np.array_equal(
                        data["dense_spikes"][..., -2:], p["dense_spikes"][..., -2:])
                    u = save_unit(dest, {"result.json": result, "decisions.json": ledger,
                                         "pulses.json": [vars(p) for p in pulses]}, data)
                result = read(u / "result.json")
                summaries.append(result)
                print(gid, arm, result["steps"], result["pulse_count"], flush=True)
        assert len(summaries) == 24
        write_json(root / "summary.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "reference", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    run(a.source.resolve(), a.reference.resolve(), a.output.resolve())
