"""Online 8-step screening and 32-step confirmation on seen E5-E cases."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.policy import screen
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import complete, context, read, save_unit, sha, write_json
from .e5e_repeated import (Pulse, VoltageMemory, endpoints, forecast, native_window,
                           predicted_window, replay)


def choose(actor, prior, args, env, obs, window, budget):
    base8, trace = forecast(actor, prior, args, env, obs, None, 8)
    if base8[0] and base8[2] > .20:
        return None, None
    candidates = screen({"targets": []}, args[1], trace)["candidates"]
    passed = []
    for amp in (.6, 1.8):
        if round(10 * amp) > budget:
            continue
        for c in [c for c in candidates if c["operation"]["cost"] == amp][:4]:
            o = c["operation"]
            p = Pulse(window, o["target"], o["delta"], o["tick"])
            s8, _ = forecast(actor, prior, args, env, obs, p, 8)
            if s8 > base8:
                passed.append((p, s8))
    log = {"window": window, "base8": base8, "short_pass": len(passed), "compared": []}
    if not passed:
        return None, log
    base32, _ = forecast(actor, prior, args, env, obs, None, 32)
    log["base32"] = base32
    best, chosen = base32, None
    for p, s8 in passed:
        s32, _ = forecast(actor, prior, args, env, obs, p, 32)
        log["compared"].append({"pulse": vars(p), "score8": s8, "score32": s32})
        if s32 > best:
            chosen, best = p, s32
    log["selected"] = vars(chosen) if chosen else None
    return chosen, log


def simulate(args):
    w0, wd, initial, enc, snap = args
    env, obs = clone(snap)
    env._max_episode_steps = env._elapsed_steps + 1000
    actor, prior = VoltageMemory(w0, wd, initial), None
    state, rows, decisions, pulses = initial.copy(), {}, [], []
    cost = 0
    try:
        for i in range(1000):
            p = None
            if i < 500 and i % 5 == 0 and len(pulses) < 8 and cost < 48:
                p, log = choose(actor, prior, args, env, obs, i, 48 - cost)
                if log is not None:
                    decisions.append(log)
                if p:
                    pulses.append(p)
                    cost += round(10 * abs(p.delta))
            action, counts, trace, state = native_window(state, wd, enc.encode(obs) / 5., p)
            pa, pc, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
            if p:
                decisions[-1]["delivery_action_exact"] = bool(pa == action)
                decisions[-1]["delivery_counts_exact"] = np.array_equal(pc[-2:], counts[-2:])
            obs, _, failed, truncated, _ = env.step(action)
            for k, value in {"actions": action, "environment_state_after": np.asarray(env.unwrapped.state).copy(),
                             "terminated": failed, "truncated": truncated, **trace}.items():
                rows.setdefault(k, []).append(value)
            if failed or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}, decisions, pulses


def run(source, old, rank, root):
    plan = sealed_request(source)
    baseline = read(old / "summary.json")
    ids = sorted({r["group"] for r in baseline})
    assert len(ids) == 12
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        config = {"source_plan": sha(source / "plan.json"), "old_summary": sha(old / "summary.json"),
                  "rank_summary": sha(rank / "summary.json"), "code": sha(Path(__file__)),
                  "groups": ids, "interval": 5, "risk_margin": .20, "screen": 8, "confirm": 32,
                  "pulse_limit": 8, "amplitude_limit": 4.8, "assist_steps": 500, "horizon": 1000}
        path = root / "config.json"
        if path.exists():
            assert read(path) == config
        else:
            write_json(path, config)
        checkpoint_checks = {}
        for g in read(rank / "summary.json"):
            gid, w = g["group"], g["window"]
            raw, enc, snap = context(source, next(x for x in plan["groups"] if x["id"] == gid))
            args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            env, obs = clone(snap)
            env._max_episode_steps = env._elapsed_steps + 1000
            actor, prior = VoltageMemory(*args[:3]), None
            first = Pulse(**g["first"])
            try:
                for i in range(w):
                    a, _, prior, actor = predicted_window(actor, prior, *args[:4], obs,
                                                          first if i == first.window else None)
                    obs, _, failed, truncated, _ = env.step(a)
                    assert not (failed or truncated)
                chosen, log = choose(actor, prior, args, env, obs, w, 6)
                expected = g["choices"][g["winners"]["32"]]
                assert (vars(chosen) if chosen else None) == expected, gid
                checkpoint_checks[gid] = {"selected": expected, "matches_frozen_rank": True, "log": log}
            finally:
                env.close()
        write_json(root / "checkpoint_checks.json", checkpoint_checks)
        summaries = []
        for gid in ids:
            dest = root / "cases" / gid
            u = complete(dest)
            if not u:
                raw, enc, snap = context(source, next(g for g in plan["groups"] if g["id"] == gid))
                args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
                data, logs, pulses = simulate(args)
                result = {"group": gid, **endpoints(data, snap, 500)}
                assert result["pulse_count"] == len(pulses) <= 8 and result["total_amplitude"] <= 4.8 + 1e-12
                for row in baseline:
                    if row["group"] == gid:
                        result[row["arm"] + "_steps"] = row["steps"]
                        result[row["arm"] + "_pulse_count"] = row["pulse_count"]
                predicted = replay(*args, pulses, prediction=True)
                result["schedule_actions_exact"] = np.array_equal(data["actions"], predicted["actions"])
                result["schedule_outputs_exact"] = np.array_equal(
                    data["dense_spikes"][..., -2:], predicted["dense_spikes"][..., -2:])
                u = save_unit(dest, {"result.json": result, "decisions.json": logs}, data)
            summary = read(u / "result.json")
            summaries.append(summary)
            print(summary, flush=True)
        write_json(root / "summary.json", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "old", "rank", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.old.resolve(), a.rank.resolve(), a.output.resolve())
