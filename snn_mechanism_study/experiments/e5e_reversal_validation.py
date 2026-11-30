"""Validate a bounded reversal exception without refitting its c09 thresholds."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5b_path_timing.policy import screen
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, context, encoder, read, save_unit, sha, write_json
from .e5e_confirm32 import choose
from .e5e_cost_holdout import prepare
from .e5e_repeated import Pulse, VoltageMemory, endpoints, forecast, native_window, predicted_window, replay
from .e5e_reversal_trigger import features, opens


def exception(actor, prior, args, env, obs, w):
    _, trace = forecast(actor, prior, args, env, obs, None, 8)
    pool = screen({"targets": []}, args[1], trace)["candidates"]
    base, _ = forecast(actor, prior, args, env, obs, None, 32)
    candidates, chosen, best = [], None, base
    for c in [c for c in pool if c["operation"]["cost"] == .6][:4]:
        o = c["operation"]
        p = Pulse(w, o["target"], o["delta"], o["tick"])
        value, _ = forecast(actor, prior, args, env, obs, p, 32)
        candidates.append({"pulse": vars(p), "score": value})
        if value > best:
            chosen, best = p, value
    return chosen, {"window": w, "base32": base, "candidates": candidates,
                    "selected": vars(chosen) if chosen else None}


def simulate(args, enabled, prefix=(), resume=0):
    w0, wd, initial, enc, snap = args
    env, obs = clone(snap)
    env._max_episode_steps = env._elapsed_steps + 1000
    actor, prior, state = VoltageMemory(w0, wd, initial), None, initial.copy()
    fixed = {p.window: p for p in prefix}
    pulses, logs, rows = [], [], {}
    used = False
    try:
        for w in range(1000):
            p = fixed.get(w)
            available = w < 500 and len(pulses) < 8
            if available and w >= resume:
                f = features(env.unwrapped.state, snap["parameters"]["x_threshold"])
                if enabled and not used and opens(f):
                    p, log = exception(actor, prior, args, env, obs, w)
                    logs.append({**log, **f})
                    used = p is not None
                if p is None and w % 5 == 0:
                    p, _ = choose(actor, prior, args, env, obs, w, 6)
            if available:
                _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
            if p:
                pulses.append(p)
            action, _, trace, state = native_window(state, wd, enc.encode(obs) / 5., p)
            obs, _, failed, truncated, _ = env.step(action)
            for key, value in {"actions": action, "environment_state_after": np.asarray(env.unwrapped.state).copy(),
                               "terminated": failed, "truncated": truncated,
                               "voltage_injection": trace["voltage_injection"],
                               "output_spikes": trace["dense_spikes"][:, -2:]}.items():
                rows.setdefault(key, []).append(value)
            if failed or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}, pulses, logs


def eligible_checkpoints(data, snap, pulses):
    states = np.vstack([snap["state"], data["environment_state_after"][:-1]])
    limit = snap["parameters"]["x_threshold"]
    return [i for i, state in enumerate(states[:500]) if opens(features(state, limit))
            and sum(p.window < i for p in pulses) < 8]


def compare(args, baseline, p0, root):
    active = eligible_checkpoints(baseline, args[-1], p0)
    m0 = endpoints(baseline, args[-1], 500)
    u = complete(root)
    if not u:
        if active:
            w = active[0]
            data, pulses, logs = simulate(args, True, [p for p in p0 if p.window < w], w)
            for k in ("actions", "environment_state_after", "voltage_injection"):
                np.testing.assert_array_equal(data[k][:w], baseline[k][:w])
        else:
            data, pulses, logs = baseline, p0, []
        assert len(pulses) <= 8 and all(abs(p.delta) == .6 for p in pulses)
        pred = replay(*args, pulses, prediction=True)
        m1 = endpoints(data, args[-1], 500)
        result = {"baseline": m0, "exception": m1, "baseline_eligible_windows": active,
                  "exception_checks": len(logs), "exception_deliveries": sum(x["selected"] is not None for x in logs),
                  "schedule_actions_exact": np.array_equal(pred["actions"], data["actions"]),
                  "schedule_outputs_exact": np.array_equal(pred["dense_spikes"][..., -2:],
                      data["output_spikes"] if "output_spikes" in data else data["dense_spikes"][..., -2:])}
        assert result["exception_deliveries"] <= 1
        u = save_unit(root, {"result.json": result, "decisions.json": logs, "pulses.json": [vars(p) for p in pulses]}, data)
    return read(u / "result.json")


def run(source, old, prototype, root):
    previous = sealed_request(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    assert len(parents) == 8
    enc = encoder(source)
    old_ids = [r["group"] for r in read(old / "summary.json") if r["group"] != "c09"]
    assert len(old_ids) == 11
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        config = {"source_plan": sha(source / "plan.json"), "reference": sha(old / "summary.json"),
                  "prototype": sha(prototype / "summary.json"),
                  "code": {name: sha(Path(__file__).with_name(name)) for name in
                           ("e5e_reversal_validation.py", "e5e_reversal_trigger.py", "e5e_confirm32.py", "e5e_repeated.py")},
                  "known": old_ids, "fresh": [{"id": f"r{i:02d}", "network_seed": p["network_seed"],
                                              "episode": 61247101 + i, "deletion": 71239101 + i,
                                              "parent": p["reference"]} for i, p in enumerate(parents)],
                  "thresholds": [.15, .5, .5], "ordinary_interval": 5,
                  "exception_candidates": 4, "exception_deliveries_max": 1, "total_pulses_max": 8,
                  "amplitude": .6, "assist": 500, "horizon": 1000, "requested_anchor": 80}
        path = root / "plan.json"
        if path.exists():
            assert read(path) == config
        else:
            write_json(path, config)
        refs = {}
        for f in config["fresh"]:
            dest = root / "inputs" / f["id"]
            u = complete(dest)
            if not u:
                assert not (root / "fresh").exists()
                w0 = arrays(check_ref(source, f["parent"]))["w0"]
                adjacency = (w0 != 0).astype(np.uint8)
                edges = sample_edges(adjacency, int(.2 * len(hh_edges(adjacency))), f["deletion"])
                wd = w0.copy()
                wd[tuple(edges.T)] = 0.
                for g in previous["groups"]:
                    if g["network_seed"] == f["network_seed"]:
                        old_w = arrays(check_ref(source, g["input_reference"]))["wd"]
                        assert not np.array_equal(old_w, wd)
                snap, initial, anchor = prepare(w0, enc, f["episode"])
                u = save_unit(dest, {"environment.json": snap, "anchor.json": {"actual": anchor}},
                              {"w0": w0, "wd": wd, "initial": initial, "edges": edges})
            refs[f["id"]] = sha(u / "completion.json")
        gate = {"plan": sha(path), "input_completions": refs}
        u = complete(root / "input_gate")
        if u:
            assert read(u / "gate.json") == gate
        else:
            save_unit(root / "input_gate", {"gate.json": gate})
        rows = []
        for gid in old_ids:
            g = next(g for g in previous["groups"] if g["id"] == gid)
            raw, e, snap = context(source, g)
            old_unit = complete(old / "cases" / gid)
            p0 = [Pulse(**d["selected"]) for d in read(old_unit / "decisions.json") if d.get("selected")]
            assert all(abs(p.delta) == .6 for p in p0)
            res = compare((raw["w0"], raw["wd"], raw["initial_v"], e, snap),
                          arrays(old_unit), p0, root / "known" / gid)
            rows.append({"id": gid, "set": "known_other_case", **res})
            print(gid, res["baseline"]["steps"], res["exception"]["steps"], res["exception_deliveries"], flush=True)
        for f in config["fresh"]:
            gid = f["id"]
            u = complete(root / "inputs" / gid)
            raw = arrays(u)
            args = raw["w0"], raw["wd"], raw["initial"], enc, read(u / "environment.json")
            dest = root / "fresh" / gid / "baseline"
            base = complete(dest)
            if not base:
                data, pulses, _ = simulate(args, False)
                base = save_unit(dest, {"pulses.json": [vars(p) for p in pulses]}, data)
            res = compare(args, arrays(base), [Pulse(**p) for p in read(base / "pulses.json")],
                          root / "fresh" / gid / "exception")
            rows.append({"id": gid, "set": "fresh_same_parent", **res})
            print(gid, res["baseline"]["steps"], res["exception"]["steps"], res["exception_deliveries"], flush=True)
        write_json(root / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "old", "prototype", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.old.resolve(), args.prototype.resolve(), args.output.resolve())
