"""One-pulse budget comparison on fresh starts and HH deletions of known parents."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_lesion.edits import hh_edges, sample_edges
from .e2_m1.environment import capture, clone, gym
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, save_unit, sha, write_json
from .e5e_confirm32 import choose
from .e5e_repeated import VoltageMemory, endpoints, native_window, predicted_window, replay


def prepare(w0, enc, seed):
    env = gym.make("CartPole-v1")
    try:
        obs, _ = env.reset(seed=seed)
        state = np.zeros(128)
        for step in range(81):
            snap = capture(env, obs)
            if step == 80:
                break
            a, _, _, new = native_window(state, w0, enc.encode(obs) / 5., None)
            obs, _, failed, truncated, _ = env.step(a)
            if failed or truncated:
                break
            state = new
        return snap, state, step
    finally:
        env.close()


def online(args, interval):
    w0, wd, initial, enc, snap = args
    env, obs = clone(snap)
    env._max_episode_steps = env._elapsed_steps + 1000
    actor, prior = VoltageMemory(w0, wd, initial), None
    state, delivered, log, rows = initial.copy(), [], [], {}
    try:
        for i in range(1000):
            p = None
            available = i < 500 and interval and not delivered
            if available and i % interval == 0:
                p, check = choose(actor, prior, args, env, obs, i, 6)
                if check:
                    log.append(check)
            if available:
                _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
            if p:
                delivered.append(p)
            action, _, trace, state = native_window(state, wd, enc.encode(obs) / 5., p)
            obs, _, failed, truncated, _ = env.step(action)
            for k, value in {"actions": action, "terminated": failed, "truncated": truncated,
                             "environment_state_after": np.asarray(env.unwrapped.state).copy(), **trace}.items():
                rows.setdefault(k, []).append(value)
            if failed or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}, delivered, log


def run(source, matching, root):
    previous = sealed_request(source)
    enc = encoder(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    assert len(parents) == 8 and len(read(matching / "summary.json")) == 12
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"scope": "new episode states and deletion sets, same 8 already-seen parents",
                "parent_source": str(source), "cost_audit": sha(matching / "summary.json"),
                "code": {name: sha(Path(__file__).with_name(name)) for name in
                         ("e5e_cost_holdout.py", "e5e_confirm32.py", "e5e_repeated.py")},
                "intervals": {"none": 0, "five": 5, "one": 1}, "risk_margin": .20,
                "screen": 8, "confirm": 32, "pulse_limit": 1, "amplitude_limit": .6,
                "assist": 500, "horizon": 1000, "groups": []}
        for i, parent in enumerate(parents):
            plan["groups"].append({"id": f"h{i:02d}", "network_seed": parent["network_seed"],
                                   "episode_seed": 61247001 + i, "edge_seed": 71239001 + i,
                                   "requested_anchor": 80, "parent_reference": parent["reference"]})
        path = root / "plan.json"
        if path.exists():
            assert read(path) == plan
        else:
            write_json(path, plan)
        refs = {}
        for g in plan["groups"]:
            dest = root / "inputs" / g["id"]
            u = complete(dest)
            if not u:
                assert not (root / "outcomes").exists()
                w0 = arrays(check_ref(source, g["parent_reference"]))["w0"]
                a = (w0 != 0).astype(np.uint8)
                edges = sample_edges(a, int(.20 * len(hh_edges(a))), g["edge_seed"])
                wd = w0.copy()
                wd[tuple(edges.T)] = 0.
                for old in previous["groups"]:
                    if old["network_seed"] == g["network_seed"]:
                        prior = arrays(check_ref(source, old["input_reference"]))
                        assert not np.array_equal(prior["wd"], wd)
                snap, initial, step = prepare(w0, enc, g["episode_seed"])
                u = save_unit(dest, {"environment.json": snap, "anchor.json": {"step": step}},
                              {"w0": w0, "wd": wd, "initial": initial, "edges": edges})
            refs[g["id"]] = sha(u / "completion.json")
        gate = {"plan": sha(path), "inputs": refs}
        u = complete(root / "input_gate")
        if u:
            assert read(u / "gate.json") == gate
        else:
            save_unit(root / "input_gate", {"gate.json": gate})
        summary = []
        for g in plan["groups"]:
            gid = g["id"]
            u = complete(root / "inputs" / gid)
            raw, snap = arrays(u), read(u / "environment.json")
            args = raw["w0"], raw["wd"], raw["initial"], enc, snap
            outcomes = {}
            for arm, interval in plan["intervals"].items():
                dest = root / "outcomes" / (gid + "_" + arm)
                rec = complete(dest)
                if not rec:
                    data, pulses, log = online(args, interval)
                    m = endpoints(data, snap, 500)
                    assert m["pulse_count"] == len(pulses) <= 1
                    assert m["total_amplitude"] in (0., .6)
                    predicted = replay(*args, pulses, prediction=True)
                    m["schedule_actions_exact"] = np.array_equal(predicted["actions"], data["actions"])
                    m["schedule_outputs_exact"] = np.array_equal(predicted["dense_spikes"][..., -2:],
                                                                data["dense_spikes"][..., -2:])
                    m["pulse"] = vars(pulses[0]) if pulses else None
                    rec = save_unit(dest, {"result.json": m, "decisions.json": log}, data)
                outcomes[arm] = read(rec / "result.json")
                print(gid, arm, outcomes[arm]["steps"], outcomes[arm]["pulse_count"], flush=True)
            summary.append({**g, "anchor": read(u / "anchor.json")["step"], "outcomes": outcomes})
        write_json(root / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "matching", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.matching.resolve(), a.output.resolve())
