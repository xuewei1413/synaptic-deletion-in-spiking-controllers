"""Prospective state-selected comparison of original and dual-boundary reviews."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, save_unit, sha, write_json
from .e5e_collect_assisted import collect
from .e5e_cost_holdout import prepare
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score, transfers
from .e5e_repeated import Pulse, VoltageMemory, native_window, predicted_window, replay
from .e5e_reversal_trigger import features, opens
from .e5e_reversal_validation import exception


def predictions(record, args, result):
    w0, wd, initial, enc, start = args
    snap = read(record / "environment.json")
    env, obs = clone(start)
    actor, prior, v = VoltageMemory(w0, wd, initial), None, initial.copy()
    preparation = Pulse(**result["pulse"]) if result["pulse"] else None
    try:
        while env._elapsed_steps < result["checkpoint_step"]:
            p = preparation if preparation and env._elapsed_steps == preparation.window else None
            a, _, _, v = native_window(v, wd, enc.encode(obs) / 5., p)
            _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
            obs, _, term, trunc, _ = env.step(a)
            assert not (term or trunc)
        assert capture(env, obs) == snap
        np.testing.assert_array_equal(v, arrays(record)["initial_v"])
        f = features(env.unwrapped.state, snap["parameters"]["x_threshold"])
        assert f == result["features"] and opens(f)
        horizon = result["anchor"] + 1000 - result["checkpoint_step"]
        assist = result["anchor"] + 500 - result["checkpoint_step"]
        env._max_episode_steps = env._elapsed_steps + horizon
        _, log = exception(actor, prior, args, env, obs, 0)
        cases = []
        for p in [None, *[Pulse(**c["pulse"]) for c in log["candidates"]]]:
            states, _, fail = branch(args, snap, actor, prior, env, obs, p, 32)
            m = endpoint(states, fail, snap["parameters"])
            cases.append({"pulse": vars(p) if p else None, "short": m,
                          "score": score(states, fail, snap["parameters"]),
                          "transfer": bool(cases and transfers(cases[0]["short"], m))})
        old = max(cases, key=lambda c: c["score"])
        new = max((c for c in cases if not c["transfer"]), key=lambda c: c["score"])
        choices = {}
        for key, c in (("none", cases[0]), ("original", old), ("guarded", new)):
            p = Pulse(**c["pulse"]) if c["pulse"] else None
            x, a, fail = branch(args, snap, actor, prior, env, obs, p, horizon)
            choices[key] = {**c, "prediction": endpoint(x, fail, snap["parameters"]), "actions": a.tolist()}
        return {"horizon": horizon, "assist": assist, "candidates": cases, "arms": choices}, (w0, wd, v, enc, snap)
    finally:
        env.close()


def run(source, assisted, natural, validation, root):
    registered = sealed_request(source)
    enc = encoder(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    old_plans = [read(complete(p / "collection_plan") / "plan.json") for p in (assisted, natural)]
    oldval = read(validation / "plan.json")
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"scope": "fresh seeds and lesions, existing parents; first trigger only",
                "source": sha(source / "plan.json"), "preparation_reference": sha(assisted / "summary.json"),
                "rule": old_plans[0]["rule"], "preparation": old_plans[0]["scan"],
                "code": {n: sha(Path(__file__).with_name(n)) for n in (
                    "e5e_boundary_holdout.py", "e5e_collect_assisted.py", "e5e_reversal_trigger.py",
                    "e5e_reversal_validation.py", "e5e_dual_boundary.py", "e5e_repeated.py")},
                "trials": []}
        for i, parent in enumerate(parents):
            for j in range(128):
                k = i * 128 + j
                plan["trials"].append({"id": f"b{k:04d}", "network_seed": parent["network_seed"],
                                       "episode_seed": 61251001 + k, "deletion_seed": 71251001 + k})
        assert len(parents) == 8 and len(plan["trials"]) == 1024
        existing_seeds = {g["episode_seed"] for g in registered["groups"]}
        existing_seeds.update(f["episode"] for f in oldval["fresh"])
        existing_seeds.update(t["episode_seed"] for p in old_plans for t in p["trials"])
        assert not existing_seeds.intersection(t["episode_seed"] for t in plan["trials"])
        gate = complete(root / "collection_plan")
        if gate:
            assert read(gate / "plan.json") == plan
        else:
            assert not (root / "trials").exists()
            save_unit(root / "collection_plan", {"plan.json": plan})
        networks = {}
        for p in parents:
            seed = p["network_seed"]
            w0 = arrays(check_ref(source, p["reference"]))["w0"]
            a = (w0 != 0).astype(np.uint8)
            count = int(.2 * len(hh_edges(a)))
            older = set()
            for g in registered["groups"]:
                if g["network_seed"] == seed:
                    wd = arrays(check_ref(source, g["input_reference"]))["wd"]
                    older.add(wd.tobytes())
            for f in oldval["fresh"]:
                if f["network_seed"] == seed:
                    older.add(arrays(complete(validation / "inputs" / f["id"]))["wd"].tobytes())
            for old in old_plans:
                for t in old["trials"]:
                    if t["network_seed"] == seed:
                        wd = w0.copy()
                        wd[tuple(sample_edges(a, count, t["deletion_seed"]).T)] = 0.
                        older.add(wd.tobytes())
            networks[seed] = w0, a, count, older
        rows, matches = [], []
        for t in plan["trials"]:
            dest = root / "trials" / t["id"]
            u = complete(dest)
            w0, a, count, older = networks[t["network_seed"]]
            edges = sample_edges(a, count, t["deletion_seed"])
            wd = w0.copy()
            wd[tuple(edges.T)] = 0.
            assert wd.tobytes() not in older
            older.add(wd.tobytes())
            if not u:
                start, v, anchor = prepare(w0, enc, t["episode_seed"])
                m, logs, snap, state = collect(wd, v, enc, start)
                result = {**t, **m, "anchor": anchor}
                data = {"result.json": result, "preparation_checks.json": logs}
                u = (save_unit(dest, {**data, "environment.json": snap},
                               {"w0": w0, "wd": wd, "initial_v": state, "edges": edges})
                     if snap else save_unit(dest, data))
            result = read(u / "result.json")
            rows.append(result)
            if result["matched"]:
                matches.append((result, u, wd))
                print("match", t["id"], t["network_seed"], result["checkpoint_step"], flush=True)
            if len(rows) % 128 == 0:
                print("scanned", len(rows), "of", len(plan["trials"]), "matches", len(matches), flush=True)
        write_json(root / "collection_summary.json", {"trials": rows, "matches": [m[0] for m in matches]})
        forecasts, contexts = {}, {}
        for t, record, wd in matches:
            w0 = networks[t["network_seed"]][0]
            start, v, anchor = prepare(w0, enc, t["episode_seed"])
            assert anchor == t["anchor"]
            forecasts[t["id"]], contexts[t["id"]] = predictions(record, (w0, wd, v, enc, start), t)
        seal = {"collection_sha256": sha(root / "collection_summary.json"),
                "checkpoint_completions": {t["id"]: sha(u / "completion.json") for t, u, _ in matches},
                "predictions": forecasts}
        gate = complete(root / "prediction_gate")
        if gate:
            assert read(gate / "gate.json") == seal
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": seal})
        results = []
        for t, _, _ in matches:
            gid = t["id"]
            d, args = forecasts[gid], contexts[gid]
            outcomes = {}
            for name, p in d["arms"].items():
                pulses = (Pulse(**p["pulse"]),) if p["pulse"] else ()
                dest = root / "truth" / gid / name
                u = complete(dest) or save_unit(dest, {}, replay(*args, pulses, prediction=False,
                                                                  horizon=d["horizon"], assist_steps=d["assist"]))
                data = arrays(u)
                m = endpoint(data["environment_state_after"], bool(data["terminated"][-1]), args[-1]["parameters"])
                outcomes[name] = {"pulse": p["pulse"], "prediction": p["prediction"], "truth": m,
                                  "actions_exact": np.array_equal(data["actions"], p["actions"])}
            results.append({"trial": t, "candidates": d["candidates"], "arms": outcomes})
            print(gid, {n: v["truth"]["steps"] for n, v in outcomes.items()}, flush=True)
        write_json(root / "summary.json", {"sampled": len(rows), "matched": len(matches),
                   "matched_parents": sorted({t["network_seed"] for t, _, _ in matches}), "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "assisted", "natural", "validation", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(*(getattr(a, n).resolve() for n in ("source", "assisted", "natural", "validation", "output")))
