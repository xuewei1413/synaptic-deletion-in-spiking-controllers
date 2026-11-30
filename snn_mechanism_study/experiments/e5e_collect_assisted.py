"""Collect reversal states after a prespecified, bounded return-inducing pulse."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5b_path_timing.policy import screen
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_cost_holdout import prepare
from .e5e_repeated import Pulse, native_window
from .e5e_reversal_trigger import features, opens


def speed_probe(env, obs, state, wd, enc, side, pulse, limit):
    branch = deepcopy(env)
    best = -side * float(branch.unwrapped.state[1])
    try:
        for tick in range(32):
            action, _, _, state = native_window(state, wd, enc.encode(obs) / 5., pulse if tick == 0 else None)
            obs, _, term, trunc, _ = branch.step(action)
            x, v = branch.unwrapped.state[:2]
            if term or trunc:
                break
            if side * x > 0 and 0 < limit - abs(x) <= .35:
                best = max(best, -side * float(v))
        return best
    finally:
        branch.close()


def collect(wd, initial, enc, snap):
    env, obs = clone(snap)
    state = initial.copy()
    limit = snap["parameters"]["x_threshold"]
    log, delivered, near, near_inward, examined, probes = [], None, 0, 0, 0, 0
    try:
        while True:
            elapsed = env._elapsed_steps
            f = features(env.unwrapped.state, limit)
            examined += 1
            close = 0 < f["position_margin"] <= .15
            near += int(close)
            near_inward += int(close and f["inward_speed"] >= .5)
            if opens(f):
                return {"examined": examined, "near": near, "near_inward": near_inward,
                        "pulse": delivered, "matched": True, "checkpoint_step": elapsed,
                        "features": f, "probes": probes}, log, capture(env, obs), state
            p = None
            if (delivered is None and probes < 4 and elapsed <= 467
                    and 0 < f["position_margin"] <= .35 and f["inward_speed"] <= -.05):
                a, counts, trace, _ = native_window(state, wd, enc.encode(obs) / 5., None)
                one = {k: trace[k][None] for k in ("dense_v_pre", "dense_spikes")}
                one.update(actions=np.array([a]), counts=counts[None])
                pool = screen({"targets": []}, wd, one)["candidates"]
                options = [c["operation"] for c in pool if c["operation"]["cost"] == .6][:4]
                if options:
                    probes += 1
                    side = float(np.sign(env.unwrapped.state[0]))
                    base = speed_probe(env, obs, state, wd, enc, side, None, limit)
                    best, trials = base, []
                    for o in options:
                        q = Pulse(elapsed, o["target"], o["delta"], o["tick"])
                        score = speed_probe(env, obs, state, wd, enc, side, q, limit)
                        trials.append({"pulse": vars(q), "peak_inward_speed": score})
                        if score > best + 1e-12:
                            best, p = score, q
                    delivered = vars(p) if p else None
                    log.append({"elapsed": elapsed, "baseline_peak": base, "trials": trials,
                                "selected": delivered})
            a, _, _, state = native_window(state, wd, enc.encode(obs) / 5., p)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                return {"examined": examined, "near": near, "near_inward": near_inward,
                        "pulse": delivered, "matched": False, "terminated": bool(term),
                        "probes": probes}, log, None, None
    finally:
        env.close()


def run(source, validation, previous, root):
    enc = encoder(source)
    source_plan = sealed_request(source)
    prior_plan = read(complete(previous / "collection_plan") / "plan.json")
    val_plan = read(validation / "plan.json")
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    assert len(parents) == 8
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"scope": "collection only; at most one preparation pulse; no exception efficacy test",
                "source_plan": sha(source / "plan.json"), "prior_collection": sha(previous / "summary.json"),
                "code": {name: sha(Path(__file__).with_name(name)) for name in (
                    "e5e_collect_assisted.py", "e5e_reversal_trigger.py", "e5e_repeated.py",
                    "e5e_reversal_validation.py", "e5e_cost_holdout.py")},
                "rule": prior_plan["rule"], "scan": prior_plan["scan"] | {
                    "damaged_rollout_interventions": 1, "preparation_margin_m": .35,
                    "preparation_outward_speed_min": .05, "preparation_max_elapsed": 467,
                    "preparation_candidate_windows_max": 4, "preparation_candidates_max": 4,
                    "preparation_lookahead": 32, "objective": "strict increase in peak inward speed within approach zone"},
                "trials": []}
        for i, parent in enumerate(parents):
            for j in range(16):
                slot = 16 * i + j
                plan["trials"].append({"id": f"a{slot:03d}", "network_seed": parent["network_seed"],
                                       "episode_seed": 61248401 + slot, "deletion_seed": 71240401 + slot})
        assert {t["episode_seed"] for t in plan["trials"]}.isdisjoint(
            {t["episode_seed"] for t in prior_plan["trials"]} |
            {g["episode_seed"] for g in source_plan["groups"]} | {f["episode"] for f in val_plan["fresh"]})
        gate = complete(root / "collection_plan")
        if gate:
            assert read(gate / "plan.json") == plan
        else:
            assert not (root / "trials").exists()
            gate = save_unit(root / "collection_plan", {"plan.json": plan})
        networks = {}
        for parent in parents:
            seed = parent["network_seed"]
            w0 = arrays(check_ref(source, parent["reference"]))["w0"]
            adj = (w0 != 0).astype(np.uint8)
            n = int(.2 * len(hh_edges(adj)))
            older = [arrays(check_ref(source, g["input_reference"]))["wd"]
                     for g in source_plan["groups"] if g["network_seed"] == seed]
            older += [arrays(complete(validation / "inputs" / f["id"]))["wd"]
                      for f in val_plan["fresh"] if f["network_seed"] == seed]
            for t in prior_plan["trials"]:
                if t["network_seed"] == seed:
                    wd = w0.copy()
                    wd[tuple(sample_edges(adj, n, t["deletion_seed"]).T)] = 0.
                    older.append(wd)
            networks[seed] = w0, adj, n, older
        rows = []
        for t in plan["trials"]:
            dest = root / "trials" / t["id"]
            u = complete(dest)
            w0, adj, n, older = networks[t["network_seed"]]
            edges = sample_edges(adj, n, t["deletion_seed"])
            wd = w0.copy()
            wd[tuple(edges.T)] = 0.
            assert not any(np.array_equal(wd, old) for old in older)
            older.append(wd)
            if not u:
                snap, initial, anchor = prepare(w0, enc, t["episode_seed"])
                m, logs, checkpoint, state = collect(wd, initial, enc, snap)
                result = {**t, **m, "anchor": anchor, "plan": receipt(gate, root)}
                data = {"result.json": result, "preparation_checks.json": logs}
                if checkpoint:
                    u = save_unit(dest, {**data, "environment.json": checkpoint},
                                  {"w0": w0, "wd": wd, "initial_v": state, "edges": edges})
                else:
                    u = save_unit(dest, data)
            row = {**read(u / "result.json"), "record": receipt(u, root)}
            rows.append(row)
            if row["matched"] or len(rows) % 16 == 0:
                print(len(rows), "of", len(plan["trials"]), "preparation pulses",
                      sum(x["pulse"] is not None for x in rows), "matches",
                      sum(x["matched"] for x in rows), flush=True)
        matches = [r for r in rows if r["matched"]]
        write_json(root / "summary.json", {"trials": rows, "matches": matches,
                   "matched_parents": sorted({x["network_seed"] for x in matches}),
                   "exception_effects_measured": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "validation", "previous", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    run(a.source.resolve(), a.validation.resolve(), a.previous.resolve(), a.output.resolve())
