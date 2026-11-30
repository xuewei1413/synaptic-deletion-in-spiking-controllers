"""Freeze the reversal rule and collect first eligible states without interventions."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_lesion.edits import hh_edges, sample_edges
from .e2_m1.environment import capture, clone
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_cost_holdout import prepare
from .e5e_repeated import native_window
from .e5e_reversal_trigger import features, opens


def scan(wd, initial, enc, snap):
    env, obs = clone(snap)
    state = initial.copy()
    counts = {"near": 0, "near_inward": 0, "examined": 0}
    try:
        while True:
            f = features(env.unwrapped.state, snap["parameters"]["x_threshold"])
            counts["examined"] += 1
            near = 0 < f["position_margin"] <= .15
            counts["near"] += int(near)
            counts["near_inward"] += int(near and f["inward_speed"] >= .5)
            if opens(f):
                return counts, {"environment.json": capture(env, obs), "features.json": f}, state
            action, _, _, state = native_window(state, wd, enc.encode(obs) / 5., None)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                return {**counts, "terminated": bool(terminated)}, None, None
    finally:
        env.close()


def run(source, validation, root):
    previous = sealed_request(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    assert len(parents) == 8
    enc = encoder(source)
    historical_validation = read(validation / "plan.json")
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        code_dir = Path(__file__).parent
        plan = {"scope": "prospective state collection only, no interventions or outcome-based selection",
                "source_plan": sha(source / "plan.json"), "validation_plan": sha(validation / "plan.json"),
                "code": {name: sha(code_dir / name) for name in (
                    "e5e_collect_reversal.py", "e5e_reversal_trigger.py", "e5e_reversal_validation.py",
                    "e5e_repeated.py", "e5e_cost_holdout.py")},
                "encoder": sha(source / "normalization/encoder.json"),
                "rule": {"position_margin_max_m": .15, "inward_speed_min_m_s": .5,
                         "signed_pole_speed_min_rad_s": .5, "exception_compare_steps": 32,
                         "max_candidates": 4, "pulse_absolute_amplitude": .6,
                         "exception_deliveries_max": 1, "total_pulses_max": 8},
                "scan": {"trials_per_parent": 16, "anchor": 80, "hh_deletion_fraction": .2,
                         "until_original_episode_cap": 500, "damaged_rollout_interventions": 0,
                         "checkpoint_selection": "first qualifying pre-action state only"},
                "trials": []}
        for i, parent in enumerate(parents):
            for j in range(16):
                slot = i * 16 + j
                plan["trials"].append({"id": f"k{slot:03d}", "network_seed": parent["network_seed"],
                                       "parent": parent["reference"], "episode_seed": 61248201 + slot,
                                       "deletion_seed": 71240201 + slot})
        old_seeds = {g["episode_seed"] for g in previous["groups"]}
        old_seeds.update(f["episode"] for f in historical_validation["fresh"])
        assert not old_seeds.intersection(t["episode_seed"] for t in plan["trials"])
        gate = complete(root / "collection_plan")
        if gate:
            assert read(gate / "plan.json") == plan
        else:
            assert not (root / "trials").exists()
            gate = save_unit(root / "collection_plan", {"plan.json": plan})
        networks = {}
        for p in parents:
            seed = p["network_seed"]
            w = arrays(check_ref(source, p["reference"]))["w0"]
            older = [arrays(check_ref(source, g["input_reference"]))["wd"]
                     for g in previous["groups"] if g["network_seed"] == seed]
            for f in historical_validation["fresh"]:
                if f["network_seed"] == seed:
                    older.append(arrays(complete(validation / "inputs" / f["id"]))["wd"])
            networks[seed] = w, older
        rows = []
        for t in plan["trials"]:
            dest = root / "trials" / t["id"]
            u = complete(dest)
            w0, older = networks[t["network_seed"]]
            adj = (w0 != 0).astype(np.uint8)
            edges = sample_edges(adj, int(.2 * len(hh_edges(adj))), t["deletion_seed"])
            wd = w0.copy()
            wd[tuple(edges.T)] = 0.
            assert not any(np.array_equal(a, wd) for a in older)
            older.append(wd)
            if not u:
                snap, initial, anchor = prepare(w0, enc, t["episode_seed"])
                counts, checkpoint, v = scan(wd, initial, enc, snap)
                result = {**t, **counts, "anchor": anchor, "matched": checkpoint is not None,
                          "collection_plan": receipt(gate, root)}
                if checkpoint:
                    result["checkpoint_step"] = checkpoint["environment.json"]["wrappers"][0]["fields"]["_elapsed_steps"]
                    result["features"] = checkpoint["features.json"]
                    u = save_unit(dest, {"result.json": result, **checkpoint},
                                  {"w0": w0, "wd": wd, "initial_v": v, "edges": edges})
                else:
                    u = save_unit(dest, {"result.json": result})
            rows.append({**read(u / "result.json"), "record": receipt(u, root)})
            if rows[-1]["matched"] or len(rows) % 16 == 0:
                print(len(rows), "of", len(plan["trials"]), "matches", sum(x["matched"] for x in rows), flush=True)
        matches = [r for r in rows if r["matched"]]
        write_json(root / "summary.json", {"trials": rows, "matches": matches,
                   "matched_parents": sorted({x["network_seed"] for x in matches}),
                   "no_intervention_effects_measured": True})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "validation", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.validation.resolve(), a.output.resolve())
