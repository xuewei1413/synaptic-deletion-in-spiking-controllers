"""Prospective two-arm check at the sealed a083 collection checkpoint."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, sha, save_unit, write_json
from .e5e_cost_holdout import prepare
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import Pulse, VoltageMemory, endpoints, native_window, predicted_window, replay
from .e5e_reversal_trigger import features, opens
from .e5e_reversal_validation import exception


def run(source, collection, root):
    matches = read(collection / "summary.json")["matches"]
    sample = next(t for t in matches if t["id"] == "a083")
    ref = check_ref(collection, sample["record"])
    raw = arrays(ref)
    snap = read(ref / "environment.json")
    enc = encoder(source)
    p = Pulse(**sample["pulse"])
    w0, wd = raw["w0"], raw["wd"]
    start, v, anchor = prepare(w0, enc, sample["episode_seed"])
    assert anchor == sample["anchor"]
    env, obs = clone(start)
    actor, prior = VoltageMemory(w0, wd, v), None
    try:
        while env._elapsed_steps < sample["checkpoint_step"]:
            q = p if env._elapsed_steps == p.window else None
            a, _, _, v = native_window(v, wd, enc.encode(obs) / 5., q)
            _, _, prior, actor = predicted_window(actor, prior, w0, wd, raw["initial_v"], enc, obs, q)
            obs, _, term, trunc, _ = env.step(a)
            assert not (term or trunc)
        assert capture(env, obs) == snap
        np.testing.assert_array_equal(v, raw["initial_v"])
        f = features(env.unwrapped.state, snap["parameters"]["x_threshold"])
        assert f == sample["features"] and opens(f)
        horizon = anchor + 1000 - env._elapsed_steps
        assistance = anchor + 500 - env._elapsed_steps
        env._max_episode_steps = env._elapsed_steps + horizon
        args = w0, wd, v, enc, snap
        selected, decision = exception(actor, prior, args, env, obs, 0)
        predictions = {}
        for name, q in (("none", None), ("exception", selected)):
            states, actions, failed = branch(args, snap, actor, prior, env, obs, q, horizon)
            predictions[name] = {"pulse": vars(q) if q else None, "actions": actions.tolist(),
                                 "endpoint": endpoint(states, failed, snap["parameters"])}
    finally:
        env.close()
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"checkpoint": sample["record"], "collection_summary": sha(collection / "summary.json"),
                "code": {n: sha(Path(__file__).with_name(n)) for n in ("e5e_check_assisted.py",
                         "e5e_reversal_validation.py", "e5e_repeated.py")},
                "features": f, "horizon": horizon, "assist_steps_remaining": assistance,
                "decision": decision, "predictions": predictions}
        # The existing selector returns tuples; persist the JSON form on both paths.
        import json
        plan = json.loads(json.dumps(plan))
        gate = complete(root / "prediction_gate")
        if gate:
            assert read(gate / "gate.json") == plan
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": plan})
        outcomes = {}
        for name, pred in predictions.items():
            pulse = (Pulse(**pred["pulse"]),) if pred["pulse"] else ()
            dest = root / "truth" / name
            u = complete(dest) or save_unit(dest, {}, replay(*args, pulse, prediction=False,
                                                              horizon=horizon, assist_steps=assistance))
            d = arrays(u)
            outcomes[name] = {**endpoint(d["environment_state_after"], bool(d["terminated"][-1]), snap["parameters"]),
                              **endpoints(d, snap, assistance), "selected": pred["pulse"],
                              "actions_exact": np.array_equal(d["actions"], pred["actions"]),
                              "predicted_steps": pred["endpoint"]["steps"]}
        write_json(root / "summary.json", {"checkpoint": sample["id"], "features": f, "decision": plan["decision"],
                                           "horizon": horizon, "outcomes": outcomes})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "collection", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.collection.resolve(), a.output.resolve())
