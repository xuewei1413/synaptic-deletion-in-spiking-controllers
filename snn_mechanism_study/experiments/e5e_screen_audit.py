"""Check c09 candidates rejected before the 32-step evaluation."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.model import restore
from .e5b_path_timing.policy import screen
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_budget_sweep import native_schedule
from .e5e_repeated import Pulse, forecast, replay


def audit(source, budget, output):
    g = next(x for x in read(source / "plan.json")["groups"] if x["id"] == "c09")
    raw, enc, snap = context(source, g)
    args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
    unit = complete(budget / "expanded/c09")
    prefix = tuple(Pulse(**p) for p in read(unit / "pulses.json"))
    assert len(prefix) == 8
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        pred = replay(*args, prefix, prediction=True)
        native = arrays(unit)
        np.testing.assert_array_equal(pred["actions"], native["actions"])
        np.testing.assert_array_equal(pred["environment_state_after"], native["environment_state_after"])
        assert len(pred["actions"]) == 488
        plan = {"source_plan": sha(source / "plan.json"), "baseline": sha(unit / "completion.json"),
                "code": sha(Path(__file__)), "scope": "seen c09, actually screened 0.6 candidates", "windows": []}
        gate = complete(output / "prediction_gate")
        env, obs = clone(snap)
        env._max_episode_steps = env._elapsed_steps + 1000
        try:
            for w, action in enumerate(pred["actions"]):
                if w >= 469:
                    trace = {k: pred[k][w:w + 1] for k in ("actions", "counts", "dense_v_pre", "dense_spikes")}
                    pool = screen({"targets": []}, args[1], trace)["candidates"]
                    options = [c["operation"] for c in pool if c["operation"]["cost"] == .6][:4]
                    if options:
                        actor = restore(*args[:3], pred, w)
                        prior = {k: v[w - 1] for k, v in pred.items() if v.ndim >= 2}
                        base8, _ = forecast(actor, prior, args, env, obs, None, 8)
                        base32, _ = forecast(actor, prior, args, env, obs, None, 32)
                        rows = []
                        for i, o in enumerate(options):
                            p = Pulse(w, o["target"], o["delta"], o["tick"])
                            key = f"w{w + 1}_{i}"
                            s8, _ = forecast(actor, prior, args, env, obs, p, 8)
                            assert s8 <= base8
                            s32, _ = forecast(actor, prior, args, env, obs, p, 32)
                            full, _ = forecast(actor, prior, args, env, obs, p, 1000 - w)
                            rows.append({"id": key, "pulse": vars(p), "score8": list(s8),
                                         "score32": list(s32), "predicted_steps": w + full[1],
                                         "predicted_failed": not full[0]})
                        plan["windows"].append({"window": w, "base8": list(base8), "base32": list(base32),
                                                "candidates": rows})
                obs, _, failed, truncated, _ = env.step(int(action))
                if failed or truncated:
                    break
        finally:
            env.close()
        assert len(plan["windows"]) == 9
        if gate:
            assert read(gate / "gate.json") == plan
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": plan})
        results = []
        for group in plan["windows"]:
            w = group["window"]
            for row in group["candidates"]:
                dest = output / "truth" / row["id"]
                u = complete(dest)
                if not u:
                    data = native_schedule(args, (*prefix, Pulse(**row["pulse"])))
                    for k in ("actions", "environment_state_after"):
                        np.testing.assert_array_equal(data[k][:w], native[k][:w])
                    assert np.count_nonzero(data["voltage_injection"]) == 9
                    u = save_unit(dest, {}, data)
                data = arrays(u)
                result = {**row, "truth_steps": len(data["actions"]),
                          "truth_failed": bool(data["terminated"][-1]),
                          "beats_32_baseline": row["score32"] > group["base32"]}
                results.append(result)
                print(result["id"], result["predicted_steps"], result["truth_steps"], flush=True)
        write_json(output / "summary.json", {"baseline_steps": 488, "rows": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "budget", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    audit(a.source.resolve(), a.budget.resolve(), a.output.resolve())
