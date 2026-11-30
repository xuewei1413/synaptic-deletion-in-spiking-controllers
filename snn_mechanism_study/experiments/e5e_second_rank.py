"""Compare short and long objectives on the same second-pulse branches."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.policy import screen
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_repeated import Pulse, VoltageMemory, forecast, normalized_margin, predicted_window, replay


def build(args, first, second):
    env, obs = clone(args[-1])
    actor, prior = VoltageMemory(*args[:3]), None
    env._max_episode_steps = env._elapsed_steps + 1000
    try:
        for i in range(second.window):
            a, _, prior, actor = predicted_window(actor, prior, *args[:4], obs,
                                                  first if i == first.window else None)
            obs, _, failed, truncated, _ = env.step(a)
            assert not (failed or truncated)
        _, trace = forecast(actor, prior, args, env, obs, None, 8)
        pool = screen({"targets": []}, args[1], trace)["candidates"]
        candidates = [Pulse(second.window, o["target"], o["delta"], o["tick"])
                      for o in [c["operation"] for c in pool if c["operation"]["cost"] == .6][:4]]
        assert second in candidates
        return list(dict.fromkeys([None, *candidates]))
    finally:
        env.close()


def metrics(data, start, params):
    end = len(data["actions"])
    result = {}
    for h in (8, 32, None):
        stop = min(end, start + h) if h else end
        survived = not bool(data["terminated"][stop - 1])
        margin = min(normalized_margin(s, params) for s in data["environment_state_after"][start:stop])
        result[str(h or "full")] = [survived, stop - start, margin] if h else [survived, stop - start]
    return result


def run(source, development, root):
    plan = sealed_request(source)
    parent = development / "summary.json"
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        config = {"source_plan": sha(source / "plan.json"), "development_summary": sha(parent),
                  "code": sha(Path(__file__)), "groups": []}
        inputs = {}
        for g in read(parent):
            gid = g["group"]
            assert gid in ("c09", "c13")
            raw, enc, snap = context(source, next(x for x in plan["groups"] if x["id"] == gid))
            args = inputs[gid] = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            first, second = map(lambda p: Pulse(**p), g["schedules"]["risk"])
            pulses = build(args, first, second)
            config["groups"].append({"group": gid, "window": second.window, "first": vars(first),
                                     "choices": [vars(p) if p else None for p in pulses],
                                     "old_choice": pulses.index(second)})
        path = root / "plan.json"
        if path.exists():
            assert read(path) == config
        else:
            write_json(path, config)
        refs, ranking = {}, {}
        for g in config["groups"]:
            gid, w = g["group"], g["window"]
            args = inputs[gid]
            ranking[gid] = []
            for i, q in enumerate(g["choices"]):
                key = f"{gid}_{i}"
                p = (Pulse(**g["first"]),) + ((Pulse(**q),) if q else ())
                dest = root / "forecast" / key
                u = complete(dest)
                if not u:
                    assert not (root / "truth").exists()
                    u = save_unit(dest, {}, replay(*args, p, prediction=True))
                refs[key] = sha(u / "completion.json")
                ranking[gid].append(metrics(arrays(u), w, args[-1]["parameters"]))
        seal = {"plan": sha(path), "forecast_completions": refs, "scores": ranking,
                "winners": {gid: {h: max(range(len(rows)), key=lambda i: rows[i][h])
                                   for h in ("8", "32", "full")} for gid, rows in ranking.items()}}
        u = complete(root / "prediction_gate")
        if u:
            assert read(u / "gate.json") == seal
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": seal})
        report = []
        for g in config["groups"]:
            gid, w = g["group"], g["window"]
            args, rows, baseline = inputs[gid], [], None
            for i, q in enumerate(g["choices"]):
                key = f"{gid}_{i}"
                p = (Pulse(**g["first"]),) + ((Pulse(**q),) if q else ())
                dest = root / "truth" / key
                u = complete(dest) or save_unit(dest, {}, replay(*args, p, prediction=False))
                truth, pred = arrays(u), arrays(complete(root / "forecast" / key))
                if i == 0:
                    baseline = truth
                for k in ("observations", "start_v"):
                    np.testing.assert_array_equal(baseline[k][:w + 1], truth[k][:w + 1])
                rows.append({"i": i, "pulse": q, "pred": ranking[gid][i],
                             "truth": metrics(truth, w, args[-1]["parameters"]),
                             "steps": len(truth["actions"]),
                             "actions_exact": np.array_equal(pred["actions"], truth["actions"]),
                             "outputs_exact": np.array_equal(pred["dense_spikes"][..., -2:],
                                                             truth["dense_spikes"][..., -2:])})
            report.append({**g, "winners": seal["winners"][gid], "rows": rows})
        write_json(root / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "development", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.development.resolve(), a.output.resolve())
