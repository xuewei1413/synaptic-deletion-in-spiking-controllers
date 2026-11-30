"""Seen-case ranking audit at two prespecified decision checkpoints."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5b_path_timing.policy import screen
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_repeated import Pulse, VoltageMemory, forecast, normalized_margin, predicted_window, replay


def candidates(args, historical):
    w0, wd, initial, encoder, snapshot = args
    actor, prior = VoltageMemory(w0, wd, initial), None
    env, obs = clone(snapshot)
    env._max_episode_steps = env._elapsed_steps + 1000
    try:
        for _ in range(historical.window):
            action, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, None)
            obs, _, failed, truncated, _ = env.step(action)
            assert not (failed or truncated)
        base, trace = forecast(actor, prior, args, env, obs, None, 8)
        pool = screen({"targets": []}, wd, trace)["candidates"]
        shortlist = []
        for amp in (.6, 1.8):
            for c in [c for c in pool if c["operation"]["cost"] == amp][:4]:
                op = c["operation"]
                shortlist.append(Pulse(historical.window, op["target"], op["delta"], op["tick"]))
        return base, list(dict.fromkeys(shortlist))
    finally:
        env.close()


def score(data, window, params):
    stop = min(len(data["actions"]), window + 8)
    assert stop > window
    margins = [normalized_margin(x, params) for x in data["environment_state_after"][window:stop]]
    return [not bool(data["terminated"][stop - 1]), stop - window, min(margins)]


def run(source, root):
    request = sealed_request(source)
    decisions = read(complete(source / "analysis") / "decisions.json")
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"scope": "seen-case diagnostic, not independent validation",
                "source_plan_sha256": sha(source / "plan.json"), "source": str(source),
                "code_sha256": {name: sha(Path(__file__).with_name(name)) for name in
                                ("e5e_counterfactual.py", "e5e_repeated.py")}, "groups": []}
        inputs = {}
        for gid in ("c09", "c13"):
            d = next(d for d in decisions if d["group_id"] == gid)
            g = next(g for g in request["groups"] if g["id"] == gid)
            raw, enc, snap = context(source, g)
            args = inputs[gid] = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            op = d["selected_operation"]
            historical = Pulse(*(op[k] for k in ("window", "target", "delta", "tick")))
            base, shortlist = candidates(args, historical)
            pulses = list(dict.fromkeys([None, *shortlist, historical]))
            plan["groups"].append({"id": gid, "window": historical.window, "base_short": base,
                                   "historical_in_shortlist": historical in shortlist,
                                   "cases": [{"id": f"{gid}_{i:02d}", "pulse": vars(p) if p else None,
                                              "historical": p == historical,
                                              "in_policy_choices": p is None or p in shortlist}
                                             for i, p in enumerate(pulses)]})
        # Normalize tuples before comparing saved JSON on resume.
        for g in plan["groups"]:
            g["base_short"] = list(g["base_short"])
        path = root / "plan.json"
        if path.exists():
            assert read(path) == plan
        else:
            write_json(path, plan)
        refs = []
        for g in plan["groups"]:
            for c in g["cases"]:
                target = root / "forecasts" / c["id"]
                if not complete(target):
                    assert not (root / "truth").exists()
                    p = (Pulse(**c["pulse"]),) if c["pulse"] else ()
                    data = replay(*inputs[g["id"]], p, prediction=True)
                    save_unit(target, {}, data)
                refs.append(sha(complete(target) / "completion.json"))
        seal = {"plan_sha256": sha(path), "forecast_completions": refs}
        frozen = complete(root / "prediction_gate")
        if frozen:
            assert read(frozen / "gate.json") == seal
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": seal})
        output = []
        for g in plan["groups"]:
            args = inputs[g["id"]]
            rows = []
            for c in g["cases"]:
                pred = arrays(complete(root / "forecasts" / c["id"]))
                target = root / "truth" / c["id"]
                if not complete(target):
                    p = (Pulse(**c["pulse"]),) if c["pulse"] else ()
                    save_unit(target, {}, replay(*args, p, prediction=False))
                truth = arrays(complete(target))
                params = args[-1]["parameters"]
                rows.append({**c, "pred_short": score(pred, g["window"], params),
                             "truth_short": score(truth, g["window"], params),
                             "pred_steps": len(pred["actions"]), "truth_steps": len(truth["actions"]),
                             "pred_failed": bool(pred["terminated"][-1]),
                             "truth_failed": bool(truth["terminated"][-1]),
                             "actions_exact": np.array_equal(pred["actions"], truth["actions"]),
                             "output_exact": np.array_equal(pred["dense_spikes"][..., -2:], truth["dense_spikes"][..., -2:])})
            eligible = [r for r in rows if r["in_policy_choices"]]
            output.append({**g, "cases": rows,
                           "short_winner": max(eligible, key=lambda r: r["pred_short"])["id"],
                           "truth_long_winner": max(rows, key=lambda r: (not r["truth_failed"], r["truth_steps"]))["id"]})
        write_json(root / "summary.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
