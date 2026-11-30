"""Boundary-aware 32-step review of the frozen reversal candidates."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e5d_new_parents.storage import arrays, check_ref, complete, context, encoder, read, save_unit, sha, write_json
from .e5e_cost_holdout import prepare
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import Pulse, VoltageMemory, native_window, normalized_margin, predicted_window, replay
from .e5e_reversal_validation import exception


def score(states, failed, params):
    return [not failed, len(states), min(normalized_margin(x, params) for x in states)]


def transfers(base, candidate):
    """Treat either crossed position boundary as a transfer, even if both fail."""
    return (base["failed"] and base["angle_crossed"] and not base["cart_crossed"]
            and candidate["failed"] and candidate["cart_crossed"]
            and candidate["steps"] > base["steps"])


def prepare_case(source, collection, reversal, name):
    if name == "a083":
        s = next(t for t in read(collection / "summary.json")["matches"] if t["id"] == name)
        unit = check_ref(collection, s["record"])
        raw = arrays(unit)
        enc = encoder(source)
        snap, v, anchor = prepare(raw["w0"], enc, s["episode_seed"])
        assert anchor == s["anchor"]
        w = s["checkpoint_step"] - anchor
        p = Pulse(**s["pulse"])
        prefix = (Pulse(p.window - anchor, p.target, p.delta, p.tick),)
        return (raw["w0"], raw["wd"], v, enc, snap), w, prefix, unit
    g = next(g for g in read(source / "plan.json")["groups"] if g["id"] == "c09")
    raw, enc, snap = context(source, g)
    gate = read(complete(reversal / "prediction_gate") / "gate.json")
    return (raw["w0"], raw["wd"], raw["initial_v"], enc, snap), 491, tuple(
        Pulse(**p) for p in gate["prefix"]), None


def run(source, collection, reversal, root):
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plans, inputs = [], {}
        for name in ("a083", "c09"):
            args, w, prefix, unit = prepare_case(source, collection, reversal, name)
            w0, wd, initial, enc, snap = args
            env, obs = clone(snap)
            actor, prior, state = VoltageMemory(w0, wd, initial), None, initial.copy()
            schedule = {p.window: p for p in prefix}
            if not unit:
                env._max_episode_steps = env._elapsed_steps + 1000
            try:
                for i in range(w):
                    p = schedule.get(i)
                    a, _, _, state = native_window(state, wd, enc.encode(obs) / 5., p)
                    _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
                    obs, _, term, trunc, _ = env.step(a)
                    assert not (term or trunc)
                if unit:
                    assert capture(env, obs) == read(unit / "environment.json")
                    np.testing.assert_array_equal(state, arrays(unit)["initial_v"])
                inputs[name] = args, prefix, w
                env._max_episode_steps = env._elapsed_steps + 1000 - w
                _, existing = exception(actor, prior, args, env, obs, 0)
                options = [None] + [Pulse(**x["pulse"]) for x in existing["candidates"]]
                cases = []
                for i, p in enumerate(options):
                    states, actions, fail = branch(args, snap, actor, prior, env, obs, p, 32)
                    m = endpoint(states, fail, snap["parameters"])
                    transfer = i > 0 and transfers(cases[0]["short_endpoint"], m)
                    cases.append({"i": i, "pulse": vars(p) if p else None, "short_endpoint": m,
                                  "score32": score(states, fail, snap["parameters"]),
                                  "risk_transfer": transfer})
                old = max(cases, key=lambda c: c["score32"])
                selected = max((c for c in cases if not c["risk_transfer"]), key=lambda c: c["score32"])
                for c in cases:
                    p = Pulse(**c["pulse"]) if c["pulse"] else None
                    states, actions, fail = branch(args, snap, actor, prior, env, obs, p, 1000 - w)
                    c["forecast"] = endpoint(states, fail, snap["parameters"])
                    c["actions"] = actions.tolist()
                plans.append({"case": name, "w": w, "unfiltered_choice": old["i"],
                              "guarded_choice": selected["i"], "candidates": cases})
            finally:
                env.close()
        seal = {"code": sha(Path(__file__)), "collection": sha(collection / "summary.json"),
                "plans": plans, "scope": "diagnostic, not independent rule validation"}
        u = complete(root / "prediction_gate")
        if u:
            assert read(u / "gate.json") == seal
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": seal})
        for g in plans:
            args, prefix, w = inputs[g["case"]]
            for c in g["candidates"]:
                p = (Pulse(**(c["pulse"] | {"window": w})),) if c["pulse"] else ()
                dest = root / "truth" / (g["case"] + "_" + str(c["i"]))
                rec = complete(dest) or save_unit(dest, {}, replay(*args, prefix + p, prediction=False))
                data = arrays(rec)
                c["truth"] = endpoint(data["environment_state_after"][w:], bool(data["terminated"][-1]),
                                      args[-1]["parameters"])
                c["actions_exact"] = np.array_equal(data["actions"][w:], c.pop("actions"))
                c["score32_exact"] = c["score32"] == score(data["environment_state_after"][w:w + 32],
                    bool(data["terminated"][min(w + 31, len(data["actions"]) - 1)]), args[-1]["parameters"])
        write_json(root / "summary.json", plans)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "collection", "reversal", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.collection.resolve(), a.reversal.resolve(), a.output.resolve())
