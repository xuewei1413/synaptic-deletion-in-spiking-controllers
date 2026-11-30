"""State-stratified validation after a fixed external return-action prefix."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, save_unit, sha, write_json
from .e5e_cost_holdout import prepare
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score, transfers
from .e5e_repeated import Pulse, VoltageMemory, native_window, predicted_window, replay
from . import e5e_return_prefix
from .e5e_reversal_trigger import features, opens
from .e5e_reversal_validation import exception


def collect(wd, initial, enc, snap):
    env, obs = clone(snap)
    state, actions, forced = initial.copy(), [], []
    direction = None
    limit = snap["parameters"]["x_threshold"]
    try:
        while True:
            f = features(env.unwrapped.state, limit)
            if opens(f):
                return {"matched": True, "forced_count": len(forced), "features": f,
                        "checkpoint": capture(env, obs), "state": state, "actions": actions, "forced": forced}
            if direction is None and not forced and 0 < f["position_margin"] <= .15 and f["inward_speed"] <= -.05:
                direction = int(env.unwrapped.state[0] < 0)
            a, _, _, state = native_window(state, wd, enc.encode(obs) / 5., None)
            if direction is not None and len(forced) < 12:
                a = direction
                forced.append(len(actions))
            actions.append(int(a))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                return {"matched": False, "forced_count": len(forced), "terminated": bool(term)}
    finally:
        env.close()


def restore_actor(raw, enc, start, checkpoint):
    w0, wd, v = raw["w0"], raw["wd"], raw["initial"]
    actor, prior = VoltageMemory(w0, wd, v), None
    env, obs = clone(start)
    try:
        for a in raw["history"]:
            _, _, prior, actor = predicted_window(actor, prior, w0, wd, v, enc, obs, None)
            obs, _, term, trunc, _ = env.step(int(a))
            assert not (term or trunc)
        assert capture(env, obs) == checkpoint
        elapsed = env._elapsed_steps
        horizon = start["wrappers"][0]["fields"]["_elapsed_steps"] + 1000 - elapsed
        env._max_episode_steps = elapsed + horizon
        return env, obs, actor, prior, horizon
    except BaseException:
        env.close()
        raise


def stratum(m):
    if m["cart_crossed"] and m["angle_crossed"]:
        return "both"
    if m["angle_crossed"]:
        return "angle"
    if m["cart_crossed"]:
        return "cart"
    return "neither"


def run(source, root, decision_strata=False, return_prefix=False, lead_check=False):
    old = sealed_request(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    enc = encoder(source)
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"scope": "controlled state challenge; not natural incidence",
                "code": {n: sha(Path(__file__).with_name(n)) for n in (
                    "e5e_controlled_strata.py", "e5e_reversal_trigger.py", "e5e_reversal_validation.py",
                    "e5e_dual_boundary.py", "e5e_repeated.py")},
                "source": sha(source / "plan.json"), "thresholds": [.15, .5, .5],
                "prefix": "first approach within .15m while outward speed >= .05; up to 12 inward actions",
                "quota": {"angle": 8, "cart": 4}, "max_per_parent_per_stratum": 2,
                "trials": []}
        assert len(parents) == 8
        if decision_strata:
            plan["quota"] = {"disagree": 6, "agree": 6}
            plan["control_match"] = "same parent, same baseline boundary, baseline steps, position margin; fill by trial order"
        offset = 1000 if decision_strata else 0
        per_parent = 64
        collector = collect
        if return_prefix:
            assert decision_strata
            offset, per_parent = 2000, 8
            plan["prefix"] = e5e_return_prefix.PROTOCOL
            plan["code"]["e5e_return_prefix.py"] = sha(Path(e5e_return_prefix.__file__))
            collector = e5e_return_prefix.collect
            if lead_check:
                plan["scope"] = "paired sampling development replay; not independent validation"
                plan["prefix"] = {**plan["prefix"], "initial_outward_steps": [0, 1, 2]}
                collector = partial(collector, initial_outward=(0, 1, 2))
            positive = root.parent / "E5E_M1_positive_recheck_20261104_v1" / "summary.json"
            case = next(c for c in read(positive) if c["case"] == "a083")
            original = case["candidates"][case["unfiltered_choice"]]
            guarded = case["candidates"][case["guarded_choice"]]
            assert original["risk_transfer"] and not guarded["risk_transfer"]
            assert original["truth"]["cart_crossed"] and guarded["truth"]["angle_crossed"]
            assert all(c["actions_exact"] for c in case["candidates"])
            plan["positive_control"] = sha(positive)
        for i, p in enumerate(parents):
            for j in range(per_parent):
                k = per_parent * i + j
                plan["trials"].append({"id": f"s{k:03d}", "network_seed": p["network_seed"],
                                       "episode": 61255001 + offset + k, "deletion": 71255001 + offset + k})
        assert not {g["episode_seed"] for g in old["groups"]}.intersection(t["episode"] for t in plan["trials"])
        frozen = complete(root / "collection_plan")
        if frozen:
            assert read(frozen / "plan.json") == plan
        else:
            assert not (root / "trials").exists()
            save_unit(root / "collection_plan", {"plan.json": plan})
        nets = {}
        for p in parents:
            seed = p["network_seed"]
            w0 = arrays(check_ref(source, p["reference"]))["w0"]
            prior = {arrays(check_ref(source, g["input_reference"]))["wd"].tobytes()
                     for g in old["groups"] if g["network_seed"] == seed}
            nets[seed] = w0, prior
        collected, selected, counts = [], [], {}
        for t in plan["trials"]:
            w0, prior = nets[t["network_seed"]]
            a = (w0 != 0).astype(np.uint8)
            edges = sample_edges(a, int(.2 * len(hh_edges(a))), t["deletion"])
            wd = w0.copy()
            wd[tuple(edges.T)] = 0.
            assert wd.tobytes() not in prior
            prior.add(wd.tobytes())
            dest = root / "trials" / t["id"]
            u = complete(dest)
            if not u:
                start, v, anchor = prepare(w0, enc, t["episode"])
                result = collector(wd, v, enc, start)
                m = {**t, **result, "anchor": anchor}
                if result["matched"]:
                    cp, state, history = (m.pop(k) for k in ("checkpoint", "state", "actions"))
                    data = {"w0": w0, "wd": wd, "initial": v, "checkpoint_v": state,
                            "history": np.asarray(history), "edges": edges}
                    env, obs, actor, prev, _ = restore_actor(data, enc, start, cp)
                    try:
                        x, _, fail = branch((w0, wd, v, enc, start), cp, actor, prev, env, obs, None, 32)
                    finally:
                        env.close()
                    m["baseline32"] = endpoint(x, fail, cp["parameters"])
                    m["stratum"] = stratum(m["baseline32"])
                    u = save_unit(dest, {"result.json": m, "start.json": start, "environment.json": cp}, data)
                else:
                    u = save_unit(dest, {"result.json": m})
            m = read(u / "result.json")
            collected.append(m)
            if m["matched"] and decision_strata:
                selected.append((m, u))
            elif m["matched"]:
                group = m["stratum"]
                key = group, t["network_seed"]
                if (group in plan["quota"] and counts.get(key, 0) < 2
                        and sum(q["stratum"] == group for q, _ in selected) < plan["quota"][group]):
                    selected.append((m, u))
                    counts[key] = counts.get(key, 0) + 1
                    print("selected", t["id"], group, t["network_seed"], flush=True)
            if len(collected) % per_parent == 0:
                print("scanned", len(collected), "of", len(plan["trials"]), "pool", len(selected), flush=True)
        choices, inputs, screened = {}, {}, {}
        for m, u in selected:
            raw, cp, start = arrays(u), read(u / "environment.json"), read(u / "start.json")
            args = raw["w0"], raw["wd"], raw["initial"], enc, start
            env, obs, actor, prior, horizon = restore_actor(raw, enc, start, cp)
            assist = m["anchor"] + 500 - cp["wrappers"][0]["fields"]["_elapsed_steps"]
            try:
                _, log = exception(actor, prior, args, env, obs, 0)
                candidates = []
                for p in [None, *[Pulse(**c["pulse"]) for c in log["candidates"]]]:
                    x, _, fail = branch(args, cp, actor, prior, env, obs, p, 32)
                    short = endpoint(x, fail, cp["parameters"])
                    candidates.append({"pulse": vars(p) if p else None, "short": short,
                                       "score": score(x, fail, cp["parameters"]),
                                       "transfer": bool(candidates and transfers(candidates[0]["short"], short))})
                assert candidates[0]["short"] == m["baseline32"]
                best = max(candidates, key=lambda c: c["score"])
                guarded = max((c for c in candidates if not c["transfer"]), key=lambda c: c["score"])
                if decision_strata:
                    screened[m["id"]] = {"candidates": candidates, "original": best, "guarded": guarded}
                    continue
                arms = {}
                for name, c in (("none", candidates[0]), ("original", best), ("guarded", guarded)):
                    p = Pulse(**c["pulse"]) if c["pulse"] else None
                    x, a, fail = branch(args, cp, actor, prior, env, obs, p, horizon)
                    arms[name] = {**c, "prediction": endpoint(x, fail, cp["parameters"]), "actions": a.tolist()}
                choices[m["id"]] = {"candidates": candidates, "arms": arms}
                inputs[m["id"]] = (raw["w0"], raw["wd"], raw["checkpoint_v"], enc, cp), horizon, assist
            finally:
                env.close()
        if decision_strata:
            pool = selected
            selected = []
            for m, u in pool:
                c = screened[m["id"]]
                if c["original"] != c["guarded"] and counts.get(m["network_seed"], 0) < 2:
                    selected.append((m, u))
                    counts[m["network_seed"]] = counts.get(m["network_seed"], 0) + 1
                    if len(selected) == 6:
                        break
            cases = list(selected)
            counts = {}
            for i in range(6):
                m = cases[i][0] if i < len(cases) else None
                eligible = [(q, u) for q, u in pool if (q, u) not in selected
                            and counts.get(q["network_seed"], 0) < 2
                            and screened[q["id"]]["original"] == screened[q["id"]]["guarded"]]
                if not eligible:
                    break
                q, u = eligible[0] if m is None else min(eligible, key=lambda item: (
                    item[0]["network_seed"] != m["network_seed"],
                    item[0]["stratum"] != m["stratum"],
                    abs(item[0]["baseline32"]["steps"] - m["baseline32"]["steps"]),
                    abs(item[0]["features"]["position_margin"] - m["features"]["position_margin"]),
                    item[0]["id"]))
                selected.append((q, u))
                counts[q["network_seed"]] = counts.get(q["network_seed"], 0) + 1
            write_json(root / "decision_screen.json", screened)
            for m, u in selected:
                raw, cp, start = arrays(u), read(u / "environment.json"), read(u / "start.json")
                args = raw["w0"], raw["wd"], raw["initial"], enc, start
                env, obs, actor, prior, horizon = restore_actor(raw, enc, start, cp)
                assist = m["anchor"] + 500 - cp["wrappers"][0]["fields"]["_elapsed_steps"]
                c = screened[m["id"]]
                arms = {}
                try:
                    for name, choice in (("none", c["candidates"][0]), ("original", c["original"]),
                                         ("guarded", c["guarded"])):
                        p = Pulse(**choice["pulse"]) if choice["pulse"] else None
                        x, a, fail = branch(args, cp, actor, prior, env, obs, p, horizon)
                        arms[name] = {**choice, "prediction": endpoint(x, fail, cp["parameters"]),
                                      "actions": a.tolist()}
                finally:
                    env.close()
                choices[m["id"]] = {"candidates": c["candidates"], "arms": arms}
                inputs[m["id"]] = (raw["w0"], raw["wd"], raw["checkpoint_v"], enc, cp), horizon, assist
        write_json(root / "collection_summary.json", {"trials": collected, "selected": [m for m, _ in selected]})
        seal = {"collection": sha(root / "collection_summary.json"), "choices": choices}
        if decision_strata:
            seal["screen"] = sha(root / "decision_screen.json")
            seal["decision_strata"] = {"disagree": [m["id"] for m, _ in cases],
                                       "agree": [m["id"] for m, _ in selected[len(cases):]]}
        if return_prefix:
            seal["checkpoint_completions"] = {m["id"]: sha(u / "completion.json") for m, u in selected}
        u = complete(root / "prediction_gate")
        if u:
            assert read(u / "gate.json") == seal
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": seal})
        results = []
        for m, _ in selected:
            gid = m["id"]
            args, horizon, assist = inputs[gid]
            arms = {}
            for name, c in choices[gid]["arms"].items():
                p = (Pulse(**c["pulse"]),) if c["pulse"] else ()
                dest = root / "truth" / gid / name
                u = complete(dest) or save_unit(dest, {}, replay(*args, p, prediction=False,
                                                                 horizon=horizon, assist_steps=assist))
                d = arrays(u)
                truth = endpoint(d["environment_state_after"], bool(d["terminated"][-1]), args[-1]["parameters"])
                arms[name] = {k: v for k, v in c.items() if k != "actions"} | {
                    "truth": truth, "actions_exact": np.array_equal(d["actions"], c["actions"])}
            results.append({"trial": m, "arms": arms, "candidates": choices[gid]["candidates"]})
            print(gid, m["stratum"], {k: v["truth"]["steps"] for k, v in arms.items()}, flush=True)
        write_json(root / "summary.json", {"sampled": len(collected), "matched": sum(x["matched"] for x in collected),
                   "selected": len(selected), "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--decision-strata", action="store_true")
    p.add_argument("--return-prefix", action="store_true")
    p.add_argument("--lead-check", action="store_true")
    a = p.parse_args()
    run(a.source.resolve(), a.output.resolve(), a.decision_strata or a.return_prefix or a.lead_check,
        a.return_prefix or a.lead_check, a.lead_check)
