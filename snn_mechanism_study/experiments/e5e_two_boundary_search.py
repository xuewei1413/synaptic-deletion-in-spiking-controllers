"""Bounded prediction-only search for two-boundary-safe single and paired pulses."""

import argparse
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_action_diversity import candidates
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score
from .e5e_repeated import Pulse, VoltageMemory, native_window, predicted_window


def context(raw, start, trial, enc):
    stop = len(raw["history"]) - 16
    assert stop > 0
    env, obs = clone(start)
    actor, prior, state = VoltageMemory(raw["w0"], raw["wd"], raw["initial"]), None, raw["initial"].copy()
    args = raw["w0"], raw["wd"], raw["initial"], enc, start
    try:
        for i in range(stop):
            a, _, _, state = native_window(state, raw["wd"], enc.encode(obs) / 5., None)
            _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, None)
            delivered = int(raw["history"][i])
            assert i in trial["forced"] or a == delivered
            obs, _, term, trunc, _ = env.step(delivered)
            assert not (term or trunc)
        env._max_episode_steps = env._elapsed_steps + 256
        return {"env": env, "obs": obs, "actor": actor, "prior": prior, "args": args, "native_v": state,
                "checkpoint": capture(env, obs),
                "forced": {i - stop: int(raw["history"][i]) for i in trial["forced"] if i >= stop}}
    except BaseException:
        env.close()
        raise


def simulate(ctx, pulses, steps, checkpoint=False):
    env, obs, actor, prior = deepcopy(ctx["env"]), ctx["obs"], copy(ctx["actor"]), ctx["prior"]
    schedule = {p.window: p for p in pulses}
    assert len(schedule) == len(pulses) <= 2 and sum(abs(p.delta) for p in pulses) <= 1.2 + 1e-12
    states, actions = [], []
    failed = truncated = False
    try:
        for i in range(steps):
            a, _, prior, actor = predicted_window(actor, prior, *ctx["args"][:4], obs, schedule.get(i))
            a = ctx["forced"].get(i, a)
            obs, _, failed, truncated, _ = env.step(a)
            actions.append(int(a))
            states.append(np.asarray(env.unwrapped.state).copy())
            if failed or truncated:
                break
        if checkpoint:
            if failed or truncated:
                env.close()
                return None
            return actor, prior, env, obs
        states = np.asarray(states)
        params = ctx["args"][-1]["parameters"]
        return {"endpoint": endpoint(states, bool(failed), params), "score": score(states, bool(failed), params),
                "truncated": bool(truncated)}, {"actions": np.asarray(actions), "states": states}
    finally:
        if not checkpoint:
            env.close()


def propose(ctx, pulses, window, cap):
    state = simulate(ctx, pulses, window, checkpoint=True)
    if state is None:
        return [], "ended_before_second"
    actor, prior, env, obs = state
    try:
        action, counts, trace, _ = predicted_window(copy(actor), prior, *ctx["args"][:4], obs, None)
        one = {k: trace[k][None] for k in ("dense_v_pre", "dense_spikes")}
        one.update(actions=np.asarray([action]), counts=counts[None])
        _, chosen = candidates(one, ctx["args"][1])
        return [Pulse(window, c["operation"]["target"], c["operation"]["delta"], c["operation"]["tick"])
                for c in chosen[:cap]], None
    finally:
        env.close()


def schedule_key(pulses):
    return hashlib.sha256(json.dumps([vars(p) for p in pulses], sort_keys=True).encode()).hexdigest()[:16]


def run(sealed, output):
    gate = complete(sealed / "prediction_gate") / "gate.json"
    old = read(gate)
    original_root = sealed.parent / "E5E_M1_angle_headroom_seal_20261104_v1"
    original_gate = complete(original_root / "prediction_gate") / "gate.json"
    assert sha(original_gate) == old["plan"]["source_gate_sha256"]
    base = read(original_gate)["plan"]
    for n, h in {**base["code"], **old["plan"]["code"]}.items():
        assert sha(Path(__file__).with_name(n)) == h
    source = sealed.parent / base["source"]
    assert sha(source / "normalization/encoder.json") == base["encoder_sha256"]
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"scope": "two seen cases, bounded development predictions, no native outcomes",
                "source_gate_sha256": sha(gate), "origin_offset": -16, "first_windows": [0, 4, 8],
                "first_cap": 8, "first_nonbaseline_retained_per_window": 2,
                "second_windows": [16, 19, 22], "second_cap": 4, "pulses_max": 2,
                "amplitude": .6, "total_amplitude_max": 1.2, "horizon": 64, "extension": 256,
                "predictions_cap": 264, "extension_cap": 2, "forced_prefix_unchanged": True,
                "retention": "complete64-action dedup, best two nonbaseline by score; baseline always included",
                "limitation": "different hidden states within an action group are not exhaustively searched",
                "code": {n: sha(Path(__file__).with_name(n)) for n in (
                    "e5e_two_boundary_search.py", "e5e_action_diversity.py", "e5e_repeated.py")},
                "policy_sha256": sha(Path(__file__).parent / "e5b_path_timing/policy.py")}
        frozen = complete(output / "plan")
        if frozen:
            assert read(frozen / "plan.json") == plan
        else:
            assert not (output / "predictions").exists()
            save_unit(output / "plan", {"plan.json": plan})
        reports = []
        for trial_id in ("s091", "s204"):
            row = next(r for r in old["results"] if r["trial"] == trial_id and r["offset"] == -8)
            record = check_ref(sealed.parent / row["collection"], row["input_record"])
            raw, start, trial = arrays(record), read(record / "start.json"), read(record / "result.json")
            ctx = context(raw, start, trial, enc)
            outcomes, skips = {}, []
            try:
                def evaluate(ps, h=64):
                    key = schedule_key(ps) + "_" + str(h)
                    if key not in outcomes:
                        dest = output / "predictions" / trial_id / key
                        unit = complete(dest)
                        if not unit:
                            result, curves = simulate(ctx, ps, h)
                            unit = save_unit(dest, {"result.json": {"pulses": [vars(p) for p in ps],
                                                                  "horizon": h, **result}}, curves)
                        result = read(unit / "result.json")
                        assert result["pulses"] == [vars(p) for p in ps] and result["horizon"] == h
                        outcomes[key] = {**result, "record": receipt(unit, output)}
                        print(trial_id, len(outcomes), h, result["endpoint"]["steps"],
                              not result["endpoint"]["failed"], flush=True)
                    return outcomes[key]

                def signature(result):
                    curves = arrays(check_ref(output, result["record"]))
                    return tuple(curves["actions"]), result["endpoint"]["failed"], result["truncated"]

                baseline = evaluate(())
                baseline_sig = signature(baseline)
                retained = {schedule_key(()): ()}
                for window in plan["first_windows"]:
                    options, why = propose(ctx, (), window, plan["first_cap"])
                    if why:
                        skips.append({"first_window": window, "reason": why})
                    unique = {}
                    for p in options:
                        ps = (p,)
                        result = evaluate(ps)
                        sig = signature(result)
                        if sig != baseline_sig and sig not in unique:
                            unique[sig] = ps, result
                    for ps, result in sorted(unique.values(), key=lambda item: item[1]["score"], reverse=True)[:2]:
                        retained[schedule_key(ps)] = ps
                for ps in retained.values():
                    for window in plan["second_windows"]:
                        options, why = propose(ctx, ps, window, plan["second_cap"])
                        if why:
                            skips.append({"first": [vars(p) for p in ps], "second_window": window, "reason": why})
                        for p in options:
                            evaluate(ps + (p,))
                primary = list(outcomes.values())
                passed = [r for r in primary if not r["endpoint"]["failed"] and not r["truncated"]
                          and r["endpoint"]["steps"] == 64 and r["endpoint"]["min_cart_margin"] > 0
                          and r["endpoint"]["min_angle_margin"] > 0]
                extension = None
                if passed:
                    best = max(passed, key=lambda r: r["score"])
                    extension = evaluate(tuple(Pulse(**p) for p in best["pulses"]), 256)
                assert len(primary) <= 132
                reports.append({"trial": trial_id, "input_record": row["input_record"],
                                "collection": row["collection"], "checkpoint": ctx["checkpoint"],
                                "native_v": ctx["native_v"].tolist(), "forced_actions": ctx["forced"],
                                "baseline": baseline, "predictions": primary, "skipped": skips,
                                "retained_first_schedules": [[vars(p) for p in ps] for ps in retained.values()],
                                "unique_complete_trajectories": len({signature(r) for r in primary}),
                                "passed64": passed, "extension256": extension})
            finally:
                ctx["env"].close()
        assert sum(len(r["predictions"]) for r in reports) <= plan["predictions_cap"]
        seal = {"plan": plan, "results": reports, "native_truth_run": False}
        frozen = complete(output / "prediction_gate")
        if frozen:
            assert read(frozen / "gate.json") == seal
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": seal})
        write_json(output / "summary.json", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sealed", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    run(a.sealed.resolve(), a.output.resolve())
