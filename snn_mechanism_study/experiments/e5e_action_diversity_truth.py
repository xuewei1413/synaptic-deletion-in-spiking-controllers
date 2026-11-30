"""Native paired replay of the two sealed early-timing risk transfers."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score, transfers
from .e5e_repeated import Pulse, native_window


def prepare(raw, start, trial, row, enc):
    stop = len(raw["history"]) + row["offset"]
    state = raw["initial"].copy()
    env, obs = clone(start)
    forced = set(trial["forced"])
    try:
        for i, delivered in enumerate(raw["history"][:stop]):
            a, _, _, state = native_window(state, raw["wd"], enc.encode(obs) / 5., None)
            assert i in forced or a == int(delivered)
            obs, _, term, trunc, _ = env.step(int(delivered))
            assert not (term or trunc)
        env._max_episode_steps = row["checkpoint"]["wrappers"][0]["fields"]["_max_episode_steps"]
        assert capture(env, obs) == row["checkpoint"]
        return state, env, obs
    except BaseException:
        env.close()
        raise


def replay(raw, initial, env, obs, row, pulse, enc, steps):
    state = initial.copy()
    env = deepcopy(env)
    forced = {int(i): int(a) for i, a in row["forced_actions"].items()}
    records = {}
    try:
        for i in range(steps):
            a, counts, trace, state = native_window(
                state, raw["wd"], enc.encode(obs) / 5., pulse if i == 0 else None)
            delivered = forced.get(i, a)
            obs, _, term, trunc, _ = env.step(delivered)
            values = {"actions": delivered, "controller_actions": a, "forced": i in forced,
                      "counts": counts, "environment_state_after": np.asarray(env.unwrapped.state).copy(),
                      "terminated": term, "truncated": trunc, **trace}
            for k, v in values.items():
                records.setdefault(k, []).append(v)
            if term or trunc:
                break
        return {k: np.asarray(v) for k, v in records.items()}
    finally:
        env.close()


def run(sealed, output):
    gate = complete(sealed / "prediction_gate") / "gate.json"
    data = read(gate)
    original = sealed.parent / "E5E_M1_angle_headroom_seal_20261104_v1"
    original_gate = complete(original / "prediction_gate") / "gate.json"
    assert sha(original_gate) == data["plan"]["source_gate_sha256"]
    base_plan = read(original_gate)["plan"]
    for n, h in {**base_plan["code"], **data["plan"]["code"]}.items():
        assert sha(Path(__file__).with_name(n)) == h
    assert sha(Path(__file__).parent / "e5b_path_timing/policy.py") == data["plan"]["policy_sha256"]
    source = sealed.parent / base_plan["source"]
    assert sha(source / "normalization/encoder.json") == base_plan["encoder_sha256"]
    enc = encoder(source)
    chosen = [r for r in data["results"] if r["trial"] in ("s091", "s204") and r["offset"] == -8]
    assert len(chosen) == 2
    request = {"gate_sha256": sha(gate), "code_sha256": sha(Path(__file__)), "window": data["plan"]["window"],
               "branches": [{"trial": r["trial"], "indices": [0, r["choices"]["original"]]} for r in chosen]}
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        old = complete(output / "request")
        if old:
            assert read(old / "request.json") == request
        else:
            assert not (output / "truth").exists()
            save_unit(output / "request", {"request.json": request})
        results, pairs = [], []
        for r in chosen:
            check_ref(sealed, r["prediction_record"])
            record = check_ref(sealed.parent / r["collection"], r["input_record"])
            raw, start, trial = arrays(record), read(record / "start.json"), read(record / "result.json")
            initial, prepared_env, prepared_obs = prepare(raw, start, trial, r, enc)
            index = r["choices"]["original"]
            assert index != 0 and index in r["representatives"] and r["choices"]["guarded"] == 0
            assert r["candidates"][index]["transfer"]
            truth_pair = []
            try:
                for i in (0, index):
                    c = r["candidates"][i]
                    p = Pulse(**c["pulse"]) if c["pulse"] else None
                    dest = output / "truth" / r["trial"] / str(i)
                    unit = complete(dest) or save_unit(dest, {}, replay(
                        raw, initial, prepared_env, prepared_obs, r, p, enc, request["window"]))
                    d = arrays(unit)
                    params = r["checkpoint"]["parameters"]
                    end = endpoint(d["environment_state_after"], bool(d["terminated"][-1]), params)
                    value = {"trial": r["trial"], "index": i, "pulse": c["pulse"], "prediction": c["endpoint"],
                             "truth": end, "actions_exact": np.array_equal(d["actions"], c["actions"]),
                             "endpoint_exact": end == c["endpoint"],
                             "score_exact": score(d["environment_state_after"], bool(d["terminated"][-1]), params) == c["score"],
                             "truncation_exact": bool(d["truncated"][-1]) == c["truncated"],
                             "forced_actions_preserved": all(int(d["actions"][j]) == int(a)
                                for j, a in ((int(k), v) for k, v in r["forced_actions"].items())
                                if j < len(d["actions"])), "record": receipt(unit, output)}
                    results.append(value)
                    truth_pair.append(end)
                    print(r["trial"], i, end["steps"], value["actions_exact"], value["endpoint_exact"], flush=True)
            finally:
                prepared_env.close()
            pairs.append({"trial": r["trial"], "risk_transfer_confirmed": transfers(*truth_pair),
                          "steps_gain": truth_pair[1]["steps"] - truth_pair[0]["steps"]})
        assert len(results) == 4
        write_json(output / "summary.json", {"request": request, "results": results, "pairs": pairs})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sealed", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.sealed.resolve(), a.output.resolve())
