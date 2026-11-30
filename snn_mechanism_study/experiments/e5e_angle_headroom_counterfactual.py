"""Validate all previously rejected candidates at the three sealed checkpoints."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_controlled_strata import restore_actor
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score
from .e5e_repeated import Pulse, replay


def run(sealed, baseline, output):
    gate = complete(sealed / "prediction_gate") / "gate.json"
    data = read(gate)
    plan = data["plan"]
    source = sealed.parent / plan["source"]
    assert sha(source / "normalization" / "encoder.json") == plan["encoder_sha256"]
    for name, digest in plan["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    for name, digest in plan["collections"].items():
        assert sha(sealed.parent / name / "collection_summary.json") == digest
    base_report = baseline / "summary.json"
    base = read(base_report)
    assert base["request"]["gate_sha256"] == sha(gate)
    controls = {(r["collection"], r["trial"]): r for r in base["results"]}
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        forecasts, contexts = [], {}
        for case in data["selected"]:
            key = case["collection"], case["trial"]
            control = controls[key]
            check_ref(baseline, control["record"])
            assert control["pulse"] is None and control["endpoint_exact"] and control["actions_exact"]
            assert control["truth"] == case["baseline32"] == case["branches"]["0"]["prediction"]
            record = check_ref(sealed.parent / key[0], case["record"])
            raw, cp, start = arrays(record), read(record / "environment.json"), read(record / "start.json")
            params = cp["parameters"]
            args = raw["w0"], raw["wd"], raw["initial"], enc, start
            env, obs, actor, prior, horizon = restore_actor(raw, enc, start, cp)
            assert horizon == case["horizon"]
            contexts[key] = (raw["w0"], raw["wd"], raw["checkpoint_v"], enc, cp)
            try:
                for i, c in enumerate(case["candidates"][1:], 1):
                    pulse = Pulse(**c["pulse"])
                    states, actions, fail = branch(args, cp, actor, prior, env, obs, pulse, horizon)
                    pred = endpoint(states, fail, params)
                    assert pred == c["short"] and score(states, fail, params) == c["score"]
                    forecasts.append({"collection": key[0], "trial": key[1], "index": i, "pulse": c["pulse"],
                                      "prediction": pred, "actions": actions.tolist(), "baseline": control["truth"],
                                      "horizon": horizon, "assist_steps": case["assist_steps"]})
            finally:
                env.close()
        assert len(contexts) == 3 and len(forecasts) == 12
        freeze = {"original_gate_sha256": sha(gate), "baseline_sha256": sha(base_report),
                  "code_sha256": sha(Path(__file__)), "forecasts": forecasts}
        old = complete(output / "prediction_gate")
        if old:
            assert read(old / "gate.json") == freeze
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": freeze})
        rows = []
        for f in forecasts:
            key = f["collection"], f["trial"]
            args = contexts[key]
            dest = output / "truth" / key[0] / key[1] / str(f["index"])
            unit = complete(dest) or save_unit(dest, {}, replay(
                *args, (Pulse(**f["pulse"]),), prediction=False, horizon=f["horizon"],
                assist_steps=f["assist_steps"]))
            d = arrays(unit)
            truth = endpoint(d["environment_state_after"], bool(d["terminated"][-1]), args[-1]["parameters"])
            result = {k: v for k, v in f.items() if k != "actions"}
            result.update(truth=truth, steps_delta=truth["steps"] - f["baseline"]["steps"],
                          actions_exact=np.array_equal(d["actions"], f["actions"]),
                          endpoint_exact=truth == f["prediction"], record=receipt(unit, output))
            rows.append(result)
            print(f["trial"], f["index"], result["steps_delta"], result["actions_exact"],
                  result["endpoint_exact"], flush=True)
        write_json(output / "summary.json", {"branches": len(rows), "results": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("sealed", "baseline", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    run(a.sealed.resolve(), a.baseline.resolve(), a.output.resolve())
