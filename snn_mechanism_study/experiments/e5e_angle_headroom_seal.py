"""Screen stored checkpoints by baseline angle failure and seal, without native truth."""

import argparse
from pathlib import Path

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, complete, encoder, read, receipt, save_unit, sha
from .e5e_controlled_strata import restore_actor
from .e5e_drift_audit import branch
from .e5e_drift_tradeoff import endpoint
from .e5e_dual_boundary import score, transfers
from .e5e_repeated import Pulse
from .e5e_reversal_validation import exception


WINDOW, MIN_STEPS = 32, 6


def eligible(endpoint32):
    return (endpoint32["failed"] and endpoint32["angle_crossed"] and not endpoint32["cart_crossed"]
            and MIN_STEPS <= endpoint32["steps"] < WINDOW)


def forecast(raw, cp, start, enc, trial):
    args = raw["w0"], raw["wd"], raw["initial"], enc, start
    env, obs, actor, prior, horizon = restore_actor(raw, enc, start, cp)
    params = cp["parameters"]
    try:
        x, _, fail = branch(args, cp, actor, prior, env, obs, None, WINDOW)
        base = endpoint(x, fail, params)
        assert base == trial["baseline32"] and eligible(base)
        candidates = [{"pulse": None, "short": base, "score": score(x, fail, params), "transfer": False}]
        _, log = exception(actor, prior, args, env, obs, 0)
        for item in log["candidates"]:
            p = Pulse(**item["pulse"])
            x, _, fail = branch(args, cp, actor, prior, env, obs, p, WINDOW)
            short = endpoint(x, fail, params)
            candidates.append({"pulse": vars(p), "short": short, "score": score(x, fail, params),
                               "transfer": transfers(base, short)})
        old = max(range(len(candidates)), key=lambda i: candidates[i]["score"])
        guarded = max((i for i, c in enumerate(candidates) if not c["transfer"]),
                      key=lambda i: candidates[i]["score"])
        choices = {"none": 0, "original": old, "guarded": guarded}
        branches = {}
        for i in sorted(set(choices.values())):
            pulse = candidates[i]["pulse"]
            x, a, fail = branch(args, cp, actor, prior, env, obs, Pulse(**pulse) if pulse else None, horizon)
            branches[str(i)] = {"pulse": pulse, "prediction": endpoint(x, fail, params),
                                "actions": a.tolist()}
        elapsed = cp["wrappers"][0]["fields"]["_elapsed_steps"]
        return {"candidates": candidates, "choices": choices, "branches": branches,
                "horizon": horizon, "assist_steps": trial["anchor"] + 500 - elapsed}
    finally:
        env.close()


def run(source, output, inputs):
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        assert not (output / "truth").exists()
        plan = {"scope": "screen stored checkpoints; no native truth; not an independent cohort",
                "window": WINDOW, "minimum_baseline_steps": MIN_STEPS,
                "maximum_baseline_steps": WINDOW - 1, "baseline_boundary": "angle only",
                "source": source.name, "encoder_sha256": sha(source / "normalization" / "encoder.json"),
                "code": {n: sha(Path(__file__).with_name(n)) for n in (
                    "e5e_angle_headroom_seal.py", "e5e_controlled_strata.py", "e5e_reversal_validation.py",
                    "e5e_dual_boundary.py", "e5e_repeated.py", "e5e_drift_audit.py",
                    "e5e_drift_tradeoff.py")},
                "collections": {p.name: sha(p / "collection_summary.json") for p in inputs}}
        frozen = complete(output / "screen_plan")
        if frozen:
            assert read(frozen / "plan.json") == plan
        else:
            assert not (output / "prediction_gate").exists()
            save_unit(output / "screen_plan", {"plan.json": plan})
        enc = encoder(source)
        screened, selected, seen = [], [], set()
        for path in inputs:
            trials = read(path / "collection_summary.json")["trials"]
            for t in trials:
                key = t["network_seed"], t["episode"], t["deletion"]
                if not t["matched"] or key in seen:
                    continue
                seen.add(key)
                status = {"collection": path.name, "trial": t["id"], "baseline32": t["baseline32"],
                          "eligible": eligible(t["baseline32"])}
                screened.append(status)
                if not status["eligible"]:
                    continue
                record = complete(path / "trials" / t["id"])
                assert record is not None and read(record / "result.json") == t
                cp, start = read(record / "environment.json"), read(record / "start.json")
                result = forecast(arrays(record), cp, start, enc, t)
                selected.append({**status, "record": receipt(record, path), "network_seed": key[0],
                                 "episode": key[1], "deletion": key[2], **result})
                print(path.name, t["id"], t["baseline32"]["steps"], result["choices"], flush=True)
        seal = {"plan": plan, "screened": screened, "selected": selected, "native_truth_run": False}
        old = complete(output / "prediction_gate")
        if old:
            assert read(old / "gate.json") == seal
        else:
            save_unit(output / "prediction_gate", {"gate.json": seal})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    a = p.parse_args()
    run(a.source.resolve(), a.output.resolve(), [v.resolve() for v in a.inputs])
