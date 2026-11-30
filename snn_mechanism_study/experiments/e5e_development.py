"""Run the 12 already-seen E5-D cases; never treat them as a holdout."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import complete, context, read, save_unit, sha, write_json
from .e5e_repeated import Pulse, endpoints, replay


def run(source, output, only=None):
    request = sealed_request(source)
    unit = complete(source / "analysis")
    decisions = [d for d in read(unit / "decisions.json") if d["improved"] and not d["rescued"]]
    assert len(decisions) == 12
    if only:
        decisions = [d for d in decisions if d["group_id"] == only]
        assert len(decisions) == 1
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        config = {"scope": "seen-case development", "source": str(source),
                  "source_decisions": sha(unit / "decisions.json"),
                  "source_prediction_plan": sha(source / "plan.json"),
                  "code": {name: sha(Path(__file__).with_name(name))
                           for name in ("e5e_development.py", "e5e_repeated.py")},
                  "groups": [d["group_id"] for d in decisions], "horizon": 1000,
                  "assist_steps": 500, "risk_interval": 5, "fixed_interval": 60,
                  "forecast_steps": 8, "risk_margin": .2, "pulse_limit": 8,
                  "amplitude_limit": 4.8, "candidates_per_amplitude": 4}
        path = output / "development_config.json"
        if path.exists():
            assert read(path) == config, "Use a new run for changed development rules"
        else:
            write_json(path, config)
        summaries = []
        for d in decisions:
            g = next(g for g in request["groups"] if g["id"] == d["group_id"])
            raw, enc, snap = context(source, g)
            args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            pulse = Pulse(*(d["selected_operation"][k] for k in ("window", "target", "delta", "tick")))
            for arm in ("none", "single", "risk", "fixed"):
                parent = output / "cases" / (g["id"] + "_" + arm)
                saved = complete(parent)
                if saved is None:
                    ledger = []
                    pulses = (pulse,) if arm == "single" else ()
                    data = replay(*args, pulses, prediction=False,
                                  arm=arm if arm in ("risk", "fixed") else None, ledger=ledger)
                    result = {"group": g["id"], "arm": arm, **endpoints(data, snap, 500)}
                    if arm in ("risk", "fixed"):
                        delivered = [Pulse(**row["pulse"]) for row in ledger if row["pulse"]]
                        assert result["pulse_count"] == len(delivered) <= 8
                        assert result["total_amplitude"] <= 4.8 + 1e-12
                        forecast = replay(*args, delivered, prediction=True)
                        result["delivered_schedule_replay_actions_exact"] = bool(np.array_equal(
                            forecast["actions"], data["actions"]))
                        result["delivered_schedule_replay_output_exact"] = bool(np.array_equal(
                            forecast["dense_spikes"][..., -2:], data["dense_spikes"][..., -2:]))
                        result["delivered_schedule_replay_steps"] = len(forecast["actions"])
                    saved = save_unit(parent, {"result.json": result, "decisions.json": ledger}, data)
                summary = read(saved / "result.json")
                summaries.append(summary)
                print(summary, flush=True)
        write_json(output / "summary.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only")
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve(), args.only)
