"""Bounded timing ablation and matched second-pulse development audit."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_repeated import Pulse, VoltageMemory, choose_pulse, endpoints, predicted_window, replay


def audit(source, counterfactual, root):
    request = sealed_request(source)
    assert complete(counterfactual / "prediction_gate")
    prior_results = read(counterfactual / "summary.json")
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        config = {"source": str(source), "counterfactual_sha256": sha(counterfactual / "summary.json"),
                  "code_sha256": sha(Path(__file__)), "scope": "two seen development cases",
                  "risk_interval": 5, "fixed_second_window_zero_based": 60,
                  "second_amplitude": .6, "assist_steps": 500, "horizon": 1000}
        path = root / "config.json"
        if path.exists():
            assert read(path) == config
        else:
            write_json(path, config)
        reports = []
        for g in prior_results:
            gid, window = g["id"], g["window"]
            assert gid in ("c09", "c13")
            group = next(x for x in request["groups"] if x["id"] == gid)
            raw, enc, snap = context(source, group)
            args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            first = Pulse(**next(c["pulse"] for c in g["cases"] if c["historical"]))
            winner = next(c for c in g["cases"] if c["id"] == g["short_winner"])
            timing = []
            for interval in (5, 1):
                for threshold in (.20, None):
                    due = window % interval == 0
                    opens = due and (threshold is None or not g["base_short"][0] or g["base_short"][2] <= threshold)
                    timing.append({"interval": interval, "threshold": threshold, "checked": due,
                                   "opens_candidate_evaluation": opens,
                                   "selected_case": winner["id"] if opens else None})
            if gid == "c13":
                timing.append({"interval": 5, "threshold": .30, "checked": True,
                               "opens_candidate_evaluation": g["base_short"][2] <= .30,
                               "selected_case": winner["id"] if g["base_short"][2] <= .30 else None})

            actor, previous = VoltageMemory(*args[:3]), None
            env, obs = clone(snap)
            env._max_episode_steps = env._elapsed_steps + 1000
            proposals, checks = {}, []
            try:
                for i in range(500):
                    if i > first.window:
                        for arm in ("risk", "fixed"):
                            due = i % 5 == 0 if arm == "risk" else i == 60
                            if not due or arm in proposals:
                                continue
                            p, score, tested = choose_pulse(actor, previous, args, env, obs, i, arm, 6)
                            checks.append({"arm": arm, "window": i, "score": score, "tested": tested,
                                           "pulse": vars(p) if p else None})
                            if p:
                                proposals[arm] = p
                    action, _, previous, actor = predicted_window(
                        actor, previous, *args[:4], obs, first if i == first.window else None)
                    obs, _, failed, truncated, _ = env.step(action)
                    if failed or truncated or len(proposals) == 2:
                        break
            finally:
                env.close()
            schedules = {"single": (first,)}
            schedules.update({arm: (first, pulse) for arm, pulse in proposals.items()})
            saved = complete(root / gid / "prediction_gate")
            if not saved:
                assert not (root / gid / "truth").exists()
                refs = {}
                for arm, pulses in schedules.items():
                    dest = root / gid / "predictions" / arm
                    record = complete(dest)
                    if not record:
                        pred = replay(*args, pulses, prediction=True)
                        record = save_unit(dest, {"endpoints.json": endpoints(pred, snap, 500)}, pred)
                    refs[arm] = sha(record / "completion.json")
                saved = save_unit(root / gid / "prediction_gate", {"gate.json": {
                    "schedules": {arm: [vars(p) for p in pulses] for arm, pulses in schedules.items()},
                    "prediction_completions": refs, "checks": checks, "timing": timing}})
            gate = read(saved / "gate.json")
            assert gate["schedules"] == {arm: [vars(p) for p in ps] for arm, ps in schedules.items()}
            rows = {}
            baseline = None
            for arm, pulses in schedules.items():
                rec = complete(root / gid / "predictions" / arm)
                assert sha(rec / "completion.json") == gate["prediction_completions"][arm]
                pred = arrays(rec)
                dest = root / gid / "truth" / arm
                truth_rec = complete(dest) or save_unit(dest, {}, replay(*args, pulses, prediction=False))
                truth = arrays(truth_rec)
                if arm == "single":
                    baseline = truth
                else:
                    end = pulses[-1].window + 1
                    assert len(truth["actions"]) >= end and len(baseline["actions"]) >= end
                    for k in ("start_v", "observations"):
                        np.testing.assert_array_equal(truth[k][:end], baseline[k][:end])
                rows[arm] = {**endpoints(truth, snap, 500), "predicted_steps": len(pred["actions"]),
                             "actions_exact": np.array_equal(pred["actions"], truth["actions"]),
                             "output_exact": np.array_equal(pred["dense_spikes"][..., -2:], truth["dense_spikes"][..., -2:])}
            reports.append({"group": gid, "timing": timing, "schedules": gate["schedules"], "outcomes": rows,
                            "matched_second_pulse_available": set(proposals) == {"risk", "fixed"}})
        write_json(root / "summary.json", reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "counterfactual", "output"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    audit(opts.source.resolve(), opts.counterfactual.resolve(), opts.output.resolve())
