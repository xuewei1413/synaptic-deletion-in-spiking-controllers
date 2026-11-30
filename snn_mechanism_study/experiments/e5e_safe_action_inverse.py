"""Inverse local voltage operations on a fixed safe observation history."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_repeated import Pulse, native_window, predicted_window
from .e5e_two_boundary_search import context


def proposals(wd, trace, desired):
    options = []
    other = 1 - desired
    counts = trace["dense_spikes"][:, -2:].sum(axis=0).astype(int)
    gap = int(counts[desired] - counts[other])
    for node in range(8, 126):
        if not np.any(wd[-2:, node]):
            continue
        for tick in range(19):
            pre = trace["dense_v_pre"][tick, node]
            fired = int(trace["dense_spikes"][tick, node])
            for delta in (-.6, .6, -1.8, 1.8):
                ds = int(pre + delta >= .4) - fired
                if not ds:
                    continue
                current = wd[-2:, node] * ds
                signed_current = float(current[desired] - current[other])
                if signed_current <= 0:
                    continue
                nxt = (trace["dense_v_pre"][tick + 1, -2:] + current >= .4).astype(int)
                dc = nxt - trace["dense_spikes"][tick + 1, -2:].astype(int)
                estimate = int(gap + dc[desired] - dc[other])
                options.append({"pulse": vars(Pulse(0, node, delta, tick)),
                                "target_spike_change": ds, "desired_current_advantage": signed_current,
                                "surrogate_desired_count_gap": estimate})
    chosen = []
    for amplitude in (.6, 1.8):
        pool = sorted((o for o in options if abs(o["pulse"]["delta"]) == amplitude),
                      key=lambda o: (-o["surrogate_desired_count_gap"], -o["desired_current_advantage"],
                                     o["pulse"]["tick"], o["pulse"]["target"], o["pulse"]["delta"]))
        seen, diverse = set(), []
        for o in pool:
            key = o["pulse"]["target"], o["target_spike_change"]
            if key not in seen:
                seen.add(key)
                diverse.append(o)
        diverse.extend(o for o in pool if o not in diverse)
        chosen.extend(diverse[:8])
    return len(options), chosen


def run(audit, output):
    report = audit / "summary.json"
    baseline = read(report)
    assert sha(Path(__file__).with_name("e5e_safe_path_audit.py")) == baseline["plan"]["code_sha256"]
    source = audit.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    assert sha(source / "normalization/encoder.json") == baseline["plan"]["encoder_sha256"]
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"scope": "independent one-window inversions under fixed unoperated safe-path history",
                "baseline_sha256": sha(report), "code_sha256": sha(Path(__file__)),
                "kernel_sha256": sha(Path(__file__).with_name("e5e_repeated.py")),
                "amplitudes": [.6, 1.8], "candidate_cap_per_amplitude": 8,
                "mismatch_conditions": 47, "candidate_cap": 752,
                "inverse_rule": "favorable signed output current; rank by desired count-gap estimate",
                "selection": "predicted desired action, then smallest amplitude and fewest output-spike changes",
                "truth": "native one-window forks only; no autonomous correction or cumulative pulse policy"}
        frozen = complete(output / "plan")
        if frozen:
            assert read(frozen / "plan.json") == plan
        else:
            assert not (output / "predictions").exists()
            save_unit(output / "plan", {"plan.json": plan})
        conditions, inputs = [], {}
        for case in baseline["results"]:
            name = case["trial"]
            record = check_ref(audit.parent / case["collection"], case["input_record"])
            raw = arrays(record)
            native = arrays(check_ref(audit, case["native_record"]))
            model = arrays(check_ref(audit, case["model_record"]))
            ctx = context(raw, read(record / "start.json"), read(record / "result.json"), enc)
            actor, previous = ctx["actor"], ctx["prior"]
            inputs[name] = raw, native
            try:
                for i, row in enumerate(case["rows"]):
                    np.testing.assert_array_equal(actor.state(), model["start_v"][i])
                    obs = native["observations"][i]
                    before, oldtrace = copy(actor), previous
                    action, counts, trace, actor = predicted_window(actor, previous, *ctx["args"][:4], obs, None)
                    previous = trace
                    assert action == int(native["actions"][i])
                    np.testing.assert_array_equal(trace["dense_spikes"][:, -2:], native["dense_spikes"][i, :, -2:])
                    if not row["mismatch"] or row["forced_preparation"]:
                        continue
                    pool_size, options = proposals(raw["wd"], trace, row["safe_action"])
                    predictions = []
                    for j, option in enumerate(options):
                        dest = output / "predictions" / name / str(i) / str(j)
                        unit = complete(dest)
                        if not unit:
                            pa, pc, pt, _ = predicted_window(copy(before), oldtrace, *ctx["args"][:4],
                                                            obs, Pulse(**option["pulse"]))
                            prediction = {**option, "index": j, "action": pa,
                                          "desired_action": row["safe_action"],
                                          "matches_desired": pa == row["safe_action"],
                                          "output_counts": pc[-2:].astype(int).tolist(),
                                          "output_spikes": pt["dense_spikes"][:, -2:].tolist(),
                                          "output_spike_changes": int(np.sum(
                                              pt["dense_spikes"][:, -2:] != trace["dense_spikes"][:, -2:]))}
                            unit = save_unit(dest, {"prediction.json": prediction})
                        predictions.append({**read(unit / "prediction.json"), "record": receipt(unit, output)})
                    valid = [p for p in predictions if p["matches_desired"]]
                    chosen = min(valid, key=lambda p: (abs(p["pulse"]["delta"]), p["output_spike_changes"],
                                                       p["pulse"]["tick"], p["pulse"]["target"])) if valid else None
                    conditions.append({"trial": name, "window": i, "step": i + 1,
                                       "native_action": row["native_action"], "safe_action": row["safe_action"],
                                       "baseline_output_counts": row["output_counts"],
                                       "desired_count_gap": row["desired_count_gap"], "surrogate_pool_size": pool_size,
                                       "predictions": predictions, "selected_index": chosen["index"] if chosen else None})
                print(name, "predicted", sum(c["trial"] == name for c in conditions), "conditions", flush=True)
            finally:
                ctx["env"].close()
        assert len(conditions) == 47 and sum(len(c["predictions"]) for c in conditions) <= 752
        gate = {"plan": plan, "conditions": conditions}
        frozen = complete(output / "prediction_gate")
        if frozen:
            assert read(frozen / "gate.json") == gate
        else:
            assert not (output / "truth").exists()
            save_unit(output / "prediction_gate", {"gate.json": gate})
        results = []
        for c in conditions:
            raw, native = inputs[c["trial"]]
            i, outcomes = c["window"], []
            for p in c["predictions"]:
                dest = output / "truth" / c["trial"] / str(i) / str(p["index"])
                unit = complete(dest)
                if not unit:
                    action, counts, trace, post = native_window(
                        native["start_v"][i], raw["wd"], enc.encode(native["observations"][i]) / 5.,
                        Pulse(**p["pulse"]))
                    unit = save_unit(dest, {"truth.json": {"action": action, "output_counts": counts[-2:].astype(int).tolist()}},
                                     {"post_v": post, "counts": counts, **trace})
                truth, arrays_truth = read(unit / "truth.json"), arrays(unit)
                outcomes.append({"index": p["index"], "pulse": p["pulse"], "prediction": p["action"],
                                 "truth": truth["action"], "matches_desired": truth["action"] == c["safe_action"],
                                 "action_exact": truth["action"] == p["action"],
                                 "counts_exact": truth["output_counts"] == p["output_counts"],
                                 "output_spikes_exact": np.array_equal(
                                     arrays_truth["dense_spikes"][:, -2:], p["output_spikes"]),
                                 "record": receipt(unit, output)})
            selected = next((o for o in outcomes if o["index"] == c["selected_index"]), None)
            result = {k: v for k, v in c.items() if k != "predictions"}
            result.update(predicted_candidates=len(c["predictions"]), outcomes=outcomes,
                          any_native_success=any(o["matches_desired"] for o in outcomes),
                          selected_native_success=selected["matches_desired"] if selected else False)
            results.append(result)
        write_json(output / "summary.json", {"plan": plan, "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.audit.resolve(), a.output.resolve())
