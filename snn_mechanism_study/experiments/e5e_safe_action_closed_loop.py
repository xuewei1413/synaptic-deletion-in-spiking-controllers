"""Adaptive voltage inverse control without externally delivering the safe actions."""

import argparse
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import Pulse, native_window, predicted_window
from .e5e_safe_action_inverse import proposals
from .e5e_two_boundary_search import context


HORIZON = 64


def choose(actor, prior, args, obs, desired, enabled):
    baseline = predicted_window(copy(actor), prior, *args[:4], obs, None)
    action, counts, trace, _ = baseline
    options, evaluated = [], []
    selected, result = None, baseline
    if enabled and action != desired:
        _, options = proposals(args[1], trace, desired)
        for i, option in enumerate(options):
            p = Pulse(**option["pulse"])
            candidate = predicted_window(copy(actor), prior, *args[:4], obs, p)
            pa, pc, pt, _ = candidate
            row = {**option, "index": i, "action": pa, "matches_desired": pa == desired,
                   "counts": pc[-2:].astype(int).tolist(),
                   "output_spike_changes": int(np.sum(pt["dense_spikes"][:, -2:] != trace["dense_spikes"][:, -2:]))}
            evaluated.append(row)
            if pa == desired:
                rank = abs(p.delta), row["output_spike_changes"], p.tick, p.target
                if selected is None or rank < selected[0]:
                    selected, result = (rank, p, i), candidate
    pulse = selected[1] if selected else None
    pa, pc, pt, next_actor = result
    ledger = {"desired_action": desired, "unoperated_predicted_action": action,
              "unoperated_predicted_counts": counts[-2:].astype(int).tolist(), "candidates": evaluated,
              "selected_index": selected[2] if selected else None, "pulse": vars(pulse) if pulse else None,
              "predicted_action": pa, "predicted_counts": pc[-2:].astype(int).tolist(),
              "predicted_output_spikes": pt["dense_spikes"][:, -2:].tolist()}
    return pulse, next_actor, pt, ledger


def run_branch(ctx, safe_actions, inverse, native, decision_root=None):
    env, obs = deepcopy(ctx["env"]), ctx["obs"]
    actor, prior, state = copy(ctx["actor"]), ctx["prior"], ctx["native_v"].copy()
    curves, ledger, pulse_count, amplitude = {}, [], 0, 0.
    try:
        for i in range(HORIZON):
            enabled = inverse and i not in ctx["forced"]
            before = state.copy()
            obs_before = obs.copy()
            p, actor, prior, decision = choose(actor, prior, ctx["args"], obs, safe_actions[i], enabled)
            decision.update(window=i, forced_preparation=i in ctx["forced"])
            if native and decision_root is not None:
                dest = decision_root / str(i)
                old = complete(dest)
                if old:
                    assert read(old / "decision.json") == decision
                else:
                    save_unit(dest, {"decision.json": decision})
            if p:
                pulse_count += 1
                amplitude += abs(p.delta)
            if native:
                action, counts, trace, state = native_window(
                    state, ctx["args"][1], ctx["args"][3].encode(obs) / 5., p)
                output_spikes = trace["dense_spikes"][:, -2:]
            else:
                action = decision["predicted_action"]
                counts = np.r_[np.zeros(126), decision["predicted_counts"]]
                trace = prior
                output_spikes = prior["dense_spikes"][:, -2:]
                state = actor.state()
            delivered = ctx["forced"].get(i, action)
            obs, _, term, trunc, _ = env.step(delivered)
            decision.update(actual_controller_action=int(action), delivered_action=int(delivered),
                            desired_matched=int(delivered) == safe_actions[i],
                            actual_counts=counts[-2:].astype(int).tolist(),
                            action_exact=int(action) == decision["predicted_action"],
                            counts_exact=counts[-2:].astype(int).tolist() == decision["predicted_counts"],
                            output_spikes_exact=bool(np.array_equal(
                                output_spikes, decision["predicted_output_spikes"])))
            ledger.append(decision)
            values = {"observations": obs_before, "start_v": before, "post_v": state.copy(),
                      "actions": delivered, "controller_actions": action, "output_counts": counts[-2:],
                      "output_spikes": output_spikes, "injection": trace["voltage_injection"],
                      "environment_states": np.asarray(env.unwrapped.state).copy(),
                      "terminated": term, "truncated": trunc}
            for key, value in values.items():
                curves.setdefault(key, []).append(value)
            if term or trunc:
                break
        curves = {k: np.asarray(v) for k, v in curves.items()}
        metrics = endpoint(curves["environment_states"], bool(curves["terminated"][-1]),
                           ctx["args"][-1]["parameters"])
        metrics.update(pulse_count=pulse_count, total_amplitude=amplitude,
                       desired_matches=sum(r["desired_matched"] for r in ledger),
                       first_desired_mismatch=next((r["window"] for r in ledger if not r["desired_matched"]), None),
                       first_prediction_action_error=next((r["window"] for r in ledger if not r["action_exact"]), None),
                       all_output_counts_exact=all(r["counts_exact"] for r in ledger),
                       all_output_spikes_exact=all(r["output_spikes_exact"] for r in ledger),
                       candidates_evaluated=sum(len(r["candidates"]) for r in ledger),
                       operator_abs_amplitudes=sorted({abs(r["pulse"]["delta"]) for r in ledger if r["pulse"]}),
                       state_continuity_exact=bool(np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])))
        return {"metrics": metrics, "ledger": ledger}, curves
    finally:
        env.close()


def run(safe, inverse, output):
    safe_summary, inverse_summary = safe / "summary.json", inverse / "summary.json"
    safe_data, inverse_data = read(safe_summary), read(inverse_summary)
    assert sha(Path(__file__).with_name("e5e_safe_action_inverse.py")) == inverse_data["plan"]["code_sha256"]
    assert sha(Path(__file__).with_name("e5e_repeated.py")) == inverse_data["plan"]["kernel_sha256"]
    audit = safe.parent / "E5E_M1_safe_path_audit_20261104_v1"
    assert sha(audit / "summary.json") == inverse_data["plan"]["baseline_sha256"]
    search = safe.parent / "E5E_M1_two_boundary_search_20261104_v1"
    gate = complete(search / "prediction_gate") / "gate.json"
    assert sha(gate) == safe_data["plan"]["source_gate_sha256"]
    search_data = read(gate)
    for n, h in search_data["plan"]["code"].items():
        assert sha(Path(__file__).with_name(n)) == h
    source = safe.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    enc = encoder(source)
    assert sha(source / "normalization/encoder.json") == read(audit / "summary.json")["plan"]["encoder_sha256"]
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"scope": "two seen development cases; online voltage inverse to a preplanned64 target action sequence",
                "safe_summary_sha256": sha(safe_summary), "inverse_summary_sha256": sha(inverse_summary),
                "code_sha256": sha(Path(__file__)), "horizon": HORIZON,
                "arms": ["none", "inverse"], "candidate_cap_per_step": 16,
                "pulse_cap_per_step": 1, "pulse_cap_per_branch": 64, "amplitudes": [.6, 1.8],
                "native_hidden_state": "retained continuously; never copied into predictor",
                "physical_actions": "native controller only, except original fixed preparation",
                "safe_reference": "desired actions only, never substitute safe observations or environment states",
                "fallback": "if no predicted desired action, no operation; no oracle or forced correction",
                "online_rule": "same inverse proposal and tie-breaking rules as the local test"}
        old = complete(output / "plan")
        if old:
            assert read(old / "plan.json") == plan
        else:
            assert not (output / "forecasts").exists()
            save_unit(output / "plan", {"plan.json": plan})
        contexts, forecasts = {}, []
        try:
            for path in safe_data["results"]:
                name = path["trial"]
                c = next(c for c in search_data["results"] if c["trial"] == name)
                record = check_ref(safe.parent / c["collection"], c["input_record"])
                raw, start, trial = arrays(record), read(record / "start.json"), read(record / "result.json")
                ctx = context(raw, start, trial, enc)
                assert ctx["checkpoint"] == c["checkpoint"]
                check_ref(safe, path["replay_record"])
                assert len(path["actions"]) == HORIZON
                contexts[name] = ctx, path["actions"]
                for arm in plan["arms"]:
                    dest = output / "forecasts" / name / arm
                    unit = complete(dest)
                    if not unit:
                        report, curves = run_branch(ctx, path["actions"], arm == "inverse", False)
                        unit = save_unit(dest, {"report.json": report}, curves)
                    report = read(unit / "report.json")
                    forecasts.append({"trial": name, "arm": arm, "record": receipt(unit, output),
                                      "metrics": report["metrics"]})
                    print("forecast", name, arm, report["metrics"], flush=True)
            seal = {"plan": plan, "forecasts": forecasts}
            frozen = complete(output / "prediction_gate")
            if frozen:
                assert read(frozen / "gate.json") == seal
            else:
                assert not (output / "truth").exists()
                save_unit(output / "prediction_gate", {"gate.json": seal})
            results = []
            for forecast in forecasts:
                name, arm = forecast["trial"], forecast["arm"]
                ctx, desired = contexts[name]
                dest = output / "truth" / name / arm
                unit = complete(dest)
                if not unit:
                    report, curves = run_branch(ctx, desired, arm == "inverse", True,
                                                output / "online_decisions" / name / arm)
                    unit = save_unit(dest, {"report.json": report}, curves)
                report, curves = read(unit / "report.json"), arrays(unit)
                pred_unit = check_ref(output, forecast["record"])
                pred, pred_report = arrays(pred_unit), read(pred_unit / "report.json")
                results.append({"trial": name, "arm": arm, "prediction": forecast["metrics"],
                                "truth": report["metrics"], "record": receipt(unit, output),
                                "whole_actions_exact": np.array_equal(curves["actions"], pred["actions"]),
                                "whole_environment_states_exact": np.array_equal(
                                    curves["environment_states"], pred["environment_states"]),
                                "whole_output_spikes_exact": np.array_equal(curves["output_spikes"], pred["output_spikes"]),
                                "decisions_exact": [r["pulse"] for r in report["ledger"]] ==
                                                   [r["pulse"] for r in pred_report["ledger"]]})
                print("truth", name, arm, report["metrics"], flush=True)
            write_json(output / "summary.json", {"plan": plan, "results": results})
        finally:
            for ctx, _ in contexts.values():
                ctx["env"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("safe", type=Path)
    parser.add_argument("inverse", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    run(a.safe.resolve(), a.inverse.resolve(), a.output.resolve())
