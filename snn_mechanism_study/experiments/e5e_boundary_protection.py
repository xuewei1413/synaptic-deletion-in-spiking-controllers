"""Approved five-arm v04 development: recorded replay, sealed forecasts, then truth."""

import argparse
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_boundary_protection_model import ARMS, BoundaryMemory, choose
from .e5e_drift_tradeoff import endpoint
from .e5e_portfolio_validation import context
from .e5e_repeated import Pulse, native_window


NEW_TRUTH = ("reset57", "capacity21", "reset53")
COMPARE = ("observations", "start_v", "post_v", "actions", "controller_actions", "output_counts",
           "output_spikes", "injection", "environment_states", "terminated", "truncated")


def freeze(parent, filename, value):
    old = complete(parent)
    if old:
        assert read(old / filename) == value
        return old
    return save_unit(parent, {filename: value})


def first_difference(a, b):
    n = min(len(a), len(b))
    mask = np.any(a[:n] != b[:n], axis=tuple(range(1, a.ndim))) if a.ndim > 1 else a[:n] != b[:n]
    found = np.flatnonzero(mask)
    return int(found[0]) if len(found) else (n if len(a) != len(b) else None)


def fixed(raw, enc, truth, old_report, reference, arm):
    actor = BoundaryMemory(raw["w0"], raw["wd"], raw["initial_v"], arm)
    state, rows = raw["initial_v"].copy(), {}
    for i, obs in enumerate(truth["observations"]):
        start = actor.state()
        entry = old_report["ledger"][i]["pulse"]
        pulse = Pulse(**entry) if entry else None
        drive = enc.encode(obs) / 5.
        if arm == "none":
            chosen, actor, trace, decision = choose(actor, drive, reference[i], True)
            assert (vars(chosen) if chosen else None) == entry
            np.testing.assert_array_equal(decision["predicted_counts"], old_report["ledger"][i]["predicted_counts"])
            np.testing.assert_array_equal(decision["predicted_output_spikes"], old_report["ledger"][i]["predicted_output_spikes"])
            action, counts = decision["predicted_action"], trace["dense_spikes"].sum(axis=0)
        else:
            action, counts, trace = actor.forward(drive, pulse)
        ta, tc, native, state = native_window(state, raw["wd"], drive, pulse)
        np.testing.assert_array_equal(state, truth["post_v"][i])
        np.testing.assert_array_equal(native["dense_spikes"][:, -2:], truth["output_spikes"][i])
        np.testing.assert_array_equal(tc[-2:], truth["output_counts"][i])
        assert ta == truth["actions"][i]
        values = {**trace, "start_v": start, "post_v": actor.state(), "actions": action,
                  "counts": counts, "true_v_pre": native["dense_v_pre"], "true_spikes": native["dense_spikes"]}
        for k, v in values.items():
            rows.setdefault(k, []).append(np.array(v, copy=True))
    data = {k: np.asarray(v) for k, v in rows.items()}
    report = {"mode": "posthoc fixed observations and original physical operations", "windows": len(data["actions"]),
              "first_output_difference": first_difference(data["dense_spikes"][:, :, -2:], truth["output_spikes"]),
              "first_action_difference": first_difference(data["actions"], truth["actions"]),
              "whole_output_exact": bool(np.array_equal(data["dense_spikes"][:, :, -2:], truth["output_spikes"])),
              "whole_actions_exact": bool(np.array_equal(data["actions"], truth["actions"])),
              "window205_predicted_counts": data["counts"][204, -2:].astype(int).tolist(),
              "window205_actual_counts": truth["output_counts"][204].astype(int).tolist(),
              "hidden_spike_differences": int(np.count_nonzero(data["dense_spikes"][:, :, 8:126] != data["true_spikes"][:, :, 8:126])),
              "hidden_pre_max_error": float(np.abs(data["dense_v_pre"][:, :, 8:126] - data["true_v_pre"][:, :, 8:126]).max()),
              "guard_events": actor.events,
              "guard_saved_cells": int(data["guard_saved_mask"].sum()),
              "guard_consumed_cells": int(data["guard_incoming_mask"].sum()),
              "max_hidden_entries_including_guard": int((data["base_correction_mask"][:, :, 8:126].sum(axis=2) +
                                                           data["memory_mask"].sum(axis=2) + data["guard_active_mask"].sum(axis=2)).max()),
              "max_allocated_hidden_entries_including_saved_guard": int((data["base_correction_mask"][:, :, 8:126].sum(axis=2) +
                                                           data["memory_mask"].sum(axis=2) + data["guard_saved_mask"].sum(axis=2)).max()),
              "new_environment_steps": 0, "not_autonomous_control_score": True}
    return report, data


def branch(ctx, raw, enc, reference, arm, native):
    env, obs = deepcopy(ctx["env"]), ctx["obs"]
    actor = BoundaryMemory(raw["w0"], raw["wd"], raw["initial_v"], arm)
    state, rows, ledger = raw["initial_v"].copy(), {}, []
    try:
        for i in range(512):
            desired = reference[i] if i < 256 else None
            before, model_before, observation = state.copy(), actor.state(), obs.copy()
            pulse, actor, predicted, d = choose(actor, enc.encode(obs) / 5., desired, desired is not None)
            if native:
                action, counts, trace, state = native_window(state, raw["wd"], enc.encode(obs) / 5., pulse)
            else:
                action, counts, trace, state = d["predicted_action"], predicted["dense_spikes"].sum(axis=0), predicted, actor.state()
            obs, _, failed, truncated, _ = env.step(action)
            d.update(window=i, actual_controller_action=int(action), delivered_action=int(action),
                     actual_counts=counts[-2:].astype(int).tolist(),
                     action_exact=int(action) == d["predicted_action"],
                     output_counts_exact=counts[-2:].astype(int).tolist() == d["predicted_counts"],
                     output_spikes_exact=bool(np.array_equal(trace["dense_spikes"][:, -2:], d["predicted_output_spikes"])),
                     reference_match=(int(action) == desired) if desired is not None else None)
            ledger.append(d)
            values = {"observations": observation, "start_v": before, "post_v": state.copy(),
                      "model_start_v": model_before, "model_post_v": actor.state(),
                      "actions": action, "controller_actions": action, "output_counts": counts[-2:],
                      "output_spikes": trace["dense_spikes"][:, -2:], "injection": trace["voltage_injection"],
                      "model_output_spikes": predicted["dense_spikes"][:, -2:],
                      "model_counts": np.asarray(d["predicted_counts"]),
                      "model_v_pre": predicted["dense_v_pre"], "model_spikes": predicted["dense_spikes"],
                      "native_v_pre": trace["dense_v_pre"], "native_spikes": trace["dense_spikes"],
                      "guard_active_mask": predicted["guard_active_mask"],
                      "guard_incoming_mask": predicted["guard_incoming_mask"],
                      "environment_states": np.asarray(env.unwrapped.state).copy(),
                      "terminated": failed, "truncated": truncated}
            for k, v in values.items():
                rows.setdefault(k, []).append(np.array(v, copy=True))
            if failed or truncated:
                break
        data = {k: np.asarray(v) for k, v in rows.items()}
        end = len(ledger)
        assist_end = min(end, 256)
        assist_failed = bool(data["terminated"][:assist_end].any())
        params = ctx["checkpoint"]["parameters"]
        metrics = endpoint(data["environment_states"], bool(data["terminated"][-1]), params)
        metrics.update(assistance=endpoint(data["environment_states"][:assist_end], assist_failed, params),
                       assistance_survived=end >= 256 and not assist_failed,
                       withdrawal_steps=max(0, end - 256),
                       withdrawal_outcome="not_reached" if end <= 256 else "failed" if metrics["failed"] else "observation_limit",
                       pulse_count=sum(d["pulse"] is not None for d in ledger),
                       total_amplitude=sum(abs(d["pulse"]["delta"]) for d in ledger if d["pulse"]),
                       candidates_evaluated=sum(len(d["candidates"]) for d in ledger),
                       first_prediction_action_error=next((d["window"] for d in ledger if not d["action_exact"]), None),
                       first_reference_mismatch=next((d["window"] for d in ledger if d["reference_match"] is False), None),
                       all_output_counts_exact=all(d["output_counts_exact"] for d in ledger),
                       all_output_spikes_exact=all(d["output_spikes_exact"] for d in ledger),
                       state_continuity_exact=bool(np.array_equal(data["post_v"][:-1], data["start_v"][1:])))
        return {"metrics": metrics, "ledger": ledger, "guard_events": actor.events,
                "predictor_only_protection": True, "true_state_not_fed_back": True}, data
    finally:
        env.close()


def run(source, audit, output):
    summary = read(source / "summary.json")
    case = next(c for c in summary["cases"] if c["id"] == "v04")
    decision = next(d for d in summary["decisions"] if d["case"] == "v04")
    iu = check_ref(source, case["input"])
    pu = check_ref(source, decision["candidate_forecasts"]["legacy"])
    tu = check_ref(source, summary["raw_results"]["v04_legacy"]["record"])
    ru = check_ref(source, case["reference"])
    raw, old_pred, truth = arrays(iu), arrays(pu), arrays(tu)
    old_report = read(tu / "report.json")
    reference = read(ru / "reference.json")["actions"]
    enc = encoder(source)
    review = read(complete(source / "analysis") / "review.json")
    study = Path(__file__).resolve().parents[1]
    upstream = {str((study / rel).resolve()): digest for rel, digest in review["post_run_source_archive"].items()}
    sources = {str(Path(__file__).resolve()): sha(Path(__file__)),
               str(Path(__file__).with_name("e5e_boundary_protection_model.py").resolve()): sha(Path(__file__).with_name("e5e_boundary_protection_model.py")),
               str(Path(__file__).with_name("test_e5e_boundary_protection.py").resolve()): sha(Path(__file__).with_name("test_e5e_boundary_protection.py")),
               str(study / "docs/plans/2026-11-05-e5e-boundary-protection.md"): sha(study / "docs/plans/2026-11-05-e5e-boundary-protection.md")}
    inputs = {str(source / "summary.json"): sha(source / "summary.json"),
              str(source / "normalization/encoder.json"): sha(source / "normalization/encoder.json")}
    for unit in (iu, pu, tu, ru, complete(audit / "mechanism"), complete(audit / "independent_review")):
        for path in unit.iterdir():
            if path.is_file():
                inputs[str(path)] = sha(path)
    pinned = {**upstream, **sources, **inputs}
    assert all(sha(Path(path)) == digest for path, digest in pinned.items())
    protocol = {"scope": "one seen v04 development case; predictor state handoff only", "arms": list(ARMS),
                "new_native_limit": 3, "new_native_arms": list(NEW_TRUTH), "assistance": 256, "horizon": 512,
                "boundary_window_index": 202, "guard_targets": {"reset57": 57, "capacity21": 21, "reset53": 53, "clear57": 57},
                "guard_lifetime": "one incoming internal update then standard20+16 resumes",
                "extra_hidden_slot_cap": 1, "source_files": pinned,
                "original_input": receipt(iu, source), "original_prediction": receipt(pu, source),
                "original_truth": receipt(tu, source), "no_new_training": True, "no_retuning": True,
                "native_truth_after_all_forecasts": True, "native_state_never_restored": True}
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        freeze(output / "protocol", "protocol.json", protocol)
        for path in (*upstream, *sources):
            p = Path(path)
            if p.is_relative_to(study):
                dest = output / "execution_sources" / p.relative_to(study)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(p, dest)
                assert sha(dest) == pinned[path]
        fixed_refs, forecasts = {}, {}
        for arm in ARMS:
            dest = output / "fixed" / arm
            unit = complete(dest)
            if not unit:
                report, curves = fixed(raw, enc, truth, old_report, reference, arm)
                unit = save_unit(dest, {"report.json": report}, curves)
            fixed_refs[arm] = receipt(unit, output)
            print("fixed", arm, read(unit / "report.json")["first_output_difference"], flush=True)
        base_fixed = arrays(check_ref(output, fixed_refs["none"]))
        clear_fixed = arrays(check_ref(output, fixed_refs["clear57"]))
        for key in base_fixed:
            if key not in ("guard_saved_mask",):
                np.testing.assert_array_equal(base_fixed[key], clear_fixed[key])
        freeze(output / "fixed_gate", "gate.json", {"records": fixed_refs, "clear_dynamics_equal_baseline": True})
        ctx = context(iu, enc)
        try:
            for arm in ARMS:
                dest = output / "forecasts" / arm
                unit = complete(dest)
                if not unit:
                    report, curves = branch(ctx, raw, enc, reference, arm, False)
                    unit = save_unit(dest, {"report.json": report}, curves)
                forecasts[arm] = receipt(unit, output)
                print("forecast", arm, read(unit / "report.json")["metrics"]["steps"], flush=True)
                write_json(output / "status.json", {"stage": "forecasts", "completed": len(forecasts), "planned": 5})
            none = arrays(check_ref(output, forecasts["none"]))
            clear = arrays(check_ref(output, forecasts["clear57"]))
            for key in COMPARE:
                np.testing.assert_array_equal(none[key], old_pred[key])
            for key in none:
                np.testing.assert_array_equal(none[key], clear[key])
            none_ledger = read(check_ref(output, forecasts["none"]) / "report.json")["ledger"]
            pred_ledger = read(pu / "report.json")["ledger"]
            assert [r["pulse"] for r in none_ledger] == [r["pulse"] for r in pred_ledger]
            freeze(output / "prediction_gate", "gate.json", {"protocol": protocol, "forecasts": forecasts,
                "fixed_records": fixed_refs, "unprotected_full_forecast_bitwise_original": True,
                "clear_full_forecast_bitwise_none": True, "true_native_started_in_this_run": 0})
            results = {}
            for arm in ARMS:
                pred_unit = check_ref(output, forecasts[arm])
                pred_report, pred = read(pred_unit / "report.json"), arrays(pred_unit)
                if arm in NEW_TRUTH:
                    dest = output / "truth" / arm
                    unit = complete(dest)
                    if not unit:
                        report, curves = branch(ctx, raw, enc, reference, arm, True)
                        unit = save_unit(dest, {"report.json": report}, curves)
                    actual_report, actual = read(unit / "report.json"), arrays(unit)
                    record = {"root": output.name, **receipt(unit, output)}
                    reused = False
                else:
                    actual_report, actual = old_report, truth
                    record = {"root": source.name, **receipt(tu, source)}
                    reused = True
                np.testing.assert_array_equal(actual["post_v"][:-1], actual["start_v"][1:])
                np.testing.assert_array_equal(actual["actions"], actual["controller_actions"])
                assert not actual["injection"][256:].any()
                results[arm] = {"prediction": pred_report["metrics"], "truth": actual_report["metrics"],
                    "truth_record": record, "reused_original_truth": reused,
                    "whole_actions_exact": bool(np.array_equal(pred["actions"], actual["actions"])),
                    "whole_outputs_exact": bool(np.array_equal(pred["output_spikes"], actual["output_spikes"])),
                    "whole_environment_exact": bool(np.array_equal(pred["environment_states"], actual["environment_states"])),
                    "first_action_error": first_difference(pred["actions"], actual["actions"]),
                    "first_output_error": first_difference(pred["output_spikes"], actual["output_spikes"]),
                    "operating_choices_exact": [d["pulse"] for d in pred_report["ledger"]] ==
                                                [d["pulse"] for d in actual_report["ledger"]]}
                print("truth", arm, actual_report["metrics"]["steps"], "reused" if reused else "new", flush=True)
                write_json(output / "status.json", {"stage": "truth", "logical_done": len(results), "planned": 5})
            assert len(list((output / "truth").glob("*/attempt_*/completion.json"))) == 3
            assert all(sha(Path(path)) == digest for path, digest in pinned.items())
            write_json(output / "summary.json", {"protocol": protocol, "fixed": fixed_refs, "forecasts": forecasts, "results": results})
            write_json(output / "status.json", {"status": "completed", "fixed_replays": 5, "forecasts": 5,
                                               "new_native_truth": 3, "reused_truth_logical_arms": 2, "new_training": 0})
        finally:
            ctx["env"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.audit.resolve(), args.output.resolve())
