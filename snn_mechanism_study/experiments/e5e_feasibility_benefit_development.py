"""Eight seen contexts, four logical arms, at most eight new native trajectories."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_action_recoverability import restore
from .e5e_feasible_neural_core import ASSIST, HORIZON, WIDTH, beneficial, native_branch, plan, survival_score
from .e5e_repeated import VoltageMemory


def freeze(parent, name, value):
    unit = complete(parent)
    if unit:
        assert read(unit / name) == value
        return unit
    return save_unit(parent, {name: value})


def load_context(source, root, case, enc):
    unit = check_ref(root, case["input"])
    raw, meta = arrays(unit), read(unit / "input.json")
    env, obs = restore(meta["checkpoint"])
    return {"env": env, "obs": obs, "actor": VoltageMemory(raw["w0"], raw["wd"], raw["initial_v"]),
            "prior": None, "native_v": raw["initial_v"], "forced": {},
            "checkpoint": meta["checkpoint"],
            "args": (raw["w0"], raw["wd"], raw["initial_v"], enc, meta["checkpoint"])}


def run(old, output):
    previous = read(old / "summary.json")
    old_holdout = previous["holdout"]
    assert len(old_holdout["cases"]) == 8 and len(old_holdout["results"]) == 16
    for name, digest in previous["plan"]["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    old_gate = complete(old / "holdout/prediction_gate") / "gate.json"
    old_forecasts = {r["id"]: r for r in read(old_gate)["forecasts"]}
    old_truth = {r["id"]: r for r in old_holdout["results"]}
    source = old.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    assert sha(source / "normalization/encoder.json") == previous["plan"]["encoder_sha256"]
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        protocol = {"scope": "development reuse of eight previously seen conditions; no fresh validation",
                    "old_summary_sha256": sha(old / "summary.json"), "old_gate_sha256": sha(old_gate),
                    "assistance": ASSIST, "observation": HORIZON, "beam_width": WIDTH,
                    "arms": ["none", "gate_only", "feasible_only", "combined"],
                    "new_native_limit": 8, "logical_branches": 32, "training": 0,
                    "operation_bounds": "one hidden pulse per window, +/-0.6 or +/-1.8, existing16 inverse candidates",
                    "gate": "strict lexicographic improvement in full512 completion and survival steps; ties choose none",
                    "node_retention": "LQR state value, descending accumulated normalized margin, ascending amplitude",
                    "terminal_retention": "completion, steps, smaller amplitude, larger normalized safety margin",
                    "model_state": "each branch inherits its own operated predictor history; no true-state correction",
                    "online": "re-invert each planned action from current observation/history; unavailable falls back to no operation",
                    "code": {n: sha(Path(__file__).with_name(n)) for n in (
                        "e5e_feasibility_benefit_development.py", "e5e_feasible_neural_core.py",
                        "e5e_safe_action_closed_loop.py", "e5e_safe_action_inverse.py", "e5e_repeated.py",
                        "e5e_action_recoverability.py")}}
        freeze(output / "plan", "plan.json", protocol)
        contexts, forecasts, selections = {}, [], []
        try:
            for case in old_holdout["cases"]:
                name = case["id"]
                baseline_id, legacy_id = name + "_none", name + "_replanned"
                baseline = old_forecasts[baseline_id]
                legacy = old_forecasts[legacy_id]
                for f in (baseline, legacy):
                    unit = check_ref(old, f["record"])
                    assert read(unit / "report.json")["metrics"] == f["metrics"]
                ctx = load_context(source, old, case, enc)
                contexts[name] = ctx
                dest = output / "forecasts" / name
                unit = complete(dest)
                if not unit:
                    def progress(window, live, calls):
                        write_json(output / "status.json", {"stage": "planning", "case": name,
                                                            "window": window, "live_paths": live,
                                                            "candidate_queries": calls,
                                                            "completed_forecasts": len(forecasts)})
                        if window % 64 == 1 or not live:
                            print("planning", name, window, live, calls, flush=True)
                    report, curves = plan(ctx, progress)
                    unit = save_unit(dest, {"report.json": report}, curves)
                report = read(unit / "report.json")
                new = {"case": name, "record": receipt(unit, output), "metrics": report["metrics"],
                       "search": report["search"]}
                forecasts.append(new)
                only_gate = beneficial(legacy["metrics"], baseline["metrics"])
                both_gate = beneficial(new["metrics"], baseline["metrics"])
                selection = {"case": name, "input": case["input"],
                             "baseline_prediction": baseline, "legacy_prediction": legacy,
                             "feasible_prediction": new,
                             "gate_only_accept": only_gate, "combined_accept": both_gate,
                             "scores": {"baseline": list(survival_score(baseline["metrics"])),
                                        "legacy": list(survival_score(legacy["metrics"])),
                                        "feasible": list(survival_score(new["metrics"]))},
                             "selected_sources": {"none": "old_none",
                                                  "gate_only": "old_replanned" if only_gate else "old_none",
                                                  "feasible_only": "new_feasible",
                                                  "combined": "new_feasible" if both_gate else "old_none"}}
                selections.append(selection)
                print("forecast", name, new["metrics"]["steps"], new["metrics"]["failed"],
                      "gate", both_gate, flush=True)
            freeze(output / "prediction_gate", "gate.json",
                   {"protocol": protocol, "forecasts": forecasts, "selections": selections})
            new_truth = {}
            for forecast in forecasts:
                name = forecast["case"]
                pred_unit = check_ref(output, forecast["record"])
                pred = arrays(pred_unit)
                dest = output / "truth" / name
                unit = complete(dest)
                if not unit:
                    report, curves = native_branch(contexts[name], pred["actions"])
                    unit = save_unit(dest, {"report.json": report}, curves)
                report, curves = read(unit / "report.json"), arrays(unit)
                assert np.array_equal(curves["actions"], curves["controller_actions"])
                assert np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])
                assert not curves["injection"][ASSIST:].any()
                assert np.count_nonzero(curves["injection"]) == report["metrics"]["pulse_count"]
                prediction_report = read(pred_unit / "report.json")
                new_truth[name] = {"source": "new_feasible", "record": receipt(unit, output),
                                   "metrics": report["metrics"],
                                   "whole_actions_exact": np.array_equal(curves["actions"], pred["actions"]),
                                   "whole_environment_states_exact": np.array_equal(
                                       curves["environment_states"], pred["environment_states"]),
                                   "whole_output_spikes_exact": np.array_equal(curves["output_spikes"], pred["output_spikes"]),
                                   "decisions_exact": [d["pulse"] for d in report["ledger"]] ==
                                                      [d["pulse"] for d in prediction_report["ledger"]]}
                write_json(output / "status.json", {"stage": "truth", "completed": len(new_truth), "planned": 8})
                print("truth", name, report["metrics"]["steps"], report["metrics"]["pulse_count"], flush=True)
            logical = []
            for selection in selections:
                name = selection["case"]
                for arm, target in selection["selected_sources"].items():
                    if target == "new_feasible":
                        outcome = new_truth[name]
                        pred_metrics = selection["feasible_prediction"]["metrics"]
                        old_source = False
                    else:
                        old_id = name + ("_none" if target == "old_none" else "_replanned")
                        old_row = old_truth[old_id]
                        check_ref(old, old_row["record"])
                        outcome = {"source": target, "record": old_row["record"], "metrics": old_row["truth"],
                                   **{k: old_row[k] for k in (
                                       "whole_actions_exact", "whole_environment_states_exact", "whole_output_spikes_exact", "decisions_exact")}}
                        pred_metrics = old_forecasts[old_id]["metrics"]
                        old_source = True
                    baseline = old_truth[name + "_none"]["truth"]
                    truth_score = survival_score(outcome["metrics"])
                    logical.append({"case": name, "arm": arm, "prediction": pred_metrics, "truth": outcome["metrics"],
                                    "selected_source": target, "reused_old_native": old_source, "native": outcome,
                                    "improved": truth_score > survival_score(baseline),
                                    "harmed": truth_score < survival_score(baseline)})
            assert len(logical) == 32 and len(new_truth) == 8
            write_json(output / "summary.json", {"protocol": protocol, "selections": selections,
                                               "new_truth": new_truth, "results": logical})
            write_json(output / "status.json", {"status": "completed", "logical_branches": 32,
                                               "new_native_branches": 8, "new_conditions": 0})
        finally:
            for ctx in contexts.values():
                ctx["env"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    run(a.old.resolve(), a.output.resolve())
