"""Prespecified, resumable scoring; outcomes never change the predictor."""

import csv
from datetime import datetime
import io
import numpy as np
from snn_mechanism_study.experiments.e6_sparse_increment.records import events, event_rates, check_prediction as check_old
from snn_mechanism_study.experiments.e6_sparse_increment.run import exact_record
from snn_mechanism_study.experiments.e6_risk_retention.records import check_prediction as check_risk
from snn_mechanism_study.experiments.e3c_formula_audit_v2.core import pair_audit, input_drive
from .storage import (MODELS, Sources, arrays, read, sha, receipt, save_unit, complete, inputs, progress, now)


def event_pair(pred, actual, baseline, mode, group):
    sl = slice(126, 128) if group == "output" else slice(8, 126)
    n = max(len(pred["actions"]), len(actual["actions"]))
    p = np.zeros((n, 20, sl.stop - sl.start), dtype=np.int8)
    t = p.copy()
    if mode == "fixed_input":
        if len(baseline["actions"]) != n:
            raise AssertionError("Fixed stimulus horizons differ")
        p[:len(pred["actions"])] = pred["dense_spikes"][:, :, sl].astype(np.int8) - baseline["dense_spikes"][:, :, sl].astype(np.int8)
        t[:len(actual["actions"])] = actual["dense_spikes"][:, :, sl].astype(np.int8) - baseline["dense_spikes"][:, :, sl].astype(np.int8)
    else:
        p[:len(pred["actions"])] = pred["dense_spikes"][:, :, sl]
        t[:len(actual["actions"])] = actual["dense_spikes"][:, :, sl]
    return event_rates(events(p, t))


def trajectory_metrics(pred, actual, base, mode):
    pn, tn = len(pred["actions"]), len(actual["actions"])
    n, union = min(pn, tn), max(pn, tn)
    if n < 1:
        raise AssertionError("No common action window")
    bad = pred["actions"][:n] != actual["actions"][:n]
    indices = np.flatnonzero(bad)
    input_bad = np.any(pred["observations"][:n] != actual["observations"][:n], axis=1)
    different_inputs = np.flatnonzero(input_bad)
    first_input = int(different_inputs[0]) if len(different_inputs) else n
    true_margin = actual["counts"][:n, 127] - actual["counts"][:n, 126]
    spike_bad = np.argwhere(pred["dense_spikes"][:n] != actual["dense_spikes"][:n])
    first_spike = None
    if len(spike_bad):
        w, tick, node = map(int, spike_bad[0])
        first_spike = {"window": w + 1, "tick": tick + 1, "neuron": node,
            "predicted_pre": float(pred["dense_v_pre"][w, tick, node]),
            "true_pre": float(actual["dense_v_pre"][w, tick, node])}
    return {"common_action_windows": n, "true_windows": tn, "predicted_windows": pn,
        "action_error_windows": int(bad.sum()), "action_error": float(bad.mean()),
        "union_action_error": (int(bad.sum()) + abs(pn - tn)) / union,
        "missing_windows": max(0, tn - pn), "extra_windows": max(0, pn - tn),
        "whole_action_sequence_exact": pn == tn and not bool(bad.any()),
        "first_action_error_window": int(indices[0] + 1) if len(indices) else None,
        "first_input_difference_window": first_input + 1 if first_input < n else None,
        "action_errors_before_input_difference": int(bad[:first_input].sum()),
        "action_errors_after_input_difference": int(bad[first_input:].sum()),
        "action_errors_on_true_ties": int(np.count_nonzero(bad & (true_margin == 0))),
        "action_errors_on_true_non_ties": int(np.count_nonzero(bad & (true_margin != 0))),
        "first_spike_error": first_spike,
        "count_mae": float(np.abs(pred["counts"][:n, -2:] - actual["counts"][:n, -2:]).mean()),
        "output_pre_mae": float(np.abs(pred["dense_v_pre"][:n, :, -2:] - actual["dense_v_pre"][:n, :, -2:]).mean()),
        "predicted_physical_end": bool(pred["terminated"].any()),
        "true_physical_end": bool(actual["terminated"].any()),
        "baseline_physical_end": bool(base["terminated"].any()),
        "event_definition": "signed change from sham" if mode == "fixed_input" else "absolute firing across full union horizon",
        "output_events": event_pair(pred, actual, base, mode, "output"),
        "hidden_events": event_pair(pred, actual, base, mode, "hidden")}


def combine(rows):
    if not rows:
        raise AssertionError("Empty score stratum")
    result = {"conditions": len(rows)}
    for key in ("action_error", "union_action_error", "count_mae", "output_pre_mae", "loss_absolute_error", "TD_absolute_error",
                "no_change_loss_absolute_error", "seconds_with_dense_diagnostics_and_recording"):
        values = [r[key] for r in rows if r.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None
    for group in ("output", "hidden"):
        total = {k: sum(r[group + "_events"][k] for r in rows) for k in ("tp", "fp", "fn", "true", "predicted")}
        result[group + "_events"] = event_rates(total)
    for key in ("action_error_windows", "common_action_windows", "missing_windows", "extra_windows",
                "action_errors_on_true_ties", "action_errors_on_true_non_ties"):
        result[key] = sum(r[key] for r in rows)
    result["whole_action_sequence_exact_conditions"] = sum(r["whole_action_sequence_exact"] for r in rows)
    result["whole_action_sequence_exact_fraction"] = result["whole_action_sequence_exact_conditions"] / len(rows)
    result["pooled_action_error"] = result["action_error_windows"] / result["common_action_windows"]
    result["physical_failure_misses"] = sum(r["true_physical_end"] and not r["predicted_physical_end"] for r in rows)
    result["physical_failure_false_alarms"] = sum(not r["true_physical_end"] and r["predicted_physical_end"] for r in rows)
    result["actual_physical_failures"] = sum(r["true_physical_end"] for r in rows)
    result["actual_nonfailures"] = len(rows) - result["actual_physical_failures"]
    return result


def classify(checks):
    if any(v is False for v in checks.values()):
        return "not_passed"
    return "inconclusive" if any(v is None for v in checks.values()) else "passed"


def decisions(summary, rows, plan):
    out, q = {}, plan["gate"]
    for model in MODELS:
        f, c = (summary["by_model"][model][m] for m in ("fixed_input", "closed_loop"))
        closed = [r for r in rows if r["model"] == model and r["mode"] == "closed_loop"]
        fp = {r["network_seed"] for r in closed if r["true_physical_end"]}
        np_ = {r["network_seed"] for r in closed if not r["true_physical_end"]}
        rates = [f["output_events"][r] for r in ("precision", "recall")]
        coverage = (c["actual_physical_failures"] >= q["actual_failures_min"] and len(fp) >= q["failure_parent_networks_min"]
            and c["actual_nonfailures"] >= q["actual_nonfailures_min"] and len(np_) >= q["nonfailure_parent_networks_min"])
        checks = {"engineering": summary["engineering_passed"],
            "fixed_output_precision_recall": None if any(v is None for v in rates) else all(v >= q["fixed_output_precision_recall_min"] for v in rates),
            "closed_whole_action_sequences": c["whole_action_sequence_exact_fraction"] >= q["closed_whole_actions_min"],
            "closed_normalized_loss_mae": c["loss_absolute_error"] <= q["closed_loss_mae_max"],
            "physical_failure_misses": c["physical_failure_misses"] <= q["failure_misses_max"],
            "physical_failure_false_alarms": c["physical_failure_false_alarms"] <= q["failure_false_alarms_max"],
            "failure_and_nonfailure_coverage": True if coverage else None}
        out[model] = {"status": classify(checks), "checks": checks,
            "role": "primary" if model == "risk16" else "comparison", "failure_parent_networks": len(fp),
            "nonfailure_parent_networks": len(np_), "worst_network_loss_mae": max(
                summary["by_network"][str(s)][model]["loss_absolute_error"] for s in range(261022100, 261022104))}
    return {"primary_model": "risk16", "models": out, "primary_status": out["risk16"]["status"],
        "new_network_training_started": False, "no_post_test_model_selection": True,
        "scope": plan["test_scope"], "independent_review_still_required": True}


def score(root, plan, limit=None):
    from .run import gate, prediction_gate
    pg = prediction_gate(root, plan)
    gate(root, "truth_gate", "entries", {c["id"] for c in plan["cases"]})
    if complete(root / "scores"):
        return
    enc, produced = Sources().encoder, 0
    shams = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    seal_time = datetime.fromisoformat(read(pg / "gate.json")["created_utc"])
    for case in plan["cases"]:
        if complete(root / "evaluations" / case["id"]):
            continue
        tu = complete(root / "truth" / case["id"])
        tm = read(tu / "truth.json")
        if tm["case"] != case or datetime.fromisoformat(tm["created_utc"]) < seal_time:
            raise AssertionError("Truth identity or prediction-first chronology differs")
        actual = arrays(tu)
        zero = shams[case["anchor_id"], case["mode"]]
        base = arrays(complete(root / "truth" / zero["id"]))
        raw, initial, env, _ = inputs(root, plan, case)
        audit = None
        if case["deletion_count"]:
            audit, _ = pair_audit(base, actual, raw["w0"], raw["wd"], input_drive(base["observations"], enc),
                                 input_drive(actual["observations"], enc), case["mode"])
        rows, checks = [], []
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        for model in MODELS:
            folder = complete(root / "predictions" / (case["id"] + "__" + model))
            meta, pred = read(folder / "prediction.json"), arrays(folder)
            if meta["case"] != case or meta["model"] != model or meta["truth_count_when_saved"] != 0:
                raise AssertionError("Prediction identity or isolation metadata differs")
            quality = (check_old(pred, raw["w0"], raw["wd"], initial, enc, 16, True) if model == "original_k16"
                else check_risk(pred, raw["w0"], raw["wd"], initial, enc, model))
            exact = True
            try:
                exact_record(pred, actual, case["mode"])
            except AssertionError:
                exact = False
            checks.append({"model": model, "quality": quality, "full_trajectory_exact": exact,
                           "prediction": receipt(folder, root)})
            if not case["deletion_count"]:
                if not exact:
                    raise AssertionError("Zero forecast must reproduce native trace")
                continue
            baseline_pred = arrays(complete(root / "predictions" / (zero["id"] + "__" + model)))
            exact_record(baseline_pred, base, case["mode"])
            closed = case["mode"] == "closed_loop"
            tl = (len(base["actions"]) - len(actual["actions"])) / horizon
            pl = (len(baseline_pred["actions"]) - len(pred["actions"])) / horizon
            rows.append({"case_id": case["id"], "network_seed": case["network_seed"], "anchor_id": case["anchor_id"],
                "episode_seed": case["episode_seed"], "variant_id": case["variant_id"], "mode": case["mode"],
                "model": model, "dose": case["dose"], "deletion_count": case["deletion_count"],
                **trajectory_metrics(pred, actual, base, case["mode"]), "full_trajectory_exact": exact,
                "true_loss": tl if closed else None, "predicted_loss": pl if closed else None,
                "loss_absolute_error": abs(tl - pl) if closed else None,
                "no_change_loss_absolute_error": abs(tl) if closed else None,
                "TD_absolute_error": abs(len(actual["actions"]) - len(pred["actions"])) if closed else None,
                "remaining_horizon": horizon, **meta["runtime"]})
        save_unit(root / "evaluations" / case["id"], {"rows.json": rows, "checks.json": checks, "formula_audit.json": audit})
        produced += 1
        done = len(list((root / "evaluations").glob("*/attempt_*/completion.json")))
        progress(root, "scoring_saved_records", evaluated_cases=done)
        print(f"evaluations {done}/544", flush=True)
        if limit is not None and produced >= limit and done < 544:
            return
    rows, refs, checks = [], [], []
    for case in plan["cases"]:
        folder = complete(root / "evaluations" / case["id"])
        rows.extend(read(folder / "rows.json"))
        checks.extend(read(folder / "checks.json"))
        refs.append({"id": case["id"], **receipt(folder, root)})
    if len(rows) != 1536 or len(checks) != 1632:
        raise AssertionError("Score inventory differs")
    summary = {"engineering_passed": True, "truth_records": 544, "sealed_predictions": 1632,
        "original_preparation_episodes": 16, "new_edge_combinations": 64, "new_episode_anchors": 16,
        "parent_networks": 4, "new_parent_networks": 0, "zero_predictions_exact": 96,
        "truth_count_at_prediction_seal": 0, "by_model": {}, "by_network": {}, "by_dose": {}, "by_anchor": {}}
    for model in MODELS:
        summary["by_model"][model] = {m: combine([r for r in rows if r["model"] == model and r["mode"] == m])
            for m in ("fixed_input", "closed_loop")}
    for key, field, values in (("by_network", "network_seed", list(range(261022100, 261022104))),
                               ("by_dose", "dose", [.01, .05, .1, .2]),
                               ("by_anchor", "anchor_id", [a["id"] for a in plan["anchors"]])):
        for value in values:
            summary[key][str(value)] = {model: combine([r for r in rows if r["model"] == model and
                r["mode"] == "closed_loop" and r[field] == value]) for model in MODELS}
    verdicts = decisions(summary, rows, plan)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    # The CSV is a convenience copy; sealed JSON remains authoritative.
    target = root / "conditions.csv"
    temporary = target.with_suffix(".csv.tmp")
    temporary.write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    temporary.replace(target)
    folder = save_unit(root / "scores", {"summary.json": summary, "rows.json": rows, "verdicts.json": verdicts,
        "evaluations.json": refs, "exports.json": {"conditions_csv_sha256": sha(target), "rows": len(rows)}})
    progress(root, "scored_pending_independent_review", evaluated_cases=544, scored_rows=1536,
             primary_preliminary_status=verdicts["primary_status"], score_unit=receipt(folder, root))
