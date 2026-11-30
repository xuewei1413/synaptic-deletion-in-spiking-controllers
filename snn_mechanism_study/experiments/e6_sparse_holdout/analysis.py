"""Prespecified action, event, and lifetime scoring after the full truth gate."""

import csv
from datetime import datetime
import numpy as np
from snn_mechanism_study.experiments.e6_sparse_increment.records import metrics, check_prediction
from snn_mechanism_study.experiments.e6_sparse_increment.run import aggregate, exact_record
from snn_mechanism_study.experiments.e3c_formula_audit_v2.core import pair_audit, input_drive
from .storage import (MODELS, Inputs, arrays, read, sha, receipt, check_ref, save_unit,
    complete, write_json, inputs, now)


def classify(checks):
    if any(v is False for v in checks.values()):
        return "not_passed"
    return "inconclusive" if any(v is None for v in checks.values()) else "passed"


def decisions(summary, plan):
    result = {}
    for name, _ in MODELS:
        fixed, closed = summary["by_model"][name]["fixed_input"], summary["by_model"][name]["closed_loop"]
        q, strict = plan["development_gate"], plan["stricter_behavior_gate"]
        rates = [fixed[g + "_events"][r] for g in ("output", "hidden") for r in ("precision", "recall")]
        worst = max(v[name]["loss_absolute_error"] for v in summary["by_network"].values())
        checks = {"engineering": summary["engineering_passed"],
            "fixed_signed_event_precision_recall": None if any(v is None for v in rates) else all(v >= q["event_precision_recall_min"] for v in rates),
            "fixed_action_error": fixed["action_error"] <= q["fixed_action_error_max"],
            "closed_loss_no_worse_than_both_baselines": closed["loss_absolute_error"] <= min(closed["no_change_loss_absolute_error"], closed["static_loss_absolute_error"]),
            "worst_network_loss": worst <= q["worst_network_loss_mae_max"]}
        stricter = {"original_development_gate": classify(checks) == "passed",
            "closed_action_error": closed["action_error"] <= strict["closed_action_error_max"],
            "closed_loss_mae": closed["loss_absolute_error"] <= strict["closed_loss_mae_max"],
            "worst_network_loss": worst <= strict["worst_network_loss_mae_max"],
            "physical_failure_misses": closed["physical_failure_misses"] <= strict["physical_failure_misses_max"],
            "physical_failure_false_alarms": closed["physical_failure_false_alarms"] <= strict["physical_failure_false_alarms_max"],
            "actual_failure_examples": True if summary["actual_physical_failures"] else None}
        result[name] = {"role": "primary" if name == plan["primary_model"] else "comparison",
            "original_development_gate": {"status": classify(checks), "checks": checks},
            "stricter_behavior_gate": {"status": classify(stricter), "checks": stricter},
            "worst_network_loss_mae": worst}
    return {"primary_model_unchanged": plan["primary_model"], "models": result,
        "no_post_test_model_selection": True, "scope": plan["test_scope"]}


def action_details(pred, truth):
    n = min(len(pred["actions"]), len(truth["actions"]))
    differences = np.flatnonzero(pred["actions"][:n] != truth["actions"][:n])
    true_margin = truth["counts"][:n, 127] - truth["counts"][:n, 126]
    bad = pred["actions"][:n] != truth["actions"][:n]
    whole = len(pred["actions"]) == len(truth["actions"]) and not bool(bad.any())
    return {"first_action_error_window": int(differences[0] + 1) if len(differences) else None,
        "matching_action_prefix_windows": int(differences[0]) if len(differences) else n,
        "whole_action_sequence_exact": whole,
        "action_errors_on_true_ties": int(np.count_nonzero(bad & (true_margin == 0))),
        "action_errors_on_true_non_ties": int(np.count_nonzero(bad & (true_margin != 0))),
        "common_action_windows": n, "action_error_windows": int(bad.sum())}


def score(root, plan):
    if complete(root / "scores"):
        return
    from .run import prediction_gate
    pg = prediction_gate(root, plan)
    tg = complete(root / "truth_gate")
    if tg is None:
        raise AssertionError("All 80 truths must be sealed before scores are opened")
    refs = read(tg / "gate.json")["truth"]
    if len(refs) != 80 or {r["id"] for r in refs} != {c["id"] for c in plan["cases"]}:
        raise AssertionError("Incomplete truth block")
    for ref in refs:
        check_ref(root, ref)
    source, rows, quality, audits, truth_times = Inputs(), [], [], [], []
    shams = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    true_failures = []
    for i, case in enumerate(plan["cases"]):
        truth_unit = complete(root / "truth" / case["id"])
        meta_truth = read(truth_unit / "truth.json")
        if meta_truth["case"] != case or not read(truth_unit / "quality.json")["passed"]:
            raise AssertionError("Truth identity or quality mismatch")
        truth_times.append(meta_truth["created_utc"])
        actual = arrays(truth_unit)
        zero = shams[(case["anchor_id"], case["mode"])]
        base = arrays(complete(root / "truth" / zero["id"]))
        raw, initial, _, env, _ = inputs(root, plan, case)
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        if case["deletion_count"]:
            audit, _ = pair_audit(base, actual, raw["w0"], raw["wd"],
                input_drive(base["observations"], source.source.encoder),
                input_drive(actual["observations"], source.source.encoder), case["mode"])
            audits.append({"case_id": case["id"], "residuals": audit["residuals"]})
            if case["mode"] == "closed_loop":
                true_failures.append(bool(np.any(actual["terminated"])))
        for name, k in MODELS:
            folder = complete(root / "predictions" / (case["id"] + "__" + name))
            meta, pred = read(folder / "prediction.json"), arrays(folder)
            if meta["case"] != case or meta["model"] != name:
                raise AssertionError("Prediction identity mismatch")
            check = check_prediction(pred, raw["w0"], raw["wd"], initial, source.source.encoder, k, True)
            exact = True
            try:
                exact_record(pred, actual, case["mode"])
            except AssertionError:
                exact = False
            quality.append({"case_id": case["id"], "model": name, "quality": check,
                "recorded_native_update_exact": exact, "prediction": receipt(folder, root)})
            if not case["deletion_count"]:
                if not exact:
                    raise AssertionError("Zero prediction must reproduce every recorded value")
                continue
            baseline_pred = arrays(complete(root / "predictions" / (zero["id"] + "__" + name)))
            exact_record(baseline_pred, base, case["mode"])
            m = metrics(pred, actual, base)
            details = action_details(pred, actual)
            closed = case["mode"] == "closed_loop"
            true_loss = (len(base["actions"]) - len(actual["actions"])) / horizon
            pred_loss = (len(baseline_pred["actions"]) - len(pred["actions"])) / horizon
            dose = next(v["dose"] for v in plan["variants"] if v["id"] == case["variant_id"])
            rows.append({"case_id": case["id"], "network_seed": case["network_seed"], "mode": case["mode"],
                "model": name, "dose": dose, "deletion_count": case["deletion_count"], **m, **details,
                "full_trajectory_exact": exact, "true_loss": true_loss if closed else None,
                "predicted_loss": pred_loss if closed else None, "loss_absolute_error": abs(pred_loss - true_loss) if closed else None,
                "no_change_loss_absolute_error": abs(true_loss) if closed else None,
                "static_loss_absolute_error": abs(meta["static_baseline"]["loss_fraction"] - true_loss) if closed else None,
                "TD_absolute_error": abs(len(pred["actions"]) - len(actual["actions"])) if closed else None,
                "T0_absolute_error": 0. if closed else None, **meta["runtime"]})
        print(f"saved-array/action checks {i + 1}/80", flush=True)
    seal_time = datetime.fromisoformat(read(pg / "gate.json")["created_utc"])
    if not all(datetime.fromisoformat(t) >= seal_time for t in truth_times):
        raise AssertionError("Truth timestamp predates sealed prediction block")
    summary = {"engineering_passed": True, "primary_model": "k8", "comparison_model": "k16",
        "truth_records": 80, "sealed_predictions": 160, "truth_count_at_prediction_seal": 0,
        "all_truth_records_after_prediction_gate": True, "new_edge_sets": 16,
        "parent_networks": 4, "new_parent_networks": 0, "zero_predictions_exact": 32,
        "actual_physical_failures": sum(true_failures), "actual_no_physical_failure": len(true_failures) - sum(true_failures),
        "formula_max_residual": max(v["max"] for a in audits for v in a["residuals"].values()),
        "by_model": {}, "by_network": {}, "by_dose": {}}
    def combine(group):
        out = aggregate(group)
        out["whole_action_sequence_exact_conditions"] = sum(r["whole_action_sequence_exact"] for r in group)
        out["action_error_windows"] = sum(r["action_error_windows"] for r in group)
        out["common_action_windows"] = sum(r["common_action_windows"] for r in group)
        out["pooled_action_error"] = out["action_error_windows"] / out["common_action_windows"]
        out["action_errors_on_true_ties"] = sum(r["action_errors_on_true_ties"] for r in group)
        out["action_errors_on_true_non_ties"] = sum(r["action_errors_on_true_non_ties"] for r in group)
        return out
    for name, _ in MODELS:
        summary["by_model"][name] = {mode: combine([r for r in rows if r["model"] == name and r["mode"] == mode])
            for mode in ("fixed_input", "closed_loop")}
    for seed in sorted({r["network_seed"] for r in rows}):
        summary["by_network"][str(seed)] = {name: combine([r for r in rows if r["model"] == name and
            r["mode"] == "closed_loop" and r["network_seed"] == seed]) for name, _ in MODELS}
    for dose in (1, 2, 3, 4):
        summary["by_dose"][str(dose)] = {name: combine([r for r in rows if r["model"] == name and
            r["mode"] == "closed_loop" and r["dose"] == dose]) for name, _ in MODELS}
    verdicts = decisions(summary, plan)
    saved = save_unit(root / "scores", {"summary.json": summary, "rows.json": rows,
        "verdicts.json": verdicts, "prediction_checks.json": quality, "formula_audits.json": audits,
        "sources.json": source.reverify()})
    with (root / "conditions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "progress.json", {"status": "holdout_scored", "predictions_complete": 160,
        "truth_complete": 80, "scored_nonzero_rows": len(rows), "scores": receipt(saved, root), "updated_utc": now()})
    print({"scored": True, "verdicts": verdicts, "score_unit": str(saved)}, flush=True)
