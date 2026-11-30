"""Frozen-rule per-parent assessment after all validation truths are sealed."""

import csv
from datetime import datetime
import io
from scipy.stats import beta
from snn_mechanism_study.experiments.e6_joint_holdout.analysis import trajectory_metrics, combine, classify
from snn_mechanism_study.experiments.e6_sparse_increment.records import check_prediction as check_old
from snn_mechanism_study.experiments.e6_risk_retention.records import check_prediction as check_risk
from snn_mechanism_study.experiments.e6_sparse_increment.run import exact_record
from snn_mechanism_study.experiments.e3c_formula_audit_v2.core import pair_audit, input_drive
from .storage import MODELS, arrays, complete, read, sha, receipt, save_unit, inputs, enc, progress


def binomial_interval(k, n):
    if not 0 <= k <= n or n < 1:
        raise ValueError("Invalid network-level binomial count")
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.,
            float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.]


def decisions(summary, rows, plan):
    answers, q = {}, plan["gate"]
    for model in MODELS:
        f, c = (summary["by_model"][model][m] for m in ("fixed_input", "closed_loop"))
        cases = [r for r in rows if r["model"] == model and r["mode"] == "closed_loop"]
        failure_parents = {r["network_seed"] for r in cases if r["true_physical_end"]}
        nonfailure_parents = {r["network_seed"] for r in cases if not r["true_physical_end"]}
        enough = (c["actual_physical_failures"] >= q["actual_failures_min"] and len(failure_parents) >= q["failure_parent_networks_min"]
            and c["actual_nonfailures"] >= q["actual_nonfailures_min"] and len(nonfailure_parents) >= q["nonfailure_parent_networks_min"])
        network_checks = {}
        for seed in plan["network_seeds"]:
            x = summary["by_network"][str(seed)][model]
            network_checks[str(seed)] = {"whole_actions": x["whole_action_sequence_exact_fraction"] >= q["per_network_whole_actions_min"],
                "normalized_loss": x["loss_absolute_error"] <= q["per_network_loss_mae_max"]}
        k = sum(all(v.values()) for v in network_checks.values())
        rates = [f["output_events"][r] for r in ("precision", "recall")]
        checks = {"engineering": True,
            "fixed_output_precision_recall": None if any(v is None for v in rates) else all(v >= q["fixed_output_precision_recall_min"] for v in rates),
            "closed_whole_actions": c["whole_action_sequence_exact_fraction"] >= q["closed_whole_actions_min"],
            "closed_normalized_loss": c["loss_absolute_error"] <= q["closed_loss_mae_max"],
            "all_parent_behavior_checks": k == len(plan["network_seeds"]),
            "failure_misses": c["physical_failure_misses"] <= q["failure_misses_max"],
            "failure_false_alarms": c["physical_failure_false_alarms"] <= q["failure_false_alarms_max"],
            "failure_class_coverage": True if enough else None}
        answers[model] = {"status": classify(checks), "checks": checks, "per_network_behavior": network_checks,
            "networks_meeting_behavior_gate": k, "network_count": len(plan["network_seeds"]),
            "network_behavior_clopper_pearson_95": binomial_interval(k, len(plan["network_seeds"])),
            "failure_parent_networks": len(failure_parents), "nonfailure_parent_networks": len(nonfailure_parents),
            "role": "primary" if model == "risk16" else "comparison"}
    return {"primary_model": "risk16", "primary_status": answers["risk16"]["status"], "models": answers,
        "no_post_test_model_selection": True, "prediction_refit": False,
        "scope": plan["test_scope"], "independent_review_still_required": True}


def score(root, plan, limit=None):
    from .run import prediction_gate, require_gate
    pg = prediction_gate(root, plan)
    require_gate(root, "truth_gate", {c["id"] for c in plan["cases"]})
    if complete(root / "scores"):
        return
    encoder, produced = enc(root), 0
    zeros = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    seal_time = datetime.fromisoformat(read(pg / "gate.json")["created_utc"])
    for case in plan["cases"]:
        if complete(root / "evaluations" / case["id"]):
            continue
        tu = complete(root / "truth" / case["id"])
        meta = read(tu / "truth.json")
        if meta["case"] != case or datetime.fromisoformat(meta["created_utc"]) < seal_time:
            raise AssertionError("Truth identity or forecast-before-truth order differs")
        actual = arrays(tu)
        zero = zeros[case["anchor_id"], case["mode"]]
        base = arrays(complete(root / "truth" / zero["id"]))
        raw, initial, env, _ = inputs(root, plan, case)
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        audit = None
        if case["deletion_count"]:
            audit, _ = pair_audit(base, actual, raw["w0"], raw["wd"], input_drive(base["observations"], encoder),
                                 input_drive(actual["observations"], encoder), case["mode"])
        rows, checks = [], []
        for model in MODELS:
            pu = complete(root / "predictions" / (case["id"] + "__" + model))
            pm, pred = read(pu / "prediction.json"), arrays(pu)
            if pm["case"] != case or pm["model"] != model or pm["truth_count_when_saved"] != 0 or pm["fitted_on_new_parent"]:
                raise AssertionError("Saved forecast identity or isolation differs")
            quality = (check_old(pred, raw["w0"], raw["wd"], initial, encoder, 16, True) if model == "original_k16"
                       else check_risk(pred, raw["w0"], raw["wd"], initial, encoder, model))
            exact = True
            try:
                exact_record(pred, actual, case["mode"])
            except AssertionError:
                exact = False
            checks.append({"model": model, "quality": quality, "full_trajectory_exact": exact, "prediction": receipt(pu, root)})
            if not case["deletion_count"]:
                if not exact:
                    raise AssertionError("Zero forecast is not native-identical")
                continue
            baseline_pred = arrays(complete(root / "predictions" / (zero["id"] + "__" + model)))
            exact_record(baseline_pred, base, case["mode"])
            closed = case["mode"] == "closed_loop"
            tl = (len(base["actions"]) - len(actual["actions"])) / horizon
            pl = (len(baseline_pred["actions"]) - len(pred["actions"])) / horizon
            rows.append({"case_id": case["id"], "network_seed": case["network_seed"], "anchor_id": case["anchor_id"],
                "episode_seed": case["episode_seed"], "variant_id": case["variant_id"], "mode": case["mode"], "model": model,
                "dose": case["dose"], "deletion_count": case["deletion_count"],
                **trajectory_metrics(pred, actual, base, case["mode"]), "full_trajectory_exact": exact,
                "true_loss": tl if closed else None, "predicted_loss": pl if closed else None,
                "loss_absolute_error": abs(pl - tl) if closed else None,
                "no_change_loss_absolute_error": abs(tl) if closed else None,
                "TD_absolute_error": abs(len(pred["actions"]) - len(actual["actions"])) if closed else None,
                "remaining_horizon": horizon, **pm["runtime"]})
        save_unit(root / "evaluations" / case["id"], {"rows.json": rows, "checks.json": checks, "formula_audit.json": audit})
        produced += 1
        done = len(list((root / "evaluations").glob("*/attempt_*/completion.json")))
        progress(root, "scoring_new_parent_records", evaluated_cases=done)
        print(f"new-parent evaluations {done}/576", flush=True)
        if limit is not None and produced >= limit and done < 576:
            return
    rows, refs, checks = [], [], []
    for c in plan["cases"]:
        unit = complete(root / "evaluations" / c["id"])
        rows.extend(read(unit / "rows.json"))
        checks.extend(read(unit / "checks.json"))
        refs.append({"id": c["id"], **receipt(unit, root)})
    if len(rows) != 1536 or len(checks) != 1728:
        raise AssertionError("Score row counts differ")
    summary = {"engineering_passed": True, "new_parent_networks": 8, "truth_records": 576, "predictions": 1728,
        "original_preparation_episodes": 32, "zero_predictions_exact": 192, "prediction_refit": False,
        "by_model": {}, "by_network": {}, "by_dose": {}, "by_anchor": {}, "fixed_by_network": {}}
    for model in MODELS:
        summary["by_model"][model] = {mode: combine([r for r in rows if r["model"] == model and r["mode"] == mode])
                                     for mode in ("fixed_input", "closed_loop")}
    for key, field, values in (("by_network", "network_seed", plan["network_seeds"]),
                               ("by_dose", "dose", [.01, .05, .1, .2]),
                               ("by_anchor", "anchor_id", [a["id"] for a in plan["anchors"]])):
        for value in values:
            summary[key][str(value)] = {model: combine([r for r in rows if r["model"] == model and
                r["mode"] == "closed_loop" and r[field] == value]) for model in MODELS}
    for seed in plan["network_seeds"]:
        summary["fixed_by_network"][str(seed)] = {model: combine([r for r in rows if r["model"] == model and
            r["mode"] == "fixed_input" and r["network_seed"] == seed]) for model in MODELS}
    verdict = decisions(summary, rows, plan)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    path = root / "conditions.csv"
    temporary = path.with_suffix(".csv.tmp")
    temporary.write_text("\ufeff" + stream.getvalue(), encoding="utf-8")
    temporary.replace(path)
    unit = save_unit(root / "scores", {"summary.json": summary, "rows.json": rows, "verdicts.json": verdict,
        "evaluations.json": refs, "exports.json": {"conditions_csv_sha256": sha(path), "rows": len(rows)}})
    progress(root, "scored_pending_independent_review", primary_preliminary_status=verdict["primary_status"],
             score_unit=receipt(unit, root), evaluated_cases=576)
