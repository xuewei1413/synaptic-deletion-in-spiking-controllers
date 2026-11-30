"""Frozen development evaluation; no refitting, retuning, or new truth."""

import csv
import numpy as np
from snn_mechanism_study.experiments.e6_sparse_increment.records import metrics
from snn_mechanism_study.experiments.e6_sparse_increment.run import aggregate, exact_record
from snn_mechanism_study.experiments.e6_sparse_holdout.analysis import action_details
from .model import MODELS
from .records import check_prediction
from .storage import (Archive, SOURCE, arrays, read, sha, receipt, save_unit, complete, write_json, now)


def combine(rows):
    out = aggregate(rows)
    out.update(whole_action_sequence_exact_conditions=sum(r["whole_action_sequence_exact"] for r in rows),
               action_error_windows=sum(r["action_error_windows"] for r in rows),
               common_action_windows=sum(r["common_action_windows"] for r in rows),
               missing_windows=sum(r["missing_windows"] for r in rows),
               max_risk_entries=max(r.get("max_risk_entries", 0) for r in rows),
               max_hidden_voltage_corrections=max(r.get("max_hidden_voltage_corrections", 0) for r in rows),
               unretained_flip_candidates=sum(r.get("unretained_flip_candidates", 0) for r in rows),
               flip_candidates=sum(r.get("flip_candidates", 0) for r in rows),
               probe_matvecs=sum(r.get("probe_matvecs", 0) for r in rows),
               risk_ledger_rejected_entries=sum(r.get("risk_ledger_rejected_entries", 0) for r in rows))
    out["pooled_action_error"] = out["action_error_windows"] / out["common_action_windows"]
    return out


def verdicts(summary, rows, plan):
    base = summary["by_model"]["original_k16"]
    exact_ids = {r["case_id"] for r in rows if r["model"] == "original_k16" and
                 r["mode"] == "closed_loop" and r["whole_action_sequence_exact"]}
    answers = {}
    q = plan["development_gate"]
    for name in MODELS:
        f, c = (summary["by_model"][name][m] for m in ("fixed_input", "closed_loop"))
        regressions = [r["case_id"] for r in rows if r["model"] == name and r["case_id"] in exact_ids
                       and not r["whole_action_sequence_exact"]]
        checks = {"engineering": summary["engineering_passed"],
            "fixed_output_fp": f["output_events"]["fp"] <= q["fixed_output_fp_max"],
            "fixed_output_fn": f["output_events"]["fn"] <= q["fixed_output_fn_max"],
            "fixed_actions": f["action_error_windows"] <= q["fixed_action_errors_max"],
            "fixed_hidden_precision_recall": all(f["hidden_events"][k] is not None and
                f["hidden_events"][k] >= q["fixed_hidden_precision_recall_min"] for k in ("precision", "recall")),
            "closed_more_complete_action_matches": c["whole_action_sequence_exact_conditions"] > q["closed_exact_sequences_min_exclusive"],
            "closed_fewer_action_errors": c["action_error_windows"] < q["closed_action_errors_max_exclusive"],
            "closed_macro_error_no_worse": c["action_error"] <= base["closed_loop"]["action_error"],
            "no_new_regressions": not regressions,
            "closed_lifetime_exact": c["TD_absolute_error"] <= q["closed_lifetime_error_max"],
            "failure_misses": c["physical_failure_misses"] <= q["failure_misses_max"],
            "failure_false_alarms": c["physical_failure_false_alarms"] <= q["failure_false_alarms_max"]}
        answers[name] = {"passed": all(checks.values()), "checks": checks,
                         "regressions_from_original_exact_cases": regressions,
                         "role": "cost_control" if name == "magnitude32" else "candidate"}
    passed = [m for m in ("risk16", "risk16_memory16") if answers[m]["passed"]]
    return {"models": answers, "recommended_candidate": passed[0] if passed else None,
            "meaning": "Seen development gate only; does not authorize new truth or establish held-out performance"}


def score(root, plan):
    if complete(root / "scores"):
        return
    from .run import gate
    gate(root, plan)
    archive, rows, checks = Archive(), [], []
    zeros = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    for i, case in enumerate(plan["cases"]):
        actual, base = archive.truth(case), archive.truth(zeros[case["anchor_id"], case["mode"]])
        raw, initial, env, _ = archive.inputs(case)
        old, old_meta, old_folder = archive.old_prediction(case)
        predictions = {"original_k16": (old, old_meta, old_folder)}
        for name in MODELS:
            folder = complete(root / "predictions" / (case["id"] + "__" + name))
            predictions[name] = arrays(folder), read(folder / "prediction.json"), folder
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        for name, (pred, meta, folder) in predictions.items():
            if name != "original_k16":
                quality = check_prediction(pred, raw["w0"], raw["wd"], initial, archive.source.encoder, name)
                checks.append({"case_id": case["id"], "model": name, "quality": quality,
                               "prediction": receipt(folder, root)})
            full_exact = True
            try:
                exact_record(pred, actual, case["mode"])
            except AssertionError:
                full_exact = False
            if not case["deletion_count"]:
                if not full_exact:
                    raise AssertionError("Zero prediction must be bitwise exact")
                continue
            m, detail = metrics(pred, actual, base), action_details(pred, actual)
            closed = case["mode"] == "closed_loop"
            tl = (len(base["actions"]) - len(actual["actions"])) / horizon
            pl = (len(base["actions"]) - len(pred["actions"])) / horizon
            static_loss = abs(old_meta["static_baseline"]["loss_fraction"] - tl)
            rows.append({"case_id": case["id"], "network_seed": case["network_seed"],
                "mode": case["mode"], "model": name, "variant_id": case["variant_id"],
                **m, **detail, "full_trajectory_exact": full_exact,
                "true_loss": tl if closed else None, "predicted_loss": pl if closed else None,
                "loss_absolute_error": abs(tl - pl) if closed else None,
                "no_change_loss_absolute_error": abs(tl) if closed else None,
                "static_loss_absolute_error": static_loss if closed else None,
                "TD_absolute_error": abs(len(actual["actions"]) - len(pred["actions"])) if closed else None,
                "T0_absolute_error": 0. if closed else None, **meta["runtime"]})
        print(f"saved-record reconstructions and scoring {i + 1}/80", flush=True)
    names = ("original_k16", *MODELS)
    summary = {"engineering_passed": True, "development_records": 80, "new_predictions": 240,
        "reused_original_k16_predictions": 80, "new_truth_complete": 0, "new_networks": 0,
        "not_blind_validation": True, "zero_predictions_exact": 48,
        "by_model": {}, "by_network": {}}
    for name in names:
        summary["by_model"][name] = {mode: combine([r for r in rows if r["model"] == name and r["mode"] == mode])
                                     for mode in ("fixed_input", "closed_loop")}
    for seed in sorted({c["network_seed"] for c in plan["cases"]}):
        summary["by_network"][str(seed)] = {name: combine([r for r in rows if r["model"] == name and
            r["network_seed"] == seed and r["mode"] == "closed_loop"]) for name in names}
    decisions = verdicts(summary, rows, plan)
    save_unit(root / "scores", {"summary.json": summary, "rows.json": rows, "checks.json": checks,
        "verdicts.json": decisions, "sources.json": archive.reverify()})
    with (root / "conditions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "progress.json", {"status": "development_scored", "predictions_complete": 240,
        "new_truth_complete": 0, "scored_nonzero_rows": len(rows), "updated_utc": now()})
    print({"scored_rows": len(rows), "verdicts": decisions}, flush=True)
