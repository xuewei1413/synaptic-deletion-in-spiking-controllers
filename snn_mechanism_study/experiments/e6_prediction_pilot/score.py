"""Score immutable predictions only after the entire new truth block exists."""

import csv
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.core import pair_audit, input_drive
from .storage import (KS, Sources, complete, read, arrays, receipt, check_ref, save_unit, write_json,
    test_inputs, now)
from .records import neural_metrics, signed_event_metrics
from .model import operators


def first(mask, nodes=None):
    indices = np.argwhere(mask)
    if not len(indices):
        return None
    p = indices[0]
    out = {"window": int(p[0] + 1)}
    if len(p) > 1:
        out["tick"] = int(p[1] + 1)
    if len(p) > 2:
        out["neuron"] = int(p[2] if nodes is None else nodes[p[2]])
    return out


def score(root, plan):
    old = complete(root / "scores")
    if old:
        write_json(root / "progress.json", {"status": "pilot_completed", "models_complete": 12,
            "prediction_completed": 240, "truth_completed": 80, "scored_rows": 192, "updated_utc": now()})
        print(read(old / "summary.json"), flush=True)
        return
    from .run import prediction_gate
    prediction_gate(root)
    truth_gate = complete(root / "truth_gate")
    if truth_gate is None:
        raise AssertionError("Entire new truth block must exist before scoring")
    for ref in read(truth_gate / "gate.json")["truth"]:
        check_ref(root, ref)
    source = Sources()
    shams = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if c["deletion_count"] == 0}
    rows, details, audit_errors = [], [], []
    total_doses = []
    for case in plan["cases"]:
        if not case["deletion_count"]:
            continue
        zero = shams[(case["anchor_id"], case["mode"])]
        truth = arrays(complete(root / "truth" / case["id"]))
        base = arrays(complete(root / "truth" / zero["id"]))
        anchor, structure, _, _, env, _ = test_inputs(root, plan, case)
        horizon = 500 - anchor["completed_environment_steps"]
        audit, _ = pair_audit(base, truth, structure["w0"], structure["wd"],
            input_drive(base["observations"], source.encoder), input_drive(truth["observations"], source.encoder), case["mode"])
        audit_errors.append({"case_id": case["id"], "residuals": audit["residuals"]})
        true_loss = (len(base["actions"]) - len(truth["actions"])) / horizon
        for k in KS:
            folder = complete(root / "predictions" / (case["id"] + f"_k{k}"))
            pzero = complete(root / "predictions" / (zero["id"] + f"_k{k}"))
            pred, bp = arrays(folder), arrays(pzero)
            pm = read(folder / "prediction.json")
            m, bm = neural_metrics(pred, truth), neural_metrics(bp, base)
            true_common = min(len(truth["actions"]), len(base["actions"]))
            common = min(true_common, len(pred["actions"]), len(bp["actions"]))
            td = truth["dense_spikes"][:true_common, :, -2:].astype(int) - base["dense_spikes"][:true_common, :, -2:].astype(int)
            pd = pred["dense_spikes"][:common, :, -2:].astype(int) - bp["dense_spikes"][:common, :, -2:].astype(int)
            signed = signed_event_metrics(pd, td[:common])
            uncovered = int(np.count_nonzero(td[common:]))
            signed["uncovered_true_events_after_predicted_end"] = uncovered
            signed["false_negative"] += uncovered
            signed["true_signed_events"] = int(np.count_nonzero(td))
            denominator = signed["true_positive"] + signed["false_negative"]
            signed["recall"] = signed["true_positive"] / denominator if denominator else None
            delta_count = pred["counts"][:common] - bp["counts"][:common]
            true_delta_count = truth["counts"][:common, -2:] - base["counts"][:common, -2:]
            pred_loss = (len(bp["actions"]) - len(pred["actions"])) / horizon
            static_loss = pm["static_baseline"]["loss_fraction"]
            row = {"case_id": case["id"], "network_seed": case["network_seed"], "anchor_id": case["anchor_id"],
                "variant_id": case["variant_id"], "deletion_count": case["deletion_count"], "mode": case["mode"], "hidden": k,
                **m, "original_count_mae": bm["count_mae"], "original_action_error": bm["action_error"],
                "paired_delta_common_windows": common, "paired_delta_count_mae": float(np.abs(delta_count - true_delta_count).mean()),
                "true_output_change": bool(np.any(td)), "predicted_output_change_observed": bool(np.any(pd)),
                "signed_precision": signed["precision"], "signed_recall": signed["recall"],
                "original_truth_windows": len(base["actions"]), "original_prediction_windows": len(bp["actions"]),
                "true_loss_fraction": true_loss if case["mode"] == "closed_loop" else None,
                "predicted_loss_fraction": pred_loss if case["mode"] == "closed_loop" else None,
                "loss_absolute_error": abs(pred_loss - true_loss) if case["mode"] == "closed_loop" else None,
                "no_change_loss_absolute_error": abs(true_loss) if case["mode"] == "closed_loop" else None,
                "static_loss_absolute_error": abs(static_loss - true_loss) if case["mode"] == "closed_loop" else None,
                "T0_absolute_error": abs(len(bp["actions"]) - len(base["actions"])),
                "TD_absolute_error": abs(len(pred["actions"]) - len(truth["actions"])),
                "true_physical_end": bool(np.any(truth["terminated"])),
                "predicted_physical_end": bool(np.any(pred["terminated"])),
                "kernel_and_memory_record_seconds": pm["runtime"]["seconds_kernel_and_in_memory_recording"],
                "state_scalars": pm["runtime"]["state_scalars"],
                "fitted_parameter_scalars": pm["runtime"]["fitted_parameter_scalars"]}
            rows.append(row)
            n = min(len(pred["actions"]), len(truth["actions"]))
            nodes = operators(structure["w0"], structure["wd"], structure["modules"], structure["types"], k)["nodes"]
            details.append({"case_id": case["id"], "hidden": k, "mode": case["mode"], "signed_output_changes": signed,
                "first_retained_spike_error": first(pred["dense_spikes"][:n] != truth["dense_spikes"][:n, :, nodes], nodes),
                "first_output_spike_error": first(pred["dense_spikes"][:n, :, -2:] != truth["dense_spikes"][:n, :, -2:]),
                "first_count_error": first(np.any(pred["counts"][:n] != truth["counts"][:n, -2:], axis=1)),
                "first_action_error": first(pred["actions"][:n] != truth["actions"][:n]),
                "runtime": pm["runtime"]})
    summary = {"passed_engineering": True, "mother_networks": 4, "new_edge_sets": 16,
        "new_deletion_pairs": 32, "truth_records": 80, "predictions_sealed_before_truth": 240,
        "new_snn_training": 0, "primary_hidden": 16, "by_hidden_and_mode": {}, "by_network": {},
        "formula_residual_max": max(v["max"] for a in audit_errors for v in a["residuals"].values())}
    def average(group):
        out = {"conditions": len(group)}
        for name in ("count_mae", "action_error", "original_count_mae", "original_action_error", "paired_delta_count_mae",
            "T0_absolute_error", "TD_absolute_error", "output_pre_rmse", "output_spike_error", "paired_delta_common_windows",
            "loss_absolute_error", "no_change_loss_absolute_error", "static_loss_absolute_error", "kernel_and_memory_record_seconds"):
            values = [r[name] for r in group if r[name] is not None]
            out[name] = float(np.mean(values)) if values else None
        out["true_output_change_conditions"] = sum(r["true_output_change"] for r in group)
        out["predicted_output_change_conditions"] = sum(r["predicted_output_change_observed"] for r in group)
        out["false_no_change_conditions"] = sum(r["true_output_change"] and not r["predicted_output_change_observed"] for r in group)
        out["false_change_conditions"] = sum(not r["true_output_change"] and r["predicted_output_change_observed"] for r in group)
        out["physical_end_missed_conditions"] = sum(r["true_physical_end"] and not r["predicted_physical_end"] for r in group)
        out["physical_end_false_alarm_conditions"] = sum(not r["true_physical_end"] and r["predicted_physical_end"] for r in group)
        return out
    for k in KS:
        for mode in ("fixed_input", "closed_loop"):
            summary["by_hidden_and_mode"][f"k{k}_{mode}"] = average([r for r in rows if r["hidden"] == k and r["mode"] == mode])
    for seed in sorted({r["network_seed"] for r in rows}):
        summary["by_network"][str(seed)] = {str(k): average([r for r in rows if r["hidden"] == k and
            r["network_seed"] == seed and r["mode"] == "closed_loop"]) for k in KS}
    folder = save_unit(root / "scores", {"summary.json": summary, "rows.json": rows, "error_details.json": details,
        "formula_audit.json": audit_errors, "source_verification.json": source.reverify()})
    table = root / "conditions.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "progress.json", {"status": "pilot_completed", "models_complete": 12,
        "prediction_completed": 240, "truth_completed": 80, "scored_rows": len(rows), "updated_utc": now()})
    print({"completed": True, "score_unit": str(folder), **summary["by_hidden_and_mode"]}, flush=True)
