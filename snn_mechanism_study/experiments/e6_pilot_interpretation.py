"""After-test diagnostics of saved reduced-state predictions; never refit models."""

import argparse
from pathlib import Path
import shutil
import numpy as np
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import (
    KS, Sources, arrays, complete, read, receipt, save_unit, test_inputs, verify_run, sha,
)
from snn_mechanism_study.experiments.e6_prediction_pilot.model import operators, training_rows
from snn_mechanism_study.experiments.e6_prediction_pilot.develop import selected_model


def diagnose(root):
    plan = verify_run(root)
    scores = complete(root / "scores")
    if scores is None:
        raise AssertionError("All scored test predictions must exist before diagnostics")
    source = Sources()
    rows, labels = [], []
    for case in plan["cases"]:
        if case["deletion_count"] == 0:
            continue
        true = arrays(complete(root / "truth" / case["id"]))
        anchor, structure, initial, _, env, _ = test_inputs(root, plan, case)
        if case["mode"] == "closed_loop":
            zero = next(c for c in plan["cases"] if c["anchor_id"] == case["anchor_id"] and c["mode"] == "closed_loop" and not c["deletion_count"])
            base = arrays(complete(root / "truth" / zero["id"]))
            loss = len(base["actions"]) - len(true["actions"])
            labels.append({"case_id": case["id"], "network_seed": case["network_seed"], "loss_steps": loss,
                "original_physical_end": bool(np.any(base["terminated"])), "deleted_physical_end": bool(np.any(true["terminated"]))})
            continue
        drive = np.asarray([source.encoder.encode(o) * 1.0 / 5.0 for o in true["observations"]])[:, None]
        for k in KS:
            pred = arrays(complete(root / "predictions" / (case["id"] + f"_k{k}")))
            op = operators(structure["w0"], structure["wd"], structure["modules"], structure["types"], k)
            model, _ = selected_model(root, case["network_seed"], k)
            n = min(len(pred["actions"]), len(true["actions"]))
            nodes, project = op["nodes"], op["project"]
            nonempty = op["group_size"] > 0
            true_mean = true["dense_v_post"][:n] @ project.T
            true_fraction = true["dense_spikes"][:n].astype(float) @ project.T
            free_mean_error = np.abs(pred["omitted_mean_v"][:n, :, nonempty] - true_mean[:, :, nonempty])
            free_fraction_error = np.abs(pred["omitted_fraction"][:n, :, nonempty] - true_fraction[:, :, nonempty])
            starts = np.concatenate((initial[nodes][None], pred["dense_v_post"][:n - 1, -1]), axis=0)
            prev_v = np.concatenate((starts[:, None], pred["dense_v_post"][:n, :-1]), axis=1)
            prev_s = np.concatenate((np.zeros((n, 1, len(nodes))), pred["dense_spikes"][:n, :-1].astype(float)), axis=1)
            pcurrent = pred["dense_v_pre"][:n] - .8 * prev_v - prev_s @ op["wss"].T
            true_s = np.concatenate((np.zeros((n, 1, len(nodes))), true["dense_spikes"][:n, :-1, nodes].astype(float)), axis=1)
            tcurrent = true["dense_synaptic"][:n, :, nodes] - true_s @ op["wss"].T
            x, y = training_rows(true, drive, op, list(range(n)))
            yh = x @ model["affine"] + model["bias"]
            start_coarse = 2 * len(nodes) + 44
            coarse = x[:, start_coarse:start_coarse + len(nodes)][:, 8:]
            c_hat = np.clip(coarse + yh[:, :k + 2], op["current_low"][8:], op["current_high"][8:])
            c_true = coarse + y[:, :k + 2]
            teacher_fraction = np.clip(yh[:, -8:], 0, 1)
            current_error = np.abs(pcurrent[:, :, 8:] - tcurrent[:, :, 8:])
            rows.append({"case_id": case["id"], "network_seed": case["network_seed"], "hidden": k,
                "autonomous_omitted_mean_voltage_mae": float(free_mean_error.mean()),
                "autonomous_omitted_fraction_mae": float(free_fraction_error.mean()),
                "autonomous_omitted_current_mae": float(current_error.mean()),
                "teacher_one_step_omitted_current_mae": float(np.abs(c_hat - c_true).mean()),
                "teacher_one_step_omitted_fraction_mae": float(np.abs(teacher_fraction[:, nonempty] - y[:, -8:][:, nonempty]).mean()),
                "first_window_current_mae": float(current_error[0].mean()),
                "last_window_current_mae": float(current_error[-1].mean()),
                "diagnostic_only_no_refit": True})
    by_k = {}
    for k in KS:
        group = [r for r in rows if r["hidden"] == k]
        by_k[str(k)] = {key: float(np.mean([r[key] for r in group])) for key in group[0]
            if key.endswith("_mae")}
    summary = {"passed": True, "new_truth_deletion_conditions": len(labels),
        "physical_end_conditions": sum(x["deleted_physical_end"] for x in labels),
        "original_physical_end_conditions": sum(x["original_physical_end"] for x in labels),
        "loss_conditions": sum(x["loss_steps"] > 0 for x in labels),
        "equal_survival_conditions": sum(x["loss_steps"] == 0 for x in labels),
        "improvement_conditions": sum(x["loss_steps"] < 0 for x in labels),
        "fixed_input_diagnostics": by_k, "new_simulations": 0, "refitting": False,
        "score_receipt": receipt(scores, root)}
    output = save_unit(root / "interpretation_checks", {"summary.json": summary, "rows.json": rows, "true_labels.json": labels})
    target = root / "interpretation_sources" / Path(__file__).name
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(__file__, target)
    print({"summary": summary, "unit": str(output)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    diagnose(p.parse_args().root)
