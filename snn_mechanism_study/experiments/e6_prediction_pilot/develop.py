"""Grouped development, saved candidate selection, and autonomous diagnostics."""

import hashlib
import time
import numpy as np
from .model import operators, training_rows, fit_models
from .records import rollout, neural_metrics
from .storage import (KS, ALPHAS, WINDOWS, Sources, original_old_record, structure_source,
    arrays, receipt, check_ref, complete, save_unit, read, write_json, now, static_features)


def fit_unit(root, source, seed, k, inventory):
    parent = root / "fits" / f"n{seed}_k{k}"
    done = complete(parent)
    if done:
        return done
    xs, ys, coverage = [], [], []
    started = time.perf_counter()
    for case_id in inventory["train_closed_cases"]:
        _, raw, w0, wd, data, drive, _, _ = original_old_record(source, case_id)
        op = operators(w0, wd, raw["module_labels"], raw["neuron_types"], k)
        x, y = training_rows(data, drive, op, WINDOWS)
        xs.append(x)
        ys.append(y)
        coverage.append({"case_id": case_id, "rows": len(x), "dense_windows": len(data["dense_spikes"])})
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise FloatingPointError("Invalid fitting data")
    models = fit_models(x, y, ALPHAS)
    saved, diagnostics = {}, []
    for i, alpha in enumerate(ALPHAS):
        model = models[alpha]
        prediction = x @ model["affine"] + model["bias"]
        diagnostics.append({"alpha": alpha, "teacher_row_target_mae": float(np.abs(prediction - y).mean())})
        saved.update({f"a{i}__{name}": value for name, value in model.items()})
    return save_unit(parent, {"fit.json": {"network_seed": seed, "hidden": k, "rows": len(x),
        "features": x.shape[1], "targets": y.shape[1], "cases": coverage, "alphas": ALPHAS,
        "x_sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
        "y_sha256": hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),
        "teacher_diagnostics_not_forecasting": diagnostics, "seconds": time.perf_counter() - started}}, saved)


def regression_from_fit(folder, alpha):
    z = arrays(folder)
    index = list(ALPHAS).index(float(alpha))
    prefix = f"a{index}__"
    return {key[len(prefix):]: value for key, value in z.items() if key.startswith(prefix)}


def select_unit(root, source, seed, k, inventory, fit):
    parent = root / "selections" / f"n{seed}_k{k}"
    done = complete(parent)
    if done:
        return done
    rows, saved, scores = [], {}, []
    for ai, alpha in enumerate(ALPHAS):
        model = regression_from_fit(fit, alpha)
        block_mae, block_action = [], []
        for block, case_ids in inventory["validation"].items():
            metrics = []
            for j, case_id in enumerate(case_ids):
                _, raw, w0, wd, data, _, initial, env = original_old_record(source, case_id)
                op = operators(w0, wd, raw["module_labels"], raw["neuron_types"], k)
                pred, runtime = rollout(op, model, initial, source.encoder, env, "fixed_input", data["observations"])
                m = neural_metrics(pred, data)
                metrics.append(m)
                rows.append({"alpha": alpha, "block": block, "case_id": case_id, **m, "runtime": runtime})
                for key in ("counts", "actions", "dense_spikes"):
                    saved[f"a{ai}__{block}__{j}__{key}"] = pred[key] if key != "dense_spikes" else pred[key][:, :, -2:]
            block_mae.append(float(np.mean([m["count_mae"] for m in metrics])))
            block_action.append(float(np.mean([m["action_error"] for m in metrics])))
        scores.append({"alpha": alpha, "mean_block_count_mae": float(np.mean(block_mae)),
                       "mean_block_action_error": float(np.mean(block_action)), "block_count_mae": block_mae})
    chosen = min(scores, key=lambda x: (x["mean_block_count_mae"], x["mean_block_action_error"], -x["alpha"]))
    return save_unit(parent, {"selection.json": {"network_seed": seed, "hidden": k, "fit": receipt(fit, root),
        "chosen_alpha": chosen["alpha"], "scores": scores, "details": rows,
        "selection_uses_new_test_truth": False}}, saved)


def closed_diagnostics(root, source, seed, k, inventory, fit, selection):
    parent = root / "closed_diagnostics" / f"n{seed}_k{k}"
    done = complete(parent)
    if done:
        return done
    alpha = read(selection / "selection.json")["chosen_alpha"]
    model = regression_from_fit(fit, alpha)
    rows, saved = [], {}
    for j, case_id in enumerate(inventory["closed_diagnostics"]):
        _, raw, w0, wd, data, _, initial, env = original_old_record(source, case_id)
        op = operators(w0, wd, raw["module_labels"], raw["neuron_types"], k)
        pred, runtime = rollout(op, model, initial, source.encoder, env, "closed_loop")
        rows.append({"case_id": case_id, **neural_metrics(pred, data), "runtime": runtime,
            "remaining_steps_error": len(pred["actions"]) - len(data["actions"])})
        for key in ("counts", "actions", "dense_spikes"):
            saved[f"c{j}__{key}"] = pred[key] if key != "dense_spikes" else pred[key][:, :, -2:]
    return save_unit(parent, {"diagnostics.json": {"network_seed": seed, "hidden": k, "alpha": alpha,
        "used_for_further_selection": False, "rows": rows}}, saved)


def baseline_unit(root, source, seed, inventory):
    parent = root / "baselines" / str(seed)
    done = complete(parent)
    if done:
        return done
    x0, y0, xd, yd = [], [], [], []
    for case_id in inventory["train_closed_cases"]:
        case, raw, w0, wd, data, _, initial, env = original_old_record(source, case_id)
        snapshot = source.unit("snapshots/" + case["anchor_id"])
        previous = arrays(snapshot, "initial_state.npz")["previous_counts"]
        state, full = static_features(initial, previous, env, w0, wd, raw["module_labels"], raw["neuron_types"])
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        if case["deletion_count"] == 0:
            x0.append(state)
            y0.append([len(data["actions"]) / horizon])
        xd.append(full)
        yd.append([len(data["actions"]) / horizon])
    original = fit_models(np.asarray(x0), np.asarray(y0), [.1])[.1]
    deleted = fit_models(np.asarray(xd), np.asarray(yd), [.1])[.1]
    return save_unit(parent, {"baseline.json": {"original_training_cases": len(x0), "deleted_training_cases": len(xd),
        "alpha": .1, "original_features": len(x0[0]), "deleted_features": len(xd[0]),
        "features": "current state, past counts, clock; edited branch adds signed dose and two-step structural summaries"}},
        {**{"original__" + k: v for k, v in original.items()}, **{"deleted__" + k: v for k, v in deleted.items()}})


def develop(root, plan, limit=None):
    frozen = complete(root / "model_gate")
    if frozen is not None:
        for item in read(frozen / "models.json")["models"]:
            for name in ("fit", "selection", "closed_diagnostics", "baseline"):
                check_ref(root, item[name])
        return
    source = Sources()
    produced, models = 0, []
    for seed_text, inventory in plan["development"].items():
        seed = int(seed_text)
        baseline = baseline_unit(root, source, seed, inventory)
        for k in KS:
            existed = complete(root / "closed_diagnostics" / f"n{seed}_k{k}") is not None
            fit = fit_unit(root, source, seed, k, inventory)
            selected = select_unit(root, source, seed, k, inventory, fit)
            diagnostics = closed_diagnostics(root, source, seed, k, inventory, fit, selected)
            models.append({"network_seed": seed, "hidden": k, "fit": receipt(fit, root),
                "selection": receipt(selected, root), "closed_diagnostics": receipt(diagnostics, root),
                "baseline": receipt(baseline, root)})
            write_json(root / "progress.json", {"status": "developing", "models_complete": len(models),
                "models_planned": 12, "truth_completed": 0, "prediction_completed": 0, "updated_utc": now()})
            print(f"developed network {seed}, retained hidden {k}", flush=True)
            if not existed:
                produced += 1
            if limit is not None and produced >= limit and len(models) < 12:
                return
    if complete(root / "model_gate") is None:
        for inventory in plan["development"].values():
            case_ids = set(inventory["train_closed_cases"] + inventory["closed_diagnostics"])
            case_ids.update(c for block in inventory["validation"].values() for c in block)
            for case_id in sorted(case_ids):
                source.unit("branches/" + case_id)
        save_unit(root / "model_gate", {"models.json": {"passed": True, "models": models,
            "primary_hidden": 16, "new_test_truth_seen": False}, "source_verification.json": source.reverify()})
    write_json(root / "progress.json", {"status": "models_frozen", "models_complete": 12,
        "truth_completed": 0, "prediction_completed": 0, "updated_utc": now()})


def selected_model(root, seed, k):
    gate = complete(root / "model_gate")
    if gate is None:
        raise AssertionError("All candidate models must be frozen")
    item = next(m for m in read(gate / "models.json")["models"] if m["network_seed"] == seed and m["hidden"] == k)
    fit = check_ref(root, item["fit"])
    selection = check_ref(root, item["selection"])
    return regression_from_fit(fit, read(selection / "selection.json")["chosen_alpha"]), item
