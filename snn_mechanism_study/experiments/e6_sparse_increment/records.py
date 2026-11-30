"""Prediction has no interface for perturbed future recordings."""

import time
import numpy as np
from snn_mechanism_study.experiments.e2_m1.environment import clone
from .model import SparseIncrement


def rollout(w0, wd, initial_v, encoder, environment, mode, hidden, remember_events=True, replay=None):
    if mode not in ("fixed_input", "closed_loop"):
        raise ValueError("Unknown mode")
    if (mode == "closed_loop" and replay is not None) or (mode == "fixed_input" and replay is None):
        raise ValueError("Future observations are allowed only as predefined fixed stimuli")
    model = SparseIncrement(w0, wd, initial_v, hidden, remember_events)
    env, obs = clone(environment) if mode == "closed_loop" else (None, None)
    horizon = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"]
    rows = {k: [] for k in ("observations", "start_v", "actions", "counts", "terminated", "truncated",
        "environment_state_after", "dense_v_pre", "dense_v_post", "dense_spikes", "reference_pre",
        "reference_post", "reference_spikes", "correction_mask", "propagated_events", "affected_targets", "discarded_max")}
    started = time.perf_counter()
    try:
        for j in range(horizon if env is not None else len(replay)):
            current = obs.copy() if env is not None else np.asarray(replay[j]).copy()
            start = model.rv.copy()
            start[model.indices] = model.values
            action, counts, trace = model.forward(encoder.encode(current) * 1.0 / 5.0)
            for k, v in (("observations", current), ("start_v", start), ("actions", action), ("counts", counts)):
                rows[k].append(np.array(v, copy=True))
            for k, v in trace.items():
                rows[k].append(v)
            if env is not None:
                obs, _, terminated, truncated, _ = env.step(action)
                rows["environment_state_after"].append(np.asarray(env.unwrapped.state).copy())
                rows["terminated"].append(terminated)
                rows["truncated"].append(truncated)
                if terminated or truncated:
                    break
    finally:
        if env is not None:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    stats = {**model.stats, "seconds_with_dense_diagnostics_and_recording": time.perf_counter() - started,
        "windows": len(data["actions"]), "hidden_budget": hidden, "remember_events": remember_events,
        "reference_state_scalars": 256, "initial_voltage_measurements": 128,
        "physical_termination": bool(np.any(data["terminated"])), "time_limit": bool(np.any(data["truncated"])),
        "future_true_state_reads": 0, "fitted_parameters": 0,
        "memory_note": "Dense transient arrays and weight matrices remain; this is not total K-state reduction"}
    return data, stats


def events(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    tp = int(np.count_nonzero((pred != 0) & (pred == true)))
    fp = int(np.count_nonzero((pred != 0) & (pred != true)))
    fn = int(np.count_nonzero((true != 0) & (pred != true)))
    return {"tp": tp, "fp": fp, "fn": fn, "true": int(np.count_nonzero(true)),
        "predicted": int(np.count_nonzero(pred))}


def event_rates(item):
    tp, fp, fn = (item[k] for k in ("tp", "fp", "fn"))
    return {**item, "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def adjacent_matches(pred, true):
    p, t = pred.reshape((-1, pred.shape[-1])), true.reshape((-1, true.shape[-1]))
    matched = 0
    for node in range(p.shape[1]):
        for sign in (-1, 1):
            a, b = np.flatnonzero(p[:, node] == sign), np.flatnonzero(t[:, node] == sign)
            i = j = 0
            while i < len(a) and j < len(b):
                if abs(a[i] - b[j]) <= 1:
                    matched += 1
                    i, j = i + 1, j + 1
                elif a[i] < b[j]:
                    i += 1
                else:
                    j += 1
    return matched


def metrics(pred, truth, base):
    n = min(len(pred["actions"]), len(truth["actions"]))
    common = min(n, len(base["actions"]))
    true_common = min(len(truth["actions"]), len(base["actions"]))
    true_delta = truth["dense_spikes"][:true_common].astype(np.int8) - base["dense_spikes"][:true_common].astype(np.int8)
    pred_delta = pred["dense_spikes"][:common].astype(np.int8) - base["dense_spikes"][:common].astype(np.int8)
    out = {"common_windows": n, "predicted_windows": len(pred["actions"]), "true_windows": len(truth["actions"]),
        "action_error": float(np.mean(pred["actions"][:n] != truth["actions"][:n])),
        "count_mae": float(np.abs(pred["counts"][:n, -2:] - truth["counts"][:n, -2:]).mean()),
        "output_pre_mae": float(np.abs(pred["dense_v_pre"][:n, :, -2:] - truth["dense_v_pre"][:n, :, -2:]).mean()),
        "missing_windows": max(0, len(truth["actions"]) - len(pred["actions"])),
        "predicted_physical_end": bool(np.any(pred["terminated"])), "true_physical_end": bool(np.any(truth["terminated"]))}
    for name, sl in (("output", slice(126, 128)), ("hidden", slice(8, 126))):
        score = events(pred_delta[:, :, sl], true_delta[:common, :, sl])
        missing = int(np.count_nonzero(true_delta[common:, :, sl]))
        score["fn"] += missing
        score["true"] += missing
        out[name + "_events"] = event_rates(score)
        if name == "output":
            out["output_events_one_tick_matches"] = adjacent_matches(pred_delta[:, :, sl], true_delta[:common, :, sl])
    a, b = np.argwhere(pred_delta[:, :, -2:] != 0), np.argwhere(true_delta[:, :, -2:] != 0)
    out["first_output_event_pred"] = a[0].tolist() if len(a) else None
    out["first_output_event_true"] = b[0].tolist() if len(b) else None
    out["first_event_coordinates"] = "zero-based window,tick,output index"
    bad = np.argwhere(pred["dense_spikes"][:n] != truth["dense_spikes"][:n])
    if len(bad):
        w, tick, node = map(int, bad[0])
        out["first_spike_error"] = {"window": w + 1, "tick": tick + 1, "neuron": node,
            "predicted_pre": float(pred["dense_v_pre"][w, tick, node]),
            "true_pre": float(truth["dense_v_pre"][w, tick, node]),
            "discarded_max_previous_tick": float(pred["discarded_max"][w, tick - 1] if tick else pred["discarded_max"][w - 1, -1] if w else 0)}
    else:
        out["first_spike_error"] = None
    return out


def check_prediction(data, w0, wd, initial_v, encoder, hidden, remember_events):
    np.testing.assert_array_equal(data["dense_v_pre"] >= .4, data["dense_spikes"])
    np.testing.assert_array_equal(np.where(data["dense_spikes"], 0., data["dense_v_pre"]), data["dense_v_post"])
    np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    np.testing.assert_array_equal(data["reference_pre"] >= .4, data["reference_spikes"])
    np.testing.assert_array_equal(np.where(data["reference_spikes"], 0., data["reference_pre"]), data["reference_post"])
    full, previous_reference = initial_v.copy(), initial_v.copy()
    residual = 0.
    for w in range(len(data["actions"])):
        np.testing.assert_array_equal(data["start_v"][w], full)
        drive = encoder.encode(data["observations"][w]) * 1.0 / 5.0
        previous_spikes, reference_spikes = np.zeros(128), np.zeros(128)
        for t in range(20):
            expected = .8 * full
            expected += wd @ previous_spikes if previous_spikes.any() else np.zeros(128)
            expected[:8] += drive
            np.testing.assert_array_equal(expected, data["dense_v_pre"][w, t])
            ref_expected = .8 * previous_reference
            ref_expected += w0 @ reference_spikes if reference_spikes.any() else np.zeros(128)
            ref_expected[:8] += drive
            np.testing.assert_array_equal(ref_expected, data["reference_pre"][w, t])
            current_ref = data["reference_post"][w, t]
            post, mask = data["dense_v_post"][w, t], data["correction_mask"][w, t]
            delta = post - current_ref
            pool = np.flatnonzero(delta[8:126] != 0) + 8
            keep = pool[np.lexsort((pool, -np.abs(delta[pool])))[:hidden]]
            expected_mask = np.zeros(128, bool)
            expected_mask[keep] = True
            interfaces = np.r_[np.arange(8), [126, 127]]
            expected_mask[interfaces] = delta[interfaces] != 0
            np.testing.assert_array_equal(expected_mask, mask)
            full = np.where(mask, post, current_ref)
            reference_spikes = data["reference_spikes"][w, t].astype(float)
            signed = data["dense_spikes"][w, t].astype(int) - reference_spikes.astype(int)
            if not remember_events:
                signed[~mask] = 0
            np.testing.assert_array_equal(signed, data["propagated_events"][w, t])
            previous_spikes = reference_spikes + signed
            previous_reference = current_ref
    if not all(np.isfinite(a).all() for a in data.values() if np.issubdtype(a.dtype, np.number)):
        raise AssertionError("Nonfinite saved prediction")
    return {"passed": True, "independent_reconstructed_ticks": int(len(data["actions"]) * 20),
        "native_arithmetic_max_error": residual}
