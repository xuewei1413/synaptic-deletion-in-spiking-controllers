"""Prediction and truth paths have separate interfaces and saved artifacts."""

import time
import numpy as np
from snn_mechanism_study.experiments.e2_m1.environment import clone
from snn_mechanism_study.experiments.e1_m1.dynamics import window as native_window
from .model import Reduced


def rollout(op, regression, initial_v, encoder, environment, mode, replay_inputs=None):
    if mode not in ("fixed_input", "closed_loop"):
        raise ValueError("Unknown prediction mode")
    if mode == "closed_loop" and replay_inputs is not None:
        raise ValueError("Closed-loop prediction forbids future observations")
    if mode == "fixed_input" and replay_inputs is None:
        raise ValueError("Fixed-input prediction requires predefined stimuli")
    ctrl = Reduced(op, regression, initial_v)
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    horizon = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"]
    windows = horizon if env is not None else len(replay_inputs)
    rows = {k: [] for k in ("observations", "counts", "actions", "dense_v_pre", "dense_v_post",
        "dense_spikes", "omitted_mean_v", "omitted_fraction", "environment_state_after", "terminated", "truncated")}
    started = time.perf_counter()
    try:
        for j in range(windows):
            obs = observation.copy() if env is not None else replay_inputs[j].copy()
            drive = encoder.encode(obs) * 1.0 / 5.0
            action, counts, trace = ctrl.forward(drive)
            rows["observations"].append(obs)
            rows["counts"].append(counts)
            rows["actions"].append(action)
            for key, tk in (("dense_v_pre", "pre"), ("dense_v_post", "post"), ("dense_spikes", "spikes"),
                            ("omitted_mean_v", "omitted_mean_v"), ("omitted_fraction", "omitted_fraction")):
                rows[key].append(trace[tk])
            if env is not None:
                observation, _, terminated, truncated, _ = env.step(action)
                rows["environment_state_after"].append(np.asarray(env.unwrapped.state).copy())
                rows["terminated"].append(terminated)
                rows["truncated"].append(truncated)
                if terminated or truncated:
                    break
    finally:
        if env is not None:
            env.close()
    result = {k: np.asarray(v) for k, v in rows.items()}
    return result, {"windows": len(result["actions"]), "seconds_kernel_and_in_memory_recording": time.perf_counter() - started,
        "mode": mode, "hidden": op["hidden"], "state_scalars": 2 * len(op["nodes"]) + 18,
        "initial_voltage_measurements": 128, "clipping_counts": ctrl.clips,
        "physical_termination": bool(np.any(result["terminated"])),
        "time_limit": bool(np.any(result["truncated"])), "future_true_state_reads": 0}


def native_truth(weights, initial_v, encoder, environment, mode, replay_inputs=None):
    if mode == "closed_loop" and replay_inputs is not None:
        raise ValueError("Truth closed loop cannot replay future stimuli")
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    horizon = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"]
    windows = horizon if env is not None else len(replay_inputs)
    v = initial_v.copy()
    rows = {k: [] for k in ("observations", "start_v", "counts", "actions", "window_final_v",
        "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after",
        "next_observations", "environment_states", "environment_state_after", "rewards", "terminated", "truncated")}
    started = time.perf_counter()
    try:
        for j in range(windows):
            obs = observation.copy() if env is not None else replay_inputs[j].copy()
            rows["observations"].append(obs)
            rows["start_v"].append(v.copy())
            if env is not None:
                rows["environment_states"].append(np.asarray(env.unwrapped.state).copy())
            action, counts, v, trace = native_window(weights, encoder, v, obs, record=True)
            for key, value in (("actions", action), ("counts", counts), ("window_final_v", v),
                ("dense_v_pre", trace["v_pre"]), ("dense_v_post", trace["v_post"]),
                ("dense_synaptic", trace["synaptic"]), ("dense_spikes", trace["spikes"]),
                ("dense_counts_after", np.cumsum(trace["spikes"], axis=0))):
                rows[key].append(np.array(value, copy=True))
            if env is not None:
                observation, reward, terminated, truncated, _ = env.step(action)
                for key, value in (("next_observations", observation), ("environment_state_after", np.asarray(env.unwrapped.state)),
                    ("rewards", reward), ("terminated", terminated), ("truncated", truncated)):
                    rows[key].append(np.array(value, copy=True))
                if terminated or truncated:
                    break
    finally:
        if env is not None:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    return data, {"windows": len(data["actions"]), "dense_windows": len(data["dense_spikes"]),
        "mode": mode, "seconds_kernel_and_in_memory_recording": time.perf_counter() - started,
        "physical_termination": bool(np.any(data["terminated"])), "time_limit": bool(np.any(data["truncated"]))}


def check_truth(data, w, initial_v, encoder, mode):
    n = len(data["actions"])
    for a in data.values():
        if np.issubdtype(a.dtype, np.number) and not np.isfinite(a).all():
            raise AssertionError("Nonfinite truth")
    spikes = data["dense_spikes"]
    np.testing.assert_array_equal(data["dense_v_pre"] >= .4, spikes)
    np.testing.assert_array_equal(np.where(spikes, 0, data["dense_v_pre"]), data["dense_v_post"])
    np.testing.assert_array_equal(np.cumsum(spikes, axis=1), data["dense_counts_after"])
    np.testing.assert_array_equal(spikes.sum(axis=1), data["counts"])
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    np.testing.assert_array_equal(data["start_v"][0], initial_v)
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    prev_s = np.concatenate((np.zeros((n, 1, 128)), spikes[:, :-1].astype(float)), axis=1)
    prev_v = np.concatenate((data["start_v"][:, None], data["dense_v_post"][:, :-1]), axis=1)
    expected = prev_v * .8 + data["dense_synaptic"]
    expected[:, :, :8] += np.asarray([encoder.encode(o) * 1.0 / 5.0 for o in data["observations"]])[:, None]
    np.testing.assert_array_equal(expected, data["dense_v_pre"])
    syn_error = float(np.max(np.abs(prev_s @ w.T - data["dense_synaptic"])))
    if syn_error > 1e-12:
        raise AssertionError("Truth synaptic mismatch")
    if mode == "closed_loop":
        if np.any(data["terminated"][:-1] | data["truncated"][:-1]) or not (data["terminated"][-1] or data["truncated"][-1]):
            raise AssertionError("Invalid episode termination")
        np.testing.assert_array_equal(data["environment_states"][1:], data["environment_state_after"][:-1])
    return {"passed": True, "windows": n, "dense_neuron_ticks": int(spikes.size),
        "native_pre_max_error": 0., "synaptic_max_error": syn_error}


def neural_metrics(pred, truth):
    n = min(len(pred["actions"]), len(truth["actions"]))
    if n < 1:
        raise AssertionError("No common prediction interval")
    count_p = pred["counts"][:n, -2:]
    count_t = truth["counts"][:n, -2:]
    margin_p, margin_t = count_p[:, 1] - count_p[:, 0], count_t[:, 1] - count_t[:, 0]
    dense_n = min(n, len(pred["dense_v_pre"]), len(truth["dense_v_pre"]))
    pv, tv = pred["dense_v_pre"][:dense_n, :, -2:], truth["dense_v_pre"][:dense_n, :, -2:]
    return {"common_windows": n, "prediction_windows": len(pred["actions"]), "truth_windows": len(truth["actions"]),
        "count_mae": float(np.abs(count_p - count_t).mean()),
        "count_pair_exact_fraction": float(np.all(count_p == count_t, axis=1).mean()),
        "margin_sign_error": float(np.mean(np.sign(margin_p) != np.sign(margin_t))),
        "action_error": float(np.mean(pred["actions"][:n] != truth["actions"][:n])),
        "common_dense_windows": dense_n, "output_pre_rmse": float(np.sqrt(np.mean((pv - tv) ** 2))),
        "output_spike_error": float(np.mean(pred["dense_spikes"][:dense_n, :, -2:] != truth["dense_spikes"][:dense_n, :, -2:])),
        "missing_truth_windows_due_to_predicted_end": max(0, len(truth["actions"]) - len(pred["actions"]))}


def signed_event_metrics(pred_delta, true_delta):
    active_p, active_t = pred_delta != 0, true_delta != 0
    tp = int(np.count_nonzero(active_p & active_t & (pred_delta == true_delta)))
    fp = int(np.count_nonzero(active_p & (pred_delta != true_delta)))
    fn = int(np.count_nonzero(active_t & (pred_delta != true_delta)))
    return {"true_signed_events": int(active_t.sum()), "predicted_signed_events": int(active_p.sum()),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None}
