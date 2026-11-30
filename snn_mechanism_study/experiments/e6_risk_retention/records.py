"""Forecasts only; source truths are unavailable through this interface."""

import time
import numpy as np
from snn_mechanism_study.experiments.e2_m1.environment import clone
from .model import RiskRetention, MODELS


def rollout(w0, wd, initial, encoder, environment, mode, variant, replay=None):
    if mode not in ("fixed_input", "closed_loop"):
        raise ValueError("Unknown mode")
    if (mode == "closed_loop" and replay is not None) or (mode == "fixed_input" and replay is None):
        raise ValueError("Only fixed stimuli may be supplied in advance")
    model = RiskRetention(w0, wd, initial, variant)
    env, obs = clone(environment) if mode == "closed_loop" else (None, None)
    horizon = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"]
    rows = {key: [] for key in ("observations", "start_v", "actions", "counts", "terminated",
                               "truncated", "environment_state_after")}
    started = time.perf_counter()
    try:
        for w in range(horizon if env is not None else len(replay)):
            current = obs.copy() if env is not None else np.asarray(replay[w]).copy()
            start = model.rv.copy()
            start[model.indices] = model.values
            action, counts, trace = model.forward(encoder.encode(current) * 1. / 5.)
            for key, value in (("observations", current), ("start_v", start), ("actions", action), ("counts", counts)):
                rows[key].append(np.array(value, copy=True))
            for key, value in trace.items():
                rows.setdefault(key, []).append(value)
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
    data = {key: np.asarray(value) for key, value in rows.items()}
    previous_reference_spikes = np.zeros_like(data["reference_spikes"])
    previous_reference_spikes[:, 1:] = data["reference_spikes"][:, :-1]
    assert model.stats["reference_matvecs"] == int(np.any(previous_reference_spikes, axis=2).sum())
    stats = {**model.stats, "variant": variant, "hidden_budget": MODELS[variant][0],
        "risk_capacity": MODELS[variant][1], "windows": len(data["actions"]),
        "seconds_with_dense_diagnostics_and_recording": time.perf_counter() - started,
        "physical_termination": bool(data["terminated"].any()),
        "time_limit": bool(data["truncated"].any()), "future_true_state_reads": 0,
        "fitted_parameters": 0, "reference_state_scalars": 256,
        "risk_is_voltage_or_strict_error_bound": False,
        "memory_note": "K voltage values plus separately counted risk values/indices; full reference, events, counts, matrices, diagnostics remain"}
    return data, stats


def check_prediction(data, w0, wd, initial, encoder, variant):
    """Independent Python ordering and recorded-state reconstruction, not a new rollout."""
    from collections import deque
    k, capacity, policy = MODELS[variant]
    dist = [129] * 128
    queue = deque([126, 127])
    dist[126] = dist[127] = 0
    while queue:
        target = queue.popleft()
        for source in range(128):
            if wd[target, source] and dist[source] == 129:
                dist[source] = dist[target] + 1
                queue.append(source)
    reach = np.array([1. / (1. + d) if d < 129 else 0. for d in dist])
    full, ref, risk = initial.copy(), initial.copy(), np.zeros(128)
    checked, max_residual = 0, 0.
    for w in range(len(data["actions"])):
        np.testing.assert_array_equal(data["start_v"][w], full)
        rs, sdprev = np.zeros(128), np.zeros(128)
        drive = encoder.encode(data["observations"][w]) / 5.
        for tick in range(20):
            u = .8 * full
            u += wd @ sdprev if sdprev.any() else np.zeros(128)
            u[:8] += drive
            ur = .8 * ref
            ur += w0 @ rs if rs.any() else np.zeros(128)
            ur[:8] += drive
            for name, value in (("dense_v_pre", u), ("reference_pre", ur), ("risk_before", risk)):
                np.testing.assert_array_equal(data[name][w, tick], value, err_msg=name)
            sd, sr = u >= .4, ur >= .4
            post, rp = np.where(sd, 0., u), np.where(sr, 0., ur)
            delta = post - rp
            for name, value in (("dense_v_post", post), ("reference_post", rp),
                                ("dense_spikes", sd), ("propagated_events", sd.astype(int) - sr.astype(int))):
                np.testing.assert_array_equal(data[name][w, tick], value)
            available = policy and tick < 19
            np.testing.assert_equal(data["probe_available"][w, tick], available)
            pk, pd, flip, score = np.zeros(128), np.zeros(128), np.zeros(128, bool), np.zeros(128)
            if available:
                current = wd @ sd.astype(float) if sd.any() else np.zeros(128)
                pk, pd = .8 * post, .8 * rp
                pk += current
                pd += current
                pk[:8] += drive
                pd[:8] += drive
                flip = (pk >= .4) != (pd >= .4)
            if policy:
                margin = np.abs(pk - .4) if available else np.zeros(128)
                score = .8 * (np.abs(delta) + risk) * reach / (.4 + margin)
            for name, value in (("probe_keep", pk), ("probe_drop", pd), ("flip_risk", flip), ("priority_score", score)):
                np.testing.assert_array_equal(data[name][w, tick], value)
            pool = [j for j in range(8, 126) if delta[j] != 0]
            order = sorted(pool, key=lambda j: (-int(flip[j]), -score[j], -abs(delta[j]), j))
            mask = np.zeros(128, bool)
            mask[order[:k]] = True
            for j in list(range(8)) + [126, 127]:
                mask[j] = delta[j] != 0
            np.testing.assert_array_equal(data["correction_mask"][w, tick], mask)
            discarded = np.where(mask, 0., delta)
            if capacity:
                updated = .8 * risk + np.abs(discarded)
                updated[:8], updated[126:] = 0., 0.
                risk_ids = sorted(np.flatnonzero(updated), key=lambda j: (-updated[j], j))[:capacity]
                risk = np.zeros(128)
                risk[risk_ids] = updated[risk_ids]
                rejected = updated.copy()
                rejected[risk_ids] = 0.
            else:
                risk, rejected = np.zeros(128), np.zeros(128)
            np.testing.assert_array_equal(data["risk_after"][w, tick], risk)
            np.testing.assert_equal(data["risk_rejected_max"][w, tick], rejected.max())
            np.testing.assert_equal(data["risk_rejected_entries"][w, tick], np.count_nonzero(rejected))
            e = .8 * (full - ref) - (w0 - wd) @ rs + wd @ (sdprev - rs)
            max_residual = max(max_residual, float(np.abs((u - ur) - e).max()))
            full, ref = np.where(mask, post, rp), rp
            rs, sdprev = sr.astype(float), sd.astype(float)
            checked += 1
    np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    assert max_residual <= 1e-12
    return {"passed": True, "reconstructed_ticks": checked, "formula_max_residual": max_residual}
