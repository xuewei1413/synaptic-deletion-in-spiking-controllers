"""Independent S1-S9 checks; no actor, encoder fit or new trajectory."""

from ..e3d_fine_output.storage import np
from ..e6_state_restoration.review import environment_check

ATOL = 1e-12


def error(a, b):
    value = float(np.max(np.abs(a - b)))
    assert value <= ATOL, f"Equation residual {value} exceeds {ATOL}"
    return value


def command(n, op):
    j, direction, duration = op["index"], op["direction"], op["duration"]
    assert type(j) is int and 0 <= j <= 32 and op["increment"] == j / 40. and op["active_ticks"] == 3
    assert (not j and direction is None and duration == 1 and op["arm"] == "sham") or (j and direction in (0, 1) and duration in (1, 3) and op["arm"] == "voltage")
    q = np.zeros((n, 20, 2))
    if j:
        q[:min(n, duration), :3, direction] = j / 40.
        q[:min(n, duration), :3, 1 - direction] = -j / 40.
    return q


def previous_v(data, n=None):
    n = len(data["actions"]) if n is None else n
    return np.concatenate((data["start_v"][:n, None], data["dense_v_post"][:n, :-1]), axis=1)


def previous_s(data, n=None):
    n = len(data["actions"]) if n is None else n
    s = np.zeros_like(data["dense_spikes"][:n], dtype=float)
    s[:, 1:] = data["dense_spikes"][:n, :-1]
    return s


def events(data):
    s = data["dense_spikes"]
    assert np.isfinite(data["dense_v_pre"]).all() and np.isfinite(data["dense_v_post"]).all()
    np.testing.assert_array_equal(s, data["dense_v_pre"] >= .4)
    np.testing.assert_array_equal(data["dense_v_post"], np.where(s, 0., data["dense_v_pre"]))
    np.testing.assert_array_equal(data["counts"], s.sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    np.testing.assert_array_equal(data["window_final_v"], data["dense_v_post"][:, -1])
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])


def encoded(encoder, observations):
    return np.asarray([encoder.encode(o) * 1. / 5. for o in observations])


def full_absolute(data, w, encoder, initial, env, op):
    n = len(data["actions"])
    assert data["dense_spikes"].shape == (n, 20, 128) and n > 0
    np.testing.assert_array_equal(data["start_v"][0], initial)
    events(data)
    q = command(n, op)
    np.testing.assert_array_equal(q, data["output_delta"])
    np.testing.assert_array_equal(q, data["requested_delta"])
    drive = encoded(encoder, data["observations"])
    syn = previous_s(data) @ w.T
    syn_error = error(syn, data["dense_synaptic"])
    predicted = .8 * previous_v(data) + syn
    predicted[:, :, :8] += drive[:, None]
    predicted[:, :, -2:] += q
    voltage_error = error(predicted, data["dense_v_pre"])
    physics = environment_check(data, env)
    return {"synaptic_residual": syn_error, "voltage_residual": voltage_error, "environment": physics}, drive


def difference_forms(data, reference, wd, w0, drive_d, drive_0, qd, q0):
    n = min(len(data["actions"]), len(reference["actions"]))
    pd, p0 = previous_s(data, n), previous_s(reference, n)
    ds = pd - p0
    dv = previous_v(data, n) - previous_v(reference, n)
    e = w0 - wd
    db, dq = np.zeros_like(dv), np.zeros_like(dv)
    db[:, :, :8] = (drive_d[:n] - drive_0[:n])[:, None]
    dq[:, :, -2:] = qd[:n] - q0[:n]
    target = data["dense_v_pre"][:n] - reference["dense_v_pre"][:n]
    first = .8 * dv - p0 @ e.T + ds @ wd.T + db + dq
    second = .8 * dv + ds @ w0.T - pd @ e.T + db + dq
    e1, e2 = error(first, target), error(second, target)
    equivalent = error(first, second)
    spike_delta = data["dense_spikes"][:n].astype(float) - reference["dense_spikes"][:n].astype(float)
    reset = (1 - data["dense_spikes"][:n]) * target - spike_delta * reference["dense_v_pre"][:n]
    reset_error = error(reset, data["dense_v_post"][:n] - reference["dense_v_post"][:n])
    return {"common_windows": n, "unpaired_tail_windows": len(data["actions"]) - n,
        "S1_residual": e1, "S2_residual": e2, "equivalence_residual": equivalent, "S3_reset_residual": reset_error,
        "delta_b_peak": float(np.abs(db).max()), "delta_q_peak": float(np.abs(dq).max()),
        "residual_if_delta_b_omitted": float(np.abs(first - db - target).max()),
        "residual_if_delta_q_omitted": float(np.abs(first - dq - target).max())}


def affine_prefix(data, base, incoming, op):
    alpha = op["increment"]
    if not alpha:
        return {"tested": False, "reason": "zero operation"}
    where = np.argwhere(data["dense_spikes"] != base["dense_spikes"])
    end = int(where[0, 0] * 20 + where[0, 1]) if len(where) else 399
    a, b = data["start_v"][0].copy(), np.zeros(2)
    unit = command(20, op) / alpha
    maximum, mismatches, steps = 0., 0, 0
    candidate = None
    for k in range(end + 1):
        wi, ti = divmod(k, 20)
        a = .8 * a + incoming[wi, ti]
        b = .8 * b + unit[wi, ti]
        predicted = a + b * alpha
        actual = data["dense_v_pre"][wi, ti]
        maximum = max(maximum, error(predicted, actual))
        sides = (predicted >= .4) != data["dense_spikes"][wi, ti]
        if sides.any():
            assert np.max(np.abs(predicted[sides] - .4)) <= ATOL
            assert np.max(np.abs(actual[sides] - .4)) <= ATOL
            mismatches += int(sides.sum())
        steps += 1
        if len(where) and k == end:
            ch = int(where[0, 2])
            candidate = {"window": wi + 1, "tick": ti + 1, "output": ch,
                "A": float(a[ch]), "B": float(b[ch]), "alpha": alpha,
                "conditional_root": float((.4 - a[ch]) / b[ch]) if b[ch] else None,
                "actual_spike": bool(data["dense_spikes"][wi, ti, ch]),
                "reference_spike": bool(base["dense_spikes"][wi, ti, ch])}
        fired = base["dense_spikes"][wi, ti]
        a = np.where(fired, 0., a)
        b = np.where(fired, 0., b)
    return {"tested": True, "valid_prefix_internal_steps": steps, "affine_residual": maximum,
        "floating_threshold_side_disagreements": mismatches, "first_event_candidate": candidate,
        "history_not_extended_after_first_event_difference": True}


def scan_equations(data, base, op):
    events(data)
    q = command(20, op)
    np.testing.assert_array_equal(q, data["output_delta"])
    absolute = error(.8 * previous_v(data) + base["incoming"] + q, data["dense_v_pre"])
    delta_u = data["dense_v_pre"] - base["dense_v_pre"]
    residual = error(.8 * (previous_v(data) - previous_v(base)) + q, delta_u)
    delta_s = data["dense_spikes"].astype(float) - base["dense_spikes"].astype(float)
    reset = (1 - data["dense_spikes"]) * delta_u - delta_s * base["dense_v_pre"]
    reset_residual = error(reset, data["dense_v_post"] - base["dense_v_post"])
    return {"passed": True, "windows": 20, "internal_steps": 400, "absolute_residual": absolute,
        "S1_output_delta_residual": residual, "S3_reset_residual": reset_residual,
        "affine": affine_prefix(data, base, base["incoming"], op)}


def membership(data, baseline, env, op):
    n = len(data["actions"])
    h = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
    p, states = env["parameters"], data["environment_state_after"]
    outside = (np.abs(states[:, 0]) > p["x_threshold"]) | (np.abs(states[:, 2]) > p["theta_threshold_radians"])
    np.testing.assert_array_equal(outside, data["terminated"])
    assert n <= h and (n == h or outside[-1])
    safe = bool(n == h and not outside.any())
    baseline_safe = bool(len(baseline["actions"]) == h and not baseline["terminated"].any())
    return {"H": h, "T": n, "in_measured_tolerance_set": safe, "baseline_in_set": baseline_safe,
        "new_failure": bool(baseline_safe and not safe), "operation_loss": (len(baseline["actions"]) - n) / h,
        "physical_end_at_time_limit": bool(n == h and outside[-1]),
        "release_followup_observed": bool(n > op["duration"]) if op["index"] else None,
        "label_consistency_not_prediction_accuracy": True}
