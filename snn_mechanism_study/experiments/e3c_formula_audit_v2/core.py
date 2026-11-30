"""Recorded-state identities, not a controller or a trajectory generator."""

import numpy as np

TOL = 1e-12
GROUPS = (slice(0, 8), slice(8, 126), slice(126, 128))
TERMS = ("history", "direct_deleted", "redistributed", "input_feedback", "reset_difference")
STATS = ("positive_sum", "negative_sum", "absolute_sum", "rms", "absolute_max")


def fixed_weights(adjacency, neuron_types):
    sign = neuron_types.astype(float).copy()
    sign[:8] = np.where(sign[:8] == 0, 1., sign[:8])
    return adjacency.astype(float) * sign[None, :] * .6


def residual(value):
    a = np.abs(np.asarray(value, dtype=float)).ravel()
    if not np.isfinite(a).all() or not a.size:
        raise ValueError("Empty or nonfinite residual")
    q = np.quantile(a, [0.5, 0.95, 0.99, 1])
    return dict(zip(("p50", "p95", "p99", "max"), map(float, q)))


def previous_states(data, n=None):
    n = len(data["dense_spikes"]) if n is None else n
    s = data["dense_spikes"][:n].astype(float)
    p = np.zeros_like(s)
    p[:, 1:] = s[:, :-1]
    v = np.empty_like(data["dense_v_post"][:n])
    v[:, 0] = data["start_v"][:n]
    v[:, 1:] = data["dense_v_post"][:n, :-1]
    return v, p


def input_drive(observations, encoder):
    drive = np.zeros((len(observations), 1, 128))
    drive[:, 0, :8] = np.asarray([encoder.encode(o) * 1.0 / 5.0 for o in observations])
    return drive


def native_audit(data, weights, drive, initial_v, mode, anchor_step):
    n, d = len(data["actions"]), len(data["dense_spikes"])
    if not (n >= d > 0 and data["dense_spikes"].shape == (d, 20, 128)):
        raise AssertionError("Invalid recording extent")
    checks = {}

    def require(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError("Native check failed: " + name)

    for name, a in data.items():
        if np.issubdtype(a.dtype, np.number):
            require("finite_" + name, np.isfinite(a).all())
    count = data["counts"]
    require("integer_counts", np.array_equal(count, np.round(count)) and
            np.all((count >= 0) & (count <= 20)))
    require("native_action_ties_zero", np.array_equal(np.argmax(count[:, -2:], axis=1), data["actions"]))
    require("initial_voltage", np.array_equal(data["start_v"][0], initial_v))
    require("window_voltage_carry", np.array_equal(data["start_v"][1:], data["window_final_v"][:-1]))
    require("phase_boundary_spikes_zero", not np.any(data["phase_previous_spikes"][:, 0]))
    require("phase_boundary_counts_zero", not np.any(data["phase_prefix_counts"][:, 0]))
    require("phase_boundary_voltage", np.array_equal(data["phase_v"][:, 0], data["start_v"]))
    spikes = data["dense_spikes"]
    pre = data["dense_v_pre"]
    require("native_threshold_exact", np.array_equal(pre >= 0.4, spikes))
    require("hard_reset_exact", np.array_equal(np.where(spikes, 0.0, pre), data["dense_v_post"]))
    require("dense_counts_prefix", np.array_equal(np.cumsum(spikes, axis=1), data["dense_counts_after"]))
    require("dense_counts_final", np.array_equal(spikes.sum(axis=1), count[:d]))
    require("dense_final_voltage", np.array_equal(data["dense_v_post"][:, -1], data["window_final_v"][:d]))
    vprev, sprev = previous_states(data)
    native_pre = vprev * 0.8
    native_pre += data["dense_synaptic"]
    native_pre[:, :, :8] += drive[:d, :, :8]
    errors = {
        "synaptic_from_recorded_previous_spikes": residual(sprev @ weights.T - data["dense_synaptic"]),
        "native_pre_voltage": residual(native_pre - pre),
    }
    for name, value in errors.items():
        require(name + "_within_tolerance", value["max"] <= TOL)
    if mode == "fixed_input":
        require("six_fixed_windows", n == d == 6)
    elif mode == "closed_loop":
        require("dense_prefix_100", d == min(n, 100))
        require("environment_continuity", np.array_equal(data["environment_states"][1:], data["environment_state_after"][:-1]))
        require("observation_continuity", np.array_equal(data["observations"][1:], data["next_observations"][:-1]))
        require("elapsed_clock", np.array_equal(data["elapsed_steps"], np.arange(anchor_step, anchor_step + n)))
        require("unit_rewards", np.all(data["rewards"] == 1))
        require("no_post_end_rows", not np.any(data["terminated"][:-1] | data["truncated"][:-1]))
        require("physical_or_time_end", bool(data["terminated"][-1] or data["truncated"][-1]))
        require("time_limit", bool(data["truncated"][-1]) == (anchor_step + n == 500))
    else:
        raise ValueError("Unknown mode")
    near = np.argwhere(np.abs(pre - 0.4) <= TOL)
    return {"passed": True, "windows": n, "dense_windows": d,
            "checked_neuron_ticks": int(pre.size), "checks": checks, "residuals": errors,
            "near_threshold_count": len(near),
            "near_threshold_examples": [{"window": int(w + 1), "tick": int(t + 1),
                "neuron": int(k), "u": float(pre[w, t, k]), "spike": bool(spikes[w, t, k])}
                for w, t, k in near[:16]]}


def decomposition(base, treated, w0, wd, drive0, drive_d):
    n = min(len(base["dense_spikes"]), len(treated["dense_spikes"]))
    v0, s0prev = previous_states(base, n)
    vd, sdprev = previous_states(treated, n)
    u0, ud = base["dense_v_pre"][:n], treated["dense_v_pre"][:n]
    s0 = base["dense_spikes"][:n].astype(float)
    sd = treated["dense_spikes"][:n].astype(float)
    du, ds = ud - u0, sd - s0
    h = 0.8 * (vd - v0)
    j = -(s0prev @ (w0 - wd).T)
    p = (sdprev - s0prev) @ wd.T
    b = np.broadcast_to(drive_d[:n] - drive0[:n], du.shape).copy()
    reset = sd * ud - s0 * u0
    summed = h + j + p + b
    post_diff = treated["dense_v_post"][:n] - base["dense_v_post"][:n]
    errors = {"pre_difference": residual(du - summed),
              "synaptic_difference": residual(treated["dense_synaptic"][:n] - base["dense_synaptic"][:n] - (j + p)),
              "reset_difference": residual(post_diff - (du - reset)),
              "hard_reset_identity": residual(post_diff - ((1 - sd) * du - ds * u0))}
    if any(v["max"] > TOL for v in errors.values()):
        raise AssertionError("Difference identity exceeds tolerance: " + str(errors))
    # Grouped floating sums are diagnostics; recorded native thresholds remain authoritative.
    regrouped = u0 + summed
    mismatch = (regrouped >= 0.4) != (ud >= 0.4)
    if np.any(mismatch & (np.abs(ud - 0.4) > TOL)):
        raise AssertionError("Regrouped threshold mismatch away from floating boundary")
    bad = np.argwhere(mismatch)
    diagnostics = [{"window": int(w + 1), "tick": int(t + 1), "neuron": int(k),
                    "native_u": float(ud[w, t, k]), "regrouped_u": float(regrouped[w, t, k]),
                    "native_spike": bool(sd[w, t, k])} for w, t, k in bad[:16]]
    return (h, j, p, b, reset), errors, {"count": int(mismatch.sum()), "examples": diagnostics}


def term_statistics(terms):
    out = np.empty((terms[0].shape[0], 3, len(terms), len(STATS)))
    for i, a in enumerate(terms):
        for g, group in enumerate(GROUPS):
            x = a[:, :, group]
            out[:, g, i] = np.stack((np.maximum(x, 0).sum((1, 2)),
                np.minimum(x, 0).sum((1, 2)), np.abs(x).sum((1, 2)),
                np.sqrt(np.mean(x * x, axis=(1, 2))), np.max(np.abs(x), axis=(1, 2))), axis=-1)
    return out


def first_event(mask):
    found = np.argwhere(mask)
    if not len(found):
        return None
    a = found[0]
    result = {"window": int(a[0] + 1)}
    if len(a) >= 2:
        result["tick"] = int(a[1] + 1)
    if len(a) >= 3:
        result["neuron"] = int(a[2])
    return result


def pair_audit(base, treated, w0, wd, drive0, drive_d, mode):
    terms, errors, threshold_diagnostic = decomposition(base, treated, w0, wd, drive0, drive_d)
    h, j, p, b, reset = terms
    n = h.shape[0]
    u0, ud = base["dense_v_pre"][:n], treated["dense_v_pre"][:n]
    ds = treated["dense_spikes"][:n].astype(int) - base["dense_spikes"][:n].astype(int)
    syn = treated["dense_synaptic"][:n] - base["dense_synaptic"][:n]
    events = {
        "direct_input": first_event(np.abs(j) > TOL),
        "hidden_pre_voltage": first_event(np.abs(ud[:, :, 8:126] - u0[:, :, 8:126]) > TOL),
        "hidden_spike": first_event(ds[:, :, 8:126] != 0),
        "output_net_input": first_event(np.abs(syn[:, :, -2:]) > TOL),
        "output_spike": first_event(ds[:, :, -2:] != 0),
        "input_feedback": first_event(np.abs(b) > TOL),
    }
    for key in ("hidden_pre_voltage", "hidden_spike"):
        if events[key]:
            events[key]["neuron"] += 8
    for key in ("output_net_input", "output_spike"):
        if events[key]:
            events[key]["neuron"] += 126
    common = min(len(base["actions"]), len(treated["actions"]))
    c0, cd = base["counts"][:common, -2:], treated["counts"][:common, -2:]
    dc = cd - c0
    m0, md = c0[:, 1] - c0[:, 0], cd[:, 1] - cd[:, 0]
    np.testing.assert_array_equal(base["actions"][:common], (m0 > 0).astype(int))
    np.testing.assert_array_equal(treated["actions"][:common], (md > 0).astype(int))
    events["output_count"] = first_event(np.any(dc != 0, axis=1))
    events["action"] = first_event(treated["actions"][:common] != base["actions"][:common])
    if mode == "fixed_input":
        np.testing.assert_array_equal(treated["observations"], base["observations"])
        if np.any(b):
            raise AssertionError("Fixed input feedback must be zero")
    else:
        # Equal action prefixes must produce equal observations and environment transitions.
        a = events["action"]
        prefix = common if a is None else a["window"] - 1
        np.testing.assert_array_equal(treated["observations"][:prefix + (a is not None)], base["observations"][:prefix + (a is not None)])
        np.testing.assert_array_equal(treated["environment_state_after"][:prefix], base["environment_state_after"][:prefix])
        if a is None:
            if len(base["actions"]) != len(treated["actions"]):
                raise AssertionError("Same actions but different branch length")
        if events["input_feedback"] and (a is None or events["input_feedback"]["window"] <= a["window"]):
            raise AssertionError("Input feedback precedes action divergence")
    raw_first = first_event(ud != u0)
    first = events["hidden_spike"]
    example = None
    if first:
        w, t, k = first["window"] - 1, first["tick"] - 1, first["neuron"]
        example = dict(first, original_u=float(u0[w, t, k]), deleted_u=float(ud[w, t, k]),
            original_margin=float(u0[w, t, k] - .4), delta_u=float(ud[w, t, k] - u0[w, t, k]),
            original_spike=bool(base["dense_spikes"][w, t, k]), deleted_spike=bool(treated["dense_spikes"][w, t, k]),
            **{name: float(value[w, t, k]) for name, value in zip(TERMS, terms)})
    absolute_parts = sum(np.abs(x) for x in terms[:4])
    cancellation = absolute_parts - np.abs(sum(terms[:4]))
    result = {"passed": True, "mode": mode, "common_windows": common,
        "common_dense_windows": n, "compared_neuron_ticks": int(h.size), "residuals": errors,
        "regrouped_threshold_diagnostic": threshold_diagnostic, "events": events,
        "first_raw_pre_difference": raw_first, "first_hidden_spike_detail": example,
        "output_count_changed": bool(np.any(dc)), "action_changed": events["action"] is not None,
        "output_count_changed_first6": bool(np.any(dc[:6])),
        "action_changed_first6": bool(np.any(treated["actions"][:min(common, 6)] != base["actions"][:min(common, 6)])),
        "cancellation_absolute_mass": float(cancellation.sum()),
        "total_term_absolute_mass": float(absolute_parts.sum()),
        "post_reset_difference_absolute_mass": float(np.abs(treated["dense_v_post"][:n] - base["dense_v_post"][:n]).sum()),
        "physical_termination_original": bool(np.any(base.get("terminated", np.array([False])))),
        "physical_termination_deleted": bool(np.any(treated.get("terminated", np.array([False])))),
        "original_windows": len(base["actions"]), "deleted_windows": len(treated["actions"]),
        "remaining_step_loss": len(base["actions"]) - len(treated["actions"]) if mode == "closed_loop" else None,
        "D100_step_loss": min(100, len(base["actions"])) - min(100, len(treated["actions"])) if mode == "closed_loop" else None}
    arrays = {"term_statistics": term_statistics(terms),
        "output_pre_difference": ud[:, :, -2:] - u0[:, :, -2:],
        "output_spike_difference": ds[:, :, -2:].astype(np.int8),
        "output_net_input_difference": syn[:, :, -2:],
        "output_count_original": c0, "output_count_deleted": cd,
        "margin_original_n1_minus_n0": m0, "margin_deleted_n1_minus_n0": md,
        "action_original": base["actions"][:common], "action_deleted": treated["actions"][:common]}
    return result, arrays
