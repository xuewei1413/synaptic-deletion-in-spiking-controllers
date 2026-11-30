"""Paired state, readout and behavioral measurements, without fitted predictors."""

from snn_mechanism_study.experiments.e1_m1.common import np

GROUPS = {"input": slice(0, 8), "hidden": slice(8, 126), "output": slice(126, 128)}


def first_true(values):
    found = np.flatnonzero(values)
    return int(found[0]) + 1 if len(found) else None


def validate(data, ending, base, initial, anchor, mode):
    n, common = len(data["actions"]), min(len(data["actions"]), len(base["actions"]))
    if n < 1 or not ending["recorded"] or ending["windows"] != n:
        raise AssertionError("Invalid branch length/recording")
    for key, value in data.items():
        if value.dtype.kind in "fiu" and not np.isfinite(value).all():
            raise AssertionError("Non-finite branch array: " + key)
    if data["counts"].shape != (n, 128) or np.any(data["counts"] != np.floor(data["counts"])):
        raise AssertionError("Counts are not native integers")
    if np.any(data["counts"] < 0) or np.any(data["counts"] > 20):
        raise AssertionError("Counts outside window limits")
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    np.testing.assert_array_equal(data["start_v"][0], initial["v"])
    np.testing.assert_array_equal(data["phase_filters"][0, 0], initial["filters"])
    np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(data["dense_spikes"], axis=1).astype(np.uint8))
    dense = 6 if mode == "fixed_input" else min(100, n)
    if data["dense_spikes"].shape != (dense, 20, 128) or data["trace_sha256"].shape != (n, 4):
        raise AssertionError("Wrong recording coverage")
    np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"][:dense])
    np.testing.assert_array_equal(data["phase_prefix_counts"][:, 0], 0)
    np.testing.assert_array_equal(data["phase_previous_spikes"][:, 0], False)
    np.testing.assert_array_equal(data["phase_v"][:, 0], data["start_v"])
    if n > 1:
        np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
        np.testing.assert_array_equal(data["phase_filters"][1:, 0], data["window_final_filters"][:-1])
    first_action = first_true(data["actions"][:common] != base["actions"][:common])
    if mode == "fixed_input":
        if n != 6 or ending["environment_advanced"] or ending["y100"] is not None:
            raise AssertionError("Fixed-input branch interpreted as behavior")
        np.testing.assert_array_equal(data["observations"], base["observations"])
        for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"):
            np.testing.assert_array_equal(data[key][..., :8], base[key][..., :8])
    else:
        a = anchor["completed_environment_steps"]
        if not ending["environment_advanced"] or not (data["terminated"][-1] or data["truncated"][-1]):
            raise AssertionError("Closed-loop branch lacks native endpoint")
        if np.any(data["terminated"][:-1]) or np.any(data["truncated"][:-1]):
            raise AssertionError("Environment stepped after endpoint")
        np.testing.assert_array_equal(data["elapsed_steps"], np.arange(a, a + n))
        if ending["elapsed_steps_end"] != a + n or a + n > 500:
            raise AssertionError("Environment clock changed")
        if bool(data["truncated"][-1]) != (a + n == 500):
            raise AssertionError("Time-limit endpoint mismatch")
        if ending["y100"] != float(data["rewards"][:100].sum() / 100):
            raise AssertionError("Y100 does not match actual rewards")
        if ending["remaining_reward"] != float(data["rewards"].sum()):
            raise AssertionError("Remaining reward differs from actual rewards")
        np.testing.assert_array_equal(data["rewards"], np.ones(n))
        before = common if first_action is None else first_action - 1
        for key in ("observations", "environment_states", "elapsed_steps"):
            stop = min(common, before + 1)
            np.testing.assert_array_equal(data[key][:stop], base[key][:stop])
        for key in ("next_observations", "environment_state_after", "rewards", "terminated", "truncated"):
            np.testing.assert_array_equal(data[key][:before], base[key][:before])
        if first_action is None and n != len(base["actions"]):
            raise AssertionError("Endpoint diverged without an action difference")
    return {"passed": True, "windows": n, "common_surviving_windows": common,
            "dense_windows": dense, "native_integer_readout": True,
            "fixed_input_neurons_exact": mode == "fixed_input",
            "environment_prefix_before_action_divergence_exact": mode == "closed_loop",
            "first_action_difference_window_1based": first_action}


def filtered(spikes, initial):
    rates = initial.copy()
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))[:, None]
    rows = []
    for step in spikes:
        rates = decay * rates + (1 - decay) * step
        rows.append(rates.copy())
    return np.asarray(rows)


def measure(data, ending, base, base_ending, initial, anchor, mode):
    common = min(len(data["actions"]), len(base["actions"]))
    dense_n = min(len(data["dense_spikes"]), len(base["dense_spikes"]))
    spikes = data["dense_spikes"][:dense_n].reshape(-1, 128)
    original_spikes = base["dense_spikes"][:dense_n].reshape(-1, 128)
    curves = {"relative_internal_step_1based": np.arange(1, len(spikes) + 1)}
    metrics = {"mode": mode, "common_surviving_windows": common,
               "neural_comparison_windows": dense_n, "neural_comparison_internal_steps": len(spikes),
               "neural_condition": "same_input" if mode == "fixed_input" else "closed_loop_including_feedback",
               "first_action_difference_window_1based": first_true(data["actions"][:common] != base["actions"][:common]),
               "action_disagreement_fraction_common": float(np.mean(data["actions"][:common] != base["actions"][:common])),
               "action_disagreement_fraction_first100_common": float(np.mean(data["actions"][:min(common, 100)] != base["actions"][:min(common, 100)]))}
    rates = filtered(spikes, initial["filters"])
    original_rates = filtered(original_spikes, initial["filters"])
    for group, indices in GROUPS.items():
        spike_change = (spikes[:, indices] != original_spikes[:, indices]).mean(axis=1)
        curves[group + "_spike_disagreement"] = spike_change
        metrics[group + "_spike_disagreement_mean"] = float(spike_change.mean())
        metrics[group + "_spike_disagreement_peak"] = float(spike_change.max())
        metrics[group + "_first_spike_difference_internal_step_1based"] = first_true(spike_change > 0)
        for phase in ("pre", "post"):
            delta = (data["dense_v_" + phase][:dense_n] - base["dense_v_" + phase][:dense_n]).reshape(-1, 128)[:, indices]
            curve = np.sqrt(np.mean(delta ** 2, axis=1)) / 0.4
            curves[group + "_voltage_" + phase + "_rms_threshold_units"] = curve
            metrics[group + "_voltage_" + phase + "_mean"] = float(curve.mean())
            metrics[group + "_voltage_" + phase + "_peak"] = float(curve.max())
            metrics[group + "_first_voltage_" + phase + "_difference_internal_step_1based"] = first_true(np.any(np.abs(delta) > 1e-12, axis=1))
        for index, tau in enumerate((5, 20)):
            delta = rates[:, index, indices] - original_rates[:, index, indices]
            curve = np.sqrt(np.mean(delta ** 2, axis=1))
            key = group + f"_filter_tau{tau}_rms"
            curves[key] = curve
            metrics[key + "_mean"] = float(curve.mean())
            metrics[key + "_peak"] = float(curve.max())
        curves[group + "_window_spike_count_delta"] = (data["counts"][:common, indices] - base["counts"][:common, indices]).sum(axis=1)
        curves[group + "_window_saturated_fraction"] = np.mean(data["counts"][:, indices] == 20, axis=1)
    counts, base_counts = data["counts"][:, -2:], base["counts"][:, -2:]
    curves["output_counts"] = counts
    curves["baseline_output_counts"] = base_counts
    curves["output_count_delta_common"] = counts[:common] - base_counts[:common]
    curves["output_margin_count0_minus_count1"] = counts[:, 0] - counts[:, 1]
    curves["output_margin_delta_common"] = curves["output_margin_count0_minus_count1"][:common] - (base_counts[:common, 0] - base_counts[:common, 1])
    ties, base_ties = counts[:, 0] == counts[:, 1], base_counts[:, 0] == base_counts[:, 1]
    curves["output_tied"] = ties
    curves["output_all_zero"] = np.all(counts == 0, axis=1)
    metrics["output_tie_fraction"] = float(ties.mean())
    metrics["output_all_zero_fraction"] = float(curves["output_all_zero"].mean())
    metrics["output_count_abs_delta_common_mean"] = float(np.abs(counts[:common] - base_counts[:common]).mean())
    for label, mask in (("baseline_tied", base_ties[:common]), ("baseline_not_tied", ~base_ties[:common])):
        metrics[label + "_common_windows"] = int(mask.sum())
        metrics[label + "_action_disagreement_fraction"] = float(np.mean(data["actions"][:common][mask] != base["actions"][:common][mask])) if mask.any() else None
    if mode == "closed_loop":
        a = anchor["completed_environment_steps"]
        y, y0 = ending["y100"], base_ending["y100"]
        last = data["environment_state_after"][-1]
        causes = []
        if data["terminated"][-1]:
            if abs(last[0]) > 2.4:
                causes.append("cart_position_boundary")
            if abs(last[2]) > 12 * np.pi / 180:
                causes.append("pole_angle_boundary")
            if not causes:
                causes.append("unknown_native_termination")
        metrics.update(y100=y, baseline_y100=y0, d100=y0 - y,
                       reward_shortfall_first100=float(base["rewards"][:100].sum() - data["rewards"][:100].sum()),
                       remaining_reward=ending["remaining_reward"], baseline_remaining_reward=base_ending["remaining_reward"],
                       remaining_reward_normalized=ending["remaining_reward"] / (500 - a),
                       survival_steps_difference=len(data["actions"]) - len(base["actions"]),
                       terminated=bool(data["terminated"][-1]), truncated=bool(data["truncated"][-1]),
                       natural_failure_relative_step=len(data["actions"]) if data["terminated"][-1] else None,
                       natural_failure_causes=causes, endpoint_absolute_environment_step=a + len(data["actions"]))
    return metrics, curves
