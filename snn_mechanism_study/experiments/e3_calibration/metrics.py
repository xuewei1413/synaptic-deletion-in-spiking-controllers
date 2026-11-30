"""Integrity checks and descriptive response categories, with no behavior claim."""

from snn_mechanism_study.experiments.e1_m1.common import np

CORE = ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters",
        "dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after")


def check_and_measure(data, baseline, op):
    for name, array in data.items():
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite array: " + name)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(data["dense_spikes"], axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    np.testing.assert_array_equal(data["injection_tick"], [op["phase"]])
    actual, nominal = data["injection_actual_delta"][0], data["injection_nominal_delta"][0]
    np.testing.assert_array_equal(nominal[-2:], op["delta_output"])
    np.testing.assert_array_equal(nominal[:-2], 0)
    np.testing.assert_array_equal(actual[:-2], 0)
    error = float(np.max(np.abs(actual - nominal)))
    if error > 1e-12:
        raise ValueError("Injection error exceeds tolerance")
    np.testing.assert_allclose(data["injection_after"] - data["injection_before"], data["injection_actual_delta"], rtol=0, atol=0)
    np.testing.assert_array_equal(data["injection_after_leak"], data["injection_after"] * 0.8)
    np.testing.assert_allclose(np.linalg.norm(actual[-2:]), op["magnitude"], rtol=0, atol=1e-12)
    for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "dense_counts_after"):
        np.testing.assert_array_equal(data[key][..., :-2], baseline[key][..., :-2])
        np.testing.assert_array_equal(data[key][0, :op["phase"] - 1], baseline[key][0, :op["phase"] - 1])
    np.testing.assert_array_equal(data["observations"], baseline["observations"])
    if op["is_sham"]:
        for key in CORE:
            np.testing.assert_array_equal(data[key], baseline[key], err_msg="Original sham differs: " + key)
    spike, base_spike = data["dense_spikes"][..., -2:], baseline["dense_spikes"][..., -2:]
    counts, base_counts = data["counts"][:, -2:], baseline["counts"][:, -2:]
    changed_spike, changed_counts = bool(np.any(spike != base_spike)), bool(np.any(counts != base_counts))
    action_diff = data["actions"] != baseline["actions"]
    state = "A" if action_diff.any() else "C" if changed_counts else "S" if changed_spike else "0"
    first = np.flatnonzero(action_diff)
    tick = op["phase"] - 1
    post_delta = np.max(np.abs(data["dense_v_post"][..., -2:] - baseline["dense_v_post"][..., -2:]), axis=2).reshape(-1)
    recovered = next((i + 1 for i in range(tick, len(post_delta)) if np.all(post_delta[i:] == 0)), None)
    return {"passed": True, "injection_max_error": error,
            "actual_length": float(np.linalg.norm(actual[-2:])),
            "actual_delta0": float(actual[-2]), "actual_delta1": float(actual[-1]),
            "spike_changed": changed_spike, "count_changed": changed_counts, "action_changed": bool(action_diff.any()),
            "state": state, "first_action_difference_window": None if not len(first) else int(first[0]) + 1,
            "first_window_action_changed": bool(action_diff[0]), "later_action_changed": bool(action_diff[1:].any()),
            "promoted_spikes": int((spike & ~base_spike).sum()), "suppressed_spikes": int((~spike & base_spike).sum()),
            "count0": int(counts[0, 0]), "count1": int(counts[0, 1]),
            "baseline_count0": int(base_counts[0, 0]), "baseline_count1": int(base_counts[0, 1]),
            "delta_margin": int((counts[0, 0] - counts[0, 1]) - (base_counts[0, 0] - base_counts[0, 1])),
            "action": int(data["actions"][0]), "baseline_action": int(baseline["actions"][0]),
            "stimulus_baseline_pre0": float(baseline["dense_v_pre"][0, tick, -2]),
            "stimulus_baseline_pre1": float(baseline["dense_v_pre"][0, tick, -1]),
            "stimulus_pre0": float(data["dense_v_pre"][0, tick, -2]),
            "stimulus_pre1": float(data["dense_v_pre"][0, tick, -1]),
            "stimulus_promoted": int((spike[0, tick] & ~base_spike[0, tick]).sum()),
            "stimulus_suppressed": int((~spike[0, tick] & base_spike[0, tick]).sum()),
            "exact_post_voltage_recovery_tick": recovered,
            "exact_post_voltage_recovery_elapsed": None if recovered is None else recovered - op["phase"],
            "voltage_pre_peak": float(np.max(np.abs(data["dense_v_pre"][..., -2:] - baseline["dense_v_pre"][..., -2:]))),
            "voltage_post_peak": float(np.max(np.abs(data["dense_v_post"][..., -2:] - baseline["dense_v_post"][..., -2:])))}
