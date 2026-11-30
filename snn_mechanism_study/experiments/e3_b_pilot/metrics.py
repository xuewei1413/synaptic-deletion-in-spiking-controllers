"""Check intervention fidelity and separate local, downstream and readout effects."""

from snn_mechanism_study.experiments.e1_m1.common import np
from .design import CORE, validate_operation


def first_tick(mask):
    indexes = np.flatnonzero(mask.reshape(-1))
    return None if not len(indexes) else int(indexes[0]) + 1


def measure(data, baseline, weights, op):
    validate_operation(op)
    for key, array in data.items():
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite array: " + key)
    for key in CORE:
        if data[key].shape != baseline[key].shape:
            raise ValueError("Changed shape: " + key)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(data["dense_spikes"], axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    np.testing.assert_array_equal(data["observations"], baseline["observations"])
    np.testing.assert_array_equal(data["start_v"][0], baseline["start_v"][0])
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(data["window_final_v"], data["dense_v_post"][:, -1])
    np.testing.assert_array_equal(data["dense_spikes"], data["dense_v_pre"] >= 0.4)
    np.testing.assert_array_equal(data["dense_v_post"][data["dense_spikes"]], 0)
    np.testing.assert_array_equal(data["dense_v_post"][~data["dense_spikes"]],
                                  data["dense_v_pre"][~data["dense_spikes"]])
    phase, target = op["phase"] - 1, op["target"]
    np.testing.assert_array_equal(data["injection_tick"], [phase + 1])
    expected = np.zeros(128)
    if target is not None:
        expected[target] = op["delta_v"]
    np.testing.assert_array_equal(data["injection_nominal_delta"][0], expected)
    actual = data["injection_actual_delta"][0]
    np.testing.assert_array_equal(actual[expected == 0], 0)
    error = float(np.max(np.abs(actual - expected)))
    if error > 1e-12:
        raise ValueError("Injection error")
    np.testing.assert_array_equal(data["injection_after"] - data["injection_before"], data["injection_actual_delta"])
    np.testing.assert_array_equal(data["injection_after_leak"], data["injection_after"] * 0.8)
    for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "dense_counts_after"):
        np.testing.assert_array_equal(data[key][0, :phase], baseline[key][0, :phase])
    np.testing.assert_array_equal(data["dense_synaptic"][0, phase], baseline["dense_synaptic"][0, phase])
    np.testing.assert_allclose(data["dense_v_pre"][0, phase] - baseline["dense_v_pre"][0, phase],
                               0.8 * expected, rtol=0, atol=1e-12)
    unaffected = np.ones(128, dtype=bool)
    if target is not None:
        unaffected[target] = False
    np.testing.assert_array_equal(data["dense_spikes"][0, phase, unaffected],
                                  baseline["dense_spikes"][0, phase, unaffected])
    np.testing.assert_array_equal(data["dense_v_pre"][0, phase, unaffected],
                                  baseline["dense_v_pre"][0, phase, unaffected])
    previous = np.zeros_like(data["dense_spikes"], dtype=float)
    previous[:, 1:] = data["dense_spikes"][:, :-1]
    base_previous = np.zeros_like(previous)
    base_previous[:, 1:] = baseline["dense_spikes"][:, :-1]
    predicted_current = previous @ weights.T
    np.testing.assert_allclose(data["dense_synaptic"], predicted_current, rtol=0, atol=1e-12)
    current_delta = data["dense_synaptic"] - baseline["dense_synaptic"]
    current_identity_error = float(np.max(np.abs(current_delta - (previous - base_previous) @ weights.T)))
    if current_identity_error > 1e-12:
        raise ValueError("Current difference identity failed")
    if op["arm"] == "sham":
        for key in CORE:
            np.testing.assert_array_equal(data[key], baseline[key], err_msg="Sham mismatch: " + key)
    local = {}
    if target is not None:
        pre, pre0 = float(data["dense_v_pre"][0, phase, target]), float(baseline["dense_v_pre"][0, phase, target])
        before_spike, after_spike = pre0 >= 0.4, pre >= 0.4
        if after_spike != (pre0 + 0.8 * op["delta_v"] >= 0.4):
            raise ValueError("First-event threshold prediction failed")
        if op["arm"] == "aligned":
            if pre0 != op["baseline_pre"] or abs(pre - op["target_pre"]) > 1e-12 or before_spike == after_spike:
                raise ValueError("Aligned event not realized")
        local = {"baseline_pre": pre0, "threshold_margin": 0.4 - pre0, "treated_pre": pre,
                 "baseline_local_spike": before_spike, "treated_local_spike": after_spike,
                 "local_event_changed": before_spike != after_spike,
                 "local_event_promoted": not before_spike and after_spike,
                 "local_event_suppressed": before_spike and not after_spike,
                 "target_post_delta": float(data["dense_v_post"][0, phase, target] - baseline["dense_v_post"][0, phase, target]),
                 "target_later_spike_changes": int((data["dense_spikes"][0, phase + 1:, target] != baseline["dense_spikes"][0, phase + 1:, target]).sum())}
    spike_change = data["dense_spikes"] != baseline["dense_spikes"]
    output_change = spike_change[..., -2:]
    counts = data["counts"][:, -2:]
    base_counts = baseline["counts"][:, -2:]
    actions = data["actions"] != baseline["actions"]
    voltage_change = np.any(data["dense_v_post"] != baseline["dense_v_post"], axis=2).reshape(-1)
    recovery = next((i + 1 for i in range(phase, 120) if not voltage_change[i:].any()), None)
    return {"passed": True, "injection_max_error": error, "current_identity_max_error": current_identity_error,
            **local, "downstream_spike_changed": bool(spike_change[..., unaffected].any()),
            "first_downstream_spike_tick": first_tick(np.any(spike_change[..., unaffected], axis=2)),
            "first_downstream_current_tick": first_tick(np.any(current_delta[..., unaffected] != 0, axis=2)),
            "output_spike_changed": bool(output_change.any()),
            "first_output_spike_tick": first_tick(output_change.any(axis=2)),
            "first_output_current_tick": first_tick(np.any(current_delta[..., -2:] != 0, axis=2)),
            "output_count_changed": bool((counts != base_counts).any()),
            "output_margin_changed": bool(((counts[:, 0] - counts[:, 1]) != (base_counts[:, 0] - base_counts[:, 1])).any()),
            "action_changed": bool(actions.any()), "first_window_action_changed": bool(actions[0]),
            "first_action_difference_window": first_tick(actions),
            "baseline_action": int(baseline["actions"][0]), "action": int(data["actions"][0]),
            "count0": int(counts[0, 0]), "count1": int(counts[0, 1]),
            "baseline_count0": int(base_counts[0, 0]), "baseline_count1": int(base_counts[0, 1]),
            "delta_margin": int((counts[0, 0] - counts[0, 1]) - (base_counts[0, 0] - base_counts[0, 1])),
            "post_voltage_recovery_suffix_tick": recovery,
            "later_windows_spikes_equal": bool(not spike_change[1:].any()),
            "later_windows_actions_equal": bool(not actions[1:].any()),
            "hidden_spike_differences": int(spike_change[..., 8:126].sum()),
            "output_spike_differences": int(output_change.sum())}
