"""Injection realization, upstream invariance, and paired response measurements."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e2_lesion.metrics import validate as native_validate, measure as native_measure


def validate(data, ending, base, initial, anchor, mode, op):
    result = native_validate(data, ending, base, initial, anchor, mode)
    ticks = data["injection_tick"]
    np.testing.assert_array_equal(ticks, op["injection_ticks_1based"])
    for key in ("before", "nominal_delta", "actual_delta", "after", "after_leak"):
        if data["injection_" + key].shape != (op["length"], 128):
            raise AssertionError("Incomplete injection events")
    delta = data["injection_actual_delta"]
    nominal = data["injection_nominal_delta"]
    np.testing.assert_array_equal(delta[:, :126], 0)
    np.testing.assert_array_equal(nominal[:, :126], 0)
    np.testing.assert_array_equal(nominal[:, -2:], np.tile(op["delta_output"], (op["length"], 1)))
    np.testing.assert_allclose(delta, nominal, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(data["injection_after"] - data["injection_before"], delta)
    np.testing.assert_array_equal(data["injection_after_leak"], 0.8 * data["injection_after"])
    for index, tick in enumerate(ticks):
        before = initial["v"] if tick == 1 else data["dense_v_post"][0, tick - 2]
        np.testing.assert_array_equal(data["injection_before"][index], before)
    for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "dense_counts_after"):
        np.testing.assert_array_equal(data[key][0, :op["phase"] - 1], base[key][0, :op["phase"] - 1])
    first = result["first_action_difference_window_1based"]
    common = result["common_surviving_windows"]
    prefix = common if first is None else first
    dense = min(prefix, result["dense_windows"], len(base["dense_spikes"]))
    if mode == "fixed_input":
        dense = 6
        np.testing.assert_array_equal(data["counts"][:, :126], base["counts"][:, :126])
        np.testing.assert_array_equal(data["window_final_v"][:, :126], base["window_final_v"][:, :126])
    else:
        np.testing.assert_array_equal(data["counts"][:prefix, :126], base["counts"][:prefix, :126])
        np.testing.assert_array_equal(data["window_final_v"][:prefix, :126], base["window_final_v"][:prefix, :126])
    for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"):
        np.testing.assert_array_equal(data[key][:dense, ..., :126], base[key][:dense, ..., :126])
    nominal_budget = float(np.sum(nominal**2) / 0.4**2)
    actual_budget = float(np.sum(delta**2) / 0.4**2)
    if abs(nominal_budget - op["budget"]) > 1e-12 or abs(actual_budget - op["budget"]) > 1e-10:
        raise AssertionError("Injection budget differs")
    result.update(injection_events=len(ticks), injection_max_abs_error=float(np.abs(delta - nominal).max()),
                  nominal_budget=nominal_budget, actual_budget=actual_budget, output_only_direct_edit=True,
                  input_hidden_fixed_input_exact=mode == "fixed_input",
                  input_hidden_before_first_action_exact=mode == "closed_loop",
                  injection_before_native_leak=True, native_prefix_preserved=True)
    return result


def recovery(curve, last_tick, epsilon=1e-6, hold=5):
    start = last_tick - 1
    found = None
    for index in range(start, len(curve) - hold + 1):
        if np.all(curve[index:index + hold] <= epsilon):
            found = index
            break
    return {"first_tick_1based": None if found is None else found + 1,
            "ticks_since_last_injection": None if found is None else found + 1 - last_tick,
            "observed_through_tick": len(curve), "right_censored": found is None,
            "later_separated": None if found is None else bool(np.any(curve[found + hold:] > epsilon))}


def measure(data, ending, base, base_ending, initial, anchor, mode, op):
    metrics, curves = native_measure(data, ending, base, base_ending, initial, anchor, mode)
    dense = min(len(data["dense_spikes"]), len(base["dense_spikes"]))
    for phase in ("pre", "post"):
        delta = ((data["dense_v_" + phase][:dense, ..., -2:] -
                  base["dense_v_" + phase][:dense, ..., -2:]) / 0.4).reshape(-1, 2)
        curves["output_voltage_" + phase + "_delta_threshold_units"] = delta
        curves["output_voltage_" + phase + "_common_projection"] = (delta[:, 0] + delta[:, 1]) / 2
        curves["output_voltage_" + phase + "_differential_projection"] = (delta[:, 0] - delta[:, 1]) / 2
    metrics["actual_injection_budget"] = float(np.sum(data["injection_actual_delta"]**2) / 0.4**2)
    metrics["output_recovery"] = recovery(curves["output_voltage_post_rms_threshold_units"],
                                          op["phase"] + op["length"] - 1) if mode == "fixed_input" else None
    common = min(len(data["actions"]), len(base["actions"]))
    metrics["output_count_changed_common"] = bool(np.any(data["counts"][:common, -2:] != base["counts"][:common, -2:]))
    metrics["action_changed_common"] = bool(np.any(data["actions"][:common] != base["actions"][:common]))
    if mode == "closed_loop":
        metrics.update(treated_completed100=len(data["actions"]) >= 100,
                       baseline_completed100=len(base["actions"]) >= 100,
                       relative_loss_at_most5_steps=metrics["reward_shortfall_first100"] <= 5,
                       auxiliary_d100_reference=0.05)
    return metrics, curves
