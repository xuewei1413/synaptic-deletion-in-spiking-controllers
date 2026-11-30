"""Audit saved voltage operations, native readout, feedback and paired outcomes."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e3_b_closed_loop.metrics import environment_audit, paired_measures


def reference(record, index, mode):
    end = index + 20 if mode == "fixed_input" else len(record["actions"])
    part = {k: value[index:end] for k, value in record.items()}
    result = {k: part[k] for k in ("observations", "start_v", "counts", "actions")}
    for key in ("v_pre", "v_post", "synaptic", "spikes"):
        result["dense_" + key] = part[key]
    result["window_final_v"] = part["v_post"][:, -1]
    result["dense_counts_after"] = np.cumsum(part["spikes"], axis=1)
    if mode == "closed_loop":
        for key in ("next_observations", "environment_states", "environment_state_after", "elapsed_steps",
                    "rewards", "terminated", "truncated"):
            result[key] = part[key]
    return result


def quality(data, ending, weights, encoder, initial, snapshot, op, ref):
    n = len(data["actions"])
    if n < 1 or data["dense_spikes"].shape != (n, 20, 128):
        raise ValueError("Incomplete neural record")
    for key, value in data.items():
        if not np.isfinite(value).all() or len(value) != n:
            raise ValueError("Invalid array: " + key)
    for key in ("output_native_pre", "output_requested_delta", "output_delta"):
        if data["dense_"+key].shape != (n, 20, 2):
            raise ValueError("Incomplete operation trace")
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(data["dense_spikes"], axis=1))
    np.testing.assert_array_equal(data["neural_actions"], np.argmax(data["counts"][:, -2:], axis=1))
    actions = data["neural_actions"].copy()
    if op["arm"] == "interface":
        actions[:min(n, 30)] = op["direction"]
    np.testing.assert_array_equal(data["actions"], actions)
    np.testing.assert_array_equal(data["dense_spikes"], data["dense_v_pre"] >= 0.4)
    np.testing.assert_array_equal(data["dense_v_post"], np.where(data["dense_spikes"], 0, data["dense_v_pre"]))
    np.testing.assert_array_equal(data["start_v"][0], initial["v"])
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(data["window_final_v"], data["dense_v_post"][:, -1])
    previous = np.zeros_like(data["dense_spikes"], dtype=float)
    previous[:, 1:] = data["dense_spikes"][:, :-1]
    expected_synaptic = previous @ weights.T
    syn_error = float(np.abs(expected_synaptic - data["dense_synaptic"]).max())
    if syn_error > 1e-12:
        raise ValueError("Synaptic arithmetic mismatch")
    before = np.empty_like(data["dense_v_post"])
    before[:, 0], before[:, 1:] = data["start_v"], data["dense_v_post"][:, :-1]
    expected = before * 0.8 + data["dense_synaptic"]
    drives = np.asarray([encoder.encode(obs) * 1.0 / 5.0 for obs in data["observations"]])
    expected[:, :, :8] += drives[:, None, :]
    native_error = float(np.abs(expected[:, :, -2:] - data["dense_output_native_pre"]).max())
    requested = np.zeros((n, 20, 2))
    slots = mismatches = 0
    for wi in range(min(n, op["duration"])):
        for ti in range(op["phase"]-1, op["phase"]-1+op["coverage"]):
            natural = data["dense_output_native_pre"][wi, ti]
            if op["arm"] == "aligned":
                for ch in (0, 1):
                    want = ch == op["direction"]
                    if bool(natural[ch] >= 0.4) != want:
                        requested[wi, ti, ch] = (0.45 if want else 0.35) - natural[ch]
                    slots += 1
                    mismatches += bool(data["dense_spikes"][wi, ti, 126+ch]) != want
            elif op["arm"] == "common":
                requested[wi, ti] = op["direction"] * 0.8
    delta = np.clip(requested, -12.8, 12.8)
    op_error = max(float(np.abs(requested-data["dense_output_requested_delta"]).max()),
                   float(np.abs(delta-data["dense_output_delta"]).max()))
    expected[:, :, -2:] += delta
    voltage_error = float(np.abs(expected-data["dense_v_pre"]).max())
    if max(native_error, op_error, voltage_error) > 1e-12:
        raise ValueError("Voltage or operation mismatch")
    rates = initial["filters"].copy()
    decay = np.exp(-1.0/np.array([5.0, 20.0]))[:, None]
    for wi in range(n):
        for sp in data["dense_spikes"][wi]:
            rates = decay*rates + (1-decay)*sp
        np.testing.assert_array_equal(rates, data["window_final_filters"][wi])
    common = min(n, len(ref["actions"]))
    diff = data["actions"][:common] != ref["actions"][:common]
    indices = np.flatnonzero(diff)
    first = None if not len(indices) else int(indices[0])+1
    cut = common if first is None else first
    if ending["environment_advanced"]:
        if not 1 <= n <= 500-ending["initial_elapsed_steps"]:
            raise ValueError("Invalid remaining episode length")
        environment_audit(data, ending, snapshot)
        np.testing.assert_array_equal(data["observations"][:cut], ref["observations"][:cut])
        np.testing.assert_array_equal(data["environment_states"][:cut], ref["environment_states"][:cut])
    else:
        if n != 20:
            raise ValueError("Twenty fixed windows required")
        np.testing.assert_array_equal(data["observations"], ref["observations"])
        # Output cells have no outgoing edges in this model.
        for key in ("dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes"):
            np.testing.assert_array_equal(data[key][:, :, :126], ref[key][:, :, :126])
    if op["arm"] == "sham":
        for key in ref:
            np.testing.assert_array_equal(data[key], ref[key], err_msg="Zero operation differs: " + key)
    count_changed = np.any(data["counts"][:common, -2:] != ref["counts"][:common, -2:], axis=1)
    output_events = int(np.count_nonzero(data["dense_spikes"][:common, :, -2:] != ref["dense_spikes"][:common, :, -2:]))
    norms = np.linalg.norm(delta, axis=2)
    result = dict(passed=True, windows=n, synaptic_max_error=syn_error, voltage_max_error=voltage_error,
        operation_max_error=op_error, native_pre_max_error=native_error,
        intended_event_slots=slots, unmatched_event_slots=mismatches,
        clipped_slots=int(np.count_nonzero(requested != delta)), operation_l1=float(np.abs(delta).sum()),
        operation_l2_time_sum=float(norms.sum()), operation_peak=float(np.abs(delta).max()),
        output_event_changes_in_common=output_events, output_count_changed=bool(count_changed.any()),
        output_count_change_windows_in_common=int(count_changed.sum()), action_changed=bool(diff.any()),
        first_action_difference_window=first, action_difference_count_in_common=int(diff.sum()),
        readout_override_windows=int(np.count_nonzero(data["actions"] != data["neural_actions"])))
    if ending["environment_advanced"]:
        result.update(paired_measures(data, ref))
        result["full_remaining_loss_fraction"] = result["lost_steps"]/(500-ending["initial_elapsed_steps"])
        result["extra_physical_failure"] = bool(data["terminated"][-1] and not ref["terminated"][-1])
    else:
        result["core_equal_from_window_after_operation"] = None
        for wi in range(op["duration"], 20):
            if all(np.array_equal(data[key][wi:], ref[key][wi:]) for key in
                   ("counts", "actions", "window_final_v", "dense_spikes")):
                result["core_equal_from_window_after_operation"] = wi+1
                break
    return result
