"""Independent saved-state recurrences; never call the actor's command helper."""

from .storage import np
from .kernel import validate
from ..e3c_output_cross.checks import exact_native
from ..e6_state_restoration.review import environment_check


OUTPUT_FIELDS = ("start_v", "dense_v_pre", "dense_v_post", "dense_spikes", "counts", "actions", "window_final_v")


def expected_delta(n, op):
    delta = np.zeros((n, 20, 2))
    if op["index"]:
        delta[:min(n, op["duration"]), :3, op["direction"]] = op["index"] / 40.
        delta[:min(n, op["duration"]), :3, 1 - op["direction"]] = -op["index"] / 40.
    return delta


def replay_check(data, incoming, initial, op):
    validate(op)
    n = len(data["actions"])
    assert n == 20 and incoming.shape == (20, 20, 2)
    assert data["dense_spikes"].shape == (20, 20, 2)
    for value in data.values():
        assert len(value) == n and np.isfinite(value).all()
    old = np.concatenate((data["start_v"][:, None], data["dense_v_post"][:, :-1]), axis=1)
    d = expected_delta(n, op)
    error = float(np.max(np.abs(.8 * old + incoming + d - data["dense_v_pre"])))
    assert error <= 1e-12
    np.testing.assert_array_equal(data["output_delta"], d)
    np.testing.assert_array_equal(data["start_v"][0], initial)
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(data["window_final_v"], data["dense_v_post"][:, -1])
    s = data["dense_v_pre"] >= .4
    np.testing.assert_array_equal(data["dense_spikes"], s)
    np.testing.assert_array_equal(data["dense_v_post"], np.where(s, 0., data["dense_v_pre"]))
    np.testing.assert_array_equal(data["counts"], s.sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"], axis=1))
    return {"passed": True, "windows": 20, "internal_steps": 400, "recurrence_max_error": error}


def compare_output(data, full, cut=20):
    for key in OUTPUT_FIELDS:
        reference = full[key][:cut] if key == "actions" else full[key][:cut, ..., -2:]
        np.testing.assert_array_equal(data[key][:cut], reference, err_msg=key)


def full_check(data, w, encoder, initial, environment, op, mode):
    validate(op)
    n = len(data["actions"])
    assert n and data["dense_spikes"].shape == (n, 20, 128)
    assert not np.any(w[:, -2:]) and not np.any(np.diag(w))
    for value in data.values():
        assert len(value) == n and np.isfinite(value).all()
    s = data["dense_spikes"]
    np.testing.assert_array_equal(s, data["dense_v_pre"] >= .4)
    np.testing.assert_array_equal(data["dense_v_post"], np.where(s, 0., data["dense_v_pre"]))
    np.testing.assert_array_equal(data["counts"], s.sum(axis=1))
    np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(s, axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    np.testing.assert_array_equal(data["start_v"][0], initial)
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(data["window_final_v"], data["dense_v_post"][:, -1])
    previous = np.zeros_like(s, dtype=float)
    previous[:, 1:] = s[:, :-1]
    current_error = float(np.max(np.abs(previous @ w.T - data["dense_synaptic"])))
    old = np.concatenate((data["start_v"][:, None], data["dense_v_post"][:, :-1]), axis=1)
    pre = .8 * old + data["dense_synaptic"]
    pre[:, :, :8] += np.asarray([encoder.encode(o) * 1. / 5. for o in data["observations"]])[:, None]
    native_error = float(np.max(np.abs(pre[:, :, -2:] - data["native_output_pre"])))
    d = expected_delta(n, op)
    np.testing.assert_array_equal(data["output_delta"], d)
    np.testing.assert_array_equal(data["requested_delta"], d)
    pre[:, :, -2:] += d
    voltage_error = float(np.max(np.abs(pre - data["dense_v_pre"])))
    assert max(current_error, native_error, voltage_error) <= 1e-12
    env = environment_check(data, environment) if mode == "closed_loop" else None
    if mode == "fixed_input":
        assert n == 20
    return {"passed": True, "windows": n, "internal_steps": n * 20, "synaptic_max_error": current_error,
        "native_max_error": native_error, "voltage_max_error": voltage_error, "environment": env,
        "operation_l1": float(np.abs(d).sum()), "operation_l2_time_sum": float(np.linalg.norm(d, axis=2).sum())}


def closed_prefix(data, original, light, incoming):
    n = min(20, len(data["actions"]), len(original["actions"]))
    bad = np.flatnonzero(data["actions"][:n] != original["actions"][:n])
    cut = int(bad[0] + 1) if len(bad) else n
    np.testing.assert_array_equal(data["observations"][:cut], original["observations"][:cut])
    np.testing.assert_array_equal(data["dense_synaptic"][:cut, :, -2:], incoming[:cut])
    compare_output(light, data, cut)
    return {"common_original_input_prefix_windows": cut, "future_inputs_not_compared_after_action_divergence": True}
