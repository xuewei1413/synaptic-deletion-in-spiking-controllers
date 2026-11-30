"""Independent saved-array arithmetic and environment checks, without actor calls."""

from .storage import np, operation
from ..e6_state_restoration.review import environment_check


NEURAL = ("observations", "start_v", "counts", "actions", "dense_v_pre", "dense_v_post",
          "dense_synaptic", "dense_spikes", "dense_counts_after", "window_final_v")


def exact_native(data, ref, mode):
    for key in NEURAL:
        np.testing.assert_array_equal(data[key], ref[key], err_msg=key)
    if mode == "closed_loop":
        for key in ("next_observations", "environment_states", "environment_state_after", "rewards", "terminated", "truncated"):
            np.testing.assert_array_equal(data[key], ref[key], err_msg=key)


def check(data, w, encoder, initial, environment, op, mode):
    if op != operation(op["arm"], op["direction"], op["duration"]):
        raise AssertionError("Operation configuration changed")
    n = len(data["actions"])
    assert n > 0 and data["dense_spikes"].shape == (n, 20, 128)
    assert not np.any(w[:, -2:]) and not np.any(np.diag(w))
    for value in data.values():
        assert len(value) == n and np.isfinite(value).all()
    spikes = data["dense_spikes"]
    np.testing.assert_array_equal(spikes, data["dense_v_pre"] >= .4)
    np.testing.assert_array_equal(data["dense_v_post"], np.where(spikes, 0., data["dense_v_pre"]))
    np.testing.assert_array_equal(data["counts"], spikes.sum(axis=1))
    np.testing.assert_array_equal(data["dense_counts_after"], np.cumsum(spikes, axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    np.testing.assert_array_equal(data["start_v"][0], initial)
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(data["window_final_v"], data["dense_v_post"][:, -1])
    previous_s = np.zeros_like(spikes, dtype=float)
    previous_s[:, 1:] = spikes[:, :-1]
    current_error = float(np.abs(previous_s @ w.T - data["dense_synaptic"]).max())
    old_v = np.concatenate((data["start_v"][:, None], data["dense_v_post"][:, :-1]), axis=1)
    expected = .8 * old_v + data["dense_synaptic"]
    drive = np.asarray([encoder.encode(o) * 1. / 5. for o in data["observations"]])
    expected[:, :, :8] += drive[:, None]
    native_error = float(np.abs(expected[:, :, -2:] - data["native_output_pre"]).max())
    request = np.zeros((n, 20, 2))
    unmatched, targets = 0, 0
    if op["arm"] == "voltage":
        request[:min(n, op["duration"]), :3, op["direction"]] = .8
        request[:min(n, op["duration"]), :3, 1 - op["direction"]] = -.8
    elif op["arm"] == "matched":
        for wi in range(min(n, op["duration"])):
            for ti in range(20):
                native = data["native_output_pre"][wi, ti]
                preferred = op["direction"]
                request[wi, ti, preferred] = 0. if native[preferred] >= .4 else .45 - native[preferred]
                request[wi, ti, 1 - preferred] = -native[1 - preferred]
                for channel in (0, 1):
                    targets += 1
                    unmatched += bool(spikes[wi, ti, 126 + channel]) != (channel == preferred)
    actual = np.clip(request, -12.8, 12.8)
    operation_error = max(float(np.abs(request - data["requested_delta"]).max()), float(np.abs(actual - data["output_delta"]).max()))
    expected[:, :, -2:] += actual
    voltage_error = float(np.abs(expected - data["dense_v_pre"]).max())
    assert max(current_error, native_error, operation_error, voltage_error) <= 1e-12
    exposed = min(n, op["duration"]) if op["arm"] == "matched" else 0
    end_error = float(np.abs(data["dense_v_post"][:exposed, :, -2:]).max()) if exposed else 0.
    env_check = environment_check(data, environment) if mode == "closed_loop" else None
    if mode == "fixed_input":
        assert n == 20
    return {"passed": True, "windows": n, "internal_steps": n * 20, "synaptic_max_error": current_error,
        "native_max_error": native_error, "voltage_max_error": voltage_error, "operation_max_error": operation_error,
        "matched_target_slots": targets, "unmatched_slots": int(unmatched),
        "matched_output_post_max_error": end_error, "clipped_slots": int(np.count_nonzero(request != actual)),
        "operation_l1": float(np.abs(actual).sum()), "operation_l2_time_sum": float(np.linalg.norm(actual, axis=2).sum()),
        "operation_peak": float(np.abs(actual).max()), "environment": env_check,
        "release_followup_observed": bool(n > op["duration"]) if op["arm"] == "matched" else None}


def cross_matched(data_by_variant, duration, mode):
    keys = sorted(data_by_variant)
    base = data_by_variant[keys[0]]
    exposure = min(len(base["actions"]), duration)
    for data in data_by_variant.values():
        assert min(len(data["actions"]), duration) == exposure
        for key in ("counts", "dense_spikes"):
            np.testing.assert_array_equal(data[key][:exposure, ..., -2:], base[key][:exposure, ..., -2:])
        np.testing.assert_array_equal(data["dense_v_post"][:exposure, :, -2:], base["dense_v_post"][:exposure, :, -2:])
        np.testing.assert_array_equal(data["actions"][:exposure], base["actions"][:exposure])
        if mode == "closed_loop":
            for key in ("observations", "environment_states", "environment_state_after", "terminated", "truncated"):
                np.testing.assert_array_equal(data[key][:exposure], base[key][:exposure])
            if exposure < duration:
                assert len(data["actions"]) == len(base["actions"])
    return {"passed": True, "variants": len(keys), "common_exposure_windows": exposure,
            "requested_windows": duration, "all_have_post_release_followup": all(len(d["actions"]) > duration for d in data_by_variant.values())}
