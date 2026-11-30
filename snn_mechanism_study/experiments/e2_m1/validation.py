"""Exact sham comparisons, separate from the autonomous simulation function."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import group_means
from snn_mechanism_study.experiments.e1_state_metrics.features import extract
from .dynamics import PHASES, TRACE_FIELDS, trace_hashes


def compare_sham(data, ending, source, metadata, anchor, mode, sc):
    a = anchor["completed_environment_steps"]
    n = 6 if mode == "fixed_input" else len(source["actions"]) - a
    if len(data["actions"]) != n or not ending["recorded"]:
        raise AssertionError("Branch length or recording differs")
    errors = {}

    def exact(name, actual, expected):
        if actual.shape != expected.shape:
            raise AssertionError("Shape differs: " + name)
        error = float(np.max(np.abs(actual.astype(float) - expected.astype(float)))) if actual.size else 0.0
        errors[name] = error
        if not np.array_equal(actual, expected):
            raise AssertionError(f"Sham mismatch {name}, max_abs_error={error}")

    stop = a + n
    for key in ("observations", "start_v", "counts", "actions"):
        exact(key, data[key], source[key][a:stop])
    exact("window_final_v", data["window_final_v"], source["v_post"][a:stop, -1])
    dense_n = 6 if mode == "fixed_input" else min(100, n)
    for key in TRACE_FIELDS:
        exact("dense_" + key, data["dense_" + key], source[key][a:a + dense_n])
    expected_hashes = np.asarray([trace_hashes({key: source[key][j] for key in TRACE_FIELDS}) for j in range(a, stop)])
    if not np.array_equal(data["trace_sha256"], expected_hashes):
        raise AssertionError("Whole-continuation neural fingerprint mismatch")
    exact("dense_counts_after", data["dense_counts_after"], np.cumsum(data["dense_spikes"], axis=1).astype(np.uint8))
    exact("counts_readout", np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    for index, phase in enumerate(PHASES):
        reference = extract(source, sc, phase)
        # Grouped filter reconstruction can differ at round-off from per-neuron filtering.
        actual, expected = data["phase_features"][:, index], reference["features"][a:stop]
        error = float(np.abs(actual - expected).max())
        errors[f"features_phase_{phase}"] = error
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
        exact(f"voltage_phase_{phase}", data["phase_v"][:, index], reference["voltage"][a:stop])
        exact(f"previous_spikes_phase_{phase}", data["phase_previous_spikes"][:, index], reference["previous_spikes"][a:stop])
        exact(f"prefix_counts_phase_{phase}", data["phase_prefix_counts"][:, index, -2:], reference["prefix"][a:stop])
    for j in range(n):
        final_rates = data["window_final_filters"][j]
        if j + 1 < n:
            exact("filter_continuity", data["phase_filters"][j + 1, 0], final_rates)
        if a + j + 1 < len(source["actions"]):
            expected = source["features"][a + j + 1, 18:34]
            actual = np.concatenate([np.concatenate((r[-2:], group_means(r, sc))) for r in final_rates])
            np.testing.assert_array_equal(actual, expected)
    if mode == "closed_loop":
        for key in ("next_observations", "environment_states", "environment_state_after", "elapsed_steps", "rewards", "terminated", "truncated"):
            exact(key, data[key], source[key][a:stop])
        if ending["environment_rng_before"] != metadata["environment_rng_before"][a:stop]:
            raise AssertionError("Continuation RNG differs")
        if ending["environment_rng_end"] != metadata["environment_rng_before"][-1]:
            raise AssertionError("CartPole RNG changed during deterministic stepping")
        if not bool(data["terminated"][-1] or data["truncated"][-1]):
            raise AssertionError("Closed-loop branch failed to reach its native endpoint")
        if np.any(data["terminated"][:-1]) or np.any(data["truncated"][:-1]):
            raise AssertionError("Simulation continued after episode end")
        exact("y100", np.asarray([ending["y100"]]), np.asarray([source["rewards"][a:a + 100].sum() / 100]))
    elif ending["environment_advanced"] or ending["y100"] is not None:
        raise AssertionError("Fixed-input result incorrectly interpreted as behavior")
    for key, array in data.items():
        if array.dtype.kind in "fiu" and not np.isfinite(array).all():
            raise AssertionError("Non-finite branch record: " + key)
    return {"passed": True, "native_neural_trajectory_exact": True, "neural_hashes_exact_all_windows": True,
            "environment_trajectory_exact": mode == "closed_loop", "windows": n, "dense_windows": dense_n,
            "max_abs_errors": errors, "core_float_max_abs_error": max(v for k, v in errors.items() if not k.startswith("features_phase_")),
            "feature_roundoff_max_error": max(v for k, v in errors.items() if k.startswith("features_phase_")),
            "deletion_count": 0, "formal_confirmation": False}
