"""Extract pre-tick states without reading the future response into features."""

from snn_mechanism_study.experiments.e1_m1.common import np

PHASES = (1, 5, 15)
READOUT = list(range(10)) + [42, 43]
MODELS = {
    "input": list(range(8)),
    "readout": READOUT,
    "input_voltage": list(range(8)) + list(range(34, 42)),
    "output_voltage": list(range(8)) + [10, 11],
    "hidden_voltage": list(range(8)) + list(range(12, 18)),
    "readout_input_voltage": READOUT + list(range(34, 42)),
    "readout_output_voltage": READOUT + [10, 11],
    "readout_hidden_voltage": READOUT + list(range(12, 18)),
    "readout_output_history": READOUT + [10, 11, 18, 19, 26, 27],
    "readout_hidden_history": READOUT + list(range(12, 18)) + list(range(20, 26)) + list(range(28, 34)),
    "joint_legacy": list(range(34)),
    "joint_without_input_voltage": list(range(34)) + list(range(42, 60)),
    "joint_with_input_voltage": list(range(60)),
}
COMPARISONS = (
    ("readout", "input"),
    ("readout_input_voltage", "readout"),
    ("readout_output_voltage", "readout"),
    ("readout_hidden_voltage", "readout"),
    ("readout_output_history", "readout_output_voltage"),
    ("readout_hidden_history", "readout_hidden_voltage"),
    ("joint_with_input_voltage", "joint_without_input_voltage"),
    ("joint_with_input_voltage", "readout_input_voltage"),
    ("joint_legacy", "input"),
)
LABELS = {
    "input": "仅当前输入", "readout": "输入与已知计数",
    "input_voltage": "输入与输入端电位", "output_voltage": "输入与输出端电位",
    "hidden_voltage": "输入与隐藏分组电位",
    "readout_input_voltage": "已知计数加输入端电位",
    "readout_output_voltage": "已知计数加输出端电位",
    "readout_hidden_voltage": "已知计数加隐藏分组电位",
    "readout_output_history": "已知计数加输出电位与滤波历史",
    "readout_hidden_history": "已知计数加隐藏电位与滤波历史",
    "joint_legacy": "原34列状态",
    "joint_without_input_voltage": "联合状态（未加输入电位）",
    "joint_with_input_voltage": "联合状态（加入输入电位）",
}


def schema():
    names = [f"drive_{i}" for i in range(8)]
    names += [f"previous_count_o{i}" for i in range(2)]
    names += [f"voltage_o{i}" for i in range(2)]
    groups = ["excitatory", "inhibitory", "module0", "module1", "module2", "module3"]
    names += ["voltage_h_" + g for g in groups]
    for tau in (5, 20):
        names += [f"filtered_tau{tau}_o{i}" for i in range(2)]
        names += [f"filtered_tau{tau}_h_" + g for g in groups]
    names += [f"voltage_i{i}" for i in range(8)]
    names += [f"prefix_count_o{i}" for i in range(2)]
    names += [f"previous_spike_i{i}" for i in range(8)]
    names += ["previous_spike_h_" + g for g in groups]
    names += [f"previous_spike_o{i}" for i in range(2)]
    return names


def hidden_means(values, sc):
    masks = [sc.excitatory_mask, sc.inhibitory_mask]
    masks += [sc.module_labels == i for i in range(4)]
    return np.stack([values[..., mask].mean(axis=-1) for mask in masks], axis=-1)


def output_hidden(values, sc):
    return np.concatenate((values[..., -2:], hidden_means(values, sc)), axis=-1)


def validate_record(arrays, sc, encoder):
    n = len(arrays["actions"])
    if not n or arrays["spikes"].shape != (n, 20, 128):
        raise AssertionError("Unexpected native trajectory shape")
    for key in ("start_v", "v_post", "features", "counts"):
        if not np.isfinite(arrays[key]).all():
            raise AssertionError("Non-finite source state")
    np.testing.assert_array_equal(arrays["spikes"].sum(1), arrays["counts"])
    np.testing.assert_array_equal(np.argmax(arrays["counts"][:, -2:], axis=1), arrays["actions"])
    np.testing.assert_array_equal(arrays["start_v"][0], 0)
    np.testing.assert_array_equal(arrays["start_v"][1:], arrays["v_post"][:-1, -1])
    x = arrays["features"]
    np.testing.assert_array_equal(x[:, :8], np.stack([encoder.encode(o) for o in arrays["observations"]]))
    np.testing.assert_array_equal(x[:, 8:10], np.vstack((np.zeros((1, 2)), arrays["counts"][:-1, -2:])))
    np.testing.assert_array_equal(x[:, 10:12], arrays["start_v"][:, -2:])
    np.testing.assert_allclose(x[:, 12:18], hidden_means(arrays["start_v"], sc), rtol=0, atol=1e-14)
    grouped = output_hidden(arrays["spikes"], sc)
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))[:, None]
    rates, error = np.zeros((2, 8)), 0.0
    for j in range(n):
        saved = np.stack((x[j, 18:26], x[j, 26:34]))
        error = max(error, float(np.abs(rates - saved).max()))
        for t in range(20):
            rates = decay * rates + (1 - decay) * grouped[j, t]
    if error > 1e-13:
        raise AssertionError("Stored historical filter uses inconsistent timing")
    return {"passed": True, "windows": n, "filter_reconstruction_max_error": error,
            "counts_reconstructed": True, "actions_reconstructed": True, "voltage_continuity": True}


def extract(arrays, sc, phase):
    if phase not in PHASES:
        raise ValueError("Phase is not registered")
    n, tick = len(arrays["actions"]), phase - 1
    v = arrays["start_v"].copy() if tick == 0 else arrays["v_post"][:, tick - 1].copy()
    previous = np.zeros((n, 128)) if tick == 0 else arrays["spikes"][:, tick - 1].astype(float)
    prefix = arrays["spikes"][:, :tick, -2:].sum(1).astype(float)
    x = np.zeros((n, 60))
    x[:, :10] = arrays["features"][:, :10]
    x[:, 10:12], x[:, 12:18] = v[:, -2:], hidden_means(v, sc)
    rates = np.stack((arrays["features"][:, 18:26], arrays["features"][:, 26:34]), axis=1).copy()
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))[None, :, None]
    for t in range(tick):
        rates = decay * rates + (1 - decay) * output_hidden(arrays["spikes"][:, t], sc)[:, None, :]
    x[:, 18:26], x[:, 26:34] = rates[:, 0], rates[:, 1]
    x[:, 34:42], x[:, 42:44] = v[:, :8], prefix
    x[:, 44:52], x[:, 52:58], x[:, 58:60] = previous[:, :8], hidden_means(previous, sc), previous[:, -2:]
    remaining = arrays["counts"][:, -2:] - prefix
    np.testing.assert_array_equal(remaining, arrays["spikes"][:, tick:, -2:].sum(1))
    if phase == 1:
        np.testing.assert_allclose(x[:, :34], arrays["features"], rtol=0, atol=1e-14)
    return {"features": x, "target": remaining, "prefix": prefix,
            "full_counts": arrays["counts"][:, -2:].copy(), "actions": arrays["actions"].copy(),
            "voltage": v, "previous_spikes": previous, "decision_index": np.arange(n)}


def describe(data):
    rows = []
    for group, columns in (("input", slice(0, 8)), ("hidden", slice(8, 126)), ("output", slice(126, 128))):
        v = data["voltage"][:, columns]
        rows.append({"quantity": "voltage", "group": group, "n_windows": len(v),
                     "nonzero_window_fraction": float(np.any(v != 0, axis=1).mean()),
                     "rms": float(np.sqrt(np.mean(v ** 2))), "mean": float(v.mean()),
                     "minimum": float(v.min()), "maximum": float(v.max())})
    values = {"prefix_count_o0": data["prefix"][:, 0], "prefix_count_o1": data["prefix"][:, 1],
              "prefix_margin": data["prefix"][:, 0] - data["prefix"][:, 1],
              "full_margin": data["full_counts"][:, 0] - data["full_counts"][:, 1]}
    for name, value in values.items():
        rows.append({"quantity": name, "group": "output_readout", "n_windows": len(value),
                     "nonzero_window_fraction": float(np.mean(value != 0)), "mean": float(value.mean()),
                     "minimum": float(value.min()), "maximum": float(value.max()),
                     "p05": float(np.quantile(value, 0.05)), "p95": float(np.quantile(value, 0.95))})
    return rows
