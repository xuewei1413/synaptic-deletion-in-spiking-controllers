"""Preserve native M1 arithmetic; add one pre-leak output voltage vector."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from .design import operation


def directed_window(weights, encoder, voltage, observation, op, filters=None):
    if op != operation(op["phase"], op["ray"], op["magnitude"]):
        raise ValueError("Altered operation")
    n = len(voltage)
    if weights.shape != (n, n) or n < 10 or np.any(weights[:, -2:] != 0):
        raise ValueError("Output-only calibration requires no output feedback")
    if not np.isfinite(weights).all() or not np.isfinite(voltage).all():
        raise ValueError("Nonfinite input")
    v = np.array(voltage, dtype=np.float64, copy=True)
    spikes, counts = np.zeros(n), np.zeros(n)
    drive = encoder.encode(observation)
    history = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes")}
    events = {}
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))
    for tick in range(1, 21):
        if tick == op["phase"]:
            before, nominal = v.copy(), np.zeros(n)
            nominal[-2:] = op["delta_output"]
            if not op["is_sham"]:
                v[-2:] += nominal[-2:]
            events.update(tick=np.array([tick]), before=before[None, :],
                          nominal_delta=nominal[None, :], actual_delta=(v - before)[None, :],
                          after=v.copy()[None, :])
        v *= 0.8
        if tick == op["phase"]:
            events["after_leak"] = v.copy()[None, :]
        synaptic = weights @ spikes if spikes.any() else np.zeros(n)
        v += synaptic
        v[:8] += drive * 1.0 / 5.0
        fired = v >= 0.4
        history["v_pre"].append(v.copy())
        history["synaptic"].append(synaptic)
        spikes = fired.astype(np.float64)
        v[fired] = 0.0
        counts += spikes
        if filters is not None:
            filters[:] = decay[:, None] * filters + (1 - decay[:, None]) * spikes
        history["v_post"].append(v.copy())
        history["spikes"].append(fired)
    return int(np.argmax(counts[-2:])), counts, v, {k: np.asarray(x) for k, x in history.items()}, events


def simulate_fixed(weights, encoder, initial, inputs, op):
    if weights.shape != (128, 128) or np.asarray(inputs).shape != (6, 4):
        raise ValueError("128-neuron model and six observations required")
    if np.any(weights[:, -2:]) or np.any(initial["previous_spikes"]) or np.any(initial["window_counts"]):
        raise ValueError("No output feedback and native boundary required")
    v, rates = initial["v"].copy(), initial["filters"].copy()
    rows = {k: [] for k in ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters")}
    dense = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes", "counts_after")}
    events = None
    for index, observation in enumerate(inputs):
        rows["observations"].append(observation.copy())
        rows["start_v"].append(v.copy())
        if index == 0:
            action, count, v, trace, events = directed_window(weights, encoder, v, observation, op, rates)
        else:
            action, count, v, trace = window(weights, encoder, v, observation, True, rates)
        for key, value in (("counts", count), ("actions", action), ("window_final_v", v), ("window_final_filters", rates)):
            rows[key].append(np.array(value, copy=True))
        for key in trace:
            dense[key].append(trace[key])
        dense["counts_after"].append(np.cumsum(trace["spikes"], axis=0).astype(np.uint8))
    result = {k: np.asarray(v) for k, v in rows.items()}
    result.update({"dense_" + k: np.asarray(v) for k, v in dense.items()})
    result.update({"injection_" + k: v for k, v in events.items()})
    return result
