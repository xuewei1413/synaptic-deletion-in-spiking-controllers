"""One hidden-neuron pre-leak increment with native M1 arithmetic."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from .design import validate_operation


def directed_window(weights, encoder, voltage, observation, op, filters=None):
    n = len(voltage)
    validate_operation(op, n)
    if weights.shape != (n, n) or not np.isfinite(weights).all() or not np.isfinite(voltage).all():
        raise ValueError("Invalid input arrays")
    v = np.array(voltage, dtype=np.float64, copy=True)
    spikes, counts = np.zeros(n), np.zeros(n)
    drive = encoder.encode(observation)
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))
    history = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes")}
    events = {}
    for tick in range(1, 21):
        if tick == op["phase"]:
            before, nominal = v.copy(), np.zeros(n)
            if op["arm"] != "sham":
                nominal[op["target"]] = op["delta_v"]
                v[op["target"]] += op["delta_v"]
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
        raise ValueError("M1 model and six replay observations required")
    if np.any(weights[:, -2:]) or np.any(np.diag(weights)):
        raise ValueError("Original topology constraints changed")
    if np.any(initial["previous_spikes"]) or np.any(initial["window_counts"]):
        raise ValueError("Native boundary must clear spikes and counts")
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
        for key, value in trace.items():
            dense[key].append(value)
        dense["counts_after"].append(np.cumsum(trace["spikes"], axis=0).astype(np.uint8))
    result = {k: np.asarray(v) for k, v in rows.items()}
    result.update({"dense_" + k: np.asarray(v) for k, v in dense.items()})
    result.update({"injection_" + k: v for k, v in events.items()})
    return result
