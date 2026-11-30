"""Finite output voltage operations and autonomous native M1 feedback."""

from copy import deepcopy
from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e2_m1.environment import clone
from .design import validate, output_delta


def directed_window(weights, encoder, voltage, observation, op, wi, filters):
    validate(op)
    v = np.array(voltage, dtype=np.float64, copy=True)
    spikes, counts = np.zeros(128), np.zeros(128)
    drive = encoder.encode(observation)
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))
    rows = {key: [] for key in ("v_pre", "v_post", "synaptic", "spikes", "counts_after",
            "output_native_pre", "output_requested_delta", "output_delta")}
    for tick in range(1, 21):
        v *= 0.8
        synaptic = weights @ spikes if spikes.any() else np.zeros(128)
        v += synaptic
        v[:8] += drive * 1.0 / 5.0
        native = v[-2:].copy()
        requested, delta = output_delta(native, op, wi, tick)
        v[-2:] += delta
        fired = v >= 0.4
        rows["v_pre"].append(v.copy())
        rows["synaptic"].append(synaptic)
        rows["spikes"].append(fired)
        rows["output_native_pre"].append(native)
        rows["output_requested_delta"].append(requested)
        rows["output_delta"].append(delta)
        spikes = fired.astype(float)
        v[fired] = 0.0
        counts += spikes
        filters[:] = decay[:, None] * filters + (1 - decay[:, None]) * spikes
        rows["v_post"].append(v.copy())
        rows["counts_after"].append(counts.astype(np.uint8))
    readout = int(np.argmax(counts[-2:]))
    action = int(op["direction"]) if op["arm"] == "interface" and wi < op["duration"] else readout
    return action, readout, counts, v, {k: np.asarray(values) for k, values in rows.items()}


def simulate(weights, encoder, initial, op, *, snapshot=None, inputs=None):
    validate(op)
    if (snapshot is None) == (inputs is None):
        raise ValueError("Exactly one of a cloned environment or fixed inputs is required")
    if weights.shape != (128, 128) or not np.isfinite(weights).all() or np.any(weights[:, -2:]) or np.any(np.diag(weights)):
        raise ValueError("Original M1 topology required")
    if np.any(initial["previous_spikes"]) or np.any(initial["window_counts"]):
        raise ValueError("Native window boundary required")
    if not np.isfinite(initial["v"]).all() or not np.isfinite(initial["filters"]).all():
        raise ValueError("Finite initial state required")
    closed = snapshot is not None
    if not closed and (op["arm"] == "interface" or np.asarray(inputs).shape != (20, 4)):
        raise ValueError("Twenty fixed observations, without interface override, required")
    env, obs = clone(snapshot) if closed else (None, None)
    clock = env._elapsed_steps if closed else 0
    v, rates = initial["v"].copy(), initial["filters"].copy()
    rows = {key: [] for key in ("observations", "start_v", "counts", "actions", "neural_actions",
                                "window_final_v", "window_final_filters")}
    dense = {}
    if closed:
        rows.update({k: [] for k in ("next_observations", "environment_states", "environment_state_after",
                                    "elapsed_steps", "rewards", "terminated", "truncated")})
    rng = []
    try:
        for wi in range(500-clock if closed else 20):
            if not closed:
                obs = np.asarray(inputs[wi]).copy()
            rows["observations"].append(obs.copy())
            rows["start_v"].append(v.copy())
            if closed:
                rows["environment_states"].append(np.asarray(env.unwrapped.state).copy())
                rows["elapsed_steps"].append(env._elapsed_steps)
                rng.append(deepcopy(env.unwrapped.np_random.bit_generator.state))
            action, readout, count, v, trace = directed_window(weights, encoder, v, obs, op, wi, rates)
            for key, value in (("counts", count), ("actions", action), ("neural_actions", readout),
                                ("window_final_v", v), ("window_final_filters", rates)):
                rows[key].append(np.array(value, copy=True))
            for key, value in trace.items():
                dense.setdefault("dense_" + key, []).append(value)
            if closed:
                obs, reward, term, trunc, _ = env.step(action)
                for key, value in (("next_observations", obs.copy()), ("environment_state_after", np.asarray(env.unwrapped.state).copy()),
                                   ("rewards", reward), ("terminated", term), ("truncated", trunc)):
                    rows[key].append(value)
                if term or trunc:
                    break
        ending = dict(environment_advanced=closed, windows=len(rows["actions"]), initial_elapsed_steps=clock,
                      environment_rng_before=rng, future_reference_consumed=False)
        if closed:
            ending.update(elapsed_steps_end=env._elapsed_steps,
                          environment_rng_end=deepcopy(env.unwrapped.np_random.bit_generator.state))
    finally:
        if env is not None:
            env.close()
    return {k: np.asarray(values) for k, values in {**rows, **dense}.items()}, ending
