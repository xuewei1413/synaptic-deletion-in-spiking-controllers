"""Native M1 with explicitly separated voltage-command and matched-output arms."""

import time
from .storage import np, operation
from ..e2_m1.environment import clone


def delta(native, op, window, tick):
    request = np.zeros(2)
    if window >= op["duration"] or op["arm"] == "sham":
        return request, request.copy()
    direction = op["direction"]
    if op["arm"] == "voltage" and tick < 3:
        request[:] = op["increment"]
        request[1 - direction] *= -1
    elif op["arm"] == "matched":
        if native[direction] < .4:
            request[direction] = op["fire_target"] - native[direction]
        request[1 - direction] = op["silent_target"] - native[1 - direction]
    return request, np.clip(request, -op["cap"], op["cap"])


def simulate(weights, encoder, initial, environment, replay, op, mode):
    if op != operation(op["arm"], op["direction"], op["duration"]):
        raise ValueError("Unregistered operation constants")
    if np.any(weights[:, -2:]) or np.any(np.diag(weights)):
        raise ValueError("Native no-output-feedback model required")
    if (mode == "fixed_input") != (replay is not None):
        raise ValueError("Replay isolation differs")
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    v, rows = initial.copy(), {}
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    started = time.perf_counter()
    try:
        for wi in range(n):
            obs = observation.copy() if env else replay[wi].copy()
            drive = encoder.encode(obs)
            start = v.copy()
            previous, counts = np.zeros(128), np.zeros(128, dtype=np.int64)
            trace = {k: [] for k in ("dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after",
                                     "native_output_pre", "requested_delta", "output_delta")}
            for tick in range(20):
                v *= .8
                synaptic = weights @ previous if previous.any() else np.zeros(128)
                v += synaptic
                v[:8] += drive * 1. / 5.
                native = v[-2:].copy()
                requested, actual = delta(native, op, wi, tick)
                v[-2:] += actual
                pre = v.copy()
                fired = v >= .4
                v[fired] = 0.
                counts += fired
                for key, value in (("dense_v_pre", pre), ("dense_v_post", v), ("dense_synaptic", synaptic),
                    ("dense_spikes", fired), ("dense_counts_after", counts.astype(np.uint8)),
                    ("native_output_pre", native), ("requested_delta", requested), ("output_delta", actual)):
                    trace[key].append(np.array(value, copy=True))
                previous = fired.astype(float)
            action = int(np.argmax(counts[-2:]))
            values = {"observations": obs, "start_v": start, "actions": action, "counts": counts,
                      "window_final_v": v, **{k: np.asarray(value) for k, value in trace.items()}}
            if env:
                state = np.asarray(env.unwrapped.state).copy()
                observation, reward, terminated, truncated, _ = env.step(action)
                values.update(environment_states=state, environment_state_after=np.asarray(env.unwrapped.state).copy(),
                    next_observations=observation.copy(), rewards=reward, terminated=terminated, truncated=truncated)
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    return {k: np.asarray(v) for k, v in rows.items()}, {"seconds_without_compression": time.perf_counter() - started,
        "future_reference_inputs": mode == "fixed_input", "neural_state_from_native_initialization_only": True,
        "direct_action_override": False, "output_has_no_outgoing_edges": True}
