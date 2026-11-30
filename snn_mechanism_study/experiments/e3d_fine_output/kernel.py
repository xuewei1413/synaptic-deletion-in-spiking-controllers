"""Native M1 and exact output-only replay under fixed upstream currents."""

import time
from .storage import np
from ..e2_m1.environment import clone


def operation(index=0, direction=None, duration=1):
    if type(index) is not int or not 0 <= index <= 32:
        raise ValueError("Unregistered amplitude index")
    if (not index and (direction is not None or duration != 1)) or (index and (direction not in (0, 1) or duration not in (1, 3))):
        raise ValueError("Noncanonical operation")
    return {"index": index, "increment": index / 40., "direction": direction, "duration": duration,
            "active_ticks": 3, "arm": "voltage" if index else "sham"}


def command(op, wi, tick):
    if wi >= op["duration"] or tick >= 3 or not op["index"]:
        return np.zeros(2)
    d = np.full(2, -op["increment"])
    d[op["direction"]] = op["increment"]
    return d


def validate(op):
    if op != operation(op["index"], op["direction"], op["duration"]):
        raise ValueError("Changed operation constants")


def output_replay(initial, incoming, op):
    validate(op)
    assert np.asarray(initial).shape == (2,) and incoming.shape == (20, 20, 2)
    v, rows = initial.copy(), {}
    for wi in range(20):
        start = v.copy()
        pre, post, spikes, increments = [], [], [], []
        for tick in range(20):
            v *= .8
            v += incoming[wi, tick]
            d = command(op, wi, tick)
            v += d
            pre.append(v.copy())
            s = v >= .4
            v[s] = 0.
            post.append(v.copy())
            spikes.append(s)
            increments.append(d)
        s = np.asarray(spikes)
        counts = s.sum(axis=0)
        values = {"start_v": start, "dense_v_pre": pre, "dense_v_post": post, "dense_spikes": s,
                  "output_delta": increments, "counts": counts, "actions": int(np.argmax(counts)), "window_final_v": v}
        for key, value in values.items():
            rows.setdefault(key, []).append(np.array(value, copy=True))
    return {k: np.asarray(v) for k, v in rows.items()}


def simulate(w, encoder, initial, environment, replay, op, mode):
    validate(op)
    if w.shape != (128, 128) or np.any(w[:, -2:]) or np.any(np.diag(w)):
        raise ValueError("M1 with no output feedback required")
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Invalid input isolation")
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    v, rows = initial.copy(), {}
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    started = time.perf_counter()
    try:
        for wi in range(n):
            obs = observation.copy() if env else replay[wi].copy()
            drive, start = encoder.encode(obs), v.copy()
            previous, counts = np.zeros(128), np.zeros(128, dtype=np.int64)
            trace = {k: [] for k in ("dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after", "native_output_pre", "requested_delta", "output_delta")}
            for tick in range(20):
                v *= .8
                synaptic = w @ previous if previous.any() else np.zeros(128)
                v += synaptic
                v[:8] += drive * 1. / 5.
                native, d = v[-2:].copy(), command(op, wi, tick)
                v[-2:] += d
                pre, fired = v.copy(), v >= .4
                v[fired] = 0.
                counts += fired
                for key, value in (("dense_v_pre", pre), ("dense_v_post", v), ("dense_synaptic", synaptic),
                    ("dense_spikes", fired), ("dense_counts_after", counts.astype(np.uint8)),
                    ("native_output_pre", native), ("requested_delta", d), ("output_delta", d)):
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
        "future_reference_inputs": mode == "fixed_input", "direct_action_override": False, "full_native_states": 128}
