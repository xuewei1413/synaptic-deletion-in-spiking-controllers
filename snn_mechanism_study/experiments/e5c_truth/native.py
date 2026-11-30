"""Full-state original M1 recurrence; no prediction state or future observations."""

import numpy as np
from ..e5b_path_timing.model import operation
from ..e7_unseen_intervention.model import validate_weights
from ..e2_m1.environment import clone
from ..e6_state_restoration.review import environment_check


def commands(op, window):
    if op != operation(op["window"], op["target"], op["delta"], op["tick"]):
        raise ValueError("Changed frozen intervention")
    q = np.zeros((20, 128))
    if op["target"] is not None and window == op["window"]:
        q[op["tick"], op["target"]] = op["delta"]
    return q


def rollout(w0, wd, initial, encoder, snapshot, op):
    validate_weights(w0, wd)
    state = np.asarray(initial, float).copy()
    if state.shape != (128,) or not np.isfinite(state).all():
        raise ValueError("Complete finite initial M1 state required")
    commands(op, 0)
    env, observation = clone(snapshot)
    rows = {}
    horizon = 500 - snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    try:
        for wi in range(horizon):
            start, obs = state.copy(), observation.copy()
            drive = encoder.encode(obs) / 5.
            previous = np.zeros(128)
            trace = {key: [] for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "voltage_injection")}
            for q in commands(op, wi):
                state *= .8
                current = wd @ previous if previous.any() else np.zeros(128)
                state += current
                state[:8] += drive
                state += q
                before, fired = state.copy(), state >= .4
                state[fired] = 0.
                for key, value in (("dense_v_pre", before), ("dense_v_post", state), ("dense_spikes", fired),
                                   ("dense_synaptic", current), ("voltage_injection", q)):
                    trace[key].append(np.array(value, copy=True))
                previous = fired.astype(float)
            trace = {key: np.asarray(value) for key, value in trace.items()}
            counts = trace["dense_spikes"].sum(axis=0)
            action = int(np.argmax(counts[-2:]))
            observation, _, terminated, truncated, _ = env.step(action)
            values = {"observations": obs, "start_v": start, "actions": action, "counts": counts,
                "terminated": terminated, "truncated": truncated,
                "environment_state_after": np.asarray(env.unwrapped.state).copy(), **trace}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if terminated or truncated:
                break
    finally:
        env.close()
    return {key: np.asarray(value) for key, value in rows.items()}


def review(data, wd, initial, encoder, snapshot, op):
    state = np.asarray(initial, float).copy()
    for wi in range(len(data["actions"])):
        np.testing.assert_array_equal(data["start_v"][wi], state)
        previous = np.zeros(128)
        drive = encoder.encode(data["observations"][wi]) / 5.
        for tick in range(20):
            q = np.zeros(128)
            if op["target"] is not None and wi == op["window"] and tick == op["tick"]:
                q[op["target"]] = op["delta"]
            current = wd @ previous if previous.any() else np.zeros(128)
            u = .8 * state
            u += current
            u[:8] += drive
            u += q
            fired = u >= .4
            state = np.where(fired, 0., u)
            for key, value in (("dense_v_pre", u), ("dense_v_post", state), ("dense_spikes", fired),
                               ("dense_synaptic", current), ("voltage_injection", q)):
                np.testing.assert_array_equal(data[key][wi, tick], value, err_msg=f"{key}/{wi}/{tick}")
            previous = fired.astype(float)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    expected = int(op["target"] is not None and len(data["actions"]) > op["window"])
    assert np.count_nonzero(data["voltage_injection"]) == expected
    return {"passed": True, "ticks": len(data["actions"]) * 20,
        "operation_applicable": op["target"] is not None, "operation_delivered": bool(expected),
        "budget_delivered": float(np.abs(data["voltage_injection"]).sum()),
        "environment": environment_check(data, snapshot)}
