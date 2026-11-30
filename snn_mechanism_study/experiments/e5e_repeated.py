"""Scheduled replay for repeated E5 interventions, using the frozen kernels."""

from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

from .e2_m1.environment import clone
from .e5b_path_timing.model import TRACE, operation, resume_window
from .e5b_path_timing.policy import screen
from .e5_predictive_correction.model import VoltageMemory


@dataclass(frozen=True)
class Pulse:
    window: int
    target: int
    delta: float
    tick: int


def schedule(pulses, horizon, assist_steps):
    if type(horizon) is not int or type(assist_steps) is not int or not 0 <= assist_steps <= horizon or horizon < 1:
        raise ValueError("Invalid observation or assistance horizon")
    by_window = {}
    cost = 0
    for p in pulses:
        if type(p.window) is not int or not 0 <= p.window < assist_steps or p.window in by_window:
            raise ValueError("At most one pulse per window and none after withdrawal")
        operation(0, p.target, p.delta, p.tick)
        if p.target is None:
            raise ValueError("Schedule entries must be nonzero pulses")
        cost += round(10 * abs(p.delta))
        by_window[p.window] = p
    if len(by_window) > 8 or cost > 48:
        raise ValueError("Pulse count or amplitude budget exceeded")
    return by_window


def native_window(state, wd, drive, p):
    state = state.copy()
    previous = np.zeros(128)
    trace = {k: [] for k in TRACE[:5]}
    for tick in range(20):
        state *= .8
        current = wd @ previous if previous.any() else np.zeros(128)
        state += current
        state[:8] += drive
        q = np.zeros(128)
        if p is not None and tick == p.tick:
            q[p.target] = p.delta
        state += q
        pre, fired = state.copy(), state >= .4
        state[fired] = 0.
        for key, value in zip(trace, (pre, state, fired, current, q)):
            trace[key].append(value.copy())
        previous = fired.astype(float)
    trace = {k: np.asarray(v) for k, v in trace.items()}
    counts = trace["dense_spikes"].sum(axis=0)
    return int(np.argmax(counts[-2:])), counts, trace, state


def predicted_window(actor, prior, w0, wd, initial, encoder, obs, p):
    drive = encoder.encode(obs) / 5.
    zero = np.zeros((20, 128))
    if p is None:
        action, counts, trace = actor.forward(drive, zero)
        return action, counts, trace, actor
    start = actor.state()
    # Restore from the delivered history, not from an unoperated trajectory.
    _, _, unoperated = copy(actor).forward(drive, zero)
    local_window = int(prior is not None)
    baseline = {k: np.stack([prior[k], v] if prior is not None else [v])
                for k, v in unoperated.items()}
    baseline["observations"] = np.repeat(obs[None], local_window + 1, axis=0)
    baseline["start_v"] = np.repeat(start[None], local_window + 1, axis=0)
    local, actor = resume_window(w0, wd, initial, encoder, baseline, local_window,
                                 operation(local_window, p.target, p.delta, p.tick))
    return int(local["actions"][0]), local["counts"][0], {k: local[k][0] for k in TRACE}, actor


def normalized_margin(state, params):
    return float(min(1 - abs(state[0]) / params["x_threshold"],
                     1 - abs(state[2]) / params["theta_threshold_radians"]))


def forecast(actor, prior, args, env, obs, p, steps):
    w0, wd, initial, encoder, snapshot = args
    branch, actor = deepcopy(env), copy(actor)
    margin, first_trace = float("inf"), None
    try:
        for j in range(steps):
            action, counts, trace, actor = predicted_window(actor, prior, w0, wd, initial, encoder, obs,
                                                           p if j == 0 else None)
            if j == 0:
                first_trace = {k: v[None] for k, v in trace.items()}
                first_trace.update(actions=np.array([action]), counts=counts[None])
            prior = trace
            obs, _, failed, truncated, _ = branch.step(action)
            margin = min(margin, normalized_margin(branch.unwrapped.state, snapshot["parameters"]))
            if failed or truncated:
                break
        return (not failed, j + 1, margin), first_trace
    finally:
        branch.close()


def choose_pulse(actor, prior, args, env, obs, window, arm, remaining):
    base, trace = forecast(actor, prior, args, env, obs, None, 8)
    if arm == "risk" and base[0] and base[2] > .20:
        return None, base, 0
    candidates = screen({"targets": []}, args[1], trace)["candidates"]
    best, chosen, tested = base, None, 0
    for amplitude in (.6, 1.8):
        if round(amplitude * 10) > remaining:
            continue
        # Give both amplitudes a separate quota in the closed-loop comparison.
        for c in [c for c in candidates if c["operation"]["cost"] == amplitude][:4]:
            op = c["operation"]
            p = Pulse(window, op["target"], op["delta"], op["tick"])
            score, _ = forecast(actor, prior, args, env, obs, p, 8)
            tested += 1
            if score > best:
                chosen, best = p, score
    return chosen, best, tested


def replay(w0, wd, initial, encoder, snapshot, pulses=(), *, prediction, horizon=1000, assist_steps=500,
           arm=None, ledger=None):
    """Replay an explicit schedule, with no future true input or state reset."""
    by_window = schedule(pulses, horizon, assist_steps)
    if arm is not None and (arm not in ("risk", "fixed") or by_window or prediction or ledger is None):
        raise ValueError("Online development requires a native run and a decision ledger")
    actor = VoltageMemory(w0, wd, initial)
    state = np.asarray(initial, float).copy()
    prior, rows = None, {}
    used, cost = 0, 0
    env, obs = clone(snapshot)
    env._max_episode_steps = env._elapsed_steps + horizon
    try:
        for window in range(horizon):
            p = by_window.get(window)
            if arm and window < assist_steps and used < 8 and cost < 48:
                due = window % (5 if arm == "risk" else 60) == 0
                if due:
                    p, score, tested = choose_pulse(actor, prior, (w0, wd, initial, encoder, snapshot),
                                                    env, obs, window, arm, 48 - cost)
                    ledger.append({"window": window, "pulse": vars(p) if p else None,
                                   "forecast_score": score, "candidates_tested": tested})
                    if p:
                        used += 1
                        cost += round(10 * abs(p.delta))
            observation = obs.copy()
            start = actor.state() if prediction else state.copy()
            if prediction:
                action, counts, trace, actor = predicted_window(actor, prior, w0, wd, initial, encoder, obs, p)
                prior = trace
            else:
                action, counts, trace, state = native_window(state, wd, encoder.encode(obs) / 5., p)
                if arm:
                    pa, pc, prior, actor = predicted_window(actor, prior, w0, wd, initial, encoder, obs, p)
                    if p:
                        ledger[-1].update(action_exact=bool(pa == action),
                                          output_counts_exact=bool(np.array_equal(pc[-2:], counts[-2:])),
                                          output_spikes_exact=bool(np.array_equal(
                                              prior["dense_spikes"][:, -2:], trace["dense_spikes"][:, -2:])))
            obs, _, terminated, truncated, _ = env.step(action)
            values = {"observations": observation, "start_v": start, "actions": action,
                      "counts": counts, "terminated": terminated, "truncated": truncated,
                      "environment_state_after": np.asarray(env.unwrapped.state).copy(), **trace}
            for k, value in values.items():
                rows.setdefault(k, []).append(value)
            if terminated or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}


def endpoints(data, snapshot, assist_steps):
    params = snapshot["parameters"]
    states = data["environment_state_after"]
    x_margin = params["x_threshold"] - np.abs(states[:, 0])
    angle_margin = params["theta_threshold_radians"] - np.abs(states[:, 2])
    failed = bool(data["terminated"][-1])
    steps = len(states)
    reached_withdrawal = steps >= assist_steps and not (failed and steps == assist_steps)
    delivered = data["voltage_injection"]
    return {"steps": steps, "failed": failed, "min_cart_margin": float(x_margin.min()),
            "min_angle_margin": float(angle_margin.min()), "pulse_count": int(np.count_nonzero(delivered)),
            "total_amplitude": float(np.abs(delivered).sum()),
            "withdrawal_steps": steps - assist_steps if reached_withdrawal else None,
            "withdrawal_outcome": ("failed" if failed else "observation_limit") if reached_withdrawal else "not_reached"}
