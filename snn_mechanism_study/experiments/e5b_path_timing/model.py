"""Causal checkpoint forks using the frozen E5 20+16 numerical kernel."""

import numpy as np
from ..e5_predictive_correction.model import VoltageMemory, probe
from ..e6_long_memory.model import mask_select
from ..e2_m1.environment import clone

TRACE = ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "voltage_injection", "reference_pre",
         "reference_post", "reference_spikes", "effective_v_post", "base_correction_mask", "memory_mask",
         "memory_before", "memory_after", "probe_horizon", "long_first_difference", "long_min_margin", "priority_score")


def operation(window=None, target=None, delta=0., tick=None):
    if target is None:
        if window is not None or delta != 0 or tick is not None:
            raise ValueError("Noncanonical no-operation")
        return {"window": None, "target": None, "delta": 0., "tick": None, "cost": 0., "id": "z"}
    if type(window) is not int or not 0 <= window < 20 or type(target) is not int or not 8 <= target < 126:
        raise ValueError("Unregistered window or hidden target")
    if delta not in (-1.8, -.6, .6, 1.8) or type(tick) is not int or not 0 <= tick < 19:
        raise ValueError("Amplitude or internal tick outside frozen bounds")
    return {"window": window, "target": target, "delta": float(delta), "tick": tick, "cost": abs(float(delta)),
            "id": f"w{window+1:02d}_h{target:03d}_{'p' if delta>0 else 'n'}{6 if abs(delta)==.6 else 18:02d}_k{tick+1:02d}"}


def restore(w0, wd, initial, baseline, window, tick=0):
    actor = VoltageMemory(w0, wd, initial)
    if window == 0 and tick == 0:
        return actor
    wi, ki = (window, tick - 1) if tick else (window - 1, 19)
    actor.rv = baseline["reference_post"][wi, ki].copy()
    core = baseline["base_correction_mask"][wi, ki]
    cache = baseline["memory_mask"][wi, ki]
    assert not (core & cache).any()
    actor.indices = np.flatnonzero(core)
    actor.values = baseline["dense_v_post"][wi, ki, actor.indices].copy()
    actor.mi = np.flatnonzero(cache)
    actor.mv = baseline["memory_after"][wi, ki, actor.mi].copy()
    expected = baseline["effective_v_post"][wi, ki]
    if tick == 0 and window < len(baseline["start_v"]):
        np.testing.assert_array_equal(expected, baseline["start_v"][window])
    np.testing.assert_array_equal(actor.state(), expected)
    assert len(actor.indices[(actor.indices >= 8) & (actor.indices < 126)]) <= 20 and len(actor.mi) <= 16
    return actor


def resume_window(w0, wd, initial, encoder, baseline, window, op):
    if op != operation(op["window"], op["target"], op["delta"], op["tick"]):
        raise ValueError("Changed local operation")
    begin = op["tick"] if op["target"] is not None else 0
    assert op["target"] is None or op["window"] == window
    actor = restore(w0, wd, initial, baseline, window, begin)
    previous = baseline["dense_spikes"][window, begin - 1].astype(float) if begin else np.zeros(128)
    rp = baseline["reference_spikes"][window, begin - 1].astype(float) if begin else np.zeros(128)
    counts = baseline["dense_spikes"][window, :begin].sum(axis=0).astype(np.int64)
    rows = {key: [np.array(x, copy=True) for x in baseline[key][window, :begin]] for key in TRACE}
    drive = encoder.encode(baseline["observations"][window]) / 5.
    zero_commands = np.zeros((20, 128))
    for tick in range(begin, 20):
        memory = actor.memory_vector()
        oldmask = memory != 0
        current = wd @ previous if previous.any() else np.zeros(128)
        u, ur = .8 * actor.state(), .8 * actor.rv
        u += current
        ur += w0 @ rp if rp.any() else np.zeros(128)
        u[:8] += drive
        ur[:8] += drive
        q = np.zeros(128)
        if op["target"] is not None and tick == begin:
            q[op["target"]] = op["delta"]
        u += q
        fired, rfired = u >= .4, ur >= .4
        raw, actor.rv = np.where(fired, 0., u), np.where(rfired, 0., ur)
        # Fork now; the common prefix did not anticipate the future intervention.
        h, first, margin = probe(raw, actor.rv, fired, wd, drive, zero_commands, tick)
        delta = raw - actor.rv
        score = .8 * np.abs(delta) * actor.reach / (.4 + margin)
        core = mask_select(delta, first, score, 20)
        interfaces = np.r_[np.arange(8), [126, 127]]
        core[interfaces] = delta[interfaces] != 0
        candidate = raw - np.where(core, raw, actor.rv)
        candidate[:8], candidate[126:] = 0., 0.
        ms = .8 * np.abs(candidate) * actor.reach / (.4 + margin)
        ms[oldmask] *= 2.
        cache = mask_select(candidate, first, ms, 16, excluded=core)
        actor.indices, actor.values = np.flatnonzero(core), raw[core].copy()
        actor.mi, actor.mv = np.flatnonzero(cache), candidate[cache].copy()
        values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired, "dense_synaptic": current,
            "voltage_injection": q, "reference_pre": ur, "reference_post": actor.rv, "reference_spikes": rfired,
            "effective_v_post": actor.state(), "base_correction_mask": core, "memory_mask": cache,
            "memory_before": memory, "memory_after": actor.memory_vector(), "probe_horizon": h,
            "long_first_difference": first, "long_min_margin": margin, "priority_score": score}
        for key, value in values.items():
            rows[key].append(np.array(value, copy=True))
        previous, rp = fired.astype(float), rfired.astype(float)
        counts += fired
    return {"observations": baseline["observations"][window:window+1].copy(),
        "start_v": baseline["start_v"][window:window+1].copy(), "actions": np.array([int(np.argmax(counts[-2:]))]),
        "counts": counts[None], **{key: np.asarray(value)[None] for key, value in rows.items()}}, actor


def continuation(w0, wd, initial, encoder, snapshot, baseline, local, op):
    window = op["window"]
    actor = restore(w0, wd, initial, local, 1, 0)
    env, obs = clone(snapshot)
    rows = {key: [np.array(v, copy=True) for v in baseline[key][:window]] for key in baseline}
    try:
        for wi in range(window):
            np.testing.assert_array_equal(obs, baseline["observations"][wi])
            obs, _, terminated, truncated, _ = env.step(int(baseline["actions"][wi]))
            assert not (terminated or truncated)
            np.testing.assert_array_equal(env.unwrapped.state, baseline["environment_state_after"][wi])
        np.testing.assert_array_equal(obs, local["observations"][0])
        horizon = 500 - snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
        for wi in range(window, horizon):
            observation = obs.copy()
            if wi == window:
                action, counts = int(local["actions"][0]), local["counts"][0].copy()
                start = local["start_v"][0].copy()
                trace = {key: local[key][0].copy() for key in TRACE}
            else:
                start = actor.state()
                action, counts, trace = actor.forward(encoder.encode(obs) / 5., np.zeros((20, 128)))
            obs, _, terminated, truncated, _ = env.step(action)
            values = {"observations": observation, "start_v": start, "actions": action, "counts": counts,
                "terminated": terminated, "truncated": truncated,
                "environment_state_after": np.asarray(env.unwrapped.state).copy(), **trace}
            for key, value in values.items():
                rows[key].append(np.array(value, copy=True))
            if terminated or truncated:
                break
    finally:
        env.close()
    return {key: np.asarray(value) for key, value in rows.items()}
