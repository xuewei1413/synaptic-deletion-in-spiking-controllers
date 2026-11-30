"""Known hidden voltage input; no truth-state or future-observation access."""

import numpy as np
from ..e6_long_memory.model import LongMemory, mask_select
from ..e7_unseen_intervention.model import validate_weights
from ..e2_m1.environment import clone


def operation(target=None, delta=0., tick=None):
    if target is None:
        if delta != 0 or tick is not None:
            raise ValueError("Noncanonical no-operation")
        return {"target": None, "delta": 0., "tick": None, "cost": 0., "id": "z"}
    if type(target) is not int or not 8 <= target < 126 or delta not in (-1.8, -.6, .6, 1.8) or tick not in (2, 14):
        raise ValueError("Unregistered single-step hidden operation")
    return {"target": target, "delta": float(delta), "tick": tick, "cost": abs(float(delta)),
            "id": f"h{target:03d}_{'p' if delta > 0 else 'n'}{6 if abs(delta) == .6 else 18:02d}_k{tick + 1:02d}"}


def schedule(op, window):
    if op != operation(op["target"], op["delta"], op["tick"]) or window < 0:
        raise ValueError("Changed operation definition")
    q = np.zeros((20, 128))
    if window == 0 and op["target"] is not None:
        q[op["tick"], op["target"]] = op["delta"]
    return q


def probe(post, reference, fired, wd, drive, commands, tick):
    h = min(16, 19 - tick)
    first, margin = np.full(128, 17, np.int8), np.full(128, np.inf) if h else np.zeros(128)
    keep, drop, previous = post.copy(), reference.copy(), fired.astype(float)
    for delay in range(1, h + 1):
        current = wd @ previous if previous.any() else np.zeros(128)
        a, b = .8 * keep, .8 * drop
        a += current
        b += current
        a[:8] += drive
        b[:8] += drive
        a += commands[tick + delay]
        b += commands[tick + delay]
        sa, sb = a >= .4, b >= .4
        first[(first == 17) & (sa != sb)] = delay
        margin = np.minimum(margin, np.abs(a - .4))
        keep, drop, previous = np.where(sa, 0., a), np.where(sb, 0., b), sa.astype(float)
    return h, first, margin


class VoltageMemory(LongMemory):
    def __init__(self, w0, wd, initial, variant="memory_rebuild"):
        validate_weights(w0, wd)
        if variant not in ("memory_rebuild", "full_reference"):
            raise ValueError("Unregistered predictor")
        super().__init__(w0, wd, initial, variant)

    def forward(self, drive, commands):
        drive, commands = np.asarray(drive, float), np.asarray(commands, float)
        if drive.shape != (8,) or commands.shape != (20, 128) or not np.isfinite(drive).all() or not np.isfinite(commands).all():
            raise ValueError("Current drive and known finite voltage schedule required")
        previous, rp, rows = np.zeros(128), np.zeros(128), {}
        for tick in range(20):
            memory = self.memory_vector()
            oldmask = memory != 0
            current = self.wd @ previous if previous.any() else np.zeros(128)
            u, ur = .8 * self.state(), .8 * self.rv
            u += current
            ur += self.w0 @ rp if rp.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            u += commands[tick]
            fired, rfired = u >= .4, ur >= .4
            raw, self.rv = np.where(fired, 0., u), np.where(rfired, 0., ur)
            h, first, margin = probe(raw, self.rv, fired, self.wd, drive, commands, tick)
            delta = raw - self.rv
            score = .8 * np.abs(delta) * self.reach / (.4 + margin)
            core = mask_select(delta, first, score, self.capacity)
            interface = np.r_[np.arange(8), [126, 127]]
            core[interface] = delta[interface] != 0
            candidate = raw - np.where(core, raw, self.rv)
            candidate[:8], candidate[126:] = 0., 0.
            mscore = .8 * np.abs(candidate) * self.reach / (.4 + margin)
            mscore[oldmask] *= 2.
            cache = mask_select(candidate, first, mscore, self.memory_capacity, excluded=core)
            self.mi, self.mv = np.flatnonzero(cache), candidate[cache].copy()
            self.indices, self.values = np.flatnonzero(core), raw[core].copy()
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired, "dense_synaptic": current,
                "voltage_injection": commands[tick], "reference_pre": ur, "reference_post": self.rv,
                "reference_spikes": rfired, "effective_v_post": self.state(), "base_correction_mask": core,
                "memory_mask": cache, "memory_before": memory, "memory_after": self.memory_vector(),
                "probe_horizon": h, "long_first_difference": first, "long_min_margin": margin, "priority_score": score}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            previous, rp = fired.astype(float), rfired.astype(float)
        data = {k: np.asarray(v) for k, v in rows.items()}
        counts = data["dense_spikes"].sum(axis=0)
        return int(np.argmax(counts[-2:])), counts, data


def rollout(w0, wd, initial, encoder, snapshot, op, prediction=True, variant="memory_rebuild", replay=None):
    if replay is not None:
        raise ValueError("E5 never accepts future true observations")
    validate_weights(w0, wd)
    actor = VoltageMemory(w0, wd, initial, variant) if prediction else None
    env, obs = clone(snapshot)
    state, rows = initial.copy(), {}
    n = 500 - snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    try:
        for wi in range(n):
            start, observation = actor.state() if actor else state.copy(), obs.copy()
            drive, commands = encoder.encode(obs) / 5., schedule(op, wi)
            if actor:
                action, counts, trace = actor.forward(drive, commands)
            else:
                trace = {k: [] for k in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "voltage_injection")}
                previous = np.zeros(128)
                for q in commands:
                    state *= .8
                    current = wd @ previous if previous.any() else np.zeros(128)
                    state += current
                    state[:8] += drive
                    state += q
                    pre, fired = state.copy(), state >= .4
                    state[fired] = 0.
                    for key, value in (("dense_v_pre", pre), ("dense_v_post", state), ("dense_spikes", fired),
                                       ("dense_synaptic", current), ("voltage_injection", q)):
                        trace[key].append(np.array(value, copy=True))
                    previous = fired.astype(float)
                trace = {k: np.asarray(v) for k, v in trace.items()}
                counts = trace["dense_spikes"].sum(axis=0)
                action = int(np.argmax(counts[-2:]))
            obs, _, terminated, truncated, _ = env.step(action)
            values = {"observations": observation, "start_v": start, "actions": action, "counts": counts,
                "terminated": terminated, "truncated": truncated,
                "environment_state_after": np.asarray(env.unwrapped.state).copy(), **trace}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if terminated or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}
