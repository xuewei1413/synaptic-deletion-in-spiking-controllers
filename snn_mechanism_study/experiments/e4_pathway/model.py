"""Original M1 dynamics with one-tick physical connection gates."""

import numpy as np
from ..e6_long_memory.model import LongMemory, mask_select
from ..e7_unseen_intervention.model import validate_weights
from ..e2_m1.environment import clone

ROLES = ("baseline", "restore", "matched", "late", "restore_block", "block_only")


def weights(w0, wd, spec, role, window, tick):
    if role not in ROLES or not 0 <= tick < 20 or window < 0:
        raise ValueError("Unregistered gate")
    if window:
        return wd
    change = []
    if tick == 2 and role in ("restore", "restore_block"):
        change = spec["restore"]
    if tick == 2 and role == "matched":
        change = spec["matched"]
    if tick == 3 and role == "late":
        change = spec["restore"]
    block = tick == 3 and role in ("restore_block", "block_only")
    if not change and not block:
        return wd
    w = wd.copy()
    for target, source in change:
        if not (8 <= target < 126 and 8 <= source < 126 and target != source and wd[target, source] == 0 and w0[target, source] != 0):
            raise ValueError("Restoration must refer to a removed original HH edge")
        w[target, source] = w0[target, source]
    if block:
        target, source = spec["downstream"]
        if target != 126 or source != spec["target"] or wd[target, source] == 0:
            raise ValueError("Invalid downstream block")
        w[target, source] = 0.
    return w


def probe(post, reference, fired, matrices, drive, tick):
    h = min(16, 19 - tick)
    first, margin = np.full(128, 17, np.int8), np.full(128, np.inf) if h else np.zeros(128)
    keep, drop, prev = post.copy(), reference.copy(), fired.astype(float)
    for delay in range(1, h + 1):
        current = matrices[tick + delay] @ prev if prev.any() else np.zeros(128)
        a, b = .8 * keep, .8 * drop
        a += current
        b += current
        a[:8] += drive
        b[:8] += drive
        sa, sb = a >= .4, b >= .4
        first[(first == 17) & (sa != sb)] = delay
        margin = np.minimum(margin, np.abs(a - .4))
        keep, drop, prev = np.where(sa, 0., a), np.where(sb, 0., b), sa.astype(float)
    return h, first, margin


class GateMemory(LongMemory):
    def __init__(self, w0, wd, initial, variant="memory_rebuild"):
        validate_weights(w0, wd)
        if variant not in ("memory_rebuild", "full_reference"):
            raise ValueError("Unregistered E4 model")
        super().__init__(w0, wd, initial, variant)

    def forward(self, drive, matrices):
        drive = np.asarray(drive, float)
        if drive.shape != (8,) or not np.isfinite(drive).all() or len(matrices) != 20:
            raise ValueError("Current drive and known local gates required")
        previous, rprevious, rows = np.zeros(128), np.zeros(128), {}
        for tick, w in enumerate(matrices):
            memory, oldmask = self.memory_vector(), self.memory_vector() != 0
            state = self.state()
            synaptic = w @ previous if previous.any() else np.zeros(128)
            direct = (w - self.wd) @ previous if previous.any() else np.zeros(128)
            u, ur = .8 * state, .8 * self.rv
            u += synaptic
            ur += self.w0 @ rprevious if rprevious.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            fired, rfired = u >= .4, ur >= .4
            raw, self.rv = np.where(fired, 0., u), np.where(rfired, 0., ur)
            h, first, margin = probe(raw, self.rv, fired, matrices, drive, tick)
            delta = raw - self.rv
            score = .8 * np.abs(delta) * self.reach / (.4 + margin)
            core = mask_select(delta, first, score, self.capacity)
            interfaces = np.r_[np.arange(8), [126, 127]]
            core[interfaces] = delta[interfaces] != 0
            candidate = raw - np.where(core, raw, self.rv)
            candidate[:8], candidate[126:] = 0., 0.
            mscore = .8 * np.abs(candidate) * self.reach / (.4 + margin)
            mscore[oldmask] *= 2.
            cache = mask_select(candidate, first, mscore, self.memory_capacity, excluded=core)
            self.mi, self.mv = np.flatnonzero(cache), candidate[cache].copy()
            self.indices, self.values = np.flatnonzero(core), raw[core].copy()
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                "dense_synaptic": synaptic, "edit_current": direct, "reference_pre": ur,
                "reference_post": self.rv, "reference_spikes": rfired, "effective_v_post": self.state(),
                "base_correction_mask": core, "memory_mask": cache, "memory_before": memory,
                "memory_after": self.memory_vector(), "probe_horizon": h, "long_first_difference": first,
                "long_min_margin": margin, "priority_score": score}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            previous, rprevious = fired.astype(float), rfired.astype(float)
        data = {k: np.asarray(v) for k, v in rows.items()}
        counts = data["dense_spikes"].sum(axis=0)
        return int(np.argmax(counts[-2:])), counts, data


def rollout(w0, wd, initial, encoder, snapshot, spec, role, mode, replay=None, prediction=True, variant="memory_rebuild"):
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Future input isolation differs")
    validate_weights(w0, wd)
    actor = GateMemory(w0, wd, initial, variant) if prediction else None
    state = initial.copy()
    env, obs = clone(snapshot) if mode == "closed_loop" else (None, None)
    n = 500 - snapshot["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    rows = {}
    try:
        for wi in range(n):
            observation = obs.copy() if env else np.asarray(replay[wi]).copy()
            start = actor.state() if actor else state.copy()
            drive = encoder.encode(observation) / 5.
            matrices = [weights(w0, wd, spec, role, wi, tick) for tick in range(20)]
            if actor:
                action, counts, trace = actor.forward(drive, matrices)
            else:
                trace = {k: [] for k in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "edit_current")}
                previous = np.zeros(128)
                for w in matrices:
                    state *= .8
                    synaptic = w @ previous if previous.any() else np.zeros(128)
                    direct = (w - wd) @ previous if previous.any() else np.zeros(128)
                    state += synaptic
                    state[:8] += drive
                    pre, fired = state.copy(), state >= .4
                    state[fired] = 0.
                    for key, value in (("dense_v_pre", pre), ("dense_v_post", state), ("dense_spikes", fired),
                                       ("dense_synaptic", synaptic), ("edit_current", direct)):
                        trace[key].append(np.array(value, copy=True))
                    previous = fired.astype(float)
                trace = {k: np.asarray(v) for k, v in trace.items()}
                counts = trace["dense_spikes"].sum(axis=0)
                action = int(np.argmax(counts[-2:]))
            values = {"observations": observation, "start_v": start, "actions": action, "counts": counts, **trace}
            if env:
                obs, _, terminated, truncated, _ = env.step(action)
                values.update(terminated=terminated, truncated=truncated,
                              environment_state_after=np.asarray(env.unwrapped.state).copy())
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    return {k: np.asarray(v) for k, v in rows.items()}
