"""Native M1 with explicit and residual slots; no true-state or future-input access."""

import time
import numpy as np
from ..e6_risk_retention.model import RiskRetention
from ..e2_m1.environment import clone

VARIANTS = {"long20": (20, 0), "memory_rank": (20, 16), "memory_rebuild": (20, 16), "long36": (36, 0), "full_reference": (118, 0)}


def long_probe(post, reference, fired, weights, drive, tick):
    h = min(16, 19 - tick)
    first = np.full(128, 17, np.int8)
    margin = np.full(128, np.inf) if h else np.zeros(128)
    keep, drop, previous = post.copy(), reference.copy(), fired.astype(float)
    for step in range(1, h + 1):
        current = weights @ previous if previous.any() else np.zeros(128)
        uk, ud = .8 * keep, .8 * drop
        uk += current
        ud += current
        uk[:8] += drive
        ud[:8] += drive
        sk, sd = uk >= .4, ud >= .4
        new = (first == 17) & (sk != sd)
        first[new] = step
        margin = np.minimum(margin, np.abs(uk - .4))
        keep, drop, previous = np.where(sk, 0., uk), np.where(sd, 0., ud), sk.astype(float)
    return h, first, margin


def mask_select(delta, first, score, capacity, excluded=None):
    pool = [j for j in range(8, 126) if delta[j] != 0 and (excluded is None or not excluded[j])]
    order = sorted(pool, key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
    mask = np.zeros(128, bool)
    mask[order[:capacity]] = True
    return mask


def conditional_memory(memory, pre, fired):
    shadow_spikes = pre + .8 * memory >= .4
    invalid = (shadow_spikes != fired) & (memory != 0)
    residual = np.where(~fired & ~invalid, .8 * memory, 0.)
    return residual, invalid


class LongMemory(RiskRetention):
    def __init__(self, w0, wd, initial, variant):
        if variant not in VARIANTS:
            raise ValueError("Unregistered long-memory variant")
        super().__init__(w0, wd, initial)
        self.variant, (self.capacity, self.memory_capacity) = variant, VARIANTS[variant]
        self.mi, self.mv = np.empty(0, int), np.empty(0)

    def memory_vector(self):
        value = np.zeros(128)
        value[self.mi] = self.mv
        return value

    def state(self):
        value = self.rv.copy()
        value[self.indices] = self.values
        if self.variant == "memory_rebuild":
            value[self.mi] += self.mv
        return value

    def forward(self, drive):
        drive = np.asarray(drive, float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError("Only the current eight-channel drive is accepted")
        previous, ref_previous = np.zeros(128), np.zeros(128)
        counts, trace = np.zeros(128, np.int64), {}
        for tick in range(20):
            memory = self.memory_vector()
            old_memory_mask = memory != 0
            state, reference_before = self.state(), self.rv.copy()
            u, ur = .8 * state, .8 * reference_before
            u += self.wd @ previous if previous.any() else np.zeros(128)
            ur += self.w0 @ ref_previous if ref_previous.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            fired, ref_fired = u >= .4, ur >= .4
            raw, self.rv = np.where(fired, 0., u), np.where(ref_fired, 0., ur)
            residual, invalid = np.zeros(128), np.zeros(128, bool)
            if self.variant == "memory_rank":
                residual, invalid = conditional_memory(memory, u, fired)
            ranking_post = raw + residual
            horizon, first, margin = long_probe(ranking_post, self.rv, fired, self.wd, drive, tick)
            first[invalid] = 0
            score = .8 * np.abs(ranking_post - self.rv) * self.reach / (.4 + margin)
            delta = raw - self.rv
            core = mask_select(delta, first, score, self.capacity)
            interface = np.r_[np.arange(8), [126, 127]]
            core[interface] = delta[interface] != 0
            core_state = np.where(core, raw, self.rv)
            candidate = raw - core_state + residual
            candidate[:8], candidate[126:] = 0., 0.
            memory_score = .8 * np.abs(candidate) * self.reach / (.4 + margin)
            memory_score[old_memory_mask] *= 2.
            cache = mask_select(candidate, first, memory_score, self.memory_capacity,
                excluded=core if self.variant == "memory_rebuild" else None)
            self.mi, self.mv = np.flatnonzero(cache), candidate[cache].copy()
            self.indices, self.values = np.flatnonzero(core), raw[core].copy()
            effective = self.state()
            combined = core | cache if self.variant == "memory_rebuild" else core.copy()
            evicted = (candidate != 0) & ~cache if self.memory_capacity else np.zeros(128, bool)
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                "reference_pre": ur, "reference_post": self.rv, "reference_spikes": ref_fired,
                "correction_mask": combined, "base_correction_mask": core, "core_v_post": core_state,
                "effective_v_post": effective, "memory_before": memory, "memory_after": self.memory_vector(),
                "memory_candidate": candidate, "memory_mask": cache, "memory_invalidated": invalid,
                "memory_reset": fired & old_memory_mask, "memory_transferred": old_memory_mask & core if self.variant == "memory_rebuild" else np.zeros(128, bool),
                "probe_horizon": horizon, "long_first_difference": first, "long_min_margin": margin,
                "ranking_post": ranking_post, "priority_score": score,
                "triggered": cache & ~old_memory_mask, "released": old_memory_mask & ~cache,
                "capacity_evicted": evicted}
            for key, value in values.items():
                trace.setdefault(key, []).append(np.array(value, copy=True))
            previous, ref_previous = fired.astype(float), ref_fired.astype(float)
            counts += fired
        return int(np.argmax(counts[-2:])), counts, {k: np.asarray(v) for k, v in trace.items()}


def rollout(w0, wd, initial, encoder, environment, variant, mode, replay=None):
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Replay isolation differs")
    model = LongMemory(w0, wd, initial, variant)
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    rows, start = {}, time.perf_counter()
    try:
        for window in range(n):
            obs = observation.copy() if env else np.asarray(replay[window]).copy()
            state = model.state()
            action, counts, trace = model.forward(encoder.encode(obs) / 5.)
            values = {"observations": obs, "start_v": state, "actions": action, "counts": counts, **trace}
            if env:
                observation, _, terminated, truncated, _ = env.step(action)
                values.update(terminated=terminated, truncated=truncated, environment_state_after=np.asarray(env.unwrapped.state).copy())
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    data = {key: np.asarray(value) for key, value in rows.items()}
    core_count = data["base_correction_mask"][:, :, 8:126].sum(axis=2)
    memory_count = data["memory_mask"].sum(axis=2)
    cache_roundoff = np.where(data["memory_mask"], data["effective_v_post"] - data["dense_v_post"], 0.) if variant == "memory_rebuild" else np.zeros(1)
    return data, {"seconds_without_compression": time.perf_counter() - start,
        "oracle_neural_state": False, "future_true_inputs": mode == "fixed_input", "post_hoc_target": None,
        "max_hidden_retained": int(data["correction_mask"][:, :, 8:126].sum(axis=2).max()),
        "max_extra_hidden": int((data["correction_mask"] & ~data["base_correction_mask"])[:, :, 8:126].sum(axis=2).max()),
        "max_core_entries": int(core_count.max()), "max_memory_entries": int(memory_count.max()),
        "max_hidden_information_entries": int((core_count + memory_count).max()),
        "near_threshold_pre_values_1e12": int(np.count_nonzero(np.abs(data["dense_v_pre"] - .4) <= 1e-12)),
        "memory_reconstruction_roundoff_max": float(np.abs(cache_roundoff).max()),
        "probe_matvec_upper_bound": len(data["actions"]) * 184,
        "full_reference_and_events_still_present": True}
