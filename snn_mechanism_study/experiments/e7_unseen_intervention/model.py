"""Frozen long-memory recurrence with an explicit, exogenous output command."""

import time
import numpy as np
from ..e6_long_memory.model import LongMemory, long_probe, mask_select
from ..e2_m1.environment import clone

MODELS = ("memory_rebuild", "long36", "full_reference")


def operation(numerator=0, direction=None, duration=2):
    if type(numerator) is not int or numerator < 0 or numerator > 64:
        raise ValueError("Invalid amplitude numerator")
    if duration not in (1, 2, 3):
        raise ValueError("Invalid duration")
    if (numerator == 0) != (direction is None) or direction not in (None, 0, 1):
        raise ValueError("Invalid direction")
    return {"numerator": numerator, "denominator": 80, "increment": numerator / 80.,
            "direction": direction, "duration": duration, "active_ticks": 3}


def command(op, window):
    if op != operation(op["numerator"], op["direction"], op["duration"]):
        raise ValueError("Changed command constants")
    q = np.zeros((20, 2))
    if window < op["duration"] and op["numerator"]:
        q[:3] = -op["increment"]
        q[:3, op["direction"]] = op["increment"]
    return q


def validate_weights(w0, wd):
    for w in (w0, wd):
        if w.shape != (128, 128) or not np.isfinite(w).all() or np.any(w[:, 126:]) or np.any(np.diag(w)):
            raise ValueError("M1 without outgoing output edges or self edges required")


class CommandMemory(LongMemory):
    def __init__(self, w0, wd, initial, variant):
        validate_weights(w0, wd)
        if variant not in MODELS:
            raise ValueError("Unregistered model")
        super().__init__(w0, wd, initial, variant)

    def forward(self, drive, q):
        drive, q = np.asarray(drive, float), np.asarray(q, float)
        if drive.shape != (8,) or q.shape != (20, 2) or not np.isfinite(drive).all() or not np.isfinite(q).all():
            raise ValueError("Current drive and known output command only")
        previous, ref_previous = np.zeros(128), np.zeros(128)
        counts, trace = np.zeros(128, np.int64), {}
        for tick in range(20):
            memory = self.memory_vector()
            old_mask = memory != 0
            state, reference_before = self.state(), self.rv.copy()
            u, ur = .8 * state, .8 * reference_before
            u += self.wd @ previous if previous.any() else np.zeros(128)
            ur += self.w0 @ ref_previous if ref_previous.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            native = u[-2:].copy()
            u[-2:] += q[tick]
            fired, rfired = u >= .4, ur >= .4
            raw, self.rv = np.where(fired, 0., u), np.where(rfired, 0., ur)
            ranking = raw.copy()
            # Output-only commands cannot alter hidden probe paths in this M1.
            horizon, first, margin = long_probe(ranking, self.rv, fired, self.wd, drive, tick)
            score = .8 * np.abs(ranking - self.rv) * self.reach / (.4 + margin)
            delta = raw - self.rv
            core = mask_select(delta, first, score, self.capacity)
            interface = np.r_[np.arange(8), [126, 127]]
            core[interface] = delta[interface] != 0
            core_state = np.where(core, raw, self.rv)
            candidate = raw - core_state
            candidate[:8], candidate[126:] = 0., 0.
            mscore = .8 * np.abs(candidate) * self.reach / (.4 + margin)
            mscore[old_mask] *= 2.
            cache = mask_select(candidate, first, mscore, self.memory_capacity,
                                excluded=core if self.variant == "memory_rebuild" else None)
            self.mi, self.mv = np.flatnonzero(cache), candidate[cache].copy()
            self.indices, self.values = np.flatnonzero(core), raw[core].copy()
            effective = self.state()
            combined = core | cache if self.variant == "memory_rebuild" else core.copy()
            empty = np.zeros(128, bool)
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                "reference_pre": ur, "reference_post": self.rv, "reference_spikes": rfired,
                "correction_mask": combined, "base_correction_mask": core, "core_v_post": core_state,
                "effective_v_post": effective, "memory_before": memory, "memory_after": self.memory_vector(),
                "memory_candidate": candidate, "memory_mask": cache, "memory_invalidated": empty,
                "memory_reset": fired & old_mask,
                "memory_transferred": old_mask & core if self.variant == "memory_rebuild" else empty,
                "probe_horizon": horizon, "long_first_difference": first, "long_min_margin": margin,
                "ranking_post": ranking, "priority_score": score, "triggered": cache & ~old_mask,
                "released": old_mask & ~cache,
                "capacity_evicted": (candidate != 0) & ~cache if self.memory_capacity else empty,
                "native_output_pre": native, "output_delta": q[tick]}
            for key, value in values.items():
                trace.setdefault(key, []).append(np.array(value, copy=True))
            previous, ref_previous = fired.astype(float), rfired.astype(float)
            counts += fired
        return int(np.argmax(counts[-2:])), counts, {k: np.asarray(v) for k, v in trace.items()}


def rollout(w0, wd, initial, encoder, environment, variant, mode, op, replay=None):
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Future replay is only allowed under fixed input")
    model = CommandMemory(w0, wd, initial, variant)
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    rows, started = {}, time.perf_counter()
    try:
        for wi in range(n):
            obs = observation.copy() if env else np.asarray(replay[wi]).copy()
            start = model.state()
            action, counts, trace = model.forward(encoder.encode(obs) / 5., command(op, wi))
            values = {"observations": obs, "start_v": start, "actions": action, "counts": counts, **trace}
            if env:
                observation, _, terminated, truncated, _ = env.step(action)
                values.update(terminated=terminated, truncated=truncated,
                              environment_state_after=np.asarray(env.unwrapped.state).copy())
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    return data, {"seconds": time.perf_counter() - started, "oracle_neural_state": False,
        "future_true_inputs": mode == "fixed_input", "hidden_slots": [model.capacity, model.memory_capacity],
        "full_reference_and_events_still_computed": True, "known_exogenous_command": True}


def native(w, initial, encoder, environment, mode, op, replay=None):
    """Full-state truth, separately implemented from compressed recurrence."""
    validate_weights(w, w)
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Invalid input isolation")
    env, observation = clone(environment) if mode == "closed_loop" else (None, None)
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    state, rows = initial.copy(), {}
    try:
        for wi in range(n):
            obs = observation.copy() if env else np.asarray(replay[wi]).copy()
            start, drive, previous = state.copy(), encoder.encode(obs) / 5., np.zeros(128)
            trace = {k: [] for k in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic", "output_delta")}
            for tick, q in enumerate(command(op, wi)):
                state *= .8
                current = w @ previous if previous.any() else np.zeros(128)
                state += current
                state[:8] += drive
                state[-2:] += q
                pre = state.copy()
                spikes = state >= .4
                state[spikes] = 0.
                for key, value in (("dense_v_pre", pre), ("dense_v_post", state),
                    ("dense_spikes", spikes), ("dense_synaptic", current), ("output_delta", q)):
                    trace[key].append(np.array(value, copy=True))
                previous = spikes.astype(float)
            trace = {k: np.asarray(v) for k, v in trace.items()}
            counts = trace["dense_spikes"].sum(axis=0)
            action = int(np.argmax(counts[-2:]))
            values = {"observations": obs, "start_v": start, "counts": counts, "actions": action, **trace}
            if env:
                observation, reward, terminated, truncated, _ = env.step(action)
                values.update(terminated=terminated, truncated=truncated, rewards=reward,
                              environment_state_after=np.asarray(env.unwrapped.state).copy())
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    return {k: np.asarray(v) for k, v in rows.items()}
