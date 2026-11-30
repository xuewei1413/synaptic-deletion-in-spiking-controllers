"""Single recorded boundary handoff; native SNN and frozen kernels stay unchanged."""

from copy import copy

import numpy as np

from .e5_predictive_correction.model import VoltageMemory, probe
from .e6_long_memory.model import mask_select
from .e5e_safe_action_inverse import proposals
from .e5e_repeated import Pulse


ARMS = ("none", "reset57", "capacity21", "reset53", "clear57")
TARGETS = {"reset57": 57, "capacity21": 21, "reset53": 53, "clear57": 57}
BOUNDARY = 202


class BoundaryMemory(VoltageMemory):
    def __init__(self, w0, wd, initial, arm):
        if arm not in ARMS:
            raise ValueError("Unregistered boundary arm")
        super().__init__(w0, wd, initial)
        self.arm, self.window, self.guard, self.events = arm, 0, None, []

    def state(self):
        state = super().state()
        if self.guard is not None and self.arm != "clear57":
            state[self.guard[0]] = self.guard[1]
        return state

    def protect(self, raw, fired, core, cache):
        if self.window != BOUNDARY or self.arm == "none":
            return
        node = TARGETS[self.arm]
        if core[node] or cache[node] or raw[node] == self.rv[node]:
            return
        if self.arm != "capacity21" and not fired[node]:
            return
        assert self.guard is None
        self.guard = (node, float(raw[node]))
        self.events = self.events + [{"window": self.window, "tick": 19, "neuron": node,
            "own_raw_post": float(raw[node]), "reference_post": float(self.rv[node]),
            "saved_correction": float(raw[node] - self.rv[node]),
            "used_in_next_tick": self.arm != "clear57", "extra_hidden_slots": 1}]

    def forward(self, drive, pulse=None):
        drive = np.asarray(drive, float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError("Only the current finite observation drive is accepted")
        if pulse is not None:
            if not 8 <= pulse.target < 126 or pulse.delta not in (-1.8, -.6, .6, 1.8) or not 0 <= pulse.tick < 19:
                raise ValueError("Unregistered physical pulse")
        previous, rp, rows = np.zeros(128), np.zeros(128), {}
        zero_commands = np.zeros((20, 128))
        for tick in range(20):
            memory = self.memory_vector()
            oldmask = memory != 0
            incoming = np.zeros(128, bool)
            if self.guard is not None and self.arm != "clear57":
                incoming[self.guard[0]] = True
            current = self.wd @ previous if previous.any() else np.zeros(128)
            u, ur = .8 * self.state(), .8 * self.rv
            self.guard = None
            u += current
            ur += self.w0 @ rp if rp.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            q = np.zeros(128)
            if pulse is not None and tick == pulse.tick:
                q[pulse.target] = pulse.delta
            u += q
            fired, rfired = u >= .4, ur >= .4
            raw, self.rv = np.where(fired, 0., u), np.where(rfired, 0., ur)
            # Same causal probe as the frozen local fork: no future pulse is announced.
            h, first, margin = probe(raw, self.rv, fired, self.wd, drive, zero_commands, tick)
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
            if tick == 19:
                self.protect(raw, fired, core, cache)
            saved, active = np.zeros(128, bool), np.zeros(128, bool)
            if self.guard is not None:
                saved[self.guard[0]] = True
                if self.arm != "clear57":
                    active[self.guard[0]] = True
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                "dense_synaptic": current, "voltage_injection": q, "reference_pre": ur,
                "reference_post": self.rv, "reference_spikes": rfired,
                "effective_v_post": self.state(), "base_correction_mask": core, "memory_mask": cache,
                "memory_before": memory, "memory_after": self.memory_vector(), "probe_horizon": h,
                "long_first_difference": first, "long_min_margin": margin, "priority_score": score,
                "guard_saved_mask": saved, "guard_active_mask": active, "guard_incoming_mask": incoming}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            previous, rp = fired.astype(float), rfired.astype(float)
        self.window += 1
        data = {k: np.asarray(v) for k, v in rows.items()}
        counts = data["dense_spikes"].sum(axis=0)
        return int(np.argmax(counts[-2:])), counts, data


def choose(actor, drive, desired, enabled):
    baseline_actor = copy(actor)
    action, counts, trace = baseline_actor.forward(drive)
    evaluated, selected = [], None
    result = (action, counts, trace, baseline_actor)
    if enabled and action != desired:
        _, options = proposals(actor.wd, trace, desired)
        for i, option in enumerate(options):
            candidate_actor = copy(actor)
            pulse = Pulse(**option["pulse"])
            pa, pc, pt = candidate_actor.forward(drive, pulse)
            row = {**option, "index": i, "action": pa, "matches_desired": pa == desired,
                   "counts": pc[-2:].astype(int).tolist(),
                   "output_spike_changes": int(np.sum(pt["dense_spikes"][:, -2:] != trace["dense_spikes"][:, -2:]))}
            evaluated.append(row)
            if pa == desired:
                rank = abs(pulse.delta), row["output_spike_changes"], pulse.tick, pulse.target
                if selected is None or rank < selected[0]:
                    selected = rank, pulse, i
                    result = pa, pc, pt, candidate_actor
    pulse = selected[1] if selected else None
    pa, pc, pt, next_actor = result
    ledger = {"desired_action": desired, "unoperated_predicted_action": action,
              "unoperated_predicted_counts": counts[-2:].astype(int).tolist(), "candidates": evaluated,
              "selected_index": selected[2] if selected else None, "pulse": vars(pulse) if pulse else None,
              "predicted_action": pa, "predicted_counts": pc[-2:].astype(int).tolist(),
              "predicted_output_spikes": pt["dense_spikes"][:, -2:].tolist()}
    return pulse, next_actor, pt, ledger
