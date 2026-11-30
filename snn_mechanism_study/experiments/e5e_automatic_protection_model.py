"""No named neuron or known failure time: current-state boundary selection only."""

import numpy as np

from .e5e_boundary_protection_model import BoundaryMemory


VARIANTS = ("original", "automatic", "extra")
TOLERANCE = 1e-12


def select_reset(raw, reference, fired, core, cache, reach):
    delta = raw - reference
    candidates = [j for j in range(8, 126) if fired[j] and not (core[j] or cache[j])
                  and abs(delta[j]) > TOLERANCE and reach[j] > 0.]
    if not candidates:
        return None
    return min(candidates, key=lambda j: (-abs(float(delta[j])) * float(reach[j]), -abs(float(delta[j])), j))


def select_extra(raw, reference, core, cache, reach, old_memory):
    delta = raw - reference
    score = .8 * np.abs(delta) * reach / .4
    score[old_memory] *= 2.
    candidates = [j for j in range(8, 126) if delta[j] != 0. and not core[j]]
    order = sorted(candidates, key=lambda j: (-float(score[j]), -abs(float(delta[j])), j))
    assert set(np.flatnonzero(cache)) == set(order[:16])
    return next((j for j in order if not cache[j]), None)


class AutomaticMemory(BoundaryMemory):
    def __init__(self, w0, wd, initial, variant):
        if variant not in VARIANTS:
            raise ValueError("Unknown automatic protection variant")
        super().__init__(w0, wd, initial, "none")
        self.variant_name = variant
        self.selection_memory_mask = np.zeros(128, bool)

    def memory_vector(self):
        value = super().memory_vector()
        # protect() is called after selection, before the logging call to memory_vector().
        self.selection_memory_mask = value != 0.
        return value

    def protect(self, raw, fired, core, cache):
        if self.variant_name == "original":
            return
        if self.variant_name == "automatic":
            node = select_reset(raw, self.rv, fired, core, cache, self.reach)
        else:
            node = select_extra(raw, self.rv, core, cache, self.reach, self.selection_memory_mask)
        if node is None:
            return
        assert self.guard is None and not (core[node] or cache[node])
        self.guard = (node, float(raw[node]))
        self.events = self.events + [{"window": self.window, "tick": 19, "neuron": node,
            "own_raw_post": float(raw[node]), "reference_post": float(self.rv[node]),
            "saved_correction": float(raw[node] - self.rv[node]), "predicted_fired": bool(fired[node]),
            "output_distance": int(self.distance[node]), "extra_hidden_slots": 1,
            "used_in_next_tick": True}]
