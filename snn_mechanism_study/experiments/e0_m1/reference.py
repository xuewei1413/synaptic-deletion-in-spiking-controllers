"""Independent scalar update, using explicit target/source summation."""

import numpy as np

from .simulator import Result, validate


def run_reference(probe):
    validate(probe)
    c = probe.config
    v = [float(x) for x in probe.initial_v]
    previous = [0] * c.n_total
    count = [0] * c.n_total
    # This reference does not use the vector implementation's weights or update.
    incoming_edges = [[] for _ in range(c.n_total)]
    for target in range(c.n_total):
        for source in range(c.n_total):
            if probe.adjacency[target, source]:
                sign = 1 if source < c.n_input else int(probe.neuron_types[source])
                incoming_edges[target].append((source, sign * c.w0))

    history, window_counts, window_actions, window_v = {}, [], [], []
    for step in range(1, probe.n_steps + 1):
        phase = (step - 1) % c.window_steps
        window = (step - 1) // c.window_steps
        before_boundary = previous[:]
        if phase == 0:
            count = [0] * c.n_total
            if probe.boundary == "legacy":
                previous = [0] * c.n_total
        before = v[:]
        leak_values, pos_values, neg_values, totals, external = [], [], [], [], []
        pre_values, natural, fired = [], [], []
        requested_sources = set(probe.input_events.get(step, ()))
        for target in range(c.n_total):
            leaked = v[target] * (1.0 - c.dt / c.tau)
            pos, neg, total = 0.0, 0.0, 0.0
            for source, weight in incoming_edges[target]:
                contribution = weight * previous[source]
                total += contribution
                if weight > 0:
                    pos += contribution
                else:
                    neg += contribution
            drive = 0.0
            if probe.mode == "native" and target < c.n_input:
                drive = float(probe.window_drives[window, target]) * c.dt / c.tau
            pre = leaked + total
            pre += drive
            natural_fire = pre >= c.threshold
            effective_fire = natural_fire
            if probe.mode == "events" and target < c.n_input:
                effective_fire = target in requested_sources
            leak_values.append(leaked)
            pos_values.append(pos)
            neg_values.append(neg)
            totals.append(total)
            external.append(drive)
            pre_values.append(pre)
            natural.append(natural_fire)
            fired.append(effective_fire)
        # Every target reads the same previous-step events before any reset.
        v = [0.0 if fired[i] else pre_values[i] for i in range(c.n_total)]
        count = [count[i] + int(fired[i]) for i in range(c.n_total)]
        row = {
            "step": step, "window": window + 1, "phase": phase + 1,
            "boundary": phase == 0, "previous_before_boundary": before_boundary,
            "previous_spikes_used": previous[:], "v_before": before,
            "v_after_leak": leak_values, "synaptic_positive": pos_values,
            "synaptic_negative": neg_values, "synaptic_total": totals,
            "external_increment": external, "v_pre_threshold": pre_values,
            "natural_spikes": natural,
            "requested_input_events": [probe.mode == "events" and i in requested_sources
                                       for i in range(c.n_input)],
            "spikes": fired, "v_after_reset": v[:], "spike_accum": count[:],
        }
        for key, value in row.items():
            history.setdefault(key, []).append(value)
        previous = [int(x) for x in fired]
        if phase == c.window_steps - 1:
            output = count[-c.n_output:]
            window_actions.append(output.index(max(output)))
            window_counts.append(count[:])
            window_v.append(v[:])
    return Result(
        np.asarray(v), np.asarray(previous, dtype=np.float64),
        np.asarray(window_counts, dtype=np.float64), np.asarray(window_actions),
        np.asarray(window_v), {k: np.asarray(x) for k, x in history.items()},
    )
