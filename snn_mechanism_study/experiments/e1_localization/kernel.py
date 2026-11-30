"""Within-window voltage operations that preserve spikes and prefix counts."""

from itertools import combinations
from snn_mechanism_study.experiments.e1_m1.common import np, UnifiedSNNController

GROUPS = ["".join(c) for size in (1, 2, 3) for c in combinations("IHO", size)]
CONDITIONS = [{"kind": "sham", "group": "", "label": "sham"}]
CONDITIONS += [{"kind": kind, "group": group, "label": kind + "_" + group}
               for kind in ("reset", "mirror") for group in GROUPS]


def mask_for(group):
    if any(c not in "IHO" for c in group) or len(group) != len(set(group)):
        raise ValueError("Unknown or repeated voltage group")
    mask = np.zeros(128, dtype=bool)
    if "I" in group: mask[:8] = True
    if "H" in group: mask[8:-2] = True
    if "O" in group: mask[-2:] = True
    return mask


def snapshot(anchor, phase):
    if phase not in (1, 5, 15):
        raise ValueError("Phase must be 1, 5 or 15")
    if phase == 1:
        return anchor["start_v"][0].copy(), np.zeros(128), np.zeros(128)
    return (anchor["v_post"][0, phase-2].copy(),
            anchor["spikes"][0, phase-2].astype(np.float64),
            anchor["spikes"][0, :phase-1].sum(axis=0).astype(np.float64))


def intervene(voltage, group, kind):
    if kind in ("reset", "mirror") and not group:
        raise ValueError("A voltage operation requires a nonempty group")
    value = voltage.copy()
    mask = mask_for(group)
    if kind == "reset": value[mask] = 0.0
    elif kind == "mirror": value[mask] = 2.0 * voltage[mask]
    elif kind != "sham" or group:
        raise ValueError("Invalid voltage operation")
    delta = value - voltage
    if np.any(delta[~mask]) or not np.isfinite(value).all():
        raise AssertionError("Voltage operation changed unintended entries")
    return value, delta


def continue_windows(w, encoder, voltage, previous, counts, observations, phase):
    v, spikes, count = voltage.copy(), previous.copy(), counts.copy()
    history = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes")}
    windows, phases, native_counts, native_actions, final_v = [], [], [], [], []
    for window_index, obs in enumerate(observations):
        start = phase if window_index == 0 else 1
        if window_index:
            spikes.fill(0)
            count.fill(0)
        drive = encoder.encode(obs)
        for step in range(start, 21):
            v *= 0.8
            synaptic = w @ spikes if spikes.any() else np.zeros(128)
            v += synaptic
            v[:8] += drive * 1.0 / 5.0
            fired = v >= 0.4
            history["v_pre"].append(v.copy())
            history["synaptic"].append(synaptic)
            spikes = fired.astype(np.float64)
            v[fired] = 0.0
            count += spikes
            history["v_post"].append(v.copy())
            history["spikes"].append(fired)
            windows.append(window_index)
            phases.append(step)
        native_counts.append(count.copy())
        native_actions.append(int(np.argmax(count[-2:])))
        final_v.append(v.copy())
    return {**{k: np.asarray(v) for k, v in history.items()},
            "native_counts": np.asarray(native_counts), "native_actions": np.asarray(native_actions),
            "window_final_v": np.asarray(final_v), "window_trace": np.asarray(windows),
            "phase_trace": np.asarray(phases)}


def assert_same(actual, expected, keys):
    for a, b in keys:
        if not np.array_equal(actual[a], expected[b]):
            raise AssertionError("Unmodified response mismatch: " + a)


def simulate_case(anchor, sc, adjacency, encoder, phase, mode, old_probe=None):
    if mode not in ("constant", "replay"):
        raise ValueError("Unknown prescribed input mode")
    before, previous, prefix_counts = snapshot(anchor, phase)
    observations = anchor["observations"].copy()
    if mode == "constant": observations[:] = observations[0]
    w = UnifiedSNNController(sc, adjacency, encoder).W
    branches, after_values, deltas = [], [], []
    for definition in CONDITIONS:
        after, delta = intervene(before, definition["group"], definition["kind"])
        branch = continue_windows(w, encoder, after, previous, prefix_counts, observations, phase)
        if any(not np.isfinite(branch[k]).all() for k in ("v_pre", "v_post", "synaptic", "native_counts")):
            raise AssertionError("Nonfinite response")
        branches.append(branch)
        after_values.append(after)
        deltas.append(delta)
    if mode == "replay":
        expected = {k: anchor[k].reshape((-1, 128))[phase-1:] for k in ("v_pre", "v_post", "synaptic", "spikes")}
        expected.update(native_counts=anchor["counts"], native_actions=anchor["actions"], window_final_v=anchor["v_post"][:, -1, :])
        assert_same(branches[0], expected, [(k, k) for k in expected])
    if mode == "constant" and old_probe is not None:
        names = {"sham": "intact", "reset_H": "reset_hidden", "reset_O": "reset_output", "reset_IHO": "reset_all"}
        for i, definition in enumerate(CONDITIONS):
            old_name = names.get(definition["label"])
            if old_name is None or (phase != 1 and definition["kind"] != "sham"):
                continue
            assert_same(branches[i], old_probe, [("native_counts", old_name + "_counts"),
                ("native_actions", old_name + "_actions"), ("window_final_v", old_name + "_final_v")])
    delta = np.asarray(deltas)
    for group in GROUPS:
        reset = next(i for i, d in enumerate(CONDITIONS) if d["label"] == "reset_" + group)
        mirror = next(i for i, d in enumerate(CONDITIONS) if d["label"] == "mirror_" + group)
        if not np.array_equal(np.abs(delta[reset]), np.abs(delta[mirror])):
            raise AssertionError("Matched voltage budgets differ")
    results = {k: np.asarray([b[k] for b in branches]) for k in branches[0] if k not in ("window_trace", "phase_trace")}
    results.update(initial_v_after=np.asarray(after_values), voltage_delta=delta,
                   window_trace=branches[0]["window_trace"], phase_trace=branches[0]["phase_trace"])
    inputs = {"initial_v": before, "previous_spikes": previous, "prefix_counts": prefix_counts,
              "observations": observations}
    return inputs, results


def effects(results):
    rows = []
    baseline_counts = results["native_counts"][0, :, -2:]
    for i, definition in enumerate(CONDITIONS[1:], 1):
        difference = results["native_counts"][i, :, -2:] - baseline_counts
        delta = results["voltage_delta"][i]
        hidden_difference = results["v_post"][i, :, 8:-2] - results["v_post"][0, :, 8:-2]
        output_difference = results["v_post"][i, :, -2:] - results["v_post"][0, :, -2:]
        rows.append({**definition, "voltage_changed": bool(np.any(delta != 0)),
            "voltage_delta_l2": float(np.linalg.norm(delta)), "voltage_delta_rms": float(np.sqrt(np.mean(delta**2))),
            "first_count_changed": bool(np.any(difference[0] != 0)), "first_count_l1": float(np.abs(difference[0]).sum()),
            "count_sequence_changed": bool(np.any(difference != 0)), "total_count_changed": bool(np.any(difference.sum(0) != 0)),
            "six_total_count_difference": difference.sum(0).tolist(),
            "first_action_changed": bool(results["native_actions"][i, 0] != results["native_actions"][0, 0]),
            "action_disagreement_windows": int(np.sum(results["native_actions"][i] != results["native_actions"][0])),
            "output_spike_disagreements": int(np.sum(results["spikes"][i, :, -2:] != results["spikes"][0, :, -2:])),
            "hidden_spike_disagreements": int(np.sum(results["spikes"][i, :, 8:-2] != results["spikes"][0, :, 8:-2])),
            "hidden_voltage_rms": float(np.sqrt(np.mean(hidden_difference**2))),
            "output_voltage_rms": float(np.sqrt(np.mean(output_difference**2)))})
    return rows


def interactions(results):
    responses = {frozenset(d["group"]): results["native_counts"][i, :, -2:]
                 for i, d in enumerate(CONDITIONS) if d["kind"] in ("reset", "sham")}
    records = []
    # Inclusion-exclusion, with the non-selected factors explicitly held fixed.
    for size in (2, 3):
        for selected in combinations("IHO", size):
            other = set("IHO") - set(selected)
            contexts = [frozenset()] + ([frozenset(other)] if other else [])
            for context in contexts:
                contrast = np.zeros((6, 2))
                for n in range(size + 1):
                    for subset in combinations(selected, n):
                        contrast += (-1)**(size-n) * responses[context | frozenset(subset)]
                records.append({"factors": "".join(selected), "fixed_reset": "".join(sorted(context)),
                    "first_nonzero": bool(np.any(contrast[0])), "sequence_nonzero": bool(np.any(contrast)),
                    "total_nonzero": bool(np.any(contrast.sum(0))), "count_contrast": contrast.tolist()})
    return records


def conditional_effects(results):
    responses = {frozenset(d["group"]): results["native_counts"][i, :, -2:]
                 for i, d in enumerate(CONDITIONS) if d["kind"] in ("reset", "sham")}
    records = []
    for factor in "IHO":
        others = [c for c in "IHO" if c != factor]
        for n in (0, 1, 2):
            for context in combinations(others, n):
                context = frozenset(context)
                contrast = responses[context | {factor}] - responses[context]
                records.append({"factor": factor, "fixed_reset": "".join(sorted(context)),
                    "first_nonzero": bool(np.any(contrast[0])), "sequence_nonzero": bool(np.any(contrast)),
                    "total_nonzero": bool(np.any(contrast.sum(0))), "count_contrast": contrast.tolist()})
    return records
