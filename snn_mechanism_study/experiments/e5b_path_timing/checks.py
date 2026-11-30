"""Independent array-level recurrence and direct-path causal ledger."""

import numpy as np
from ..e5_predictive_correction.checks import probe_check
from ..e6_state_restoration.storage import distances
from ..e6_state_restoration.review import environment_check
from .model import TRACE


def check(data, w0, wd, initial, encoder, snapshot, op, base=None, window=None):
    local = window is not None
    offset = window if local else 0
    state = base["start_v"][window].copy() if local else initial.copy()
    reference = base["reference_post"][window-1, 19].copy() if local and window else initial.copy()
    memory = base["memory_after"][window-1, 19].copy() if local and window else np.zeros(128)
    reach = np.array([1. / (d + 1) if d < 129 else 0. for d in distances(wd)])
    maxcore = maxcache = 0
    for wi in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["start_v"][wi])
        drive = encoder.encode(data["observations"][wi]) / 5.
        previous, rp = np.zeros(128), np.zeros(128)
        for tick in range(20):
            old = memory.copy()
            q = np.zeros(128)
            if op["target"] is not None and wi + offset == op["window"] and tick == op["tick"]:
                q[op["target"]] = op["delta"]
            current = wd @ previous if previous.any() else np.zeros(128)
            u, ur = .8 * state, .8 * reference
            u += current
            ur += w0 @ rp if rp.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            u += q
            fired, rfired = u >= .4, ur >= .4
            raw, reference = np.where(fired, 0., u), np.where(rfired, 0., ur)
            h, first, margin = probe_check(raw, reference, fired, wd, drive, np.zeros((20, 128)), tick)
            delta = raw - reference
            score = .8 * np.abs(delta) * reach / (.4 + margin)
            pool = sorted((j for j in range(8, 126) if delta[j] != 0),
                key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
            core = np.zeros(128, bool)
            core[pool[:20]] = True
            for j in list(range(8)) + [126, 127]:
                core[j] = delta[j] != 0
            state = np.where(core, raw, reference)
            candidate = raw - state
            candidate[:8], candidate[126:] = 0., 0.
            ms = .8 * np.abs(candidate) * reach / (.4 + margin)
            ms[old != 0] *= 2.
            pool = sorted((j for j in range(8, 126) if candidate[j] != 0 and not core[j]),
                key=lambda j: (int(first[j]), -float(ms[j]), -abs(float(candidate[j])), j))
            cache = np.zeros(128, bool)
            cache[pool[:16]] = True
            memory = np.where(cache, candidate, 0.)
            state[cache] += memory[cache]
            assert not (core & cache).any()
            maxcore, maxcache = max(maxcore, int(core[8:126].sum())), max(maxcache, int(cache.sum()))
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired, "dense_synaptic": current,
                "voltage_injection": q, "reference_pre": ur, "reference_post": reference, "reference_spikes": rfired,
                "effective_v_post": state, "base_correction_mask": core, "memory_mask": cache,
                "memory_before": old, "memory_after": memory, "probe_horizon": h,
                "long_first_difference": first, "long_min_margin": margin, "priority_score": score}
            for key in TRACE:
                np.testing.assert_array_equal(data[key][wi, tick], values[key], err_msg=f"{key}/{wi}/{tick}")
            previous, rp = fired.astype(float), rfired.astype(float)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    result = {"passed": True, "ticks": len(data["actions"]) * 20, "max_core": maxcore, "max_memory": maxcache}
    assert maxcore <= 20 and maxcache <= 16
    if not local:
        result["environment"] = environment_check(data, snapshot)
    return result


def local_effect(data, base, window, op):
    if op["target"] is None:
        for key in TRACE + ("observations", "start_v", "actions", "counts"):
            np.testing.assert_array_equal(data[key][0], base[key][window], err_msg=key)
        return {"passed": True, "no_op_bitwise_exact": True, "action_changed": False}
    tick, target = op["tick"], op["target"]
    for key in TRACE:
        np.testing.assert_array_equal(data[key][0, :tick], base[key][window, :tick], err_msg=key)
    pre = base["dense_v_pre"][window, tick].copy()
    pre[target] += op["delta"]
    np.testing.assert_array_equal(data["dense_v_pre"][0, tick], pre)
    ds = int(data["dense_spikes"][0, tick, target]) - int(base["dense_spikes"][window, tick, target])
    assert ds in (-1, 1)
    expected_q = np.zeros((1, 20, 128))
    expected_q[0, tick, target] = op["delta"]
    np.testing.assert_array_equal(data["voltage_injection"], expected_q)
    return {"passed": True, "prefix_exact": True, "target_spike_change": ds,
        "action_changed": bool(data["actions"][0] != base["actions"][window]),
        "output_counts": data["counts"][0, -2:].tolist(), "baseline_counts": base["counts"][window, -2:].tolist()}


def path_ledger(data, base, window, op, wd):
    effect = local_effect(data, base, window, op)
    if op["target"] is None:
        return effect
    tick, target = op["tick"], op["target"]
    expected = wd[126:, target] * effect["target_spike_change"]
    actual = data["dense_synaptic"][0, tick+1, 126:] - base["dense_synaptic"][window, tick+1, 126:]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data["dense_v_pre"][0, tick+1, 126:] - base["dense_v_pre"][window, tick+1, 126:],
                               expected, rtol=0, atol=1e-12)
    effect.update(next_output_current_change=actual.tolist(), direct_current_residual=float(np.max(np.abs(actual-expected))),
        next_output_spike_change=(data["dense_spikes"][0, tick+1, 126:].astype(int) - base["dense_spikes"][window, tick+1, 126:]).tolist(),
        whole_output_spikes_changed=bool(np.any(data["dense_spikes"][0, :, 126:] != base["dense_spikes"][window, :, 126:])),
        whole_output_count_change=(data["counts"][0, -2:] - base["counts"][window, -2:]).tolist())
    return effect
