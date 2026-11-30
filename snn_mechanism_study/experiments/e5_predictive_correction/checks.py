"""Independent recurrence, operation and allocation reconstruction from saved arrays."""

import numpy as np
from ..e6_state_restoration.storage import distances
from ..e6_state_restoration.review import environment_check


def commands_for(op, window):
    q = np.zeros((20, 128))
    if window == 0 and op["target"] is not None:
        q[op["tick"], op["target"]] = op["delta"]
    return q


def probe_check(post, reference, fired, wd, drive, commands, tick):
    h = min(16, 19 - tick)
    keep, previous, currents, pres = post.copy(), fired.astype(float), [], []
    for delay in range(1, h + 1):
        current = wd @ previous if previous.any() else np.zeros(128)
        u = .8 * keep
        u += current
        u[:8] += drive
        u += commands[tick + delay]
        s = u >= .4
        currents.append(current)
        pres.append(u)
        keep, previous = np.where(s, 0., u), s.astype(float)
    drop, first = reference.copy(), np.full(128, 17, np.int8)
    for step, current in enumerate(currents):
        u = .8 * drop
        u += current
        u[:8] += drive
        u += commands[tick + step + 1]
        s = u >= .4
        for j in np.flatnonzero((first == 17) & (s != (pres[step] >= .4))):
            first[j] = step + 1
        drop = np.where(s, 0., u)
    margin = np.min(np.abs(np.asarray(pres) - .4), axis=0) if h else np.zeros(128)
    return h, first, margin


def check(data, w0, wd, initial, encoder, snapshot, op, prediction=True, full=False, closed=True):
    state, reference, memory = initial.copy(), initial.copy(), np.zeros(128)
    reach = np.array([1. / (d + 1) if d < 129 else 0. for d in distances(wd)])
    k, cap = (118, 0) if full else (20, 16)
    maxcore = maxcache = 0
    for wi in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["start_v"][wi])
        drive = encoder.encode(data["observations"][wi]) / 5.
        q = commands_for(op, wi)
        previous, rp, expected = np.zeros(128), np.zeros(128), {}
        for tick in range(20):
            current = wd @ previous if previous.any() else np.zeros(128)
            u = .8 * state
            u += current
            u[:8] += drive
            u += q[tick]
            fired = u >= .4
            raw = np.where(fired, 0., u)
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                      "dense_synaptic": current, "voltage_injection": q[tick]}
            if prediction:
                old, oldmask = memory.copy(), memory != 0
                ur = .8 * reference
                ur += w0 @ rp if rp.any() else np.zeros(128)
                ur[:8] += drive
                rfired = ur >= .4
                reference = np.where(rfired, 0., ur)
                h, first, margin = probe_check(raw, reference, fired, wd, drive, q, tick)
                delta = raw - reference
                score = .8 * np.abs(delta) * reach / (.4 + margin)
                pool = sorted((j for j in range(8, 126) if delta[j] != 0),
                    key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
                core = np.zeros(128, bool)
                core[pool[:k]] = True
                for j in list(range(8)) + [126, 127]:
                    core[j] = delta[j] != 0
                state = np.where(core, raw, reference)
                candidate = raw - state
                candidate[:8], candidate[126:] = 0., 0.
                ms = .8 * np.abs(candidate) * reach / (.4 + margin)
                ms[oldmask] *= 2.
                pool = sorted((j for j in range(8, 126) if candidate[j] != 0 and not core[j]),
                    key=lambda j: (int(first[j]), -float(ms[j]), -abs(float(candidate[j])), j))
                cache = np.zeros(128, bool)
                cache[pool[:cap]] = True
                assert not (core & cache).any()
                memory = np.where(cache, candidate, 0.)
                state[cache] += memory[cache]
                maxcore, maxcache = max(maxcore, int(core[8:126].sum())), max(maxcache, int(cache.sum()))
                assert maxcore <= k and maxcache <= cap
                values.update(reference_pre=ur, reference_post=reference, reference_spikes=rfired,
                    effective_v_post=state, base_correction_mask=core, memory_mask=cache,
                    memory_before=old, memory_after=memory, probe_horizon=h, long_first_difference=first,
                    long_min_margin=margin, priority_score=score)
                rp = rfired.astype(float)
            else:
                state = raw
            for key, value in values.items():
                expected.setdefault(key, []).append(np.array(value, copy=True))
            previous = fired.astype(float)
        for key, value in expected.items():
            np.testing.assert_array_equal(data[key][wi], np.asarray(value), err_msg=key)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    result = {"passed": True, "ticks": len(data["actions"]) * 20, "max_core": maxcore, "max_cache": maxcache}
    if closed:
        result["environment"] = environment_check(data, snapshot)
    return result


def baseline_exact(data, old):
    for key in ("observations", "start_v", "actions", "counts", "dense_v_pre", "dense_v_post", "dense_spikes",
                "dense_synaptic", "terminated", "truncated", "environment_state_after"):
        np.testing.assert_array_equal(data[key], old[key], err_msg=key)


def intervention_check(data, base, op):
    if op["target"] is None:
        return {"no_operation": True}
    tick, target = op["tick"], op["target"]
    for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"):
        np.testing.assert_array_equal(data[key][0, :tick], base[key][0, :tick])
    expected = base["dense_v_pre"][0, tick].copy()
    expected[target] += op["delta"]
    np.testing.assert_array_equal(data["dense_v_pre"][0, tick], expected)
    assert np.count_nonzero(data["voltage_injection"]) == 1
    assert float(np.abs(data["voltage_injection"]).sum()) == op["cost"]
    return {"passed": True, "actual_budget": op["cost"], "prefix_unchanged": True,
            "target_event_changed": bool(data["dense_spikes"][0, tick, target] != base["dense_spikes"][0, tick, target])}
