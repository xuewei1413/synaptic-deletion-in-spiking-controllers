"""Independent saved-array reconstruction, without invoking forecast recurrence."""

import numpy as np
from ..e6_long_memory.checks import probe_check
from ..e6_state_restoration.storage import distances
from ..e6_state_restoration.review import environment_check


def expected_command(op, window, tick):
    value = np.zeros(2)
    if op["numerator"] and window < op["duration"] and tick < 3:
        value[:] = -op["numerator"] / 80.
        value[op["direction"]] *= -1
    return value


def exact_neural(a, b, closed=False):
    keys = ["observations", "start_v", "actions", "counts", "dense_v_pre", "dense_v_post", "dense_spikes"]
    if closed:
        keys += ["terminated", "truncated", "environment_state_after"]
    for key in keys:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def check_prediction(data, w0, wd, initial, encoder, env, variant, mode, op):
    k, cap = {"memory_rebuild": (20, 16), "long36": (36, 0), "full_reference": (118, 0)}[variant]
    state, reference, memory = initial.copy(), initial.copy(), np.zeros(128)
    reach = np.asarray([1. / (d + 1) if d < 129 else 0. for d in distances(wd)])
    maximum = [0, 0]
    for wi in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["start_v"][wi])
        prev, rprev = np.zeros(128), np.zeros(128)
        drive = encoder.encode(data["observations"][wi]) / 5.
        expected = {}
        for tick in range(20):
            old, oldmask = memory.copy(), memory != 0
            u, ur = .8 * state, .8 * reference
            u += wd @ prev if prev.any() else np.zeros(128)
            ur += w0 @ rprev if rprev.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            native, q = u[-2:].copy(), expected_command(op, wi, tick)
            u[-2:] += q
            fired, rfired = u >= .4, ur >= .4
            raw, reference = np.where(fired, 0., u), np.where(rfired, 0., ur)
            ranking = raw.copy()
            h, first, margin = probe_check(ranking, reference, fired, wd, drive, tick)
            score = .8 * np.abs(ranking - reference) * reach / (.4 + margin)
            delta = raw - reference
            ordered = sorted((j for j in range(8, 126) if delta[j] != 0),
                             key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
            core = np.zeros(128, bool)
            core[ordered[:k]] = True
            for j in list(range(8)) + [126, 127]:
                core[j] = delta[j] != 0
            cs = np.where(core, raw, reference)
            candidate = raw - cs
            candidate[:8], candidate[126:] = 0., 0.
            ms = .8 * np.abs(candidate) * reach / (.4 + margin)
            ms[oldmask] *= 2.
            pool = sorted((j for j in range(8, 126) if candidate[j] != 0 and (variant != "memory_rebuild" or not core[j])),
                          key=lambda j: (int(first[j]), -float(ms[j]), -abs(float(candidate[j])), j))
            cache = np.zeros(128, bool)
            cache[pool[:cap]] = True
            memory = np.where(cache, candidate, 0.)
            state = cs.copy()
            if variant == "memory_rebuild":
                assert not (core & cache).any()
                state[cache] += memory[cache]
            combined = core | cache if variant == "memory_rebuild" else core.copy()
            empty = np.zeros(128, bool)
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                "reference_pre": ur, "reference_post": reference, "reference_spikes": rfired,
                "correction_mask": combined, "base_correction_mask": core, "core_v_post": cs,
                "effective_v_post": state, "memory_before": old, "memory_after": memory,
                "memory_candidate": candidate, "memory_mask": cache, "memory_invalidated": empty,
                "memory_reset": fired & oldmask, "memory_transferred": oldmask & core if variant == "memory_rebuild" else empty,
                "probe_horizon": h, "long_first_difference": first, "long_min_margin": margin,
                "ranking_post": ranking, "priority_score": score, "triggered": cache & ~oldmask,
                "released": oldmask & ~cache, "capacity_evicted": (candidate != 0) & ~cache if cap else empty,
                "native_output_pre": native, "output_delta": q}
            for key, value in values.items():
                expected.setdefault(key, []).append(np.array(value, copy=True))
            maximum = [max(maximum[0], int(core[8:126].sum())), max(maximum[1], int(cache.sum()))]
            assert maximum[0] <= k and maximum[1] <= cap
            prev, rprev = fired.astype(float), rfired.astype(float)
        for key, values in expected.items():
            np.testing.assert_array_equal(data[key][wi], np.asarray(values), err_msg=key)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    result = {"passed": True, "ticks": len(data["actions"]) * 20, "max_core": maximum[0], "max_memory": maximum[1]}
    if mode == "closed_loop":
        result["environment"] = environment_check(data, env)
    return result


def check_native(data, w, initial, encoder, env, mode, op):
    state, residual = initial.copy(), 0.
    for wi in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["start_v"][wi])
        previous = np.zeros(128)
        drive = encoder.encode(data["observations"][wi]) / 5.
        for tick in range(20):
            current = w @ previous if previous.any() else np.zeros(128)
            u = .8 * state
            u += current
            u[:8] += drive
            q = expected_command(op, wi, tick)
            u[-2:] += q
            spikes = u >= .4
            state = np.where(spikes, 0., u)
            np.testing.assert_array_equal(u, data["dense_v_pre"][wi, tick])
            np.testing.assert_array_equal(state, data["dense_v_post"][wi, tick])
            np.testing.assert_array_equal(spikes, data["dense_spikes"][wi, tick])
            np.testing.assert_array_equal(current, data["dense_synaptic"][wi, tick])
            np.testing.assert_array_equal(q, data["output_delta"][wi, tick])
            previous = spikes.astype(float)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    result = {"passed": True, "ticks": len(data["actions"]) * 20, "max_residual": residual}
    if mode == "closed_loop":
        result["environment"] = environment_check(data, env)
    return result
