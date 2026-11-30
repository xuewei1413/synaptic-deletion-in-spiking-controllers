"""Saved-array reconstruction; does not call the predictor or its probe/allocator."""

import numpy as np
from ..e6_state_restoration.storage import distances


def probe_check(post, reference, fired, w, drive, tick):
    horizon = min(16, 19 - tick)
    state, previous, currents, pre = post.copy(), fired.astype(float), [], []
    for _ in range(horizon):
        current = w @ previous if previous.any() else np.zeros(128)
        u = .8 * state
        u += current
        u[:8] += drive
        spikes = u >= .4
        currents.append(current)
        pre.append(u)
        state, previous = np.where(spikes, 0., u), spikes.astype(float)
    first, drop = np.full(128, 17, np.int8), reference.copy()
    for step, current in enumerate(currents):
        u = .8 * drop
        u += current
        u[:8] += drive
        sp = u >= .4
        for j in np.flatnonzero((sp != (pre[step] >= .4)) & (first == 17)):
            first[j] = step + 1
        drop = np.where(sp, 0., u)
    margin = np.min(np.abs(np.asarray(pre) - .4), axis=0) if horizon else np.zeros(128)
    return horizon, first, margin


def check(data, w0, wd, initial, encoder, variant):
    capacities = {"long20": (20, 0), "memory_rank": (20, 16), "memory_rebuild": (20, 16), "long36": (36, 0), "full_reference": (118, 0)}
    k, cap = capacities[variant]
    state, reference, memory = initial.copy(), initial.copy(), np.zeros(128)
    reach = np.asarray([1. / (d + 1) if d < 129 else 0. for d in distances(wd)])
    max_hidden = max_core = max_memory = max_info = max_extra = 0
    for window in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["start_v"][window])
        previous, ref_previous, expected = np.zeros(128), np.zeros(128), {}
        drive = encoder.encode(data["observations"][window]) / 5.
        for tick in range(20):
            old_memory = memory.copy()
            old_mask = old_memory != 0
            u, ur = .8 * state, .8 * reference
            u += wd @ previous if previous.any() else np.zeros(128)
            ur += w0 @ ref_previous if ref_previous.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            fired, rfired = u >= .4, ur >= .4
            raw, reference = np.where(fired, 0., u), np.where(rfired, 0., ur)
            residual, invalid = np.zeros(128), np.zeros(128, bool)
            if variant == "memory_rank":
                shadow = u + .8 * old_memory
                invalid = ((shadow >= .4) != fired) & old_mask
                residual[~fired & ~invalid] = .8 * old_memory[~fired & ~invalid]
            ranking = raw + residual
            horizon, first, margin = probe_check(ranking, reference, fired, wd, drive, tick)
            first[invalid] = 0
            score = .8 * np.abs(ranking - reference) * reach / (.4 + margin)
            delta = raw - reference
            pool = [j for j in range(8, 126) if delta[j] != 0]
            ordered = sorted(pool, key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
            core = np.zeros(128, bool)
            core[ordered[:k]] = True
            for j in list(range(8)) + [126, 127]:
                core[j] = delta[j] != 0
            core_state = np.where(core, raw, reference)
            candidate = residual + (raw - core_state)
            candidate[:8], candidate[126:] = 0., 0.
            mscore = .8 * np.abs(candidate) * reach / (.4 + margin)
            mscore[old_mask] *= 2.
            mpool = [j for j in range(8, 126) if candidate[j] != 0 and (variant != "memory_rebuild" or not core[j])]
            mordered = sorted(mpool, key=lambda j: (int(first[j]), -float(mscore[j]), -abs(float(candidate[j])), j))
            cache = np.zeros(128, bool)
            cache[mordered[:cap]] = True
            memory = np.where(cache, candidate, 0.)
            state = core_state.copy()
            if variant == "memory_rebuild":
                assert not (core & cache).any()
                state[cache] += memory[cache]
            combined = core | cache if variant == "memory_rebuild" else core.copy()
            evicted = (candidate != 0) & ~cache if cap else np.zeros(128, bool)
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                "reference_pre": ur, "reference_post": reference, "reference_spikes": rfired,
                "correction_mask": combined, "base_correction_mask": core, "core_v_post": core_state,
                "effective_v_post": state, "memory_before": old_memory, "memory_after": memory,
                "memory_candidate": candidate, "memory_mask": cache, "memory_invalidated": invalid,
                "memory_reset": fired & old_mask, "memory_transferred": old_mask & core if variant == "memory_rebuild" else np.zeros(128, bool),
                "probe_horizon": horizon, "long_first_difference": first, "long_min_margin": margin,
                "ranking_post": ranking, "priority_score": score,
                "triggered": cache & ~old_mask, "released": old_mask & ~cache, "capacity_evicted": evicted}
            for key, value in values.items():
                expected.setdefault(key, []).append(np.array(value, copy=True))
            cc, mc = int(core[8:126].sum()), int(cache.sum())
            assert cc <= k and mc <= cap and cc + mc <= k + cap
            max_core, max_memory, max_info = max(max_core, cc), max(max_memory, mc), max(max_info, cc + mc)
            max_hidden, max_extra = max(max_hidden, int(combined[8:126].sum())), max(max_extra, int((combined & ~core)[8:126].sum()))
            previous, ref_previous = fired.astype(float), rfired.astype(float)
        for key, value in expected.items():
            np.testing.assert_array_equal(data[key][window], np.asarray(value), err_msg=key)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    return {"passed": True, "ticks": len(data["actions"]) * 20, "max_hidden_retained": max_hidden,
        "max_extra_hidden": max_extra, "max_core_entries": max_core, "max_memory_entries": max_memory,
        "max_hidden_information_entries": max_info}
