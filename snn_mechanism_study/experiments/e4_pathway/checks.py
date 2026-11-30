"""Independent reconstruction of gates, dynamics, retained states and environment."""

import numpy as np
from ..e6_state_restoration.review import environment_check
from ..e6_state_restoration.storage import distances


def independent_matrices(w0, wd, spec, role, window):
    answer = []
    for tick in range(20):
        w = wd.copy()
        if window == 0:
            pairs = []
            if tick == 2 and role in ("restore", "restore_block") or tick == 3 and role == "late":
                pairs = spec["restore"]
            elif tick == 2 and role == "matched":
                pairs = spec["matched"]
            for target, source in pairs:
                assert wd[target, source] == 0 and w0[target, source] != 0 and target != source
                w[target, source] = w0[target, source]
            if tick == 3 and role in ("restore_block", "block_only"):
                w[spec["downstream"][0], spec["downstream"][1]] = 0.
        answer.append(w)
    return answer


def independent_probe(post, reference, fired, matrices, drive, tick):
    h = min(16, 19 - tick)
    keep, previous, currents, pres = post.copy(), fired.astype(float), [], []
    for delay in range(1, h + 1):
        current = matrices[tick + delay] @ previous if previous.any() else np.zeros(128)
        pre = .8 * keep
        pre += current
        pre[:8] += drive
        spikes = pre >= .4
        currents.append(current)
        pres.append(pre)
        keep, previous = np.where(spikes, 0., pre), spikes.astype(float)
    drop, first = reference.copy(), np.full(128, 17, np.int8)
    for delay, current in enumerate(currents):
        pre = .8 * drop
        pre += current
        pre[:8] += drive
        s = pre >= .4
        for j in np.flatnonzero((first == 17) & (s != (pres[delay] >= .4))):
            first[j] = delay + 1
        drop = np.where(s, 0., pre)
    margin = np.min(np.abs(np.asarray(pres) - .4), axis=0) if h else np.zeros(128)
    return h, first, margin


def check(data, w0, wd, initial, encoder, snapshot, spec, role, mode, prediction=True, full=False):
    state, reference, memory = initial.copy(), initial.copy(), np.zeros(128)
    reach = np.array([1. / (d + 1) if d < 129 else 0. for d in distances(wd)])
    k, cap = (118, 0) if full else (20, 16)
    maxcore = maxcache = 0
    for wi in range(len(data["actions"])):
        np.testing.assert_array_equal(data["start_v"][wi], state)
        drive = encoder.encode(data["observations"][wi]) / 5.
        matrices = independent_matrices(w0, wd, spec, role, wi)
        previous, rp = np.zeros(128), np.zeros(128)
        expected = {}
        for tick, w in enumerate(matrices):
            current = w @ previous if previous.any() else np.zeros(128)
            direct = (w - wd) @ previous if previous.any() else np.zeros(128)
            u = .8 * state
            u += current
            u[:8] += drive
            fired = u >= .4
            raw = np.where(fired, 0., u)
            values = {"dense_v_pre": u, "dense_v_post": raw, "dense_spikes": fired,
                      "dense_synaptic": current, "edit_current": direct}
            if prediction:
                old, oldmask = memory.copy(), memory != 0
                ur = .8 * reference
                ur += w0 @ rp if rp.any() else np.zeros(128)
                ur[:8] += drive
                rfired = ur >= .4
                reference = np.where(rfired, 0., ur)
                h, first, margin = independent_probe(raw, reference, fired, matrices, drive, tick)
                delta = raw - reference
                score = .8 * np.abs(delta) * reach / (.4 + margin)
                ordered = sorted((j for j in range(8, 126) if delta[j] != 0),
                    key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
                core = np.zeros(128, bool)
                core[ordered[:k]] = True
                for j in list(range(8)) + [126, 127]:
                    core[j] = delta[j] != 0
                state = np.where(core, raw, reference)
                candidate = raw - state
                candidate[:8], candidate[126:] = 0., 0.
                mscore = .8 * np.abs(candidate) * reach / (.4 + margin)
                mscore[oldmask] *= 2
                ordered = sorted((j for j in range(8, 126) if candidate[j] != 0 and not core[j]),
                    key=lambda j: (int(first[j]), -float(mscore[j]), -abs(float(candidate[j])), j))
                cache = np.zeros(128, bool)
                cache[ordered[:cap]] = True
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
    if mode == "closed_loop":
        result["environment"] = environment_check(data, snapshot)
    return result


def compare_baseline(data, old, offset, mode):
    n = len(data["actions"])
    if mode == "closed_loop":
        assert n == len(old["actions"]) - offset
    for key in ("observations", "start_v", "counts", "actions", "dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"):
        np.testing.assert_array_equal(data[key], old[key][offset:offset + n], err_msg=key)
    if mode == "closed_loop":
        for key in ("terminated", "truncated", "environment_state_after"):
            np.testing.assert_array_equal(data[key], old[key][offset:offset + n], err_msg=key)
