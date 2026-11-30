"""Reconstruct saved native states and decisions without calling the predictor."""

import numpy as np
from ..e6_state_restoration.storage import distances


def check(data, w0, wd, initial, encoder, variant):
    state, reference = initial.copy(), initial.copy()
    reach = np.asarray([1. / (1 + d) if d < 129 else 0. for d in distances(wd)])
    active, clear = set(), [0] * 128
    max_extra, max_hidden = 0, 0
    for window in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["start_v"][window])
        prev, refprev = np.zeros(128), np.zeros(128)
        drive = encoder.encode(data["observations"][window]) / 5.
        for tick in range(20):
            u, ur = .8 * state, .8 * reference
            u += wd @ prev if prev.any() else np.zeros(128)
            ur += w0 @ refprev if refprev.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            np.testing.assert_array_equal(u, data["dense_v_pre"][window, tick])
            np.testing.assert_array_equal(ur, data["reference_pre"][window, tick])
            fired, rfired = u >= .4, ur >= .4
            raw, reference = np.where(fired, 0., u), np.where(rfired, 0., ur)
            delta, horizon = raw - reference, min(2, 19 - tick)
            k1, d1, k2, d2 = (np.zeros(128) for _ in range(4))
            f1, priority = np.zeros(128, bool), np.zeros(128, np.int8)
            if horizon:
                syn = wd @ fired.astype(float) if fired.any() else np.zeros(128)
                k1, d1 = .8 * raw, .8 * reference
                k1 += syn
                d1 += syn
                k1[:8] += drive
                d1[:8] += drive
                ks, ds = k1 >= .4, d1 >= .4
                f1 = ks != ds
                priority[f1] = 2
                if horizon == 2:
                    syn2 = wd @ ks.astype(float) if ks.any() else np.zeros(128)
                    k2 = .8 * np.where(ks, 0., k1)
                    k2 += syn2
                    k2[:8] += drive
                    # Scalar candidate expression independently enumerates all 128 states.
                    for j in range(128):
                        v = .8 * (0. if ds[j] else d1[j])
                        v += syn2[j]
                        v += wd[j, j] * (int(ds[j]) - int(ks[j]))
                        if j < 8:
                            v += drive[j]
                        d2[j] = v
                        if not f1[j] and ((k2[j] >= .4) != (v >= .4)):
                            priority[j] = 1
            score = .8 * np.abs(delta) * reach / (.4 + (np.abs(k1 - .4) if horizon else np.zeros(128)))
            pool = [j for j in range(8, 126) if delta[j] != 0]
            def order(risk):
                return sorted(pool, key=lambda j: (-int(risk[j]), -float(score[j]), -abs(float(delta[j])), j))
            base = np.zeros(128, bool)
            base[order(f1)[:20 if variant == "capacity20" else 118 if variant == "full_reference" else 16]] = True
            for j in list(range(8)) + [126, 127]:
                base[j] = delta[j] != 0
            mask = base.copy()
            triggered, released, evicted = set(), set(), set()
            if variant == "two_step16":
                mask[8:126] = False
                mask[order(priority)[:16]] = True
            elif variant == "target120":
                mask[120] = True
            elif variant == "two_step_protect":
                risk = {j for j in range(8, 126) if delta[j] != 0 and priority[j]}
                triggered = risk - active
                for j in active:
                    if horizon == 2 and j not in risk:
                        clear[j] += 1
                for j in risk:
                    clear[j] = 0
                released = {j for j in active - risk if clear[j] >= 2}
                active = (active - released) | risk
                extras = sorted([j for j in active if not base[j]],
                    key=lambda j: (-int(priority[j]), -float(score[j]), -abs(float(delta[j])), j))
                evicted = set(extras[4:])
                active -= evicted
                for j in range(128):
                    if j not in active:
                        clear[j] = 0
                mask[list(active)] = True
            state = np.where(mask, raw, reference)
            actual_active = np.zeros(128, bool)
            actual_active[list(active)] = True
            values = {"dense_spikes": fired, "dense_v_post": raw, "reference_spikes": rfired,
                "reference_post": reference, "effective_v_post": state, "base_correction_mask": base,
                "correction_mask": mask, "probe_horizon": horizon, "probe_keep": k1, "probe_drop": d1,
                "probe_keep2": k2, "probe_drop2": d2, "flip_risk": f1, "two_step_priority": priority,
                "priority_score": score, "active_protection": actual_active, "clear_count": clear}
            for name, positions in (("triggered", triggered), ("released", released), ("capacity_evicted", evicted)):
                v = np.zeros(128, bool)
                v[list(positions)] = True
                values[name] = v
            for name, value in values.items():
                np.testing.assert_array_equal(data[name][window, tick], value, err_msg=name)
            extra, hidden = int((mask & ~base)[8:126].sum()), int(mask[8:126].sum())
            max_extra, max_hidden = max(extra, max_extra), max(hidden, max_hidden)
            assert hidden <= (16 if variant in ("two_step16", "baseline") else 17 if variant == "target120" else 118 if variant == "full_reference" else 20)
            prev, refprev = fired.astype(float), rfired.astype(float)
    np.testing.assert_array_equal(data["counts"], data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1))
    return {"passed": True, "ticks": len(data["actions"]) * 20, "max_hidden": max_hidden, "max_extra": max_extra}
