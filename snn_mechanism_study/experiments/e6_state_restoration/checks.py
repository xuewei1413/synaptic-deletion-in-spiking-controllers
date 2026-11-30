"""Independent recorded-state reconstruction, including the intervention phase."""

import numpy as np
from .storage import distances


def check(data, metadata, w0, wd, initial, encoder, spec, role):
    state, reference = initial.copy(), initial.copy()
    d = distances(wd)
    reach = np.asarray([1. / (1. + v) if v < 129 else 0. for v in d])
    operations, extra_max = [], 0
    for window in range(len(data["actions"])):
        np.testing.assert_array_equal(state, data["entry_v_before"][window])
        clear = np.zeros(128, bool)
        if role == "clear_boundary":
            for item in spec["early"]:
                j = item["neuron"]
                if item["q"] < window * 20 <= spec["end_q"]:
                    clear[j] = True
                    operations.append({"phase": "window_entry", "q": window * 20, "neuron": j,
                        "before": float(state[j]), "after": float(reference[j]), "oracle": False})
                    state[j] = reference[j]
        np.testing.assert_array_equal(clear, data["entry_clear_mask"][window])
        np.testing.assert_array_equal(state, data["start_v"][window])
        prev, refprev = np.zeros(128), np.zeros(128)
        drive = encoder.encode(data["observations"][window]) / 5.
        for tick in range(20):
            q = window * 20 + tick
            up = .8 * state
            up += wd @ prev if prev.any() else np.zeros(128)
            up[:8] += drive
            ur = .8 * reference
            ur += w0 @ refprev if refprev.any() else np.zeros(128)
            ur[:8] += drive
            np.testing.assert_array_equal(up, data["dense_v_pre"][window, tick])
            np.testing.assert_array_equal(ur, data["reference_pre"][window, tick])
            fired, rfired = up >= .4, ur >= .4
            raw, reference = np.where(fired, 0., up), np.where(rfired, 0., ur)
            delta = raw - reference
            flip, score = np.zeros(128, bool), np.zeros(128)
            pk, pd = np.zeros(128), np.zeros(128)
            if tick < 19:
                current = wd @ fired.astype(float) if fired.any() else np.zeros(128)
                pk, pd = .8 * raw, .8 * reference
                pk += current
                pd += current
                pk[:8] += drive
                pd[:8] += drive
                flip = (pk >= .4) != (pd >= .4)
            margin = np.abs(pk - .4) if tick < 19 else np.zeros(128)
            score = .8 * np.abs(delta) * reach / (.4 + margin)
            pool = [s for s in range(8, 126) if delta[s] != 0]
            order = sorted(pool, key=lambda s: (-int(flip[s]), -float(score[s]), -abs(float(delta[s])), s))
            base = np.zeros(128, bool)
            base[order[:118 if role == "full_reference" else 16]] = True
            for s in list(range(8)) + [126, 127]:
                base[s] = delta[s] != 0
            mask, forced = base.copy(), np.zeros(128, bool)
            state = np.where(base, raw, reference)
            if role in ("protect_once", "protect_interval", "clear_boundary"):
                for item in spec["early"]:
                    active = q == item["q"] if role == "protect_once" else item["q"] <= q <= spec["end_q"]
                    if active:
                        j = item["neuron"]
                        operations.append({"phase": "post_projection", "kind": "protection", "q": q, "neuron": j,
                            "before": float(state[j]), "after": float(raw[j]), "oracle": False})
                        state[j], mask[j], forced[j] = raw[j], True, True
            p = spec["late"]
            if role in ("oracle_once", "wrong_sign", "wrong_site") and q == p["q"]:
                j = p["control_neuron"] if role == "wrong_site" else p["neuron"]
                before = float(state[j])
                if role == "oracle_once":
                    after = p["true_value"]
                elif role == "wrong_sign":
                    after = before - p["delta"]
                else:
                    after = before + p["delta"]
                state[j], mask[j], forced[j] = after, True, True
                operations.append({"phase": "post_projection", "kind": role, "q": q, "neuron": j,
                    "before": before, "after": float(after), "oracle": True})
            for key, value in (("dense_spikes", fired), ("dense_v_post", raw), ("reference_spikes", rfired),
                               ("reference_post", reference), ("base_correction_mask", base),
                               ("correction_mask", mask), ("forced_mask", forced), ("effective_v_post", state),
                               ("probe_keep", pk), ("probe_drop", pd), ("flip_risk", flip), ("priority_score", score)):
                np.testing.assert_array_equal(data[key][window, tick], value, err_msg=key)
            extra_max = max(extra_max, int((forced & ~base)[8:126].sum()))
            prev, refprev = fired.astype(float), rfired.astype(float)
    np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    if operations != metadata["operations"] or extra_max != metadata["max_extra_hidden"]:
        raise AssertionError("Intervention receipt differs")
    return {"passed": True, "reconstructed_ticks": len(data["actions"]) * 20,
        "operations": len(operations), "extra_hidden_max": extra_max}
