"""Outcome-blind G3 route selection from paired, saved natural neural traces."""

import numpy as np


EPS = 1e-12
BASES = {"Dtheta": 0, "Domega": 3, "Dv": 6}


def unpack(raw):
    return np.unpackbits(raw["spikes_packed"], count=128, axis=-1, bitorder="little").astype(bool)


def choose(w, types, original, shifted):
    w, types = np.asarray(w), np.asarray(types)
    if w.shape != (128, 128) or types.shape != (128,) or not np.isfinite(w).all():
        raise ValueError("Invalid original M1 graph or types")
    left, right = unpack(original), unpack(shifted)
    ap, bp = original["threshold_pre"], shifted["threshold_pre"]
    common = min(80, len(ap), len(bp))
    if left.shape != ap.shape or right.shape != bp.shape or ap.shape[1:] != (20, 128):
        raise ValueError("Complete twenty-tick native neural records required")
    selected = None
    considered = 0
    for wi in range(common):
        for tick in range(1, 14):
            active = left[wi, tick-1] & right[wi, tick-1]
            active &= left[wi, tick-1:tick+2].sum(axis=0) >= 2
            active &= right[wi, tick-1:tick+2].sum(axis=0) >= 2
            for output in (126, 127):
                for target in np.flatnonzero(w[output, 8:126])+8:
                    for source in np.flatnonzero((w[target, 8:126] != 0) & active[8:126])+8:
                        considered += 1
                        before = float(bp[wi, tick, target])
                        after = before-float(w[target, source])
                        if min(abs(before-.4), abs(after-.4)) <= EPS or (before >= .4) == (after >= .4):
                            continue
                        selected = dict(anchor_window=wi, tick=tick, output=output,
                                        target=int(target), source=int(source))
                        break
                    if selected: break
                if selected: break
            if selected: break
        if selected: break
    result = dict(eligible=selected is not None, common_prefix_windows=common,
        considered_active_routes=considered, selection_uses_task_outcomes=False,
        reason="selected" if selected else "no_eligible_active_threshold_route", spec=None)
    if not selected:
        return result
    wi, tick, output, target, source = (selected[k] for k in ("anchor_window", "tick", "output", "target", "source"))
    indegree, outdegree = (w != 0).sum(axis=1), (w != 0).sum(axis=0)
    matched = []
    for k in range(8, 126):
        if k == target or types[k] != types[target] or w[k, source]*w[target, source] <= 0 or w[output, k] != w[output, target]:
            continue
        gap = sum(abs(abs(float(p[wi, tick, k])-.4)-abs(float(p[wi, tick, target])-.4)) for p in (ap, bp))
        degree = int(abs(int(indegree[k])-int(indegree[target]))+abs(int(outdegree[k])-int(outdegree[target])))
        matched.append(dict(target=k, threshold_distance_mismatch=gap, degree_mismatch=degree,
                            priority=[gap, degree, k]))
    matched.sort(key=lambda x: tuple(x["priority"]))
    late = None
    for start in range(tick+3, min(tick+6, 16)+1):
        if all(s[wi, start-1, source] and s[wi, start-1:start+2, source].sum() >= 2 for s in (left, right)):
            late = start
            break
    selected.update(matched_target=matched[0]["target"] if matched else None, late_tick=late)
    result.update(spec={k: int(v) if v is not None else None for k, v in selected.items()},
        matching=dict(available=bool(matched), candidates=matched,
                      rule="same source, sign, hidden type and signed direct output weight"),
        late_control=dict(available=late is not None, selected_tick=late),
        local_algebra={label: dict(original_pre=float(p[wi, tick, target]),
            blocked_pre=float(p[wi, tick, target])-float(w[target, source]),
            original_fired=bool(p[wi, tick, target] >= .4),
            blocked_fired=bool(p[wi, tick, target]-w[target, source] >= .4))
            for label, p in (("D0", ap), ("OOD", bp))})
    return result


def local_arithmetic(w, raw, spec, require_flip=False):
    """Two matrix evaluations at one recorded state, not a future rollout."""
    wi, tick, target, source = (spec[k] for k in ("anchor_window", "tick", "target", "source"))
    fired = unpack(raw)[wi]
    previous = fired[tick-1].astype(float)
    post = np.where(fired[tick-1], 0., raw["threshold_pre"][wi, tick-1])
    values = []
    for edited in (False, True):
        matrix = w.copy()
        if edited: matrix[target, source] = 0.
        u = .8*post
        u += matrix @ previous if previous.any() else np.zeros(128)
        u[:8] += raw["encoded_drive"][wi]*1.0/5.0
        values.append(u)
    np.testing.assert_array_equal(values[0], raw["threshold_pre"][wi, tick])
    expected = float(values[0][target])-float(w[target, source])
    if abs(float(values[1][target])-expected) > EPS:
        raise AssertionError("Original-order local matrix calculation disagrees with selection")
    if require_flip and (min(abs(float(values[0][target])-.4), abs(float(values[1][target])-.4)) <= EPS
                         or (values[0][target] >= .4) == (values[1][target] >= .4)):
        raise AssertionError("Selected effect lies on the numerical boundary")
    return dict(original_pre=float(values[0][target]), blocked_pre=float(values[1][target]),
        original_fired=bool(values[0][target] >= .4), blocked_fired=bool(values[1][target] >= .4),
        local_checks=1, matrix_evaluations=2, no_future_steps=True)
