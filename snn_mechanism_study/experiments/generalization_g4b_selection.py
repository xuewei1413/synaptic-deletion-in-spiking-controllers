"""Saved-state selection; no forward pass, environment step or new input draw."""

import numpy as np


EPS = 1e-12


def groups(rows):
    index = {(r["network_seed"], r["base_index"], r["distribution"]): r for r in rows}
    result = []
    for seed in range(261300100, 261300108):
        good = [b for b in range(16) if index[seed, b, "D0"]["completed"]
                and index[seed, b, "DC"]["completed"]]
        bad = [b for b in range(16) if index[seed, b, "D0"]["completed"]
               and not index[seed, b, "DC"]["completed"]]
        reference = next((b for b in bad if index[seed, b, "DC"]["steps"] >= 112), None)
        cases = ([(good[0], "both_complete")] if good else [])
        cases += [(b, "D0_complete_DC_failed") for b in bad]
        for b, group in cases:
            rb = b if group == "D0_complete_DC_failed" else reference
            if rb is None:
                lo, hi = 160, 224
            else:
                end = index[seed, rb, "DC"]["steps"]
                lo, hi = max(80, end-96), end-32
            result.append(dict(network_seed=seed, base_index=b, group=group,
                success_time_reference_base=reference if group == "both_complete" else None,
                search_window=[lo, hi]))
    return result


def choose(w, types, original, shifted, lo, hi):
    if w.shape != (128, 128) or types.shape != (128,) or not np.isfinite(w).all():
        raise ValueError("Invalid original graph")
    traces = (original, shifted)
    spikes = [np.unpackbits(a["spikes_packed"], count=128, axis=-1,
                           bitorder="little").astype(bool) for a in traces]
    if any(s.shape != a["threshold_pre"].shape or s.shape[1:] != (20, 128)
           for s, a in zip(spikes, traces)):
        raise ValueError("Full native twenty-tick traces required")
    stop = min(hi, min(len(a["actions"]) for a in traces)-32)
    visited, considered, selected = 0, 0, None
    for wi in range(lo, stop+1):
        margins = [min(1-abs(a["environment_states"][wi, 0])/2.4,
                       1-abs(a["environment_states"][wi, 2])/(12*np.pi/180)) for a in traces]
        if min(margins) < .05:
            continue
        visited += 1
        for tick in range(1, 14):
            active = spikes[0][wi, tick-1] & spikes[1][wi, tick-1]
            for s in spikes:
                active &= s[wi, tick-1:tick+2].sum(axis=0) >= 2
            for output in (126, 127):
                for target in np.flatnonzero(w[output, 8:126])+8:
                    sources = np.flatnonzero((w[target, 8:126] != 0) & active[8:126])+8
                    for source in sources:
                        if source == target:
                            continue
                        before = float(shifted["threshold_pre"][wi, tick, target])
                        after = before-float(w[target, source])
                        if min(abs(before-.4), abs(after-.4)) <= EPS or (before >= .4) == (after >= .4):
                            continue
                        considered += 1
                        op = float(shifted["threshold_pre"][wi, tick+1, output])
                        oq = op+float(w[output, target])*(int(after >= .4)-int(before >= .4))
                        if min(abs(op-.4), abs(oq-.4)) <= EPS or (op >= .4) == (oq >= .4):
                            continue
                        counts = shifted["counts"][wi, -2:].astype(int).copy()
                        counts[output-126] += int(oq >= .4)-int(op >= .4)
                        alternative = int(counts[1] > counts[0])
                        if alternative == int(shifted["actions"][wi]):
                            continue
                        selected = dict(absolute_window=wi, anchor_window=0, tick=tick,
                            output=output, target=int(target), source=int(source),
                            baseline_action=int(shifted["actions"][wi]),
                            single_event_count_action=alternative, margin_min=float(min(margins)),
                            remaining_D0=len(original["actions"])-wi,
                            remaining_DC=len(shifted["actions"])-wi,
                            local_algebra=dict(target_pre=before, blocked_target_pre=after,
                                output_pre=op, single_event_output_pre=oq,
                                changed_counts=counts.tolist()))
                        break
                    if selected:
                        break
                if selected:
                    break
            if selected:
                break
        if selected:
            break
    result = dict(eligible=selected is not None, search_window=[lo, stop],
                  audited_windows=visited, eligible_local_routes_seen=considered,
                  static_single_event_only=True, full_window_searches=0, spec=None)
    if selected is None:
        result["reason"] = "no_late_live_window" if stop < lo else "no_static_action_sensitive_route"
        return result
    wi, t, o, j, i = (selected[k] for k in ("absolute_window", "tick", "output", "target", "source"))
    indegree, outdegree = (w != 0).sum(axis=1), (w != 0).sum(axis=0)
    matches = []
    for k in range(8, 126):
        if k == j or types[k] != types[j] or w[k, i]*w[j, i] <= 0 or w[o, k] != w[o, j]:
            continue
        gap = sum(abs(abs(float(a["threshold_pre"][wi, t, k])-.4)
                      - abs(float(a["threshold_pre"][wi, t, j])-.4)) for a in traces)
        degree = int(abs(int(indegree[k])-int(indegree[j]))+abs(int(outdegree[k])-int(outdegree[j])))
        matches.append(dict(target=k, priority=[gap, degree, k]))
    matches.sort(key=lambda a: tuple(a["priority"]))
    late = next((at for at in range(t+3, min(t+6, 16)+1)
                 if all(s[wi, at-1, i] and s[wi, at-1:at+2, i].sum() >= 2 for s in spikes)), None)
    selected.update(matched_target=matches[0]["target"] if matches else None, late_tick=late)
    result.update(spec=selected, matching=matches, reason="selected")
    return result
