"""Outcome-blind local screen, budget accounting and sealed shortlists."""

import numpy as np
from .model import operation
from ..e5_predictive_correction.policy import types


def rank(c):
    o = c["operation"]
    return (o["cost"], -o["tick"], o["window"], o["target"], o["id"])


def screen(group, wd, base):
    signs = types(wd)
    pool = {(band, kind, direction): [] for band in range(4) for kind in ("E", "I") for direction in (-1, 1)}
    excluded_old = 0
    for wi in range(min(20, len(base["actions"]))):
        counts = base["counts"][wi, -2:].astype(int)
        original = int(base["actions"][wi])
        for target in range(8, 126):
            if not np.any(wd[126:, target]):
                continue
            for tick in range(19):
                pre = float(base["dense_v_pre"][wi, tick, target])
                fired = int(base["dense_spikes"][wi, tick, target])
                outpre = base["dense_v_pre"][wi, tick + 1, 126:]
                outfire = base["dense_spikes"][wi, tick + 1, 126:].astype(int)
                for delta in (-1.8, -.6, .6, 1.8):
                    ds = int(pre + delta >= .4) - fired
                    if not ds:
                        continue
                    predicted = (outpre + wd[126:, target] * ds >= .4).astype(int)
                    dc = predicted - outfire
                    temporary_counts = counts + dc
                    if int(np.argmax(temporary_counts)) == original:
                        continue
                    if wi == 0 and tick in (2, 14) and target in {x["node"] for x in group["targets"]}:
                        excluded_old += 1
                        continue
                    op = operation(wi, target, delta, tick)
                    kind = "E" if signs[target] > 0 else "I"
                    entry = {"operation": op, "type": kind, "direction": ds, "band": wi // 5,
                        "target_pre": pre, "target_spike_change": ds, "output_current_change": (wd[126:, target] * ds).tolist(),
                        "next_output_spike_change": dc.tolist(), "baseline_counts": counts.tolist(),
                        "surrogate_counts": temporary_counts.tolist(), "surrogate_action": int(np.argmax(temporary_counts))}
                    pool[(wi // 5, kind, ds)].append(entry)
    for key in pool:
        pool[key].sort(key=rank)
    chosen, windows, budget = [], set(), 0
    for depth in range(4):
        for key in pool:
            if depth >= len(pool[key]):
                continue
            c = pool[key][depth]
            wi = c["operation"]["window"]
            charge = 1 + int(wi not in windows)
            if budget + charge <= 64:
                chosen.append(c)
                windows.add(wi)
                budget += charge
    return {"candidates": chosen, "replay_windows": sorted(windows), "single_window_calls": budget,
        "surrogate_pool_size": sum(map(len, pool.values())), "strata": [
            {"band": k[0], "type": k[1], "direction": k[2], "surrogate_count": len(v),
             "selected": sum((c["band"], c["type"], c["direction"]) == k for c in chosen)} for k, v in pool.items()],
        "excluded_old_operations": excluded_old, "future_truth_used": False}


def shortlist(candidates):
    selected = []
    for band in range(4):
        pool = sorted((c for c in candidates if c["band"] == band and c["action_changed"]), key=rank)
        if not pool:
            continue
        first = pool.pop(0)
        selected.append(first)
        if pool:
            pool.sort(key=lambda c: (c["type"] == first["type"],
                c["operation"]["target"] == first["operation"]["target"], rank(c)))
            selected.append(pool[0])
    assert len(selected) <= 8
    return selected
