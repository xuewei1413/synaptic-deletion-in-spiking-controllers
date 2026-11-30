"""Recorded-state error identities and ancestry; no counterfactual rollout."""

import argparse
from collections import deque
from pathlib import Path
import shutil

import numpy as np

from .e5d_new_parents.storage import arrays, complete, read, receipt, save_unit, sha


EPS = 1e-12


def difference_terms(pred, truth, weights, drive):
    windows, ticks, neurons = pred["dense_v_pre"].shape
    flat = lambda value: value.reshape(-1, neurons)
    ps, ts = flat(pred["dense_spikes"]).astype(int), flat(truth["dense_spikes"]).astype(int)
    pu, tu = flat(pred["dense_v_pre"]), flat(truth["dense_v_pre"])
    raw, tv = flat(pred["dense_v_post"]), flat(truth["dense_v_post"])
    effective = flat(pred["effective_v_post"])
    pp, tp = np.empty_like(raw), np.empty_like(tv)
    pp[0], tp[0] = pred["start_v"][0], truth["start_v"][0]
    pp[1:], tp[1:] = effective[:-1], tv[:-1]
    pprevious, tprevious = np.zeros_like(ps), np.zeros_like(ts)
    pprevious[1:], tprevious[1:] = ps[:-1], ts[:-1]
    pprevious[::ticks] = tprevious[::ticks] = 0
    pcurrent, tcurrent = pprevious @ weights.T, tprevious @ weights.T
    inputs = np.zeros_like(pu)
    inputs[:, :drive.shape[1]] = np.repeat(drive, ticks, axis=0)
    pq, tq = flat(pred["voltage_injection"]), flat(truth["voltage_injection"])
    expected_p, expected_t = .8 * pp + pcurrent + inputs + pq, .8 * tp + tcurrent + inputs + tq
    for pre, post, spikes in ((pu, raw, ps), (tu, tv, ts)):
        np.testing.assert_array_equal(pre >= .4, spikes)
        np.testing.assert_array_equal(np.where(spikes, 0., pre), post)
    np.testing.assert_array_equal(effective.reshape(windows, ticks, neurons)[:-1, -1], pred["start_v"][1:])
    np.testing.assert_array_equal(tv.reshape(windows, ticks, neurons)[:-1, -1], truth["start_v"][1:])
    previous_error = pp - tp
    synaptic = pcurrent - tcurrent
    command = pq - tq
    projection = effective - raw
    reset = ts * tu - ps * pu
    pre_error, state_error = pu - tu, effective - tv
    residuals = {
        "native_update": float(np.abs(tu - expected_t).max()),
        "predictor_update": float(np.abs(pu - expected_p).max()),
        "pre_error_identity": float(np.abs(pre_error - .8 * previous_error - synaptic - command).max()),
        "post_error_identity": float(np.abs(state_error - pre_error - reset - projection).max())}
    assert max(residuals.values()) <= EPS
    return {"p_spikes": ps, "t_spikes": ts, "p_pre": pu, "t_pre": tu, "p_raw": raw,
            "t_post": tv, "effective": effective, "previous_error": previous_error,
            "state_error": state_error, "pre_error": pre_error, "projection": projection,
            "reset": reset, "synaptic": synaptic, "commands": command,
            "previous_spike_error": pprevious - tprevious, "residuals": residuals}


def history_budget(d, q, neuron):
    zero = np.flatnonzero(d["state_error"][:q, neuron] == 0.)
    start = int(zero[-1] + 1) if len(zero) else 0
    totals = {"initial": float(.8 ** (q - start + 1) * d["previous_error"][start, neuron]),
              "projection": 0., "synaptic": 0., "reset": 0., "commands": 0.}
    projections, synapses, resets = [], [], []
    for t in range(start, q):
        weight = .8 ** (q - t)
        for key in ("projection", "synaptic", "reset", "commands"):
            totals[key] += float(weight * d[key][t, neuron])
        value = float(weight * d["projection"][t, neuron])
        if abs(value) > EPS:
            projections.append({"q": t, "weight": weight, "weighted_pre_error": value,
                                "introduced_error": float(d["projection"][t, neuron]),
                                "raw_error_before": float(d["p_raw"][t, neuron] - d["t_post"][t, neuron])})
        if abs(weight * d["synaptic"][t, neuron]) > EPS:
            synapses.append(t)
        if abs(weight * d["reset"][t, neuron]) > EPS:
            resets.append({"q": t, "weighted_pre_error": float(weight * d["reset"][t, neuron]),
                           "spikes_differ": bool(d["p_spikes"][t, neuron] != d["t_spikes"][t, neuron])})
    value = sum(totals.values())
    actual = float(.8 * d["previous_error"][q, neuron])
    assert abs(value - actual) <= EPS
    return {"start_q": start, "terms": totals, "sum": value, "expected_history_error": actual,
            "residual": abs(value - actual), "projections": projections, "synaptic_ticks": synapses,
            "reset_terms": resets}


def position(q, neuron):
    return {"q": int(q), "window_index": int(q // 20), "tick_index": int(q % 20),
            "window_ordinal": int(q // 20 + 1), "tick_ordinal": int(q % 20 + 1), "neuron": int(neuron)}


def ranking(pred, q, neuron):
    raw = pred["dense_v_post"].reshape(-1, 128)[q]
    ref = pred["reference_post"].reshape(-1, 128)[q]
    delta = raw - ref
    first = pred["long_first_difference"].reshape(-1, 128)[q]
    score = pred["priority_score"].reshape(-1, 128)[q]
    core = pred["base_correction_mask"].reshape(-1, 128)[q]
    cache = pred["memory_mask"].reshape(-1, 128)[q]
    memory = pred["memory_before"].reshape(-1, 128)[q]
    pool = [j for j in range(8, 126) if delta[j] != 0.]
    order = sorted(pool, key=lambda j: (int(first[j]), -float(score[j]), -abs(float(delta[j])), j))
    assert set(np.flatnonzero(core[8:126]) + 8) == set(order[:20])
    remaining = [j for j in pool if not core[j]]
    ms = score.copy()
    ms[memory != 0.] *= 2.
    cache_order = sorted(remaining, key=lambda j: (int(first[j]), -float(ms[j]), -abs(float(delta[j])), j))
    assert set(np.flatnonzero(cache)) == set(cache_order[:16])
    effective = pred["effective_v_post"].reshape(-1, 128)[q]
    return {**position(q, neuron), "raw_post": float(raw[neuron]), "reference_post": float(ref[neuron]),
            "effective_post": float(effective[neuron]), "correction": float(delta[neuron]),
            "core_kept": bool(core[neuron]), "cache_kept": bool(cache[neuron]),
            "core_rank": order.index(neuron) + 1 if neuron in order else None,
            "cache_rank": cache_order.index(neuron) + 1 if neuron in cache_order else None,
            "core_slots": int(core[8:126].sum()), "cache_slots": int(cache.sum()),
            "active_hidden_corrections": len(pool), "was_in_cache": bool(memory[neuron] != 0.),
            "probe_horizon": int(pred["probe_horizon"].reshape(-1)[q]),
            "first_predicted_difference": int(first[neuron]), "priority_score": float(score[neuron]),
            "probe_window_ends_at_q": q + int(pred["probe_horizon"].reshape(-1)[q])}


class Audit:
    def __init__(self, pred, truth, weights, drive):
        self.p, self.t, self.w = pred, truth, weights
        self.d = difference_terms(pred, truth, weights, drive)
        self.cache = {}

    def event(self, q, j):
        key = (q, j)
        if key in self.cache:
            return self.cache[key]
        d = self.d
        direct = self.w[j] * d["previous_spike_error"][q]
        sources = [{"source": int(s), "source_q": q - 1, "weight": float(self.w[j, s]),
                    "current_error": float(direct[s]),
                    "predicted_spike": int(d["p_spikes"][q - 1, s]),
                    "true_spike": int(d["t_spikes"][q - 1, s])} for s in np.flatnonzero(direct)]
        budget = history_budget(d, q, j)
        dependencies = {(s["source_q"], s["source"]) for s in sources}
        historical_sources = []
        for t in budget["synaptic_ticks"]:
            terms = .8 ** (q - t) * self.w[j] * d["previous_spike_error"][t]
            for s in np.flatnonzero(np.abs(terms) > EPS):
                dependencies.add((t - 1, int(s)))
                historical_sources.append({"target_q": t, "source_q": t - 1, "source": int(s),
                                           "weighted_pre_error": float(terms[s])})
        for reset in budget["reset_terms"]:
            if reset["spikes_differ"]:
                dependencies.add((reset["q"], j))
        row = {**position(q, j), "predicted_pre": float(d["p_pre"][q, j]),
               "true_pre": float(d["t_pre"][q, j]), "predicted_spike": int(d["p_spikes"][q, j]),
               "true_spike": int(d["t_spikes"][q, j]), "pre_error": float(d["pre_error"][q, j]),
               "history_error": float(.8 * d["previous_error"][q, j]),
               "synaptic_error": float(d["synaptic"][q, j]), "direct_sources": sources,
               "history_budget": budget, "historical_sources": historical_sources,
               "dependencies": [list(v) for v in sorted(dependencies)],
               "conditional_remove_history_recovers_spike": bool(
                   (d["p_pre"][q, j] - .8 * d["previous_error"][q, j] >= .4) == bool(d["t_spikes"][q, j]))}
        self.cache[key] = row
        return row

    def ancestry(self, root, limit=5000):
        queue, seen = deque([root]), set()
        while queue:
            q, j = queue.popleft()
            if (q, j) in seen:
                continue
            assert len(seen) < limit, "Ancestry limit reached; do not claim complete ancestry"
            seen.add((q, j))
            row = self.event(q, j)
            queue.extend(tuple(v) for v in row["dependencies"])
        return sorted(seen)

    def path(self, root, target):
        queue, parent = deque([root]), {root: None}
        while queue:
            key = queue.popleft()
            if key == target:
                result = []
                while key is not None:
                    result.append(list(key))
                    key = parent[key]
                return result
            for dep in self.event(*key)["dependencies"]:
                child = tuple(dep)
                if child not in parent:
                    parent[child] = key
                    queue.append(child)
        return None


def run(root):
    unit = complete(root / "reconstruction")
    assert unit is not None
    manifest = read(complete(root / "manifest") / "manifest.json")
    assert all(sha(Path(path)) == digest for path, digest in manifest["files"].items())
    own = Path(__file__)
    source_digest = sha(own)
    archive = root / "execution_sources/experiments" / own.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(own, archive)
    assert sha(archive) == source_digest
    z = arrays(unit)
    p = {k[2:]: v for k, v in z.items() if k.startswith("p_")}
    t = {k[2:]: v for k, v in z.items() if k.startswith("t_")}
    audit = Audit(p, t, z["wd"], z["drive"])
    first = np.argwhere(p["dense_spikes"][:, :, 8:126] != t["dense_spikes"][:, :, 8:126])[0]
    first_hidden = (int(first[0] * 20 + first[1]), int(first[2] + 8))
    outputs = [tuple((int(w * 20 + tick), int(j + 126))) for w, tick, j in
               np.argwhere(p["dense_spikes"][:, :, -2:] != t["dense_spikes"][:, :, -2:])]
    ancestors = {node for output in outputs for node in audit.ancestry(output)}
    records = [audit.event(*key) for key in sorted(ancestors)]
    first_row = audit.event(*first_hidden)
    drops = []
    for drop in first_row["history_budget"]["projections"]:
        row = {**drop, **ranking(p, drop["q"], first_hidden[1])}
        row["distance_to_first_hidden_event"] = first_hidden[0] - drop["q"]
        drops.append(row)
    root_projection_keys = set()
    for record in records:
        for drop in record["history_budget"]["projections"]:
            if abs(drop["raw_error_before"]) <= EPS:
                root_projection_keys.add((drop["q"], record["neuron"]))
    result = {"scope": "posthoc recorded-state identities, not intervention necessity/sufficiency",
              "reconstruction": receipt(unit, root), "source_sha256": source_digest,
              "residuals": audit.d["residuals"], "first_hidden_event": first_row,
              "first_hidden_history_projections": drops,
              "output_events": [audit.event(*key) for key in outputs],
              "output_ancestry_event_count": len(records), "ancestry_complete_under_recorded_term_rules": True,
              "ancestry": records,
              "paths_from_first_hidden_to_outputs": [
                  {"output": list(key), "recorded_dependency_path": audit.path(key, first_hidden)} for key in outputs],
              "clean_projection_roots_in_ancestry": [ranking(p, q, j) for q, j in sorted(root_projection_keys)],
              "no_environment_steps_or_new_conditions": True}
    assert all(sha(Path(path)) == digest for path, digest in manifest["files"].items())
    assert sha(own) == source_digest
    old = complete(root / "mechanism")
    if old:
        assert read(old / "report.json") == result
    else:
        old = save_unit(root / "mechanism", {"report.json": result})
    print("residuals", result["residuals"])
    print("first hidden", first_hidden, "ancestry events", len(records), "clean roots", len(root_projection_keys))
    print("paths", result["paths_from_first_hidden_to_outputs"])
    print("first hidden drops", drops)
    print(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.root.resolve())
