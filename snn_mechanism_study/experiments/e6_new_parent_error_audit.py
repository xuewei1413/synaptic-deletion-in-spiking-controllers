"""Post-hoc identities and error ancestry in saved forecasts. No rollout or fitting."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
SOURCE = STUDY / "results/E6_2_M1_new_networks_20261027T113211_a8ad38"
DELIVERY = "3270c80eb7d8fe05e205ae7c7d3ff286eb7829687c7885be738631a122c322c5"
TOL = 1e-12


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Archive:
    def __init__(self, root):
        self.root, self.files = root, {}

    def pin(self, path, expected=None):
        value = sha(path)
        if expected is not None and value != expected:
            raise AssertionError("Source hash differs: " + str(path))
        if self.files.setdefault(str(path.resolve()), value) != value:
            raise AssertionError("Source changed while reading: " + str(path))

    def unit(self, relative):
        markers = list((self.root / relative).glob("attempt_*/completion.json"))
        if len(markers) != 1:
            raise AssertionError("Expected one completed unit: " + relative)
        marker = markers[0]
        self.pin(marker)
        for name, expected in read(marker)["files"].items():
            if Path(name).name != name:
                raise AssertionError("Invalid unit member")
            self.pin(marker.parent / name, expected)
        return marker.parent

    def arrays(self, relative):
        with np.load(self.unit(relative) / "curves.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def verify(self):
        for path, expected in self.files.items():
            if sha(Path(path)) != expected:
                raise AssertionError("Source changed after analysis: " + path)


def first(mask):
    found = np.flatnonzero(mask)
    return None if not found.size else int(found[0])


def location(q, neuron):
    return {"window": int(q // 20 + 1), "tick": int(q % 20 + 1), "neuron": int(neuron)}


def retention(pred, q, j):
    w, k = divmod(q, 20)
    raw, ref = pred["dense_v_post"][w, k], pred["reference_post"][w, k]
    delta = raw - ref
    flip, score = pred["flip_risk"][w, k], pred["priority_score"][w, k]
    pool = [int(s) for s in np.flatnonzero(delta[8:126] != 0) + 8]
    order = sorted(pool, key=lambda s: (-int(flip[s]), -float(score[s]), -abs(float(delta[s])), s))
    mask = pred["correction_mask"][w, k]
    if set(np.flatnonzero(mask[8:126]) + 8) != set(order[:16]):
        raise AssertionError("Saved retention ordering differs")
    return {**location(q, j), "kept": bool(mask[j]), "raw_predicted_post": float(raw[j]),
        "reference_post": float(ref[j]), "correction": float(delta[j]),
        "hidden_rank": order.index(j) + 1 if j in order else None,
        "nonzero_hidden_corrections": len(pool), "next_tick_probe_available": bool(pred["probe_available"][w, k]),
        "one_tick_flip_risk": bool(flip[j]), "score": float(score[j]),
        "probe_keep": float(pred["probe_keep"][w, k, j]), "probe_drop": float(pred["probe_drop"][w, k, j]),
        "unretained_immediate_flip_candidates": int(np.count_nonzero(flip[8:126] & ~mask[8:126] & (delta[8:126] != 0)))}


class ErrorTrace:
    def __init__(self, pred, truth, weights, drive_error):
        self.p, self.t, self.w = pred, truth, weights
        self.n = min(len(pred["actions"]), len(truth["actions"]))
        self.ps = pred["dense_spikes"][:self.n].reshape(-1, 128).astype(int)
        self.ts = truth["dense_spikes"][:self.n].reshape(-1, 128).astype(int)
        self.es = self.ps - self.ts
        self.pu = pred["dense_v_pre"][:self.n].reshape(-1, 128)
        self.tu = truth["dense_v_pre"][:self.n].reshape(-1, 128)
        self.raw = pred["dense_v_post"][:self.n].reshape(-1, 128)
        self.tv = truth["dense_v_post"][:self.n].reshape(-1, 128)
        self.ref = pred["reference_post"][:self.n].reshape(-1, 128)
        self.mask = pred["correction_mask"][:self.n].reshape(-1, 128)
        self.effective = np.where(self.mask, self.raw, self.ref)
        self.ev = self.effective - self.tv
        self.injection = self.effective - self.raw
        self.eraw = self.raw - self.tv
        self.eu = self.pu - self.tu
        self.b = np.repeat(drive_error[:self.n], 20, axis=0)
        self.prev_e = np.empty_like(self.ev)
        self.prev_e[0] = pred["start_v"][0] - truth["start_v"][0]
        self.prev_e[1:] = self.ev[:-1]
        self.prev_s = np.zeros_like(self.es)
        self.prev_s[1:] = self.es[:-1]
        self.prev_s[::20] = 0
        history, synaptic = .8 * self.prev_e, self.prev_s @ weights.T
        error = self.eu - history - synaptic - self.b
        self.residual = float(np.max(np.abs(error)))
        if self.residual > TOL:
            raise AssertionError("Voltage error decomposition differs")
        for data in (pred, truth):
            np.testing.assert_array_equal(data["dense_v_pre"] >= .4, data["dense_spikes"])
            np.testing.assert_array_equal(np.where(data["dense_spikes"], 0., data["dense_v_pre"]), data["dense_v_post"])
            np.testing.assert_array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
            np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
        np.testing.assert_array_equal(pred["start_v"][1:self.n], self.effective.reshape(self.n, 20, 128)[:-1, -1])
        np.testing.assert_array_equal(truth["start_v"][1:self.n], self.tv.reshape(self.n, 20, 128)[:-1, -1])

    def event(self, q, j):
        terms = self.w[j] * self.prev_s[q]
        info = {**location(q, j), "predicted_pre": float(self.pu[q, j]), "true_pre": float(self.tu[q, j]),
            "predicted_spike": int(self.ps[q, j]), "true_spike": int(self.ts[q, j]),
            "pre_error": float(self.eu[q, j]), "history_error": float(.8 * self.prev_e[q, j]),
            "synaptic_error": float(terms.sum()), "input_error": float(self.b[q, j]),
            "decomposition_residual": float(abs(self.eu[q, j] - .8 * self.prev_e[q, j] - terms.sum() - self.b[q, j])),
            "near_threshold_1e12": bool(min(abs(self.pu[q, j] - .4), abs(self.tu[q, j] - .4)) <= TOL),
            "sources": [{"source": int(s), "weight": float(self.w[j, s]),
                "predicted_spike": int(self.ps[q - 1, s]), "true_spike": int(self.ts[q - 1, s]),
                "current_error": float(terms[s]),
                "correcting_only_this_current_restores_local_spike": bool((self.pu[q, j] - terms[s] >= .4) == self.ts[q, j])}
                for s in np.flatnonzero(terms)]}
        info["correcting_only_history_restores_local_spike"] = bool((self.pu[q, j] - .8 * self.prev_e[q, j] >= .4) == self.ts[q, j])
        if q:
            info["previous_retention"] = retention(self.p, q - 1, j)
            info["previous_raw_error"] = float(self.eraw[q - 1, j])
            info["previous_effective_error"] = float(self.ev[q - 1, j])
        return info

    def state_budget(self, q, j):
        # Unroll recorded error terms only, stopping at a genuinely equal retained state.
        zero = np.flatnonzero(self.ev[:q, j] == 0)
        start = int(zero[-1] + 1) if zero.size else 0
        prior = self.prev_e[start, j]
        totals = {"initial": float(.8 ** (q - start + 1) * prior), "projection": 0., "synaptic": 0., "reset": 0., "input": 0.}
        projections, synapses, resets = [], [], []
        for t in range(start, q):
            factor = .8 ** (q - t)
            injection = factor * self.injection[t, j]
            syn = factor * self.w[j] * self.prev_s[t]
            reset = factor * (self.ts[t, j] * self.tu[t, j] - self.ps[t, j] * self.pu[t, j])
            totals["projection"] += float(injection)
            totals["synaptic"] += float(syn.sum())
            totals["reset"] += float(reset)
            totals["input"] += float(factor * self.b[t, j])
            if abs(injection) > TOL:
                projections.append({**retention(self.p, t, j), "weighted_pre_error": float(injection),
                    "weight_decay": float(factor), "raw_error_before_projection": float(self.eraw[t, j]),
                    "effective_error_after_projection": float(self.ev[t, j])})
            for s in np.flatnonzero(np.abs(syn) > TOL):
                synapses.append({**location(t, j), "source": int(s), "source_flat_tick": t - 1,
                    "weighted_pre_error": float(syn[s]), "weight": float(self.w[j, s])})
            if abs(reset) > TOL:
                resets.append({**location(t, j), "flat_tick": t, "weighted_pre_error": float(reset),
                    "spikes_differ": bool(self.es[t, j])})
        value = sum(totals.values())
        residual = abs(value - .8 * self.prev_e[q, j])
        if residual > TOL:
            raise AssertionError("Recorded-state history budget differs")
        return {"from_flat_tick": start, "start": location(start, j), "terms": totals,
            "history_error": float(.8 * self.prev_e[q, j]), "residual": float(residual),
            "projection_count_above_tolerance": len(projections),
            "projections": sorted(projections, key=lambda x: -abs(x["weighted_pre_error"])),
            "synaptic_sources": synapses, "reset_terms": resets,
            "claim": "additive identity on recorded states, not a future trajectory after changing a state"}

    def influence_graph(self, q, j, max_nodes=10000):
        pending, seen, nodes = deque([(q, j)]), set(), []
        while pending:
            t, node = pending.popleft()
            if (t, node) in seen:
                continue
            if len(seen) >= max_nodes:
                raise AssertionError("Recorded influence graph exceeded explicit limit")
            seen.add((t, node))
            detail = self.event(t, node)
            budget = self.state_budget(t, node)
            detail["flat_tick"] = t
            detail["state_history_budget"] = budget
            nodes.append(detail)
            pending.extend((t - 1, s["source"]) for s in detail["sources"])
            pending.extend((s["source_flat_tick"], s["source"]) for s in budget["synaptic_sources"])
            pending.extend((r["flat_tick"], node) for r in budget["reset_terms"] if r["spikes_differ"])
        return {"nodes": sorted(nodes, key=lambda x: (x["flat_tick"], x["neuron"])),
            "node_count": len(nodes), "conditional_local_checks_are_not_closed_loop_restoration": True}

    def nearest_clean_drop(self, q, j, max_nodes=50000):
        """Find a recorded error ancestry path, not a necessary/sufficient causal path."""
        start = ("u", q, j)
        queue, successor = deque([start]), {start: None}
        visited = 0
        while queue and visited < max_nodes:
            kind, t, node = key = queue.popleft()
            visited += 1
            children = []
            if kind == "u":
                if abs(self.b[t, node]) > TOL:
                    raise AssertionError("Selected pre-action ancestry crosses changed stimulus")
                if t and abs(self.prev_e[t, node]) > TOL:
                    children.append((abs(.8 * self.prev_e[t, node]), ("v", t - 1, node)))
                if t % 20:
                    terms = self.w[node] * self.es[t - 1]
                    for s in np.flatnonzero(terms):
                        children.append((abs(terms[s]), ("u", t - 1, int(s))))
            else:
                if abs(self.injection[t, node]) > TOL and abs(self.eraw[t, node]) <= TOL:
                    path, cursor = [], key
                    while cursor is not None:
                        path.append(cursor)
                        cursor = successor[cursor]
                    root = {**retention(self.p, t, node), "true_post": float(self.tv[t, node]),
                        "raw_error": float(self.eraw[t, node]), "raw_exactly_matches_truth": bool(self.raw[t, node] == self.tv[t, node]),
                        "projection_error_injection": float(self.injection[t, node]),
                        "effective_error": float(self.ev[t, node])}
                    steps = []
                    for phase, a, b in path:
                        item = {**location(a, b), "phase": phase}
                        if phase == "u":
                            item.update(self.event(a, b))
                        else:
                            item.update(raw_error=float(self.eraw[a, b]),
                                projection_injection=float(self.injection[a, b]), effective_error=float(self.ev[a, b]))
                        steps.append(item)
                    return {"found": True, "visited_nodes": visited, "root": root, "path": steps,
                        "claim": "one algebraically linked recorded ancestry; not a unique necessary path or a restoration experiment"}
                if abs(self.eraw[t, node]) > TOL:
                    children.append((abs(self.eraw[t, node]), ("u", t, node)))
            for _, child in sorted(children, key=lambda x: (-x[0], x[1])):
                if child not in successor:
                    successor[child] = key
                    queue.append(child)
        return {"found": False, "visited_nodes": visited, "capped": bool(queue),
            "claim": "No clean projection root resolved within this search; this is not evidence that none exists"}


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(root=SOURCE):
    archive = Archive(root)
    for name in ("manifest.json", "config.json", "interpretation_zh.md", "conditions.csv", "normalization/encoder.json"):
        archive.pin(root / name)
    delivery = archive.unit("delivery")
    archive.pin(delivery / "completion.json", DELIVERY)
    if read(delivery / "verdicts.json")["independent_review_still_required"]:
        raise AssertionError("Independent source review incomplete")
    plan = read(archive.unit("validation_inventory") / "plan.json")
    rows = read(archive.unit("scores") / "rows.json")
    selected = [r for r in rows if r["model"] == "risk16" and r["mode"] == "closed_loop" and not r["whole_action_sequence_exact"]]
    if len(selected) != 8:
        raise AssertionError("Expected the eight source action-discordant conditions")
    from snn_mechanism_study.experiments.e1_m1.common import load_encoder
    encoder = load_encoder(root / "normalization")
    output = STUDY / "results" / ("E6_2_M1_action_error_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    output.mkdir()
    shutil.copy2(Path(__file__), output / "analysis_source.py")
    result, table, time_rows = [], [], []
    for label, row in zip("ABCDEFGH", selected):
        case = next(c for c in plan["cases"] if c["id"] == row["case_id"])
        p = archive.arrays("predictions/" + case["id"] + "__risk16")
        t = archive.arrays("truth/" + case["id"])
        raw = archive.arrays("structures/" + case["variant_id"])
        anchor = read(archive.unit("anchors/" + case["anchor_id"]) / "anchor.json")
        n = min(len(p["actions"]), len(t["actions"]))
        bad = p["actions"][:n] != t["actions"][:n]
        fa = first(bad)
        different_input = np.any(p["observations"][:n] != t["observations"][:n], axis=1)
        fi = first(different_input)
        if fa is None or fi != fa + 1 or different_input[:fa + 1].any():
            raise AssertionError("First-action same-stimulus boundary differs")
        drive_error = np.zeros((n, 128))
        drive_error[:, :8] = np.array([encoder.encode(o) / 5. for o in p["observations"][:n]]) - np.array([encoder.encode(o) / 5. for o in t["observations"][:n]])
        trace = ErrorTrace(p, t, raw["wd"], drive_error)
        first_neural = np.argwhere(trace.es != 0)[0]
        first_output = np.argwhere(trace.es[:, 126:] != 0)[0]
        hq, hj = map(int, first_neural)
        oq, oj = int(first_output[0]), int(first_output[1] + 126)
        first_hidden = trace.event(hq, hj)
        first_hidden["ancestry"] = trace.nearest_clean_drop(hq, hj)
        first_out = trace.event(oq, oj)
        first_out["ancestry"] = trace.nearest_clean_drop(oq, oj)
        action_events = []
        for tick, j0 in np.argwhere(trace.es.reshape(n, 20, 128)[fa, :, 126:] != 0):
            q, j = fa * 20 + int(tick), 126 + int(j0)
            detail = trace.event(q, j)
            detail["ancestry"] = trace.nearest_clean_drop(q, j)
            detail["influence_graph"] = trace.influence_graph(q, j)
            action_events.append(detail)
        true_counts = t["counts"][fa, -2:].astype(int)
        predicted_counts = p["counts"][fa, -2:].astype(int)
        spike_delta = trace.es.reshape(n, 20, 128)[fa, :, -2:].sum(axis=0)
        np.testing.assert_array_equal(predicted_counts - true_counts, spike_delta)
        before = np.any(trace.es.reshape(n, 20, 128)[:fa, :, 126:] != 0, axis=(1, 2))
        prior_count_bad = np.any(p["counts"][:fa, -2:] != t["counts"][:fa, -2:], axis=1)
        k32 = next(r for r in rows if r["case_id"] == case["id"] and r["model"] == "magnitude32")
        old = next(r for r in rows if r["case_id"] == case["id"] and r["model"] == "original_k16")
        info = {"label": label, "case": case, "anchor": anchor,
            "first_hidden_event": first_hidden, "first_output_event": first_out,
            "first_action_window": fa + 1, "first_action_absolute_step_zero_based": anchor["actual_step"] + fa,
            "first_input_difference_window": fi + 1, "true_counts": true_counts.tolist(),
            "predicted_counts": predicted_counts.tolist(), "true_action": int(t["actions"][fa]),
            "predicted_action": int(p["actions"][fa]), "first_action_output_events": action_events,
            "prior_output_error_windows_without_action_error": int(before.sum()),
            "prior_count_error_windows_without_action_error": int(prior_count_bad.sum()),
            "action_errors_same_input": int(np.count_nonzero(bad & ~different_input)),
            "action_errors_after_input_divergence": int(np.count_nonzero(bad & different_input)),
            "shared_action_errors": int(bad.sum()), "missing_tail_windows": max(0, len(t["actions"]) - len(p["actions"])),
            "extra_tail_windows": max(0, len(p["actions"]) - len(t["actions"])),
            "true_windows": len(t["actions"]), "predicted_windows": len(p["actions"]),
            "true_physical_end": bool(t["terminated"].any()), "predicted_physical_end": bool(p["terminated"].any()),
            "formula_max_residual": trace.residual, "k32_whole_actions_match": k32["whole_action_sequence_exact"],
            "k32_action_errors": k32["action_error_windows"], "old_k16_action_errors": old["action_error_windows"]}
        if info["shared_action_errors"] != row["action_error_windows"] or info["missing_tail_windows"] != row["missing_windows"]:
            raise AssertionError("Independent action error counts differ from sealed score")
        result.append(info)
        table.append({"label": label, "network_seed": case["network_seed"], "dose": case["dose"],
            "variant_id": case["variant_id"], "episode_seed": case["episode_seed"], "anchor_step": anchor["actual_step"],
            "first_hidden_window": first_hidden["window"], "first_hidden_tick": first_hidden["tick"], "first_hidden_neuron": hj,
            "first_output_window": first_out["window"], "first_output_tick": first_out["tick"], "first_output_neuron": oj,
            "first_action_window": fa + 1, "first_changed_input_window": fi + 1,
            "true_counts": ':'.join(map(str, true_counts)), "predicted_counts": ':'.join(map(str, predicted_counts)),
            "true_action": info["true_action"], "predicted_action": info["predicted_action"],
            "prior_output_error_windows": info["prior_output_error_windows_without_action_error"],
            "prior_count_error_windows": info["prior_count_error_windows_without_action_error"],
            "same_input_action_errors": info["action_errors_same_input"],
            "post_feedback_action_errors": info["action_errors_after_input_divergence"],
            "missing_tail_windows": info["missing_tail_windows"], "true_windows": info["true_windows"],
            "predicted_windows": info["predicted_windows"], "k32_action_errors": info["k32_action_errors"]})
        for w in range(n):
            time_rows.append({"label": label, "window": w + 1, "observations_equal": bool(not different_input[w]),
                "true_action": int(t["actions"][w]), "predicted_action": int(p["actions"][w]),
                "true_margin": int(t["counts"][w, 127] - t["counts"][w, 126]),
                "predicted_margin": int(p["counts"][w, 127] - p["counts"][w, 126]),
                "hidden_spike_errors": int(np.count_nonzero(trace.es.reshape(n, 20, 128)[w, :, 8:126])),
                "output_spike_errors": int(np.count_nonzero(trace.es.reshape(n, 20, 128)[w, :, 126:]))})
        write(output / (label + "_details.json"), info)
        print(json.dumps({"case": label, "first_hidden": first_hidden["window"], "first_output": first_out["window"],
            "first_action": fa + 1, "action_event_count": len(action_events),
            "roots_resolved": sum(x["ancestry"]["found"] for x in action_events)}, ensure_ascii=False), flush=True)
    archive.verify()
    summary = {"source_root": str(root.resolve()), "source_delivery_sha256": DELIVERY,
        "conditions": len(result), "independent_parent_networks": len({r["case"]["network_seed"] for r in result}),
        "shared_action_errors": sum(r["shared_action_errors"] for r in result),
        "same_input_action_errors": sum(r["action_errors_same_input"] for r in result),
        "post_feedback_action_errors": sum(r["action_errors_after_input_divergence"] for r in result),
        "missing_tail_windows": sum(r["missing_tail_windows"] for r in result),
        "formula_max_residual": max(r["formula_max_residual"] for r in result),
        "first_action_output_events": sum(len(r["first_action_output_events"]) for r in result),
        "action_event_ancestries_resolved": sum(e["ancestry"]["found"] for r in result for e in r["first_action_output_events"]),
        "no_rollout": True, "no_refit": True, "source_files_rechecked": len(archive.files),
        "trace_claim": "recorded algebraic error ancestry, not unique causal necessity or a restoration test"}
    write(output / "summary.json", summary)
    write(output / "sources.json", archive.files)
    write_table(output / "conditions.csv", table)
    write_table(output / "timelines.csv", time_rows)
    print(str(output.resolve()), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=SOURCE)
    args = parser.parse_args()
    audit(args.root)
