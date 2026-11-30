"""Read-only, separately sealed development diagnostics; no new prediction calls."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import deque
from pathlib import Path
import shutil
import numpy as np
from .e6_new_parent_error_audit import Archive, first, location, read, write, sha


class Recorded:
    def __init__(self, p, t, wd):
        self.p, self.t, self.w = p, t, wd
        n = min(len(p["actions"]), len(t["actions"]))
        self.ps = p["dense_spikes"][:n].reshape(-1, 128).astype(int)
        self.ts = t["dense_spikes"][:n].reshape(-1, 128).astype(int)
        self.es = self.ps - self.ts
        self.pu, self.tu = (x["dense_v_pre"][:n].reshape(-1, 128) for x in (p, t))
        self.raw, self.ref = (p[k][:n].reshape(-1, 128) for k in ("dense_v_post", "reference_post"))
        self.tv = t["dense_v_post"][:n].reshape(-1, 128)
        self.effective = p["effective_v_post"][:n].reshape(-1, 128)
        self.ev = self.effective - self.tv
        self.injection = self.effective - self.raw
        self.prev_e = np.vstack((p["start_v"][0] - t["start_v"][0], self.ev[:-1]))
        self.prev_s = np.vstack((np.zeros(128, int), self.es[:-1]))
        self.prev_s[::20] = 0

    def retention(self, q, j):
        w, k = divmod(q, 20)
        def at(key):
            return self.p[key][w, k, j].item()
        return {**location(q, j), "kept": at("correction_mask"), "base_kept": at("base_correction_mask"),
            "active": at("active_protection"), "two_step_priority": at("two_step_priority"),
            "horizon": int(self.p["probe_horizon"][w, k]), "triggered": at("triggered"),
            "released": at("released"), "capacity_evicted": at("capacity_evicted"), "clear_count": at("clear_count"),
            "raw": float(self.raw[q, j]), "reference": float(self.ref[q, j]), "true_post": float(self.tv[q, j]),
            "correction": float(self.raw[q, j] - self.ref[q, j]),
            "raw_error_before_compression": float(self.raw[q, j] - self.tv[q, j]),
            "injection": float(self.injection[q, j])}

    def budget(self, q, j):
        zeros = np.flatnonzero(self.ev[:q, j] == 0)
        start = int(zeros[-1] + 1) if len(zeros) else 0
        sums = {"initial": float(.8 ** (q - start + 1) * self.prev_e[start, j]), "compression": 0., "synaptic": 0., "reset": 0.}
        drops, synapses, resets = [], [], []
        for t in range(start, q):
            factor = .8 ** (q - t)
            comp = float(factor * self.injection[t, j])
            syn = factor * self.w[j] * self.prev_s[t]
            reset = float(factor * (self.ts[t, j] * self.tu[t, j] - self.ps[t, j] * self.pu[t, j]))
            sums["compression"] += comp
            sums["synaptic"] += float(syn.sum())
            sums["reset"] += reset
            if abs(comp) > 1e-12:
                drops.append({**self.retention(t, j), "weighted_error": comp, "decay": factor})
            for s in np.flatnonzero(np.abs(syn) > 1e-12):
                synapses.append({"q": t - 1, "source": int(s), "weighted_error": float(syn[s])})
            if abs(reset) > 1e-12 and self.es[t, j]:
                resets.append(t)
        residual = abs(sum(sums.values()) - .8 * self.prev_e[q, j])
        assert residual < 1e-12
        return {"start": location(start, j), "sums": sums, "residual": residual,
            "compression_terms": drops, "synaptic_terms": synapses, "reset_nodes": resets}

    def graph(self, q, j):
        pending, seen, nodes = deque([(q, j)]), set(), []
        while pending:
            q, j = pending.popleft()
            if (q, j) in seen:
                continue
            assert len(seen) < 10000
            seen.add((q, j))
            syn = self.w[j] * self.prev_s[q]
            history = float(.8 * self.prev_e[q, j])
            residual = abs(self.pu[q, j] - self.tu[q, j] - history - float(syn.sum()))
            assert residual < 1e-12
            budget = self.budget(q, j)
            sources = [{"source": int(s), "weight": float(self.w[j, s]), "current_error": float(syn[s])} for s in np.flatnonzero(syn)]
            nodes.append({**location(q, j), "q": q, "predicted_pre": float(self.pu[q, j]),
                "true_pre": float(self.tu[q, j]), "history": history, "synaptic": float(syn.sum()),
                "predicted_spike": int(self.ps[q, j]), "true_spike": int(self.ts[q, j]),
                "residual": residual, "sources": sources, "budget": budget})
            pending.extend((q - 1, s["source"]) for s in sources)
            pending.extend((s["q"], s["source"]) for s in budget["synaptic_terms"])
            pending.extend((t, j) for t in budget["reset_nodes"])
        return sorted(nodes, key=lambda x: (x["q"], x["neuron"]))


def main(root):
    a = Archive(root)
    a.pin(root / "plan.json")
    a.pin(root / "manifest.json")
    rows = read(a.unit("scores") / "rows.json")
    plan = read(root / "plan.json")
    from .e6_two_step.storage import ORIGINAL, SOURCE
    orig, restored = Archive(ORIGINAL), Archive(SOURCE)
    output = root / "posthoc_diagnostics"
    output.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__), output / "analysis_source.py")
    a.pin(Path(__file__))
    failures, independent = [], []
    for row in rows:
        p = a.arrays("trajectories/" + row["id"])
        c = next(c for c in plan["conditions"] if c["label"] == row["label"])
        t = orig.arrays("truth/" + c["source_case"]["id"])
        n = min(len(p["actions"]), len(t["actions"]))
        es = p["dense_spikes"][:n].astype(int) - t["dense_spikes"][:n].astype(int)
        for label, lo, hi in (("output", 126, 128), ("hidden", 8, 126)):
            for suffix, op in (("fp", es[:, :, lo:hi] > 0), ("fn", es[:, :, lo:hi] < 0)):
                assert int(op.sum()) == row[label + "_event_" + suffix]
        independent.append({"id": row["id"], "event_metrics_match": True})
        if row["variant"] != "two_step_protect" or row["mode"] != "closed_loop" or row["whole_action_sequence_exact"]:
            continue
        fa = first(p["actions"][:n] != t["actions"][:n])
        fi = first(np.any(p["observations"][:n] != t["observations"][:n], axis=1))
        assert fi == fa + 1
        wd = restored.arrays("inputs/" + row["label"])["wd"]
        trace = Recorded(p, t, wd)
        graphs = []
        for tick, j0 in np.argwhere(es[fa, :, -2:] != 0):
            q, j = fa * 20 + int(tick), 126 + int(j0)
            graphs.append(trace.graph(q, j))
        info = {"label": row["label"], "first_action_window": fa + 1, "first_input_difference_window": fi + 1,
            "true_counts": t["counts"][fa, -2:].astype(int).tolist(), "predicted_counts": p["counts"][fa, -2:].astype(int).tolist(),
            "graphs": graphs, "claim": "Recorded same-input error decomposition, not a new restoration or a proof of sufficiency"}
        failures.append(info)
        write(output / (row["label"] + "_failure.json"), info)
    assert len(independent) == 56
    write(output / "independent_event_metrics.json", independent)
    write(output / "summary.json", {"primary_failures": [f["label"] for f in failures], "independent_rows": 56,
        "nodes": sum(len(g) for f in failures for g in f["graphs"]),
        "max_event_residual": max(n["residual"] for f in failures for g in f["graphs"] for n in g),
        "no_new_predictions_or_truth": True})
    a.verify()
    orig.verify()
    restored.verify()
    write(output / "sources.json", {**a.files, **orig.files, **restored.files})
    write(output / "completion.json", {"files": {p.name: sha(p) for p in output.iterdir() if p.is_file()}})
    print((output / "summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root.resolve())
