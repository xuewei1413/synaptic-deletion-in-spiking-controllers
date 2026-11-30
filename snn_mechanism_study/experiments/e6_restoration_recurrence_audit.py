"""Read saved B--E restorations only; never advance a controller or environment."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

from .e6_new_parent_error_audit import Archive, ErrorTrace, STUDY, SOURCE, DELIVERY, first, read, write, write_table

RESTORED = STUDY / "results/E6_3_M1_state_restoration_20261028T011703_48f3ca"
RESTORED_DELIVERY = "c8e9c8e43711ab98678be874c88c22dd2ce7b9e6d85ab79530b0806b5a3f156c"
MODES = ("fixed_input", "closed_loop")


def first_event_after(delta, end_q, start, stop):
    candidates = np.argwhere(delta[end_q + 1:, start:stop] != 0)
    if not len(candidates):
        return None
    q, j = map(int, candidates[0])
    return q + end_q + 1, j + start


def discrete_comparison(primary, other, start_window):
    result = {"same_length": len(primary["actions"]) == len(other["actions"])}
    for key in ("observations", "actions", "counts", "dense_spikes", "reference_post"):
        result[key + "_equal"] = bool(np.array_equal(primary[key][start_window:], other[key][start_window:]))
    n = min(len(primary["actions"]), len(other["actions"]))
    result["max_effective_voltage_difference"] = float(np.max(np.abs(
        primary["effective_v_post"][start_window:n] - other["effective_v_post"][start_window:n])))
    return result


def graph_event(trace, pos, end_q):
    if pos is None:
        return None
    q, j = pos
    graph = trace.influence_graph(q, j)
    for node in graph["nodes"]:
        if node["flat_tick"] <= end_q:
            raise AssertionError("Selected new-event graph crosses the protection interval")
        for drop in node["state_history_budget"]["projections"]:
            if (drop["window"] - 1) * 20 + drop["tick"] - 1 <= end_q:
                raise AssertionError("New-event state drop predates protection release")
    return {"window": q // 20 + 1, "tick": q % 20 + 1, "neuron": j, "graph": graph}


def audit():
    from .e1_m1.common import load_encoder
    a, original = Archive(RESTORED), Archive(SOURCE)
    delivery = a.unit("delivery")
    a.pin(delivery / "completion.json", RESTORED_DELIVERY)
    if not read(delivery / "verification.json")["passed"]:
        raise AssertionError("Restoration delivery was not verified")
    old_delivery = original.unit("delivery")
    original.pin(old_delivery / "completion.json", DELIVERY)
    for name in ("plan.json", "manifest.json", "interpretation_zh.md", "conditions.csv"):
        a.pin(RESTORED / name)
    original.pin(SOURCE / "normalization/encoder.json")
    encoder = load_encoder(SOURCE / "normalization")
    plan = read(RESTORED / "plan.json")
    scored = read(a.unit("scores") / "rows.json")
    output = STUDY / "results" / ("E6_3_M1_recurrence_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    output.mkdir()
    for path in (Path(__file__), Path(__file__).with_name("e6_new_parent_error_audit.py")):
        a.pin(path)
        shutil.copy2(path, output / path.name)
    details, rows, comparisons, output_windows = [], [], [], []
    for case in [c for c in plan["conditions"] if c["label"] in "BCDE"]:
        label, end_q = case["label"], case["spec"]["end_q"]
        weights = a.arrays("inputs/" + label)["wd"]
        truth = original.arrays("truth/" + case["source_case"]["id"])
        for mode in MODES:
            key = label + "__protect_interval__" + mode
            p = a.arrays("trajectories/" + key)
            runtime = read(a.unit("trajectories/" + key) / "record.json")["runtime"]
            if runtime["true_neural_values_available"] or any(o["oracle"] or o["q"] > end_q for o in runtime["operations"]):
                raise AssertionError("Primary record contains an oracle or a late operation")
            np.testing.assert_array_equal(p["effective_v_post"], np.where(p["correction_mask"], p["dense_v_post"], p["reference_post"]))
            assert not p["entry_clear_mask"].any() and not p["forced_mask"].reshape(-1, 128)[end_q + 1:].any()
            n = min(len(p["actions"]), len(truth["actions"]))
            drive = np.zeros((n, 128))
            drive[:, :8] = np.array([encoder.encode(o) / 5 for o in p["observations"][:n]]) - np.array([encoder.encode(o) / 5 for o in truth["observations"][:n]])
            trace = ErrorTrace(p, truth, weights, drive)
            fa = first(p["actions"][:n] != truth["actions"][:n])
            fi = first(np.any(p["observations"][:n] != truth["observations"][:n], axis=1))
            assert fa is not None and fa * 20 > end_q
            if mode == "closed_loop":
                assert fi == fa + 1
            else:
                assert fi is None
            old_row = next(r for r in scored if r["id"] == key)
            assert old_row["first_action_error_window"] == fa + 1
            hidden = graph_event(trace, first_event_after(trace.es, end_q, 8, 126), end_q)
            output_event = graph_event(trace, first_event_after(trace.es, end_q, 126, 128), end_q)
            action_events = [graph_event(trace, (fa * 20 + int(tick), int(j) + 126), end_q)
                for tick, j in np.argwhere(trace.es.reshape(n, 20, 128)[fa, :, 126:] != 0)]
            info = {"label": label, "mode": mode, "case": case["source_case"], "protection_end_window": end_q // 20 + 1,
                "end_q": end_q, "first_hidden_after_release": hidden, "first_output_after_release": output_event,
                "first_action_window": fa + 1, "first_input_difference_window": None if fi is None else fi + 1,
                "action_output_events": action_events, "true_counts": truth["counts"][fa, -2:].astype(int).tolist(),
                "predicted_counts": p["counts"][fa, -2:].astype(int).tolist(),
                "true_action": int(truth["actions"][fa]), "predicted_action": int(p["actions"][fa]),
                "max_identity_residual": trace.residual}
            details.append(info)
            rows.append({"label": label, "mode": mode, "protection_end_window": info["protection_end_window"],
                "first_hidden_window": hidden["window"], "first_hidden_tick": hidden["tick"], "first_hidden_neuron": hidden["neuron"],
                "first_output_window": output_event["window"], "first_output_tick": output_event["tick"], "first_output_neuron": output_event["neuron"],
                "first_action_window": fa + 1, "first_changed_input_window": info["first_input_difference_window"],
                "true_counts": ":".join(map(str, info["true_counts"])), "predicted_counts": ":".join(map(str, info["predicted_counts"]))})
            # After feedback separates, recorded errors no longer isolate a same-input effect.
            last = n if mode == "fixed_input" else fa + 1
            es = trace.es.reshape(n, 20, 128)
            for w in range(end_q // 20 + 1, last):
                if not es[w, :, -2:].any():
                    continue
                changed = [int(x) for x in np.flatnonzero(es[w, :, 8:126].any(axis=0)) + 8]
                output_windows.append({"label": label, "mode": mode, "window": w + 1,
                    "true_counts": truth["counts"][w, -2:].astype(int).tolist(), "predicted_counts": p["counts"][w, -2:].astype(int).tolist(),
                    "true_action": int(truth["actions"][w]), "predicted_action": int(p["actions"][w]),
                    "changed_hidden_neurons": changed,
                    "output_event_differences": int(np.count_nonzero(es[w, :, -2:]))})
            for role in ("oracle_once", "protect_once"):
                other = a.arrays("trajectories/" + label + "__" + role + "__" + mode)
                comparisons.append({"label": label, "mode": mode, "compared_role": role,
                    "from_window": end_q // 20 + 2, **discrete_comparison(p, other, end_q // 20 + 1)})
            write(output / (label + "_" + mode + "_details.json"), info)
            print("Audited " + key, flush=True)
    assert len(details) == 8 and len(comparisons) == 16
    assert len({r["case"]["network_seed"] for r in details}) == 1
    assert len({r["case"]["variant_id"] for r in details}) == 1
    a.verify()
    original.verify()
    write_table(output / "first_events.csv", rows)
    write(output / "role_comparisons.json", comparisons)
    write(output / "same_input_output_windows.json", output_windows)
    write(output / "summary.json", {"source_root": str(RESTORED.resolve()), "truth_root": str(SOURCE.resolve()),
        "conditions": 4, "primary_records": 8, "comparison_records": 16, "truth_records": 4,
        "new_simulations": 0, "predictor_changed": False, "max_identity_residual": max(r["max_identity_residual"] for r in details),
        "independent_review_required": True, "created_utc": datetime.now(timezone.utc).isoformat()})
    write(output / "sources.json", {**a.files, **original.files})
    print(str(output.resolve()), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    audit()
