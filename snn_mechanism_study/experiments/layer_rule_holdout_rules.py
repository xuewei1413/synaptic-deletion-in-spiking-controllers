"""Old-data-only calibration and causal-time-limited scoring."""

from collections import Counter, defaultdict
import numpy as np

from .robustness_mechanism_synthesis import graph_description

PHASES = ("no_output_current_detected", "current_without_output_spike", "spike_without_action", "action_changed")
FEATURES = ("actual_fraction", "inhibitory_removed_fraction", "target_fraction", "output_reachable_fraction", "strong_component_fraction", "maximum_output_distance")
ALIASES = {"count_without_action": "spike_without_action"}


def features(w0, wd):
    a0, ad = w0 != 0, wd != 0
    edges = np.argwhere(a0 & ~ad)
    if not len(edges): raise ValueError("Nonzero deletion required")
    if not np.all((edges >= 8) & (edges < 126)): raise ValueError("HH edges only")
    d = graph_description(ad)
    return [len(edges) / int(a0[8:126, 8:126].sum()), float(np.mean(w0[tuple(edges.T)] < 0)),
            len(set(map(int, edges[:, 0]))) / 118., d["hidden_output_reachable"] / 118.,
            d["largest_hidden_strong_component"] / 118., float(d["hidden_max_output_distance"])]


def calibrate(rows, structures, originals):
    by_dose, by_structure, by_phase = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        by_dose[str(row["nominal_fraction"])].append(row)
        by_structure[row["variant_id"]].append(row)
        by_phase[ALIASES.get(row["fixed_stage"], row["fixed_stage"])].append(row)
    def frequencies(items):
        count = Counter(ALIASES.get(r["fixed_stage"], r["fixed_stage"]) for r in items)
        eligible = [r for r in items if not r["original_failed"]]
        assert eligible
        return {"phase_probabilities": [count[p] / len(items) for p in PHASES],
                "risk": sum(r["deleted_failed"] for r in eligible) / len(eligible),
                "risk_n": len(eligible), "risk_failures": sum(r["deleted_failed"] for r in eligible)}
    dose = {k: frequencies(v) for k, v in sorted(by_dose.items())}
    phase = {k: frequencies(v) for k, v in sorted(by_phase.items())}
    prototypes = []
    for d in sorted(structures, key=lambda x: x["variant_id"]):
        x = [d["deletion_count"] / originals[str(d["network_seed"])]["hidden_edges"],
             d["inhibitory_sources_removed"] / d["deletion_count"], d["distinct_hidden_targets"] / 118.,
             d["hidden_output_reachable"] / 118., d["largest_hidden_strong_component"] / 118., float(d["hidden_max_output_distance"])]
        prototypes.append({"id": d["variant_id"], "x": x, **frequencies(by_structure[d["variant_id"]])})
    values = np.asarray([p["x"] for p in prototypes])
    sd = values.std(axis=0)
    return {"phases": list(PHASES), "features": list(FEATURES), "nearest_k": 5,
            "mean": values.mean(axis=0).tolist(), "scale": np.where(sd > 1e-12, sd, 1.).tolist(),
            "dose": dose, "phase": phase, "prototypes": prototypes, "failure_threshold": .5,
            "new_data_used": False, "probe_windows": 6, "current_reporting_tolerance": 1e-12}


def phase_description(original, deleted):
    if len(original["actions"]) != 6 or len(deleted["actions"]) != 6:
        raise ValueError("Complete six-window probes required")
    actions = bool(np.any(original["actions"] != deleted["actions"]))
    spikes = bool(np.any(original["dense_spikes"][:, :, -2:] != deleted["dense_spikes"][:, :, -2:]))
    counts = bool(np.any(original["counts"][:, -2:] != deleted["counts"][:, -2:]))
    current = bool(np.any(np.abs(original["dense_synaptic"][:, :, -2:] - deleted["dense_synaptic"][:, :, -2:]) > 1e-12))
    if actions and not counts: raise AssertionError("Action change without count change")
    label = PHASES[3] if actions else PHASES[2] if spikes else PHASES[1] if current else PHASES[0]
    return {"phase": label, "timing_only": bool(spikes and not counts), "counts_changed": counts,
            "actions_changed": actions, "current_changed": current,
            "subtolerance_current_with_spike_change": bool(spikes and not current)}


def early_risk(phase, rule):
    # No full-trajectory result, future true state, or survival length is accepted.
    return float(rule["phase"][phase]["risk"])


def baselines(x, dose, rule):
    x, scale = np.asarray(x), np.asarray(rule["scale"])
    ordered = sorted(rule["prototypes"], key=lambda p: (float(np.sum(((np.asarray(p["x"]) - x) / scale) ** 2)), p["id"]))[:rule["nearest_k"]]
    static_probs = np.mean([p["phase_probabilities"] for p in ordered], axis=0)
    dose_values = rule["dose"][str(dose)]
    return {"dose_risk": float(dose_values["risk"]), "static_risk": float(np.mean([p["risk"] for p in ordered])),
            "dose_phase": PHASES[int(np.argmax(dose_values["phase_probabilities"]))],
            "static_phase": PHASES[int(np.argmax(static_probs))], "nearest_prototypes": [p["id"] for p in ordered]}


def evaluate_risk(records):
    result = {}
    for model in ("dose", "static", "early", "full"):
        eligible = [r for r in records if r["baseline_complete"] and r["risk"][model] is not None and r["risk"]["early"] is not None]
        parents = defaultdict(list)
        tp = fp = tn = fn = 0
        for row in eligible:
            p, y = float(row["risk"][model]), int(row["new_failure"])
            parents[str(row["network_seed"])].append((p - y) ** 2)
            predicted = p >= .5
            tp += predicted and bool(y)
            fp += predicted and not y
            tn += not predicted and not y
            fn += not predicted and bool(y)
        macro = float(np.mean([np.mean(v) for v in parents.values()])) if parents else None
        result[model] = {"n": len(eligible), "parents": len(parents), "macro_brier": macro,
            "pooled_brier": float(np.mean([v for values in parents.values() for v in values])) if parents else None,
            "true_positive": int(tp), "false_positive": int(fp), "true_negative": int(tn), "false_negative": int(fn),
            "false_negative_rate": fn / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (tn + fp) if tn + fp else None,
            "parent_brier": {k: float(np.mean(v)) for k, v in parents.items()}}
    return result
