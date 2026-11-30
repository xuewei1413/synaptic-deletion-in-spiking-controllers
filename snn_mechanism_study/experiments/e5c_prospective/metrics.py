"""Frozen pure metric definitions; no empirical truth is loaded here."""

import numpy as np


def trajectory(predicted_actions, recorded_actions, predicted_failure, recorded_failure, operation_window):
    p, t = np.asarray(predicted_actions), np.asarray(recorded_actions)
    n = min(len(p), len(t))
    wrong = np.flatnonzero(p[:n] != t[:n])
    f = int(wrong[0]) if len(wrong) else None
    return {"full_actions_exact": len(p) == len(t) and not len(wrong), "common_windows": n,
        "common_action_errors": len(wrong), "common_action_error_fraction": len(wrong) / n if n else None,
        "duration_error": len(p)-len(t), "duration_absolute_error": abs(len(p)-len(t)),
        "predicted_only_tail": max(len(p)-len(t), 0), "recorded_only_tail": max(len(t)-len(p), 0),
        "first_common_action_error_zero_based": f,
        "first_error_phase": None if f is None else "baseline" if operation_window is None else "before" if f < operation_window else "at" if f == operation_window else "after",
        "failure_class_correct": bool(predicted_failure) == bool(recorded_failure)}


def selection(selected, baseline, main_candidates, predicted_selected, nonzero, horizon):
    if horizon <= 0:
        raise ValueError("Positive remaining task horizon required")
    utility = lambda x: (int(not x["failure"]), int(x["windows"]))
    best = max([baseline] + list(main_candidates), key=utility)
    return {"improved": utility(selected) > utility(baseline), "harmed": utility(selected) < utility(baseline),
        "duration_gain": selected["windows"]-baseline["windows"],
        "normalized_duration_gain": (selected["windows"]-baseline["windows"])/horizon,
        "rescued": baseline["failure"] and not selected["failure"],
        "new_failure": not baseline["failure"] and selected["failure"],
        "nonzero_without_gain": bool(nonzero) and utility(selected) <= utility(baseline),
        "predicted_completion_but_failed": not predicted_selected["failure"] and selected["failure"],
        "missed_main_opportunity": not nonzero and utility(best) > utility(baseline),
        "main_completion_regret": not best["failure"] and selected["failure"],
        "main_duration_regret": max(0, best["windows"]-selected["windows"])}
