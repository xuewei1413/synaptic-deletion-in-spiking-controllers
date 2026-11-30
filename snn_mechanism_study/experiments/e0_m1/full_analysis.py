"""Separate quality, analytic expectations, and paired response measurements."""

import numpy as np

from .full_plan import Group, ROLES


ATOL = 1e-12
OUTPUTS = [126, 127]


def interval(group):
    return slice(group.start - 1, group.stop)


def preparation_check(group, result):
    trace = result.trace
    index = group.start - 2
    expected = np.zeros(128)
    if group.history == "P":
        expected[ROLES["X"]] = -0.6
    error = float(np.max(np.abs(trace["v_after_reset"][index] - expected)))
    pending = int(np.count_nonzero(trace["spikes"][index]))
    return {"passed": error <= ATOL and pending == 0,
            "max_voltage_error": error, "pending_spikes": pending,
            "global_step": group.start - 1,
            "actual_voltage": trace["v_after_reset"][index].tolist(),
            "actual_previous_spikes": trace["spikes"][index].astype(int).tolist(),
            "actual_window_counts": trace["spike_accum"][index].tolist(),
            "phase": int(trace["phase"][index])}


def prediction_check(group, result, prediction):
    expected = np.zeros((100, 128), dtype=np.int8)
    for role, steps in prediction["spike_steps_global_in_analysis"].items():
        for step in steps:
            expected[step - group.start, ROLES[role]] = 1
    actual = result.trace["spikes"][interval(group)].astype(np.int8)
    bad = np.argwhere(actual != expected)
    values = []
    for rule in prediction["voltage_checks"]:
        value = float(result.trace[rule["field"]][rule["step"] - 1, ROLES[rule["role"]]])
        values.append({**rule, "actual": value, "passed": abs(value - rule["value"]) <= ATOL})
    first = None if not len(bad) else {"global_step": int(bad[0, 0]) + group.start,
                                     "neuron": int(bad[0, 1])}
    return {"passed": not len(bad) and all(v["passed"] for v in values),
            "spike_mismatch_count": len(bad), "first_spike_mismatch": first,
            "voltage_checks": values}


def trace_summary(group, result):
    trace, sl = result.trace, interval(group)
    role_rows = {}
    for role in (*group.hidden_roles, "O0", "O1"):
        node = ROLES[role]
        times = trace["step"][sl][trace["spikes"][sl, node].astype(bool)]
        role_rows[role] = {"count": len(times), "first": int(times[0]) if len(times) else None,
                           "last_observed": int(times[-1]) if len(times) else None,
                           "voltage_at_analysis_end": float(trace["v_after_reset"][group.stop - 1, node])}
    windows = []
    for index, (counts, action) in enumerate(zip(result.window_counts, result.window_actions)):
        first, last = index * 20 + 1, (index + 1) * 20
        overlap = max(0, min(last, group.stop) - max(first, group.start) + 1)
        windows.append({"window": index + 1, "first": first, "last": last,
                        "analysis_overlap_steps": overlap,
                        "fully_in_analysis": overlap == 20,
                        "output_counts": counts[OUTPUTS].astype(int).tolist(),
                        "action": int(action), "tie": bool(counts[126] == counts[127])})
    before, used = trace["previous_before_boundary"], trace["previous_spikes_used"]
    lost = np.argwhere((before != 0) & (used == 0) & trace["boundary"][:, None])
    lost = [{"global_step": int(k) + 1, "source": int(i)} for k, i in lost
            if group.start <= int(k) + 1 <= group.stop]
    hidden = [ROLES[r] for r in group.hidden_roles]
    pending = bool(trace["spikes"][group.stop - 1, hidden].any())
    return {"nodes": role_rows,
            "output_counts_100": trace["spikes"][sl][:, OUTPUTS].sum(axis=0).astype(int).tolist(),
            "native_windows": windows, "cleared_events": lost,
            "hidden_spike_pending_at_analysis_end": pending,
            "termination_time": None,
            "termination_note": "Last observed spike is not proof of asymptotic termination."}


def residual_stats(residual, nodes, start, threshold_scale=False):
    values = residual[:, nodes]
    absolute = np.abs(values)
    bad = np.argwhere(absolute > ATOL)
    first = None if not len(bad) else {"global_step": start + int(bad[0, 0]),
                                     "neuron": int(nodes[int(bad[0, 1])])}
    rms = float(np.sqrt(np.mean(values ** 2))) if values.size else 0.0
    return {"rms": rms, "rms_over_theta": rms / 0.4 if threshold_scale else None,
            "peak_absolute": float(absolute.max(initial=0)),
            "absolute_sum": float(absolute.sum()), "first_difference": first,
            "additive_within_numerical_precision": not len(bad)}


def analyze_group(group, results):
    sl = interval(group)
    summaries = {branch: trace_summary(group, result) for branch, result in results.items()}
    metrics, arrays = {}, {}
    if len(group.branches) == 4:
        first, second, combined = ("F", "S", "FS") if group.experiment == "E0.2" else ("A", "B", "AB")
        for field in ("v_pre_threshold", "v_after_reset", "spikes"):
            a, b, zero, joint = [results[x].trace[field][sl].astype(float)
                                  for x in (first, second, "0", combined)]
            additive = a + b - zero
            residual = joint - additive
            arrays[field + "_additive"] = additive
            arrays[field + "_residual"] = residual
            metrics[field] = {
                "hidden": residual_stats(residual, [ROLES[r] for r in group.hidden_roles],
                                         group.start, field != "spikes"),
                "output": residual_stats(residual, OUTPUTS, group.start, field != "spikes")}
        actual_count = np.asarray(summaries[combined]["output_counts_100"])
        additive_count = (np.asarray(summaries[first]["output_counts_100"])
                          + summaries[second]["output_counts_100"]
                          - np.asarray(summaries["0"]["output_counts_100"]))
        metrics["output_count_additive"] = additive_count.tolist()
        metrics["output_count_residual"] = (actual_count - additive_count).tolist()
        metrics["output_count_mae"] = float(np.abs(actual_count - additive_count).mean())
        for index in range(group.n_steps // 20):
            counts = [results[b].window_counts[index, OUTPUTS].astype(int)
                      for b in (first, second, "0", combined)]
            summaries[combined]["native_windows"][index]["additive_count_prediction"] = (
                counts[0] + counts[1] - counts[2]).tolist()
            summaries[combined]["native_windows"][index]["count_residual"] = (
                counts[3] - counts[0] - counts[1] + counts[2]).tolist()
    return {"group": group.key, "branches": summaries, "combination_metrics": metrics}, arrays


def paired_differences(comparisons, load):
    """Cross-group history/order/boundary/operation differences at fixed input timing."""
    from .checks import compare_results

    indexed = {Group(**c["group"]): c for c in comparisons}
    rows = []
    for group, comparison in indexed.items():
        candidates = []
        fields = dict(comparison["group"])
        if group.boundary == "legacy":
            candidates.append(("boundary_C_minus_L", {**fields, "boundary": "continuous"}))
        if group.history == "R" and group.motif == "T2":
            candidates.append(("history_P_minus_R", {**fields, "history": "P"}))
        if group.experiment == "E0.4" and group.order == "AB":
            candidates.append(("order_BA_minus_AB", {**fields, "order": "BA"}))
        if group.experiment == "E0.loop" and group.operation == "intact":
            for operation in ("cut_forward", "cut_return", "cut_output", "sham"):
                candidates.append((operation + "_minus_intact", {**fields, "operation": operation}))
        for kind, other_fields in candidates:
            other = indexed.get(Group(**other_fields))
            if other is None:
                continue
            for branch in group.branches if kind == "sham_minus_intact" else (group.branches[-1],):
                left, right = load(comparison["branches"][branch]), load(other["branches"][branch])
                sl = interval(group)
                residual = right.trace["v_after_reset"][sl] - left.trace["v_after_reset"][sl]
                count = (right.trace["spikes"][sl][:, OUTPUTS].sum(0)
                         - left.trace["spikes"][sl][:, OUTPUTS].sum(0))
                hidden_spike_diff = int(np.count_nonzero(
                    right.trace["spikes"][sl][:, [ROLES[r] for r in group.hidden_roles]]
                    != left.trace["spikes"][sl][:, [ROLES[r] for r in group.hidden_roles]]))
                rows.append({"comparison": kind, "left_group": comparison["id"], "right_group": other["id"],
                             "branch": branch, "output_count_difference": count.astype(int).tolist(),
                             "hidden_spike_difference_bins": hidden_spike_diff,
                             "sham_full_state_exact": compare_results(left,right,atol=0)["passed"] if kind == "sham_minus_intact" else None,
                             "hidden_voltage": residual_stats(residual, [ROLES[r] for r in group.hidden_roles], group.start, True),
                             "output_voltage": residual_stats(residual, OUTPUTS, group.start, True)})
    return rows
