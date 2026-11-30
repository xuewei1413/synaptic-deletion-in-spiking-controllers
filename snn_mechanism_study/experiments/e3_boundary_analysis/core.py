"""Pure grouping, loss and finite-grid boundary helpers."""

from collections import defaultdict
from itertools import combinations
import math


def loss(reference_steps, steps, horizon):
    if horizon <= 0 or not 0 < steps <= horizon or not 0 < reference_steps <= horizon:
        raise ValueError("Invalid observed horizon")
    return (reference_steps-steps)/horizon


def curve_pattern(success):
    return "".join("S" if value else "F" for value in success)


def nonmonotone(success):
    seen_failure = False
    for value in success:
        if not value:
            seen_failure = True
        elif seen_failure:
            return True
    return False


def boundary(values, success):
    if len(values) != len(success) or not values:
        raise ValueError("Incomplete finite curve")
    safe, first_fail = 0, None
    for value, ok in zip(values, success):
        if not ok:
            first_fail = value
            break
        safe = value
    return dict(pattern=curve_pattern(success), nonmonotone=nonmonotone(success),
                contiguous_safe_prefix=safe, first_failed_level=first_fail,
                all_levels_safe=all(success), all_levels_failed=not any(success))


def longest_run(values):
    best = current = 0
    for value in values:
        current = current+1 if value else 0
        best = max(best, current)
    return best


def groups(rows, keys):
    result = defaultdict(list)
    def frozen(value):
        return tuple(frozen(x) for x in value) if isinstance(value, (list,tuple)) else value
    for row in rows:
        result[tuple(frozen(row[k]) for k in keys)].append(row)
    return result


def aggregate(rows, keys):
    result = []
    for values, part in sorted(groups(rows, keys).items(), key=lambda x: str(x[0])):
        n = len(part)
        good_base = [r for r in part if r["baseline_cap"]]
        out = dict(zip(keys, values))
        out.update(n=n, baseline_cap_n=len(good_base),
            strict_preserved=sum(r["strict_preserved"] for r in part),
            extra_physical_failure=sum(r["extra_failure"] for r in part),
            extra_failure_fraction=None if not good_base else sum(r["extra_failure"] for r in good_base)/len(good_base),
            earlier=sum(r["lost_steps"]>0 for r in part), equal=sum(r["lost_steps"]==0 for r in part),
            improved=sum(r["lost_steps"]<0 for r in part), raw_termination=sum(r["terminated"] for r in part),
            mean_loss=sum(r["loss"] for r in part)/n, mean_D100=sum(r["D100"] for r in part)/n,
            fixed_action_changed=sum(r["fixed_action_changed"] for r in part),
            closed_action_changed=sum(r["closed_action_changed"] for r in part),
            fixed_first_margin_mean=sum(r["fixed_first_favored_margin_delta"] for r in part)/n,
            fixed_budget_mean=sum(r["fixed_budget_l2"] for r in part)/n)
        result.append(out)
    return result


def make_curves(rows, dimension, levels):
    keys = ["anchor_id", "network_seed", "direction", "phase", "coverage", "duration"]
    keys.remove(dimension)
    result = []
    for values, part in sorted(groups(rows, keys).items(), key=lambda x: str(x[0])):
        by_level = {r[dimension]: r for r in part}
        if len(part) != len(levels) or set(by_level) != set(levels):
            raise ValueError("Incomplete factor curve")
        ordered = [by_level[v] for v in levels]
        success = [r["strict_preserved"] for r in ordered]
        item = dict(zip(keys, values))
        item.update(dimension=dimension, baseline_cap=ordered[0]["baseline_cap"],
                    **boundary(levels, success), losses=[r["loss"] for r in ordered],
                    case_ids=[r["case_id"] for r in ordered])
        # For a failing baseline, use paired non-worsening as a separate label.
        item["nonworsening_pattern"] = curve_pattern([r["lost_steps"]<=0 for r in ordered])
        result.append(item)
    return result


def paired_factor(rows, factor, a, b):
    keys = ["anchor_id", "network_seed", "direction", "phase", "coverage", "duration"]
    keys.remove(factor)
    result = []
    for values, part in sorted(groups(rows, keys).items(), key=lambda x: str(x[0])):
        by = {r[factor]: r for r in part}
        if a not in by or b not in by:
            raise ValueError("Factor pair missing")
        left, right = by[a], by[b]
        item = dict(zip(keys, values))
        item.update(factor=factor, a=a, b=b, a_case=left["case_id"], b_case=right["case_id"],
            baseline_cap=left["baseline_cap"], loss_a=left["loss"], loss_b=right["loss"],
            loss_b_minus_a=right["loss"]-left["loss"], D100_b_minus_a=right["D100"]-left["D100"],
            fail_a=left["extra_failure"], fail_b=right["extra_failure"],
            only_a_failed=left["extra_failure"] and not right["extra_failure"],
            only_b_failed=right["extra_failure"] and not left["extra_failure"],
            same_first_counts=left["fixed_first_counts"]==right["fixed_first_counts"],
            same_first_delta=left["fixed_first_delta"]==right["fixed_first_delta"],
            fixed_margin_b_minus_a=right["fixed_first_favored_margin_delta"]-left["fixed_first_favored_margin_delta"],
            fixed_budget_b_minus_a=right["fixed_budget_l2"]-left["fixed_budget_l2"])
        result.append(item)
    return result


def contrasting_pairs(rows, keys):
    result = []
    for values, part in groups(rows, keys).items():
        safe = [r for r in part if r["strict_preserved"]]
        hurt = [r for r in part if r["baseline_cap"] and r["lost_steps"]>0]
        if safe and hurt:
            a = min(safe, key=lambda r:r["case_id"])
            b = max(hurt, key=lambda r:(r["loss"],r["case_id"]))
            result.append(dict(safe=a["case_id"],hurt=b["case_id"],loss_gap=b["loss"]-a["loss"],
                               matching=dict(zip(keys,values))))
    return sorted(result,key=lambda r:(-r["loss_gap"],r["safe"],r["hurt"]))
