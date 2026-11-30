"""Verify trajectory equivalences suggested by the complete paired tables."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import shutil

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, read_json, sha256, verify_unit, new_unit, seal, now,
)
from snn_mechanism_study.experiments.e3_boundary_analysis.core import groups, aggregate
from snn_mechanism_study.experiments.e3_boundary_analysis.run import table, SOURCE
from snn_mechanism_study.experiments.e3_m1.io import write_json

ROOT = STUDY / "results/E3_A_M1_boundary_analysis_20261026T060928_b1a00d"


def main():
    verify_unit(ROOT)
    d = read_json(ROOT / "derived.json")
    plan = read_json(SOURCE / "plan.json")
    audit = read_json(SOURCE / read_json(SOURCE / "progress.json")["analysis"] / "audit.json")
    source_hashes = {cid: item["sha256"] for cid, item in audit["branches"].items()}

    @lru_cache(maxsize=12)
    def raw(cid):
        unit = SOURCE / audit["branches"][cid]["unit"]
        if sha256(unit / "completion.json") != source_hashes[cid]:
            raise ValueError("Source receipt changed")
        with np.load(unit / "trajectory.npz", allow_pickle=False) as z:
            return {k: z[k].copy() for k in ("counts", "actions", "environment_states",
                    "environment_state_after", "rewards", "terminated", "truncated")}

    rows = d["main_grid"]
    by_id = {r["case_id"]: r for r in rows}
    trajectory_keys = ("actions", "environment_states", "environment_state_after", "rewards", "terminated", "truncated")
    checks = []
    definitions = [("phase_1_vs_15", ["anchor_id", "direction", "coverage", "duration"], "phase", 1, 15),
                   ("coverage_3_vs_6", ["anchor_id", "direction", "phase", "duration"], "coverage", 3, 6)]
    for label, keys, factor, av, bv in definitions:
        for _, part in groups(rows, keys).items():
            pair = {r[factor]: r for r in part}
            a, b = pair[av], pair[bv]
            x, y = raw(a["case_id"]), raw(b["case_id"])
            checks.append(dict(comparison=label, a_case=a["case_id"], b_case=b["case_id"],
                behavior_exact=all(np.array_equal(x[k], y[k]) for k in trajectory_keys),
                output_counts_exact=np.array_equal(x["counts"][:, -2:], y["counts"][:, -2:]),
                first_counts_exact=np.array_equal(x["counts"][0, -2:], y["counts"][0, -2:]),
                loss_difference=b["loss"]-a["loss"],
                fixed_budget_a=a["fixed_budget_l2"], fixed_budget_b=b["fixed_budget_l2"]))
        print(label, "raw arrays checked", flush=True)

    def paired_summary(name):
        values = d[name]
        return dict(n=len(values), only_a_failed=sum(p["only_a_failed"] for p in values),
            only_b_failed=sum(p["only_b_failed"] for p in values),
            loss_b_greater=sum(p["loss_b_minus_a"]>0 for p in values),
            loss_b_lower=sum(p["loss_b_minus_a"]<0 for p in values),
            loss_equal=sum(p["loss_b_minus_a"]==0 for p in values),
            same_first_counts=sum(p["same_first_counts"] for p in values),
            same_first_delta=sum(p["same_first_delta"] for p in values))

    exact_summary = []
    for (label,), part in groups(checks, ["comparison"]).items():
        exact_summary.append(dict(comparison=label, n=len(part),
            behavior_exact=sum(p["behavior_exact"] for p in part),
            output_counts_exact=sum(p["output_counts_exact"] for p in part),
            first_counts_exact=sum(p["first_counts_exact"] for p in part)))
    source_examples = read_json(ROOT / "examples.json")
    first_failure = sorted([r for r in rows if r["duration"]==1 and r["extra_failure"]],
                           key=lambda r: (-r["loss"], r["case_id"]))[0]
    cases = set([first_failure["case_id"]])
    for name in ("direction", "same_counts_different_state"):
        ex = source_examples[name]
        cases.update(ex[k] for k in (("a_case", "b_case") if name=="direction" else ("safe", "hurt")))
    examples = {}
    sham_lookup = {(c["anchor_id"], c["mode"]): c["id"] for c in plan["cases"] if c["is_sham"]}
    for cid in sorted(cases):
        r = by_id[cid]
        b = raw(sham_lookup[(r["anchor_id"], "closed_loop")])
        a = raw(cid)
        n = min(12, len(a["actions"]), len(b["actions"]))
        examples[cid] = dict(row=r, first_actions=a["actions"][:n].tolist(),
            baseline_first_actions=b["actions"][:n].tolist(),
            first_output_counts=a["counts"][:n,-2:].tolist(),
            baseline_first_output_counts=b["counts"][:n,-2:].tolist(),
            terminal_state=a["environment_state_after"][-1].tolist())

    background = [r for r in rows if not r["baseline_cap"]]
    summary = dict(created_at_utc=now(), viewed_primary_summary_before_analysis=True,
        purpose="Post-summary exact trajectory checks; no new simulation or independent validation",
        exact_comparisons=exact_summary,
        factor_pairs={name: paired_summary(name) for name in ("direction_pairs", "phase_pairs", "duration_pairs", "coverage_pairs")},
        output_action_behavior=dict(
            fixed_count_changed=len(rows), fixed_action_changed=sum(r["fixed_action_changed"] for r in rows),
            fixed_action_changed_no_earlier=sum(r["fixed_action_changed"] and r["lost_steps"]<=0 for r in rows),
            changed_action_and_preserved=sum(r["closed_action_changed"] and r["strict_preserved"] for r in rows),
            unchanged_action_and_preserved=sum(not r["closed_action_changed"] and r["strict_preserved"] for r in rows)),
        recovery_histogram=dict(Counter(str(r["fixed_recovery_window"]) for r in rows)),
        failure_after100_by_duration=dict(Counter(str(r["duration"]) for r in rows if r["late_loss_after100"])),
        strict_failure_after100=sum(r["extra_failure"] and r["D100"]==0 for r in rows),
        weakest_failure=first_failure,
        baseline_failure=dict(anchor_ids=sorted(set(r["anchor_id"] for r in background)),
            reference_steps=sorted(set(r["reference_steps"] for r in background)),
            n=len(background), earlier=sum(r["lost_steps"]>0 for r in background),
            equal=sum(r["lost_steps"]==0 for r in background), improved=sum(r["lost_steps"]<0 for r in background),
            best_steps=max(r["remaining_steps"] for r in background)),
        arm_summaries=aggregate(d["conditions"], ["arm"]),
        safe_10window_cases=[r for r in rows if r["duration"]==10 and r["strict_preserved"]])
    unit = new_unit(ROOT / "detail")
    table(unit / "trajectory_equivalence.csv", checks)
    table(unit / "baseline_failure_conditions.csv", background)
    write_json(unit / "summary.json", summary)
    write_json(unit / "examples.json", examples)
    code=Path(__file__)
    shutil.copy2(code, unit / "detail.py")
    write_json(unit / "provenance.json", dict(source_analysis_sha256=sha256(ROOT/"completion.json"),
        source_detail_code_sha256=sha256(code), numpy=np.__version__,
        source_units_used={cid: source_hashes[cid] for cid in sorted(raw_used(checks, cases, sham_lookup, by_id))}))
    seal(unit)
    print(str(unit), flush=True)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("weakest_failure", "safe_10window_cases")}, ensure_ascii=False), flush=True)


def raw_used(checks, cases, sham_lookup, by_id):
    used=set(cases)
    for p in checks: used.update((p["a_case"],p["b_case"]))
    for cid in cases:used.add(sham_lookup[(by_id[cid]["anchor_id"],"closed_loop")])
    return used


if __name__=="__main__":
    main()
