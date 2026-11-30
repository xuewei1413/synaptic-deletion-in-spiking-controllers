"""Prediction-only portfolio selection, with no-intervention as the strict baseline."""

import argparse
from pathlib import Path

from .e5d_new_parents.storage import check_ref, complete, read, receipt, save_unit, sha, write_json
from .e5e_feasible_neural_core import beneficial, survival_score


def cost_units(metrics):
    units = round(10 * metrics["total_amplitude"])
    if abs(units / 10 - metrics["total_amplitude"]) > 1e-7:
        raise ValueError("Noncanonical amplitude budget")
    return units


def select(candidates):
    if set(candidates) != {"none", "legacy", "joint"}:
        raise ValueError("The portfolio requires all three candidates")
    base = candidates["none"]
    eligible = [name for name in ("legacy", "joint") if beneficial(candidates[name], base)]
    if not eligible:
        choice = "none"
    else:
        score = max(survival_score(candidates[n]) for n in eligible)
        pool = [n for n in eligible if survival_score(candidates[n]) == score]
        choice = min(pool, key=lambda n: (cost_units(candidates[n]), candidates[n]["pulse_count"],
                                          ("legacy", "joint").index(n)))
    selected_score = survival_score(candidates[choice])
    assert selected_score >= max(survival_score(v) for v in candidates.values())
    return {"choice": choice, "score": list(selected_score), "cost_units": cost_units(candidates[choice]),
            "pulse_count": candidates[choice]["pulse_count"],
            "eligible": eligible, "candidate_scores": {n: list(survival_score(v)) for n, v in candidates.items()}}


def freeze(parent, name, value):
    unit = complete(parent)
    if unit:
        assert read(unit / name) == value
        return unit
    return save_unit(parent, {name: value})


def develop(joint_root, output):
    data = read(joint_root / "summary.json")
    for n, digest in data["protocol"]["code"].items():
        assert sha(Path(__file__).with_name(n)) == digest
    old_root = joint_root.parent / "E5E_M1_extended_recovery_validation_20261104_v1"
    assert sha(old_root / "summary.json") == data["protocol"]["old_summary_sha256"]
    old = {r["id"]: r for r in read(old_root / "summary.json")["holdout"]["results"]}
    output.mkdir(parents=True, exist_ok=True)
    plan = {"scope": "portfolio development on eight previously seen conditions; no new trajectories",
            "joint_summary_sha256": sha(joint_root / "summary.json"),
            "old_summary_sha256": sha(old_root / "summary.json"),
            "code_sha256": sha(Path(__file__)),
            "score": "full512 physical completion, then survival steps",
            "gate": "strict improvement over no intervention; tie to baseline always selects none",
            "tie_between_improving_candidates": "smaller integer amplitude cost, fewer pulses, legacy first",
            "candidate_count": 3, "condition_count": 8, "new_native_count": 0}
    freeze(output / "development_plan", "plan.json", plan)
    rows = []
    for s in data["selections"]:
        name = s["case"]
        predictions = {"none": s["baseline_prediction"]["metrics"], "legacy": s["legacy_prediction"]["metrics"],
                       "joint": s["feasible_prediction"]["metrics"]}
        decision = select(predictions)
        row = {"case": name, "predictions": predictions, "decision": decision}
        rows.append(row)
    freeze(output / "development_selection", "selection.json",
           {"plan": plan, "rows": rows, "note": "all source outcomes already seen; this is not prospective validation"})
    results = []
    for row in rows:
        name = row["case"]
        truth = {}
        references = {}
        for key, suffix in (("none", "_none"), ("legacy", "_replanned")):
            source = old[name + suffix]
            check_ref(old_root, source["record"])
            truth[key], references[key] = source["truth"], {"root": old_root.name, "record": source["record"]}
        source = data["new_truth"][name]
        check_ref(joint_root, source["record"])
        truth["joint"], references["joint"] = source["metrics"], {"root": joint_root.name, "record": source["record"]}
        choice = row["decision"]["choice"]
        chosen = truth[choice]
        results.append({**row, "truth": truth, "chosen_truth": chosen, "sources": references,
                        "harmed": survival_score(chosen) < survival_score(truth["none"]),
                        "improved": survival_score(chosen) > survival_score(truth["none"]),
                        "at_least_legacy_gate_truth": survival_score(chosen) >= max(
                            survival_score(truth["none"]), survival_score(truth["legacy"])),
                        "at_least_joint_gate_truth": survival_score(chosen) >= max(
                            survival_score(truth["none"]), survival_score(truth["joint"]))})
    assert len(results) == 8
    summary = {"plan": plan, "results": results, "new_native_count": 0,
               "completed512": sum(not r["chosen_truth"]["failed"] and r["chosen_truth"]["steps"] == 512 for r in results),
               "improved": sum(r["improved"] for r in results), "harmed": sum(r["harmed"] for r in results),
               "total_steps": sum(r["chosen_truth"]["steps"] for r in results),
               "total_pulses": sum(r["chosen_truth"]["pulse_count"] for r in results),
               "total_amplitude": sum(r["chosen_truth"]["total_amplitude"] for r in results)}
    write_json(output / "development_summary.json", summary)
    rule = {"scope": "frozen portfolio rule; validation sample size is a separate authorization",
            "development_summary_sha256": sha(output / "development_summary.json"),
            "selector_sha256": sha(Path(__file__)),
            "shared_code": data["protocol"]["code"],
            "assistance": 256, "observation": 512, "beam_width": 2, "amplitudes": [.6, 1.8],
            "single_window_candidate_cap": 16, "operations_per_window": 1,
            "legacy_planner_widths": [256, 4096],
            "candidate_semantics": {"none": "native no-intervention policy",
                                   "legacy": "physical reference plus inverse policy, scored by its produced neural actions",
                                   "joint": "feasible joint-state planner plus online inverse"},
            "reference_reuse": "regenerate per validation condition, never replay a development-case action sequence",
            "score": plan["score"], "gate": plan["gate"],
            "tie_break": plan["tie_between_improving_candidates"],
            "truth_usage": "all selections from forecasts only; keep rejected candidate truths in validation"}
    unit = freeze(output / "frozen_rule", "rule.json", rule)
    write_json(output / "status.json", {"stage": "rule_frozen", "development_conditions": 8,
                                       "new_native_count": 0, "validation_inputs": 0, "validation_truth": 0,
                                       "frozen_rule": receipt(unit, output)})
    print({k: summary[k] for k in ("completed512", "improved", "harmed", "total_steps", "total_pulses", "total_amplitude")})
    print(unit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("joint_root", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    develop(a.joint_root.resolve(), a.output.resolve())
