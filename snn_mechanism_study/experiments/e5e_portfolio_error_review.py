"""Post-hoc first-divergence audit; does not run or revise any trajectory."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e5d_new_parents.storage import arrays, check_ref, complete, read, save_unit, sha
from .e5e_portfolio_selection import select


def run(root):
    data = read(root / "summary.json")
    errors, actual_choices = {}, {}
    for decision in data["decisions"]:
        case = decision["case"]
        actual = {p: data["raw_results"][case + "_" + p]["truth"]
                  for p in ("none", "legacy", "joint")}
        chosen = select(actual)
        actual_choices[case] = {
            "frozen_choice": decision["portfolio_decision"]["choice"],
            "posthoc_true_best_choice": chosen["choice"],
            "match": decision["portfolio_decision"]["choice"] == chosen["choice"],
            "posthoc_only_not_used_for_selection": True}
        for policy in ("none", "legacy", "joint"):
            key = case + "_" + policy
            row = data["raw_results"][key]
            pred_unit = check_ref(root, decision["candidate_forecasts"][policy])
            true_unit = check_ref(root, row["record"])
            x, y = arrays(pred_unit), arrays(true_unit)
            n = min(len(x["actions"]), len(y["actions"]))
            differing = np.flatnonzero(x["actions"][:n] != y["actions"][:n])
            if not len(differing) and len(x["actions"]) == len(y["actions"]):
                continue
            k = int(differing[0]) if len(differing) else n
            item = {"first_action_difference_zero_based": k,
                    "predicted_steps": len(x["actions"]), "actual_steps": len(y["actions"]),
                    "shared_prefix_action_difference_count": int(len(differing)),
                    "missing_predicted_tail_truth_windows": max(0, len(y["actions"]) - len(x["actions"])),
                    "unrealized_forecast_tail_windows": max(0, len(x["actions"]) - len(y["actions"])),
                    "prediction": row["prediction"], "truth": row["truth"]}
            if k < n:
                delta = x["start_v"][k] - y["start_v"][k]
                ids = np.flatnonzero(np.abs(delta) > 1e-12)
                pr, tr = read(pred_unit / "report.json"), read(true_unit / "report.json")
                item.update(
                    observations_equal_through_first_action=bool(np.array_equal(
                        x["observations"][:k + 1], y["observations"][:k + 1])),
                    injections_equal_through_first_action=bool(np.array_equal(
                        x["injection"][:k + 1], y["injection"][:k + 1])),
                    predicted_action=int(x["actions"][k]), actual_action=int(y["actions"][k]),
                    predicted_counts=x["output_counts"][k].astype(int).tolist(),
                    actual_counts=y["output_counts"][k].astype(int).tolist(),
                    desired_action=tr["ledger"][k].get("desired_action"),
                    predicted_pulse=pr["ledger"][k]["pulse"], actual_pulse=tr["ledger"][k]["pulse"],
                    output_event_differences_through_first_action=[
                        {"window": int(w), "tick": int(t), "output_index": int(j),
                         "predicted": int(x["output_spikes"][w, t, j]),
                         "actual": int(y["output_spikes"][w, t, j])}
                        for w, t, j in np.argwhere(
                            x["output_spikes"][:k + 1] != y["output_spikes"][:k + 1])],
                    start_v_errors=[{"neuron": int(i), "prediction_minus_truth": float(delta[i])}
                                    for i in ids])
            errors[key] = item
    source = Path(__file__)
    archive = root / "posthoc_review_sources" / source.name
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, archive)
    assert sha(source) == sha(archive)
    result = {"posthoc_only": True, "new_trajectories": 0,
              "summary_sha256": sha(root / "summary.json"), "source_sha256": sha(source),
              "actual_choice_comparison": actual_choices, "action_or_length_errors": errors}
    unit = complete(root / "error_review")
    if unit:
        assert read(unit / "review.json") == result
    else:
        unit = save_unit(root / "error_review", {"review.json": result})
    print(unit)
    print("errors", sorted(errors), "actual choices match", sum(c["match"] for c in actual_choices.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.root.resolve())
