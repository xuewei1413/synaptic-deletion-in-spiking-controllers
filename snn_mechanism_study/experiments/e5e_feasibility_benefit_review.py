"""Independent receipt, gate-selection and paired-outcome review."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import scipy
import gymnasium

from .e5d_new_parents.storage import arrays, check_ref, complete, read, save_unit, sha
from .e5e_feasible_neural_core import ASSIST, beneficial, survival_score


def run(root):
    data = read(root / "summary.json")
    protocol = data["protocol"]
    for name, digest in protocol["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    old = root.parent / "E5E_M1_extended_recovery_validation_20261104_v1"
    assert sha(old / "summary.json") == protocol["old_summary_sha256"]
    assert sha(complete(old / "holdout/prediction_gate") / "gate.json") == protocol["old_gate_sha256"]
    selections = data["selections"]
    assert len(selections) == 8 and len(data["results"]) == 32 and len(data["new_truth"]) == 8
    for s in selections:
        base = s["baseline_prediction"]["metrics"]
        assert s["gate_only_accept"] == beneficial(s["legacy_prediction"]["metrics"], base)
        assert s["combined_accept"] == beneficial(s["feasible_prediction"]["metrics"], base)
        assert s["selected_sources"]["gate_only"] == ("old_replanned" if s["gate_only_accept"] else "old_none")
        assert s["selected_sources"]["combined"] == ("new_feasible" if s["combined_accept"] else "old_none")
    first_truth = min(p.stat().st_mtime for p in (root / "truth").rglob("completion.json"))
    gate = complete(root / "prediction_gate")
    assert (gate / "completion.json").stat().st_mtime < first_truth
    assert max(p.stat().st_mtime for p in (root / "forecasts").rglob("completion.json")) < (gate / "completion.json").stat().st_mtime
    input_archives = {}
    for case in read(old / "summary.json")["holdout"]["cases"]:
        source_unit = check_ref(old, case["input"])
        value = {"input.json": read(source_unit / "input.json"),
                 "source.json": {"root": old.name, "record": case["input"], "unchanged_copy": True}}
        raw = arrays(source_unit)
        unit = complete(root / "input_archive" / case["id"])
        if unit:
            assert read(unit / "source.json") == value["source.json"]
            archived = arrays(unit)
            for k in raw:
                np.testing.assert_array_equal(archived[k], raw[k])
        else:
            unit = save_unit(root / "input_archive" / case["id"], value, raw)
        input_archives[case["id"]] = {"unit": str(unit.relative_to(root)).replace("\\", "/"),
                                     "completion_sha256": sha(unit / "completion.json")}
    native_reviews = {}
    for name, row in data["new_truth"].items():
        unit = check_ref(root, row["record"])
        report, curves = read(unit / "report.json"), arrays(unit)
        q = curves["injection"]
        assert np.array_equal(curves["actions"], curves["controller_actions"])
        assert np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])
        assert not q[ASSIST:].any()
        assert np.all(np.count_nonzero(q, axis=(1, 2)) <= 1)
        assert np.all(q[:, :, :8] == 0) and np.all(q[:, :, 126:] == 0)
        assert all(abs(float(v)) in (.6, 1.8) for v in q[q != 0])
        assert int(np.count_nonzero(q)) == report["metrics"]["pulse_count"]
        assert abs(float(np.abs(q).sum()) - report["metrics"]["total_amplitude"]) < 1e-9
        prediction = next(s["feasible_prediction"] for s in selections if s["case"] == name)
        pu = check_ref(root, prediction["record"])
        pred, pr = arrays(pu), read(pu / "report.json")
        for key, field in (("actions", "whole_actions_exact"), ("environment_states", "whole_environment_states_exact"),
                           ("output_spikes", "whole_output_spikes_exact")):
            assert row[field] == bool(np.array_equal(curves[key], pred[key]))
        pulses_exact = [d["pulse"] for d in report["ledger"]] == [d["pulse"] for d in pr["ledger"]]
        assert row["decisions_exact"] == pulses_exact
        # Every retained forecast pulse must have realized the corresponding forecast action.
        for d in pr["ledger"]:
            if d["pulse"]:
                assert d["selected_index"] is not None
                selected = d["candidates"][d["selected_index"]]
                assert selected["matches_desired"] and selected["action"] == d["predicted_action"]
        native_reviews[name] = {k: row[k] for k in (
            "whole_actions_exact", "whole_environment_states_exact", "whole_output_spikes_exact", "decisions_exact")}
        native_reviews[name].update(
            planning_candidate_queries=pr["search"]["candidate_queries"],
            first_unrealized_planned_action=next((i for i, (a, b) in enumerate(
                zip(curves["actions"][:ASSIST], pred["actions"][:ASSIST])) if a != b), None),
            first_prediction_action_error=report["metrics"]["first_prediction_action_error"])
    aggregate = {}
    for arm in protocol["arms"]:
        rows = [r for r in data["results"] if r["arm"] == arm]
        assert len(rows) == 8
        for row in rows:
            check_ref(old if row["reused_old_native"] else root, row["native"]["record"])
        aggregate[arm] = {"conditions": len(rows), "assistance_survivors": sum(r["truth"]["assistance_survived"] for r in rows),
                          "completed512": sum(not r["truth"]["failed"] and r["truth"]["steps"] == 512 for r in rows),
                          "improved": sum(r["improved"] for r in rows), "harmed": sum(r["harmed"] for r in rows),
                          "total_pulses": sum(r["truth"]["pulse_count"] for r in rows),
                          "total_amplitude": sum(r["truth"]["total_amplitude"] for r in rows)}
    sources, files = {}, {Path(__file__).with_name(n).resolve() for n in protocol["code"]}
    project = Path(__file__).resolve().parents[1]
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        p = Path(path).resolve()
        if p.suffix != ".py" or not p.is_relative_to(project):
            continue
        files.add(p)
    for p in sorted(files):
        rel = p.relative_to(project)
        dest = root / "review_sources" / rel
        digest = sha(p)
        if dest.exists():
            assert sha(dest) == digest
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        sources[rel.as_posix()] = digest
    review = {"scope": protocol["scope"], "logical_branches": 32, "new_native_branches": 8,
              "new_predictions_sealed_before_new_truth": True, "gate_decisions_recomputed": 16,
              "new_native_reviews": native_reviews, "aggregate": aggregate,
              "unchanged_input_archives": input_archives,
              "core_sources_match_pre_run_protocol": True,
              "environment": {"python": sys.version, "executable": sys.executable,
                              "numpy": np.__version__, "scipy": scipy.__version__, "gymnasium": gymnasium.__version__},
              "post_run_imported_source_archive": sources, "review_code_sha256": sha(Path(__file__))}
    unit = complete(root / "analysis")
    if unit:
        assert read(unit / "review.json") == review
    else:
        unit = save_unit(root / "analysis", {"review.json": review})
    print(aggregate)
    print(unit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())
