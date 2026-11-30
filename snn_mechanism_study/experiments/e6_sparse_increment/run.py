"""Resumable development only. There is deliberately no new-truth command."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import io
from pathlib import Path
import shutil
import unittest
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from .storage import (Archive, MODELS, STUDY, PRIOR, arrays, read, sha, receipt, check_ref,
    save_unit, complete, verify_unit, write_json, prepare, verify_run, now)
from .records import rollout, check_prediction, metrics, event_rates


def tests():
    suite = unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments.e6_sparse_increment.test_model")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    value = {"passed": result.wasSuccessful(), "tests": result.testsRun, "output": stream.getvalue()}
    if not result.wasSuccessful():
        print(stream.getvalue(), flush=True)
        raise AssertionError("Synthetic checks failed")
    return value


def predict(root, plan, limit=None):
    archive = Archive()
    produced, entries = 0, []
    gate = complete(root / "prediction_gate")
    if gate:
        for r in read(gate / "gate.json")["entries"]:
            check_ref(root, r)
        return
    for case in plan["seen_development_cases"]:
        loaded = None
        for name, hidden, remember in MODELS:
            identifier = case["id"] + "__" + name
            done = complete(root / "predictions" / identifier)
            if done is None:
                if shutil.disk_usage(root).free < 5 * 1024 ** 3:
                    raise RuntimeError("Less than 5 GiB free")
                if loaded is None:
                    loaded = archive.inputs(case)
                raw, initial, env, replay = loaded
                data, runtime = rollout(raw["w0"], raw["wd"], initial, archive.source.encoder,
                    env, case["mode"], hidden, remember, replay)
                if runtime["formula_max_residual"] > 1e-12:
                    raise AssertionError("Difference formula check failed")
                done = save_unit(root / "predictions" / identifier,
                    {"prediction.json": {"case": case, "model": name, "runtime": runtime,
                        "old_truth_array_opened_by_predictor": False,
                        "data_status": "seen development condition", "created_utc": now()}}, data)
                produced += 1
            entries.append({"id": identifier, **receipt(done, root)})
            write_json(root / "progress.json", {"status": "developing", "development_predictions_complete": len(entries),
                "development_predictions_planned": 400, "new_truth_complete": 0,
                "reserved_nonzero_edge_sets": 16, "updated_utc": now()})
            if len(entries) % 20 == 0:
                print(f"development predictions {len(entries)}/400", flush=True)
            if limit is not None and produced >= limit and len(entries) < 400:
                return
    if len(entries) != 400:
        raise AssertionError("Incomplete development inventory")
    save_unit(root / "prediction_gate", {"gate.json": {"entries": entries, "count": 400,
        "new_truth_complete": 0, "reserved_test_predictions": 0, "not_blind_validation": True},
        "sources.json": archive.reverify()})


def exact_record(pred, truth, mode):
    for key in ("observations", "start_v", "counts", "actions", "dense_v_pre", "dense_v_post", "dense_spikes"):
        np.testing.assert_array_equal(pred[key], truth[key], err_msg=key)
    if mode == "closed_loop":
        for key in ("environment_state_after", "terminated", "truncated"):
            np.testing.assert_array_equal(pred[key], truth[key], err_msg=key)


def aggregate(rows):
    out = {"conditions": len(rows)}
    for key in ("action_error", "count_mae", "output_pre_mae", "loss_absolute_error",
        "no_change_loss_absolute_error", "static_loss_absolute_error", "TD_absolute_error",
        "T0_absolute_error", "seconds_with_dense_diagnostics_and_recording"):
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = float(np.mean(values)) if values else None
    for group in ("output", "hidden"):
        sums = {k: sum(r[group + "_events"][k] for r in rows) for k in ("tp", "fp", "fn", "true", "predicted")}
        out[group + "_events"] = event_rates(sums)
    out["physical_failure_misses"] = sum(r["true_physical_end"] and not r["predicted_physical_end"] for r in rows)
    out["physical_failure_false_alarms"] = sum(not r["true_physical_end"] and r["predicted_physical_end"] for r in rows)
    out["full_trajectory_exact_conditions"] = sum(r["full_trajectory_exact"] for r in rows)
    out["max_voltage_corrections"] = max(r["max_voltage_corrections"] for r in rows)
    out["max_signed_events"] = max(r["max_signed_events"] for r in rows)
    out["max_affected_targets"] = max(r["max_affected_targets"] for r in rows)
    out["discarded_values"] = sum(r["discarded_values"] for r in rows)
    out["formula_max_residual"] = max(r["formula_max_residual"] for r in rows)
    return out


def qualify(summary, plan):
    result = {}
    for name in ("k8", "k16", "k32"):
        f, c = summary["by_model"][name]["fixed_input"], summary["by_model"][name]["closed_loop"]
        q = plan["qualification"]
        ev = [f[g + "_events"][r] for g in ("output", "hidden") for r in ("precision", "recall")]
        worst = max(summary["by_network"][seed][name]["loss_absolute_error"] for seed in summary["by_network"])
        checks = {"fixed_event_precision_and_recall": all(v is not None and v >= q["event_precision_recall_min"] for v in ev),
            "fixed_action_error": f["action_error"] <= q["fixed_action_error_max"],
            "closed_loss_vs_both_baselines": c["loss_absolute_error"] <= min(c["no_change_loss_absolute_error"], c["static_loss_absolute_error"]),
            "worst_network_loss": worst <= q["worst_network_loss_mae_max"],
            "engineering": summary["engineering_passed"]}
        result[name] = {"qualified": all(checks.values()), "checks": checks, "worst_network_loss_mae": worst}
    good = [name for name in ("k8", "k16", "k32") if result[name]["qualified"]]
    return {"candidates": result, "selected": good[0] if good else None,
        "meaning": "development gate only; no new-set predictive performance established",
        "new_truth_still_requires_user_authorization": True}


def score(root, plan):
    previous = complete(root / "scores")
    if previous:
        return
    pgate = complete(root / "prediction_gate")
    if pgate is None:
        raise AssertionError("All 400 development predictions must be saved first")
    for r in read(pgate / "gate.json")["entries"]:
        check_ref(root, r)
    archive, rows, checks = Archive(), [], []
    shams = {(c["anchor_id"], c["mode"]): c for c in plan["seen_development_cases"] if not c["deletion_count"]}
    for i, case in enumerate(plan["seen_development_cases"]):
        truth, base = archive.truth(case), archive.truth(shams[case["anchor_id"], case["mode"]])
        raw, initial, env, _ = archive.inputs(case)
        horizon = 500 - env["wrappers"][0]["fields"]["_elapsed_steps"]
        static = archive.static_loss(case)
        for name, hidden, remember in MODELS:
            folder = complete(root / "predictions" / (case["id"] + "__" + name))
            pred, meta = arrays(folder), read(folder / "prediction.json")
            quality = check_prediction(pred, raw["w0"], raw["wd"], initial, archive.source.encoder, hidden, remember)
            is_exact = True
            try:
                exact_record(pred, truth, case["mode"])
            except AssertionError:
                is_exact = False
            if (hidden == 118 or not case["deletion_count"]) and not is_exact:
                raise AssertionError("Full-state or sham prediction must be bit identical: " + case["id"] + "/" + name)
            checks.append({"case": case["id"], "model": name, "prediction": receipt(folder, root),
                "quality": quality, "full_trajectory_exact": is_exact})
            if not case["deletion_count"]:
                continue
            m = metrics(pred, truth, base)
            zero_pred = arrays(complete(root / "predictions" / (shams[case["anchor_id"], case["mode"]]["id"] + "__" + name)))
            exact_record(zero_pred, base, case["mode"])
            tl = (len(base["actions"]) - len(truth["actions"])) / horizon
            pl = (len(zero_pred["actions"]) - len(pred["actions"])) / horizon
            closed = case["mode"] == "closed_loop"
            rows.append({"case_id": case["id"], "network_seed": case["network_seed"], "variant_id": case["variant_id"],
                "mode": case["mode"], "model": name, "hidden": hidden, "remember_events": remember,
                **m, "full_trajectory_exact": is_exact, "true_loss": tl if closed else None,
                "predicted_loss": pl if closed else None, "loss_absolute_error": abs(pl - tl) if closed else None,
                "no_change_loss_absolute_error": abs(tl) if closed else None,
                "static_loss_absolute_error": abs(static - tl) if closed else None,
                "TD_absolute_error": abs(len(pred["actions"]) - len(truth["actions"])) if closed else None,
                "T0_absolute_error": 0. if closed else None, **meta["runtime"]})
        print(f"independent saved-array checks {i + 1}/80", flush=True)
    summary = {"engineering_passed": True, "development_records": 80, "development_predictions": 400,
        "zero_exact_predictions": sum(not archive.cases[c["case"]]["deletion_count"] for c in checks),
        "full118_exact_predictions": sum(c["model"] == "full118" for c in checks),
        "new_truth_complete": 0, "reserved_nonzero_edge_sets": 16, "by_model": {}, "by_network": {}}
    for name, _, _ in MODELS:
        summary["by_model"][name] = {mode: aggregate([r for r in rows if r["model"] == name and r["mode"] == mode])
            for mode in ("fixed_input", "closed_loop")}
    for seed in sorted({r["network_seed"] for r in rows}):
        summary["by_network"][str(seed)] = {name: aggregate([r for r in rows if r["model"] == name and
            r["network_seed"] == seed and r["mode"] == "closed_loop"]) for name, _, _ in MODELS}
    qualification = qualify(summary, plan)
    folder = save_unit(root / "scores", {"summary.json": summary, "rows.json": rows, "checks.json": checks,
        "qualification.json": qualification, "sources.json": archive.reverify()})
    with (root / "conditions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "progress.json", {"status": "development_completed_test_reserved", "development_predictions_complete": 400,
        "development_records_scored": 80, "new_truth_complete": 0, "reserved_test_predictions_complete": 0,
        "selected_development_candidate": qualification["selected"], "score_unit": str(folder), "updated_utc": now()})
    print({"completed": True, "qualification": qualification, "score_unit": str(folder)}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "predict", "score", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.stage == "prepare":
        print(prepare(tests()), flush=True)
        return
    if args.root is None or (args.limit is not None and (args.limit < 1 or args.stage != "predict")):
        p.error("--root required; positive --limit is for predict only")
    root = args.root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Run outside intended workspace")
    with run_lock(root):
        try:
            plan = verify_run(root)
            if args.stage == "predict":
                predict(root, plan, args.limit)
            elif args.stage == "score":
                score(root, plan)
            else:
                for marker in root.glob("**/completion.json"):
                    if "execution_sources" not in marker.parts:
                        verify_unit(marker.parent)
                print("Frozen sources, reserved structures, and completed units verified", flush=True)
        except Exception as exc:
            write_json(root / ("failure_" + uuid4().hex + ".json"), {"stage": args.stage, "error": repr(exc), "created_utc": now()})
            raise


if __name__ == "__main__":
    main()
