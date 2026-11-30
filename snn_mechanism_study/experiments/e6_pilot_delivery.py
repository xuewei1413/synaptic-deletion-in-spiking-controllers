"""Independent record checks and final delivery sealing for the prediction pilot."""

import argparse
from pathlib import Path
import shutil
import numpy as np
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import (
    KS, arrays, read, sha, verify_run, complete, verify_unit, save_unit, check_ref,
)


def verify(root):
    plan = verify_run(root)
    if read(root / "progress.json")["status"] != "pilot_completed":
        raise AssertionError("Pilot incomplete")
    predictions = list((root / "predictions").glob("*/attempt_*/completion.json"))
    truths = list((root / "truth").glob("*/attempt_*/completion.json"))
    if (len(predictions), len(truths)) != (240, 80):
        raise AssertionError("Unexpected actual branch counts")
    gate = read(complete(root / "prediction_gate") / "gate.json")
    if gate["truth_count_at_sealing"] != 0:
        raise AssertionError("Prediction-first boundary failed")
    for ref in gate["predictions"]:
        check_ref(root, ref)
    resume = read(root / "resume_check.json")
    if not resume["passed"]:
        raise AssertionError("Resume check failed")
    fit = complete(root / "fits/n261022100_k8")
    if sha(fit / "completion.json") != resume["fit_checkpoint"]["first_fit_completion_sha256"]:
        raise AssertionError("Original fitting receipt changed")
    for category, folder in (("prediction_checkpoint", "predictions"), ("truth_checkpoint", "truth")):
        for name, expected in resume[category]["unchanged_before_exit_receipts"].items():
            if sha(complete(root / folder / name) / "completion.json") != expected:
                raise AssertionError("Original branch receipt changed")
    prediction_windows = {k: 0 for k in KS}
    prediction_seconds = {k: {"fixed_input": 0., "closed_loop": 0.} for k in KS}
    truth_seconds = {m: 0. for m in ("fixed_input", "closed_loop")}
    for marker in predictions:
        unit = marker.parent
        verify_unit(unit)
        a = arrays(unit)
        m = read(unit / "prediction.json")
        k = m["hidden"]
        np.testing.assert_array_equal(a["dense_v_pre"] >= .4, a["dense_spikes"])
        np.testing.assert_array_equal(np.where(a["dense_spikes"], 0, a["dense_v_pre"]), a["dense_v_post"])
        np.testing.assert_array_equal(a["dense_spikes"][:, :, -2:].sum(axis=1), a["counts"])
        np.testing.assert_array_equal(a["actions"], np.argmax(a["counts"], axis=1))
        prediction_windows[k] += len(a["actions"])
        prediction_seconds[k][m["case"]["mode"]] += m["runtime"]["seconds_kernel_and_in_memory_recording"]
    for marker in truths:
        unit = marker.parent
        verify_unit(unit)
        m = read(unit / "truth.json")
        if not read(unit / "quality.json")["passed"]:
            raise AssertionError("Truth quality failure")
        truth_seconds[m["case"]["mode"]] += m["runtime"]["seconds_kernel_and_in_memory_recording"]
    scores = read(complete(root / "scores") / "rows.json")
    baseline = {(c["anchor_id"], c["mode"]): c for c in plan["cases"] if not c["deletion_count"]}
    independent_loss_checks = 0
    for row in scores:
        if row["mode"] != "closed_loop":
            continue
        case = next(c for c in plan["cases"] if c["id"] == row["case_id"])
        zero = baseline[(case["anchor_id"], "closed_loop")]
        n0 = read(complete(root / "truth" / zero["id"]) / "truth.json")["runtime"]["windows"]
        nd = read(complete(root / "truth" / case["id"]) / "truth.json")["runtime"]["windows"]
        p0 = read(complete(root / "predictions" / (zero["id"] + f"_k{row['hidden']}")) / "prediction.json")["runtime"]["windows"]
        pd = read(complete(root / "predictions" / (case["id"] + f"_k{row['hidden']}")) / "prediction.json")["runtime"]["windows"]
        anchor = next(a for a in plan["anchors"] if a["id"] == case["anchor_id"])
        horizon = 500 - anchor["completed_environment_steps"]
        if abs(row["loss_absolute_error"] - abs((p0 - pd - n0 + nd) / horizon)) > 1e-14:
            raise AssertionError("Independent paired loss mismatch")
        independent_loss_checks += 1
    sources = {}
    files = list(root.glob("*/attempt_*/source_verification.json"))
    files += list(root.glob("source_inventory/attempt_*/checks.json"))
    for file in files:
        for path, expected in read(file)["verified_file_sha256"].items():
            if path in sources and sources[path] != expected:
                raise AssertionError("Conflicting source digests between stages")
            sources[path] = expected
    for path, expected in sources.items():
        if sha(path) != expected:
            raise AssertionError("Original source changed: " + path)
    for marker in root.glob("**/completion.json"):
        if "execution_sources" not in marker.relative_to(root).parts:
            verify_unit(marker.parent)
    result = {"passed": True, "truth_records": 80, "prediction_records": 240,
        "prediction_windows": prediction_windows, "prediction_seconds": prediction_seconds,
        "truth_seconds": truth_seconds, "independently_recomputed_pair_loss_rows": independent_loss_checks,
        "original_source_files_rechecked": len(sources), "core_predictive_state_scalars": {8: 54, 16: 70, 32: 102},
        "allocated_window_voltage_spike_count_scalars": {8: 70, 16: 94, 32: 142},
        "state_count_note": "Core count uses only two behavior-relevant output counters; implementation additionally accumulates retained counters for recording. Neither is peak memory.",
        "timing_note": "Kernel plus in-memory recording, excluding disk IO and startup. Closed-loop lengths differ; fixed-input work is equal 40x20 windows."}
    folder = complete(root / "independent_validation")
    if folder is None:
        save_unit(root / "independent_validation", {"verification.json": result})
    print(result, flush=True)
    return result


def finish(root):
    result = verify(root)
    if not (root / "interpretation_zh.md").is_file():
        raise AssertionError("Missing Chinese interpretation")
    target = root / "interpretation_sources" / Path(__file__).name
    shutil.copy2(__file__, target)
    files = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()
        and "delivery" not in p.relative_to(root).parts and p.name != "execution.lock" and p.suffix not in (".pyc", ".tmp")}
    folder = save_unit(root / "delivery", {"verification.json": {"passed": True, "files_sha256": files,
        "files": len(files), "prediction_first": True, "truth_records": 80, "prediction_records": 240,
        "new_snn_training": 0, "scientific_result": "Short-horizon approximation; reliable new-deletion behavior prediction not established"}})
    for rel, expected in files.items():
        if sha(root / rel) != expected:
            raise AssertionError("Delivery changed during sealing")
    print({"delivery_passed": True, "files": len(files), "unit": str(folder)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    finish(args.root) if args.seal else verify(args.root)
