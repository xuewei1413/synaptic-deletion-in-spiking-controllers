"""Synthetic forecast-to-native handoff contract, isolated from study conditions."""

from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch
import numpy as np
from .e5c_prospective import run as forecast
from .e5c_prospective.storage import (STUDY, read, sha, write_json, complete, save_unit, receipt,
    gym, verify as verify_prediction, probe_plan)
from .e5c_prospective.seal import finalize as seal_forecasts
from .e5b_path_timing import run as previous
from .e5c_truth import storage as native_store
from .e5c_truth import run as native_run
from .e5c_truth.score import finalize as score_native
from .e2_m1.environment import capture


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-root", type=Path, required=True)
    args = parser.parse_args()
    real = args.prediction_root.resolve()
    verify_prediction(real, historical=True)
    env = gym.make("CartPole-v1")
    try:
        env.reset(seed=726)
        env.unwrapped.state = np.array([0., 0., .195, .2])
        env._elapsed_steps = 497
        snapshot = capture(env, np.asarray(env.unwrapped.state, np.float32))
    finally:
        env.close()
    w0, wd, initial = np.zeros((128, 128)), np.zeros((128, 128)), np.zeros(128)
    wd[127, 8] = wd[127, 10] = .6
    w0[:] = wd
    w0[9, 8] = .6
    initial[8], initial[10] = .1, -.1
    with tempfile.TemporaryDirectory(prefix="E5C_NATIVE_ENGINEERING_", dir=STUDY / "results") as name:
        bench = Path(name).resolve()
        assert bench.is_relative_to((STUDY / "results").resolve()) and bench.name.startswith("E5C_NATIVE_ENGINEERING_")
        prediction = bench / "prediction"
        prediction.mkdir()
        (prediction / "normalization").mkdir()
        shutil.copy2(real / "normalization/encoder.json", prediction / "normalization/encoder.json")
        m = read(real / "manifest.json")
        for rel, digest in m["source_sha256"].items():
            target = prediction / "execution_sources" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(real / "execution_sources" / rel, target)
            assert sha(target) == digest
        groups = []
        for index in range(16):
            gid = f"s{index:02d}"
            unit = save_unit(prediction / "inputs" / gid, {"environment.json": snapshot}, {"w0": w0, "wd": wd, "initial_v": initial})
            groups.append({"id": gid, "network_seed": 100+index//4, "source_anchor_id": gid, "elapsed_steps": 497,
                "variant_id": gid, "holdout_type": "new_e5_start" if index%2 else "new_e5_background",
                "targets": [], "input_reference": receipt(unit, prediction)})
        config = {"groups": groups, "new_truth_authorized": False}
        write_json(prediction / "context_plan.json", config)
        write_json(prediction / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
            "source_sha256": m["source_sha256"], "historical_files": {}, "registered_files": {
                p: sha(prediction / p) for p in ("context_plan.json", "normalization/encoder.json")}})
        forecast.baselines(prediction, config, 1000)
        forecast.screening(prediction, config)
        plan = probe_plan(prediction)
        previous.probes(prediction, plan, 2000)
        forecast.select(prediction, plan)
        previous.forecasts(prediction, plan, 2000)
        forecast.choices(prediction, plan)
        forecast.controls(prediction, plan, 2000)
        seal_forecasts(prediction, plan)
        with patch.object(native_store, "PREDICTION", prediction):
            native_store.arm(prediction, {"synthetic_contract": True, "passed": True})
            (bench / "results").mkdir()
            with patch.object(native_store, "STUDY", bench):
                truth = native_store.prepare(prediction)
                native_plan = native_store.verify(truth, historical=True)
                native_run.work(truth, native_plan, 1000)
                score_native(truth, native_plan)
                summary = read(complete(truth / "analysis") / "summary.json")
                assert complete(truth / "delivery")
                assert summary["n"] == summary["whole_actions_exact"] == 80
                assert summary["rescued_groups"] == 16 and summary["harmed_groups"] == 0
                result = {"passed": True, "synthetic_native_cases": summary["n"],
                    "authorization_and_prediction_gate_checked": True, "native_baseline_gate_checked": True,
                    "score_and_delivery_checked": True, "study_truth_generated": 0,
                    "check_source_sha256": sha(__file__)}
    verify_prediction(real, historical=True)
    directory = native_store.handoff(real)
    if not complete(directory / "engineering_check"):
        save_unit(directory / "engineering_check", {"check.json": result})
        target = directory / "engineering_sources"
        target.mkdir(exist_ok=True)
        shutil.copy2(__file__, target / Path(__file__).name)
    print(result)


if __name__ == "__main__":
    main()
