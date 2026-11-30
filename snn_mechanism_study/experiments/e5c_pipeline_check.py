"""Synthetic end-to-end stage/receipt check, separate from all study conditions."""

from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
from .e5c_prospective import run as pipeline
from .e5c_prospective.storage import (STUDY, read, sha, write_json, complete, save_unit,
    receipt, gym, verify, probe_plan)
from .e5c_prospective.seal import finalize
from .e5b_path_timing import run as old_run
from .e2_m1.environment import capture


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    real = args.root.resolve()
    verify(real, historical=True)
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
    # The managed temporary directory is checked before its recursive cleanup.
    with tempfile.TemporaryDirectory(prefix="E5C_ENGINEERING_", dir=STUDY / "results") as td:
        root = Path(td).resolve()
        assert root.is_relative_to((STUDY / "results").resolve()) and root.name.startswith("E5C_ENGINEERING_")
        (root / "normalization").mkdir()
        shutil.copy2(real / "normalization/encoder.json", root / "normalization/encoder.json")
        groups = []
        for index in range(16):
            gid = f"s{index:02d}"
            unit = save_unit(root / "inputs" / gid, {"environment.json": snapshot}, {"w0": w0, "wd": wd, "initial_v": initial})
            groups.append({"id": gid, "network_seed": 100+index//4, "source_anchor_id": gid,
                "variant_id": gid, "holdout_type": "new_e5_start" if index%2 else "new_e5_background",
                "targets": [], "input_reference": receipt(unit, root)})
        config = {"groups": groups, "new_truth_authorized": False}
        write_json(root / "context_plan.json", config)
        write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
            "source_sha256": {}, "historical_files": {}, "registered_files": {
                p: sha(root / p) for p in ("context_plan.json", "normalization/encoder.json")}})
        pipeline.baselines(root, config, 100)
        pipeline.screening(root, config)
        plan = probe_plan(root)
        old_run.probes(root, plan, 2000)
        pipeline.select(root, plan)
        old_run.forecasts(root, plan, 2000)
        pipeline.choices(root, plan)
        pipeline.controls(root, plan, 2000)
        finalize(root, plan)
        output = read(complete(root / "analysis") / "predictions.json")
        choices = read(complete(root / "choices") / "choices.json")
        assert complete(root / "delivery") and not (root / "truth").exists()
        assert any(d["selected_operation"]["target"] is not None for d in choices)
        assert any(len(c["roles"]) > 1 for c in output["cases"])
        assert all(g["selected"]["windows"] >= g["baseline"]["windows"] for g in output["groups"])
        result = {"passed": True, "synthetic_groups": 16, "synthetic_complete_predictions": len(output["cases"]),
            "matched_control_aliases_tested": True, "prediction_seal_and_pending_authorization_tested": True,
            "experimental_forecasts_generated": 0, "new_truth": 0, "check_source_sha256": sha(__file__)}
    verify(real, historical=True)
    if not complete(real / "pipeline_engineering_check"):
        save_unit(real / "pipeline_engineering_check", {"check.json": result})
        directory = real / "engineering_sources"
        directory.mkdir(exist_ok=True)
        shutil.copy2(__file__, directory / Path(__file__).name)
    print(result)


if __name__ == "__main__":
    main()
