"""Separate read-only verification of prescribed initial states and saved starts."""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import read, sha, complete, save_unit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT / "snn_mechanism_study/results/M1_generalization_G0_G1_20261111_v1")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to((PROJECT / "snn_mechanism_study/results").resolve()):
        raise ValueError("Audit root outside intended results")
    plan, config, manifest = read(root / "plan.json"), read(root / "config.json"), read(root / "manifest.json")
    assert sha(root / "plan.json") == manifest["plan_sha256"]
    assert sha(root / "config.json") == manifest["config_sha256"]
    signs = ((-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1))
    expected = {}
    for b in range(16):
        u = complete(root / "initial_states" / f"b{b:02d}")
        record = read(u / "record.json")
        assert record["seed"] == 61271001 + b
        assert record["preparation_environment_steps"] == 0
        assert set(record["distributions"]) == {"D0", "Dtheta", "Domega", "Dv"}
        raw = np.array(record["raw_native_snapshot"]["state"])
        for distribution, target in (("D0", None), ("Dtheta", 2), ("Domega", 3), ("Dv", 1)):
            state = raw.copy()
            state[1:] = np.abs(raw[1:]) * np.array(signs[b % 8])
            if target is not None:
                state[target] = signs[b % 8][target - 1] * (.06 + .8 * abs(raw[target]))
            snapshot = record["distributions"][distribution]
            np.testing.assert_array_equal(state, snapshot["state"])
            np.testing.assert_array_equal(state.astype(np.float32), np.array(snapshot["observation"], np.float32))
            assert snapshot["environment_rng"] == record["raw_native_snapshot"]["environment_rng"]
            expected[(b, distribution)] = state
    assert len(plan["branches"]) == len({b["id"] for b in plan["branches"]}) == 512
    assert config["only_stages"] == ["G0", "G1"] and not config["G2_G4_authorized"]
    observed = []
    for branch in plan["branches"]:
        state = expected[(branch["base_index"], branch["distribution"])]
        for mode in ("forecasts", "truth"):
            u = complete(root / mode / branch["id"])
            if u is None:
                continue
            record = read(u / "record.json")
            for key in ("id", "base_index", "network_seed", "distribution"):
                assert record[key] == branch[key]
            with np.load(u / "curves.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["environment_states"][0], state)
                np.testing.assert_array_equal(z["observations"][0], state.astype(np.float32))
                np.testing.assert_array_equal(z["start_v"][0], np.zeros(128))
            observed.append({"unit": u.relative_to(root).as_posix(), "completion_sha256": sha(u / "completion.json")})
    report = dict(passed=True, prescribed_snapshots_checked=64, planned_branch_identities_checked=512,
        completed_starts_checked=len(observed), completed_starts=observed,
        holdout_states_generated=0, environment_steps_in_this_audit=0, controller_rollouts_in_this_audit=0,
        source_path=Path(__file__).relative_to(PROJECT).as_posix(), source_sha256=sha(Path(__file__)),
        plan_sha256=sha(root / "plan.json"))
    unit = save_unit(root / "input_audits" / ("check_" + str(len(observed)).zfill(4)), {"record.json": report})
    print("INPUT AUDIT passed: 64 prescribed snapshots, 512 identities, " + str(len(observed)) + " completed starts; " + unit.relative_to(root).as_posix())


if __name__ == "__main__":
    main()
