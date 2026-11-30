"""Independent initial-state, native equation, phase-order and factorial checks."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit, write_json
from .e5d_new_parents.storage import arrays, check_ref
from .e5e_v04_independent_review import physical_update


def run(root):
    manifest, plan, summary = read(root / "manifest.json"), read(root / "plan.json"), read(root / "summary.json")
    assert all(sha(Path(p)) == h for p, h in manifest["pinned"].items())
    assert sha(root / "plan.json") == manifest["plan_sha256"]
    assert sha(root / "normalization/encoder.json") == manifest["encoder_sha256"]
    assert len(summary["comparison"]) == 64
    assert len(list((root / "truth").glob("*/attempt_*/completion.json"))) == 64
    assert len(list((root / "forecasts").glob("*/attempt_*/completion.json"))) == 64
    pg, ng = complete(root / "prediction_gate"), complete(root / "natural_replay_gate")
    assert pg and ng
    assert max(p.stat().st_mtime for p in (root / "inputs").glob("*/attempt_*/completion.json")) < min(p.stat().st_mtime for p in (root / "forecasts").glob("*/attempt_*/completion.json"))
    assert max(p.stat().st_mtime for p in (root / "forecasts").glob("*/attempt_*/completion.json")) < (pg / "completion.json").stat().st_mtime
    assert (pg / "completion.json").stat().st_mtime < min(p.stat().st_mtime for p in (root / "truth").glob("*/attempt_*/completion.json"))
    gate = read(pg / "record.json")
    assert len(gate["records"]) == 64
    natural_keys = set(read(ng / "record.json")["records"])
    assert len(natural_keys) == 16
    assert all((root / "truth" / key).exists() for key in natural_keys)
    assert (ng / "completion.json").stat().st_mtime < min(p.stat().st_mtime for p in (root / "truth").glob("*/attempt_*/completion.json") if p.parent.parent.name not in natural_keys)
    encoder = load_encoder(root / "normalization")
    reviewed, matches, factor_checks = {}, {}, {}
    for case in plan["cases"]:
        iu = check_ref(root, case["input"])
        raw, meta = arrays(iu), read(iu / "record.json")
        cp, k = meta["snapshot"], case["source_window_zero"]
        with np.load(Path(case["original_source"]) / "trajectory.npz", allow_pickle=False) as z:
            old0 = {key: z[key] for key in z.files}
        with np.load(Path(case["deleted_source"]) / "trajectory.npz", allow_pickle=False) as z:
            oldd = {key: z[key] for key in z.files}
        np.testing.assert_array_equal(raw["v0"], old0["start_v"][k])
        np.testing.assert_array_equal(raw["vd"], oldd["start_v"][k])
        np.testing.assert_array_equal(raw["fixed_observations"], old0["observations"][k:k + 6])
        np.testing.assert_array_equal(old0["environment_states"][:k + 1], oldd["environment_states"][:k + 1])
        np.testing.assert_array_equal(cp["state"], old0["environment_states"][k])
        assert cp["wrappers"][0]["fields"]["_elapsed_steps"] == int(old0["elapsed_steps"][k])
        common = min(len(old0["actions"]), len(oldd["actions"]))
        assert np.flatnonzero(old0["actions"][:common] != oldd["actions"][:common])[0] == k
        fixed = {}
        for arm in ("OO", "OD", "DO", "DD"):
            weights = raw["w0"] if arm[0] == "O" else raw["wd"]
            initial = raw["v0"] if arm[1] == "O" else raw["vd"]
            for mode in ("fixed_input", "closed_loop"):
                key = case["id"] + "_" + arm + "_" + mode
                tu, pu = complete(root / "truth" / key), check_ref(root, gate["records"][key])
                t, p = arrays(tu), arrays(pu)
                np.testing.assert_array_equal(t["start_v"][0], initial)
                np.testing.assert_array_equal(p["start_v"][0], initial)
                np.testing.assert_array_equal(t["window_final_v"][:-1], t["start_v"][1:])
                np.testing.assert_array_equal(p["window_final_v"][:-1], p["start_v"][1:])
                np.testing.assert_array_equal(t["dense_spikes"], t["dense_v_pre"] >= .4)
                post = np.where(t["dense_spikes"], 0., t["dense_v_pre"])
                np.testing.assert_array_equal(post, t["dense_v_post"])
                np.testing.assert_array_equal(post[:, -1], t["window_final_v"])
                np.testing.assert_array_equal(t["counts"], t["dense_spikes"].sum(axis=1))
                np.testing.assert_array_equal(t["actions"], np.argmax(t["counts"][:, -2:], axis=1))
                assert not t["guard_saved"].any() and not t["guard_incoming"].any()
                neural, physical = 0., 0.
                for wi in range(len(t["actions"])):
                    state, previous = t["start_v"][wi], np.zeros(128)
                    for tick in range(20):
                        syn = weights @ previous if previous.any() else np.zeros(128)
                        expected = .8 * state
                        expected += syn
                        expected[:8] += encoder.encode(t["observations"][wi]) / 5.
                        neural = max(neural, float(np.max(np.abs(expected - t["dense_v_pre"][wi, tick]))))
                        np.testing.assert_array_equal(syn, t["dense_synaptic"][wi, tick])
                        state, previous = post[wi, tick], t["dense_spikes"][wi, tick].astype(float)
                assert neural < 1e-12
                if mode == "fixed_input":
                    assert len(t["actions"]) == len(p["actions"]) == 6
                    np.testing.assert_array_equal(t["observations"], raw["fixed_observations"])
                    np.testing.assert_array_equal(p["observations"], raw["fixed_observations"])
                    assert "environment_states" not in t
                    fixed[arm] = t["counts"][:, -2:]
                else:
                    np.testing.assert_array_equal(t["environment_states"][0], cp["state"])
                    np.testing.assert_array_equal(p["environment_states"][0], cp["state"])
                    np.testing.assert_array_equal(t["environment_states"][1:], t["environment_state_after"][:-1])
                    np.testing.assert_array_equal(t["observations"], t["environment_states"].astype(np.float32))
                    np.testing.assert_array_equal(t["elapsed_steps"], np.arange(cp["wrappers"][0]["fields"]["_elapsed_steps"], cp["wrappers"][0]["fields"]["_elapsed_steps"] + len(t["actions"])))
                    for before, action, after in zip(t["environment_states"], t["actions"], t["environment_state_after"]):
                        expected = physical_update(before, int(action), cp["parameters"])
                        physical = max(physical, float(np.max(np.abs(expected - after))))
                    assert physical < 1e-12
                    assert not t["terminated"][:-1].any() and not t["truncated"][:-1].any()
                    assert t["terminated"][-1] or t["truncated"][-1]
                    assert len(t["actions"]) <= meta["remaining_cap"]
                    if key in natural_keys:
                        old = old0 if arm == "OO" else oldd
                        for field in ("actions", "counts", "start_v", "window_final_v", "observations", "environment_states", "environment_state_after", "terminated", "truncated"):
                            np.testing.assert_array_equal(t[field], old[field][k:])
                row = summary["comparison"][key]
                actual_matches = {"actions_whole_exact": bool(np.array_equal(p["actions"], t["actions"])),
                    "output_counts_whole_exact": bool(np.array_equal(p["counts"][:, -2:], t["counts"][:, -2:])),
                    "output_spikes_whole_exact": bool(np.array_equal(p["dense_spikes"][:, :, -2:], t["dense_spikes"][:, :, -2:]))}
                assert all(row[k] == v for k, v in actual_matches.items())
                matches[key] = actual_matches
                reviewed[key] = {"neural_residual": neural, "physical_residual": physical, "steps": len(t["actions"])}
                print("review", len(reviewed), key, flush=True)
        target = next(c for c in summary["cases"] if c["id"] == case["id"])
        interaction = fixed["DD"] - fixed["DO"] - fixed["OD"] + fixed["OO"]
        np.testing.assert_array_equal(interaction, target["fixed_count_contrasts"]["interaction"])
        factor_checks[case["id"]] = {"nonadditive_count_windows": int(np.any(interaction != 0, axis=1).sum())}
    assert all(sha(Path(p)) == h for p, h in manifest["pinned"].items())
    result = {"passed_engineering_and_source_review": True, "native_branches_reviewed": 64,
        "natural_closed_suffixes_bitwise": 16, "all_predictions_precede_all_truth": True,
        "source_files_verified": len(manifest["pinned"]), "reviewed": reviewed, "matches": matches,
        "factor_checks": factor_checks, "prediction_actions_whole_exact": sum(r["actions_whole_exact"] for r in matches.values()),
        "prediction_output_spikes_whole_exact": sum(r["output_spikes_whole_exact"] for r in matches.values()),
        "summary_sha256": sha(root / "summary.json"), "review_source_sha256": sha(Path(__file__))}
    existing = complete(root / "independent_review")
    if existing:
        assert read(existing / "review.json") == result
    else:
        existing = save_unit(root / "independent_review", {"review.json": result})
    archive = root / "review_sources" / Path(__file__).name
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists(): shutil.copy2(Path(__file__), archive)
    assert sha(archive) == sha(Path(__file__))
    write_json(root / "status.json", {"stage": "completed_reviewed", "forecasts": 64, "native_truth": 64,
        "prediction_actions_whole_exact": result["prediction_actions_whole_exact"],
        "prediction_output_spikes_whole_exact": result["prediction_output_spikes_whole_exact"], "new_training": 0})
    print(existing)
    print("reviewed64; exact actions", result["prediction_actions_whole_exact"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())
