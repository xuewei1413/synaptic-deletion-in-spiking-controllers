"""Independent checks for the one-case boundary handoff development run."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e5d_new_parents.storage import arrays, check_ref, complete, read, receipt, save_unit, sha
from .e5e_v04_independent_review import physical_update


def exact(a, b):
    return bool(np.array_equal(a, b))


def run(root, source):
    summary = read(root / "summary.json")
    protocol = summary["protocol"]
    for name, digest in protocol["source_files"].items():
        assert sha(Path(name)) == digest
    arms = protocol["arms"]
    assert len(arms) == 5 and len(list((root / "truth").glob("*/attempt_*/completion.json"))) == 3
    gate = complete(root / "prediction_gate")
    assert gate
    assert max(p.stat().st_mtime for p in (root / "forecasts").rglob("completion.json")) < (gate / "completion.json").stat().st_mtime
    assert (gate / "completion.json").stat().st_mtime < min(p.stat().st_mtime for p in (root / "truth").rglob("completion.json"))
    old_summary = read(source / "summary.json")
    case = next(v for v in old_summary["cases"] if v["id"] == "v04")
    iu = check_ref(source, case["input"])
    raw, meta = arrays(iu), read(iu / "input.json")
    params, initial_physical = meta["checkpoint"]["parameters"], np.asarray(meta["checkpoint"]["state"])
    enc_file = source / "normalization/encoder.json"
    from .e5d_new_parents.storage import encoder
    enc = encoder(source)
    original = arrays(check_ref(source, old_summary["raw_results"]["v04_legacy"]["record"]))
    baseline = arrays(check_ref(root, summary["fixed"]["none"]))
    fixed_review = {}
    for arm in arms:
        unit = check_ref(root, summary["fixed"][arm])
        x, report = arrays(unit), read(unit / "report.json")
        saved, active, used = (np.argwhere(x[k]) for k in ("guard_saved_mask", "guard_active_mask", "guard_incoming_mask"))
        if arm == "none":
            assert not len(saved) and not len(active) and not len(used)
        else:
            target = protocol["guard_targets"][arm]
            assert saved.tolist() == [[202, 19, target]]
            if arm == "clear57":
                assert not len(active) and not len(used)
            else:
                assert active.tolist() == [[202, 19, target]]
                assert used.tolist() == [[203, 0, target]]
                assert x["effective_v_post"][202, 19, target] == x["dense_v_post"][202, 19, target]
                delta = report["guard_events"][0]["saved_correction"]
                assert abs((x["dense_v_pre"][203, 0, target] - baseline["dense_v_pre"][203, 0, target]) - .8 * delta) < 1e-12
            for key in ("dense_spikes", "dense_v_pre", "voltage_injection"):
                np.testing.assert_array_equal(x[key][:203], baseline[key][:203])
        assert report["max_allocated_hidden_entries_including_saved_guard"] <= 37
        assert np.all(x["base_correction_mask"][:, :, 8:126].sum(axis=2) <= 20)
        assert np.all(x["memory_mask"].sum(axis=2) <= 16)
        action_equal = exact(x["actions"], original["actions"])
        output_equal = exact(x["dense_spikes"][:, :, -2:], original["output_spikes"])
        assert action_equal == report["whole_actions_exact"] and output_equal == report["whole_output_exact"]
        fixed_review[arm] = {**report, "guard_locations_independently_verified": True}
    results = {}
    for arm in arms:
        pu = check_ref(root, summary["forecasts"][arm])
        p, pr = arrays(pu), read(pu / "report.json")
        row = summary["results"][arm]
        ref = row["truth_record"]
        truth_root = root if ref["root"] == root.name else source
        tu = check_ref(truth_root, {k: ref[k] for k in ("unit", "completion_sha256")})
        t, tr = arrays(tu), read(tu / "report.json")
        assert row["truth"] == tr["metrics"] and row["prediction"] == pr["metrics"]
        for field, key in (("whole_actions_exact", "actions"), ("whole_outputs_exact", "output_spikes"),
                           ("whole_environment_exact", "environment_states")):
            assert row[field] == exact(p[key], t[key])
        assert row["operating_choices_exact"] == ([d["pulse"] for d in pr["ledger"]] == [d["pulse"] for d in tr["ledger"]])
        np.testing.assert_array_equal(t["actions"], t["controller_actions"])
        np.testing.assert_array_equal(t["post_v"][:-1], t["start_v"][1:])
        np.testing.assert_array_equal(t["start_v"][0], raw["initial_v"])
        assert not t["injection"][256:].any()
        assert not t["injection"][:, :, :8].any() and not t["injection"][:, :, 126:].any()
        assert np.all(np.count_nonzero(t["injection"], axis=(1, 2)) <= 1)
        assert all(abs(float(v)) in (.6, 1.8) for v in t["injection"][t["injection"] != 0])
        physical_residual = 0.
        for i in range(len(t["actions"])):
            previous = initial_physical if i == 0 else t["environment_states"][i - 1]
            expected = physical_update(previous, int(t["actions"][i]), params)
            physical_residual = max(physical_residual, float(np.abs(t["environment_states"][i] - expected).max()))
        assert physical_residual < 1e-12
        neuron_residual = None
        if not row["reused_original_truth"]:
            neuron_residual = 0.
            np.testing.assert_array_equal(t["native_spikes"], t["native_v_pre"] >= .4)
            actual_post = np.where(t["native_spikes"], 0., t["native_v_pre"])
            np.testing.assert_array_equal(actual_post[:, -1], t["post_v"])
            for i, obs in enumerate(t["observations"]):
                previous_state = t["start_v"][i]
                previous_spike = np.zeros(128)
                drive = enc.encode(obs) / 5.
                for tick in range(20):
                    expected = .8 * previous_state
                    expected += raw["wd"] @ previous_spike if previous_spike.any() else np.zeros(128)
                    expected[:8] += drive
                    expected += t["injection"][i, tick]
                    neuron_residual = max(neuron_residual, float(np.abs(expected - t["native_v_pre"][i, tick]).max()))
                    previous_state, previous_spike = actual_post[i, tick], t["native_spikes"][i, tick].astype(float)
            assert neuron_residual < 1e-12
            np.testing.assert_array_equal(t["model_post_v"][:-1], t["model_start_v"][1:])
        d = tr["ledger"][204] if len(tr["ledger"]) > 204 else None
        results[arm] = {**row, "guard_events": pr["guard_events"], "native_physics_residual": physical_residual,
                       "native_neural_residual": neuron_residual,
                       "window205": None if d is None else {k: d[k] for k in (
                           "desired_action", "unoperated_predicted_action", "unoperated_predicted_counts", "pulse",
                           "predicted_action", "predicted_counts", "actual_controller_action", "actual_counts")},
                       "window205_candidate_count": None if d is None else len(d["candidates"])}
    own = Path(__file__)
    archive = root / "review_sources" / own.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(own, archive)
    assert sha(own) == sha(archive)
    review = {"scope": "one seen v04 case, no generalization claim", "new_native_trajectories": 3,
              "logical_arms": 5, "all_predictions_before_new_truth": True,
              "unchanged_source_hashes_checked": len(protocol["source_files"]),
              "fixed": fixed_review, "results": results, "review_sha256": sha(own),
              "encoder_sha256": sha(enc_file), "raw_native_states_never_replaced_by_guard": True}
    old = complete(root / "analysis")
    if old:
        assert read(old / "review.json") == review
    else:
        old = save_unit(root / "analysis", {"review.json": review})
    print({arm: {k: row[k] for k in ("whole_actions_exact", "whole_outputs_exact", "first_action_error")} for arm, row in results.items()})
    print({arm: row["truth"]["steps"] for arm, row in results.items()})
    print(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.source.resolve())
