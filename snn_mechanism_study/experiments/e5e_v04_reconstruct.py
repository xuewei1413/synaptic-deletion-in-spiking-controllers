"""Reconstruct recorded internal ticks only; no environment step or new branch."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha
from .e5e_repeated import Pulse, VoltageMemory, native_window, predicted_window


WINDOWS = 205


def run(source, output):
    summary = read(source / "summary.json")
    case = next(c for c in summary["cases"] if c["id"] == "v04")
    decision = next(d for d in summary["decisions"] if d["case"] == "v04")
    pu = check_ref(source, decision["candidate_forecasts"]["legacy"])
    tu = check_ref(source, summary["raw_results"]["v04_legacy"]["record"])
    iu = check_ref(source, case["input"])
    p, t, raw = arrays(pu), arrays(tu), arrays(iu)
    pr, tr = read(pu / "report.json"), read(tu / "report.json")
    paths = {source / "summary.json", source / "normalization/encoder.json"}
    for unit in (pu, tu, iu):
        paths.add(unit / "completion.json")
        paths.update(unit / name for name in read(unit / "completion.json")["files"])
    for name, digest in summary["protocol"]["code"].items():
        path = Path(__file__).with_name(name)
        assert sha(path) == digest
        paths.add(path)
    paths.add(Path(__file__))
    study = Path(__file__).resolve().parents[1]
    for rel in ("experiments/e5_predictive_correction/model.py", "experiments/e5b_path_timing/model.py",
                "experiments/e6_long_memory/model.py", "experiments/e6_risk_retention/model.py",
                "experiments/e6_sparse_increment/model.py", "docs/plans/2026-11-05-e5e-v04-prediction-audit.md"):
        paths.add(study / rel)
    before = {str(path.resolve()): sha(path) for path in sorted(paths)}
    manifest = {"scope": "recorded v04/legacy prefix reconstruction; not new predictive validation",
                "windows": WINDOWS, "new_episodes": 0, "new_truth_branches": 0,
                "environment_step_calls": 0, "files": before,
                "prediction": receipt(pu, source), "truth": receipt(tu, source), "input": receipt(iu, source)}
    output.mkdir(parents=True, exist_ok=True)
    old = complete(output / "manifest")
    if old:
        assert read(old / "manifest.json") == manifest
    else:
        save_unit(output / "manifest", {"manifest.json": manifest})
    for path in sorted(paths):
        if path.suffix == ".py" and path.resolve().is_relative_to(study):
            dest = output / "execution_sources" / path.resolve().relative_to(study)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(path, dest)
            assert sha(dest) == sha(path)
    if complete(output / "reconstruction"):
        assert all(sha(Path(path)) == digest for path, digest in before.items())
        print(complete(output / "reconstruction"))
        return
    enc = encoder(source)
    np.testing.assert_array_equal(p["observations"][:WINDOWS], t["observations"][:WINDOWS])
    np.testing.assert_array_equal(p["injection"][:WINDOWS], t["injection"][:WINDOWS])
    actor = VoltageMemory(raw["w0"], raw["wd"], raw["initial_v"])
    prior, native = None, raw["initial_v"].copy()
    records = {"p": {}, "t": {}}
    for wi in range(WINDOWS):
        np.testing.assert_array_equal(actor.state(), p["start_v"][wi])
        np.testing.assert_array_equal(native, t["start_v"][wi])
        entry = pr["ledger"][wi]["pulse"]
        assert entry == tr["ledger"][wi]["pulse"]
        pulse = Pulse(**entry) if entry else None
        pa, pc, pt, actor = predicted_window(actor, prior, raw["w0"], raw["wd"], raw["initial_v"],
                                            enc, p["observations"][wi], pulse)
        ta, tc, tt, native = native_window(native, raw["wd"], enc.encode(t["observations"][wi]) / 5., pulse)
        prior = pt
        for action, counts, trace, state, saved in ((pa, pc, pt, actor.state(), p), (ta, tc, tt, native, t)):
            assert action == saved["actions"][wi]
            np.testing.assert_array_equal(counts[-2:], saved["output_counts"][wi])
            np.testing.assert_array_equal(trace["dense_spikes"][:, -2:], saved["output_spikes"][wi])
            np.testing.assert_array_equal(trace["voltage_injection"], saved["injection"][wi])
            np.testing.assert_array_equal(state, saved["post_v"][wi])
        for label, trace, saved in (("p", pt, p), ("t", tt, t)):
            for key, value in {**trace, "start_v": saved["start_v"][wi],
                               "actions": saved["actions"][wi], "counts": trace["dense_spikes"].sum(axis=0)}.items():
                records[label].setdefault(key, []).append(np.array(value, copy=True))
        if wi % 40 == 0 or wi == WINDOWS - 1:
            print("reconstructed", wi + 1, "recorded windows", flush=True)
    curves = {label + "_" + key: np.asarray(value) for label, row in records.items() for key, value in row.items()}
    curves.update(w0=raw["w0"], wd=raw["wd"], observations=p["observations"][:WINDOWS],
                  drive=np.asarray([enc.encode(obs) / 5. for obs in p["observations"][:WINDOWS]]))
    ps, ts = curves["p_dense_spikes"], curves["t_dense_spikes"]
    hidden = np.argwhere(ps[:, :, 8:126] != ts[:, :, 8:126])
    out = np.argwhere(ps[:, :, -2:] != ts[:, :, -2:])
    report = {"recorded_windows_reconstructed": WINDOWS, "internal_ticks_each": WINDOWS * 20,
              "saved_start_end_output_action_and_injection_exact": True,
              "first_hidden_spike_difference": None if not len(hidden) else
              [int(hidden[0, 0]), int(hidden[0, 1]), int(hidden[0, 2] + 8)],
              "hidden_spike_difference_count": len(hidden),
              "output_spike_differences": [[int(w), int(k), int(j + 126)] for w, k, j in out],
              "source_files_unchanged": True, "new_conditions": 0, "environment_step_calls": 0}
    assert all(sha(Path(path)) == digest for path, digest in before.items())
    unit = save_unit(output / "reconstruction", {"report.json": report}, curves)
    print(report)
    print(unit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
