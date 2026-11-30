"""Read-only completion statistics; no controller or environment calls."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from pathlib import Path
import shutil
import numpy as np
from .e6_new_parent_error_audit import Archive, read, write, sha


def main(root):
    source = root.parent / "E6_2_M1_new_networks_20261027T113211_a8ad38"
    a, truth_archive = Archive(root), Archive(source)
    d = a.unit("delivery")
    a.pin(d / "completion.json", "f363e87e9fdce2d281198cabcd9aa798e9da32e0ca09f06851cef420af0c5a89")
    verified = read(d / "verification.json")
    assert verified["passed"] and verified["independent_reconstructions"] == 64
    for name, expected in (("interpretation_zh.md", verified["report_sha256"]), ("conditions.csv", verified["csv_sha256"])):
        a.pin(root / name, expected)
    a.pin(root / "plan.json")
    a.pin(root / "manifest.json")
    a.pin(Path(__file__))
    plan, rows = read(root / "plan.json"), read(a.unit("scores") / "rows.json")
    groups, points = {}, []
    output = root / "completion_audit"
    output.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__), output / "analysis_source.py")
    for row in rows:
        p = a.arrays("trajectories/" + row["id"])
        c = next(c for c in plan["conditions"] if c["label"] == row["label"])
        t = truth_archive.arrays("truth/" + c["source_case"]["id"])
        assert len(p["actions"]) == len(t["actions"])
        np.testing.assert_array_equal(p["actions"], t["actions"])
        np.testing.assert_array_equal(p["observations"], t["observations"])
        np.testing.assert_array_equal(p["counts"][:, -2:], t["counts"][:, -2:])
        np.testing.assert_array_equal(p["dense_spikes"][:, :, -2:], t["dense_spikes"][:, :, -2:])
        es = p["dense_spikes"].astype(int) - t["dense_spikes"].astype(int)
        hidden_fp, hidden_fn = int((es[:, :, 8:126] > 0).sum()), int((es[:, :, 8:126] < 0).sum())
        assert (hidden_fp, hidden_fn) == (row["hidden_event_fp"], row["hidden_event_fn"])
        key = row["mode"] + "__" + row["variant"]
        g = groups.setdefault(key, {"conditions": 0, "windows": 0, "hidden_fp": 0, "hidden_fn": 0,
            "output_event_errors": 0, "max_all_pre_error": 0., "max_hidden_pre_error": 0., "max_output_pre_error": 0.,
            "memory_invalidations": 0, "max_information_entries": 0})
        pre_error = np.abs(p["dense_v_pre"] - t["dense_v_pre"])
        g["conditions"] += 1
        g["windows"] += len(p["actions"])
        g["hidden_fp"] += hidden_fp
        g["hidden_fn"] += hidden_fn
        g["max_all_pre_error"] = max(g["max_all_pre_error"], float(pre_error.max()))
        g["max_hidden_pre_error"] = max(g["max_hidden_pre_error"], float(pre_error[:, :, 8:126].max()))
        g["max_output_pre_error"] = max(g["max_output_pre_error"], float(pre_error[:, :, -2:].max()))
        g["memory_invalidations"] += int(p["memory_invalidated"].sum())
        g["max_information_entries"] = max(g["max_information_entries"], row["max_hidden_information_entries"])
        if row["variant"] == "long20" and row["mode"] == "closed_loop":
            targets = {"F": [(331, 7, 66)], "H": [(149, 3, 96), (149, 4, 25), (149, 4, 73), (149, 4, 118)]}.get(row["label"], [])
            for w, k, j in targets:
                points.append({"label": row["label"], "window": w, "tick": k, "neuron": j,
                    "kept": bool(p["base_correction_mask"][w - 1, k - 1, j]),
                    "horizon": int(p["probe_horizon"][w - 1, k - 1]),
                    "first_difference": int(p["long_first_difference"][w - 1, k - 1, j]),
                    "min_margin": float(p["long_min_margin"][w - 1, k - 1, j]),
                    "raw_post": float(p["dense_v_post"][w - 1, k - 1, j]),
                    "true_post": float(t["dense_v_post"][w - 1, k - 1, j])})
    assert len(rows) == 64 and len(groups) == 8
    a.verify()
    truth_archive.verify()
    write(output / "summary.json", {"passed": True, "predictions": 64, "groups": groups,
        "critical_long20_retention": points, "new_simulations": 0,
        "interpretation": "All four arms match output spikes/actions; memory-specific behavioral gain is not isolated."})
    write(output / "sources.json", {**a.files, **truth_archive.files})
    write(output / "completion.json", {"files": {p.name: sha(p) for p in output.iterdir() if p.is_file()}})
    print((output / "summary.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root.resolve())
