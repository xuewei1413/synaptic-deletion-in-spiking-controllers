"""Read-only post-hoc audit of sealed K16 prediction trajectories. No rollout."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
SOURCE = STUDY / "results/E6_M1_sparse_holdout_20261027T004918_1f7c0a"
TOL = 1e-12


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Archive:
    def __init__(self):
        self.files = {}

    def pin(self, path, expected=None):
        actual = digest(path)
        assert expected is None or actual == expected, str(path)
        assert self.files.setdefault(str(path.resolve()), actual) == actual

    def unit(self, relative):
        markers = list((SOURCE / relative).glob("attempt_*/completion.json"))
        assert len(markers) == 1, relative
        marker = markers[0]
        self.pin(marker)
        for name, expected in read(marker)["files"].items():
            assert Path(name).name == name
            self.pin(marker.parent / name, expected)
        return marker.parent

    def arrays(self, relative):
        with np.load(self.unit(relative) / "curves.npz", allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def recheck(self):
        for path, expected in self.files.items():
            assert digest(Path(path)) == expected, path


def effective_post(pred):
    # The saved raw post-reset value is not always the state kept for the next tick.
    return np.where(pred["correction_mask"], pred["dense_v_post"], pred["reference_post"])


def previous(data, window, tick, projected=False):
    if tick == 0:
        return data["start_v"][window], np.zeros(128)
    voltage = (np.where(data["correction_mask"][window, tick - 1],
                        data["dense_v_post"][window, tick - 1],
                        data["reference_post"][window, tick - 1]) if projected else
               data["dense_v_post"][window, tick - 1])
    return voltage, data["dense_spikes"][window, tick - 1].astype(float)


def event_detail(pred, truth, wd, point):
    w, k, j = map(int, point)
    pv, ps = previous(pred, w, k, True)
    tv, ts = previous(truth, w, k)
    terms = wd[j] * (ps - ts)
    history = .8 * (pv[j] - tv[j])
    error = pred["dense_v_pre"][w, k, j] - truth["dense_v_pre"][w, k, j]
    assert j >= 8, "This diagnostic checks hidden/output events without an encoder approximation"
    residual = abs(error - history - terms.sum())
    assert residual <= TOL
    info = {"window": w + 1, "tick": k + 1, "neuron": j,
            "predicted_pre": float(pred["dense_v_pre"][w, k, j]),
            "true_pre": float(truth["dense_v_pre"][w, k, j]),
            "predicted_spike": int(pred["dense_spikes"][w, k, j]),
            "true_spike": int(truth["dense_spikes"][w, k, j]),
            "history_error": float(history), "synaptic_error": float(terms.sum()),
            "decomposition_residual": float(residual),
            "previous_effective_predicted": float(pv[j]), "previous_true": float(tv[j]),
            "previous_spikes_equal": bool(np.array_equal(ps, ts)),
            "current_observation_equal": bool(np.array_equal(pred["observations"][w], truth["observations"][w])),
            "sources": [{"source": int(s), "weight": float(wd[j, s]),
                         "predicted_spike": int(ps[s]), "true_spike": int(ts[s]),
                         "current_error": float(terms[s])} for s in np.flatnonzero(terms)]}
    if k:
        raw = pred["dense_v_post"][w, k - 1]
        ref = pred["reference_post"][w, k - 1]
        delta = raw - ref
        nodes = np.flatnonzero(delta[8:126] != 0) + 8
        order = nodes[np.lexsort((nodes, -np.abs(delta[nodes])))]
        rank = np.flatnonzero(order == j)
        info.update(previous_raw_predicted=float(raw[j]), previous_reference=float(ref[j]),
                    previous_kept=bool(pred["correction_mask"][w, k - 1, j]),
                    hidden_correction_rank=None if not rank.size else int(rank[0] + 1),
                    nonzero_hidden_corrections=int(nodes.size),
                    previous_raw_matches_truth_at_node=bool(raw[j] == tv[j]))
        assert np.array_equal(pred["correction_mask"][w, k - 1, 8:126].nonzero()[0] + 8,
                              np.sort(order[:16]))
    return info


def first_event(pred, truth, wd, columns=slice(None)):
    positions = np.argwhere(pred["dense_spikes"][:, :, columns] != truth["dense_spikes"][:, :, columns])
    if not len(positions):
        return None
    point = positions[0].copy()
    if columns.start:
        point[2] += columns.start
    return event_detail(pred, truth, wd, point)


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    archive = Archive()
    for name in ("plan.json", "manifest.json", "interpretation_zh.md"):
        archive.pin(SOURCE / name)
    archive.pin(archive.unit("delivery") / "completion.json",
                "2b26b14ffcd910c769c960cca5304b326f4f70d1f958d983d63b49b9f9bd2729")
    plan = read(SOURCE / "plan.json")
    scored = read(archive.unit("scores") / "rows.json")
    selected = [row for row in scored if row["model"] == "k16"]
    assert len(selected) == 64
    result, focus, timeline, local = [], [], [], []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = STUDY / "results" / ("E6_M1_process_error_audit_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    for row in selected:
        case = next(c for c in plan["cases"] if c["id"] == row["case_id"])
        pred = archive.arrays("predictions/" + case["id"] + "__k16")
        truth = archive.arrays("truth/" + case["id"])
        raw = archive.arrays("structures/" + case["variant_id"])
        assert len(pred["actions"]) == len(truth["actions"])
        for data in (pred, truth):
            assert np.array_equal(data["dense_spikes"].sum(axis=1), data["counts"])
            assert np.array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
            assert np.array_equal(data["dense_v_pre"] >= .4, data["dense_spikes"])
        n = len(truth["actions"])
        bad = pred["actions"] != truth["actions"]
        bad_indices = np.flatnonzero(bad)
        fa = None if not bad_indices.size else int(bad_indices[0])
        fe = first_event(pred, truth, raw["wd"])
        fo = first_event(pred, truth, raw["wd"], slice(126, 128))
        if fe:
            assert fe["previous_spikes_equal"] and fe["current_observation_equal"]
            assert abs(fe["synaptic_error"]) <= TOL
        changed_input = np.any(pred["observations"] != truth["observations"], axis=1)
        ci = np.flatnonzero(changed_input)
        if fa is None or case["mode"] == "fixed_input":
            assert not changed_input.any()
        else:
            assert not changed_input[:fa + 1].any()
            assert len(ci) and ci[0] == fa + 1
        cutoff = n if fa is None else fa + 1
        event_before = np.count_nonzero(pred["dense_spikes"][:cutoff, :, 126:] !=
                                       truth["dense_spikes"][:cutoff, :, 126:])
        item = {"case_id": case["id"], "mode": case["mode"], "network_seed": case["network_seed"],
                "windows": n, "action_errors": int(bad.sum()), "first_event": fe, "first_output_event": fo,
                "first_action_window": None if fa is None else fa + 1,
                "first_different_observation_window": None if not len(ci) else int(ci[0] + 1),
                "output_event_errors_through_first_action_or_end": int(event_before),
                "action_errors_after_observation_divergence": int(np.count_nonzero(bad & changed_input))}
        result.append(item)
        if row["mode"] == "closed_loop" and fa is not None:
            label = "A" if not focus else "B"
            env = read(archive.unit("anchors/" + case["anchor_id"]) / "environment.json")
            pairs = [(fa, 3, 115), (fa, 4, 126)]
            if fo["window"] != fa + 1:
                pairs += [(fo["window"] - 1, 4, 52), (fo["window"] - 1, 5, 71),
                          (fo["window"] - 1, 6, 126), (fo["window"] - 1, 6, 50),
                          (fo["window"] - 1, 7, 52)]
            chain = [event_detail(pred, truth, raw["wd"], point) for point in pairs]
            position_limit = env["parameters"]["x_threshold"]
            angle_limit = env["parameters"]["theta_threshold_radians"]
            item.update(label=label, anchor_step=env["wrappers"][0]["fields"]["_elapsed_steps"],
                        true_counts_at_first_action=truth["counts"][fa, -2:].astype(int).tolist(),
                        predicted_counts_at_first_action=pred["counts"][fa, -2:].astype(int).tolist(),
                        chain=chain, position_limit=position_limit, angle_limit=angle_limit,
                        true_physical_end=bool(truth["terminated"].any()),
                        predicted_physical_end=bool(pred["terminated"].any()),
                        true_max_abs_position=float(np.max(np.abs(truth["environment_state_after"][:, 0]))),
                        predicted_max_abs_position=float(np.max(np.abs(pred["environment_state_after"][:, 0]))),
                        true_max_abs_angle=float(np.max(np.abs(truth["environment_state_after"][:, 2]))),
                        predicted_max_abs_angle=float(np.max(np.abs(pred["environment_state_after"][:, 2]))))
            focus.append(item)
            for w in range(n):
                timeline.append({"case": label, "window": w + 1,
                    "true_margin": int(truth["counts"][w, 127] - truth["counts"][w, 126]),
                    "predicted_margin": int(pred["counts"][w, 127] - pred["counts"][w, 126]),
                    "true_action": int(truth["actions"][w]), "predicted_action": int(pred["actions"][w]),
                    "true_angle": float(truth["environment_state_after"][w, 2]),
                    "predicted_angle": float(pred["environment_state_after"][w, 2]),
                    "observations_equal": bool(not changed_input[w]),
                    "hidden_spike_errors": int(np.count_nonzero(pred["dense_spikes"][w, :, 8:126] != truth["dense_spikes"][w, :, 8:126])),
                    "output_spike_errors": int(np.count_nonzero(pred["dense_spikes"][w, :, 126:] != truth["dense_spikes"][w, :, 126:]))})
            for k in range(7):
                for j in (115, 126):
                    local.append({"case": label, "window": fa + 1, "tick": k + 1, "neuron": j,
                                  "true_pre": float(truth["dense_v_pre"][fa, k, j]),
                                  "predicted_pre": float(pred["dense_v_pre"][fa, k, j])})
        print("audited", len(result), "/64", flush=True)
    assert len(focus) == 2
    assert [f["action_errors"] for f in focus] == [212, 27]
    assert all(f["true_counts_at_first_action"] == [16, 16] and
               f["predicted_counts_at_first_action"] == [15, 16] for f in focus)
    closed = [a for a in result if a["mode"] == "closed_loop"]
    summary = {"post_hoc": True, "new_simulations": 0, "model_changes": 0,
               "new_fits": 0, "k16_nonzero_records_audited": len(result),
               "closed_loop_exact_action_sequences": sum(a["action_errors"] == 0 for a in closed),
               "closed_loop_hidden_or_output_event_errors": sum(a["first_event"] is not None for a in closed),
               "closed_loop_output_event_errors": sum(a["first_output_event"] is not None for a in closed),
               "first_event_errors_reconstructed": sum(a["first_event"] is not None for a in result),
               "first_event_decomposition_max_residual": max(a["first_event"]["decomposition_residual"] for a in result if a["first_event"]),
               "diagnosis_limit": "Later error magnitudes cannot be partitioned into projection and environmental feedback effects without matched-input counterfactuals."}
    archive.recheck()
    write(root / "summary.json", summary)
    write(root / "cases.json", result)
    write(root / "focus_cases.json", focus)
    table(root / "focus_timeline.csv", timeline)
    table(root / "first_action_voltages.csv", local)
    shutil.copy2(__file__, root / Path(__file__).name)
    write(root / "sources.json", {"all_read_source_files_unchanged": True, "files": archive.files})
    write(root / "analysis_completion.json", {"passed": True, "files": {
        p.name: digest(p) for p in root.iterdir() if p.is_file()}})
    print(json.dumps({"root": str(root), "summary": summary, "focus": focus}, ensure_ascii=False), flush=True)


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    for name, expected in read(root / "analysis_completion.json")["files"].items():
        assert digest(root / name) == expected
    with (root / "focus_timeline.csv").open(encoding="utf-8-sig") as f:
        timeline = list(csv.DictReader(f))
    with (root / "first_action_voltages.csv").open(encoding="utf-8-sig") as f:
        local = list(csv.DictReader(f))
    focus = read(root / "focus_cases.json")
    colors = ("#006C67", "#B23A21")
    handles = [Line2D([], [], color=colors[0], label="True", lw=1.4),
               Line2D([], [], color=colors[1], label="Predicted", lw=1.4, ls="--")]
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
             "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
        for row, case in enumerate(focus):
            q = [a for a in timeline if a["case"] == case["label"]]
            x = np.array([int(a["window"]) for a in q])
            for col, suffix in enumerate(("margin", "angle")):
                ax = axes[row, col]
                for key, color, ls in zip(("true_", "predicted_"), colors, ("-", "--")):
                    y = np.array([float(a[key + suffix]) for a in q])
                    ax.plot(x, y, color=color, ls=ls, lw=1)
                ax.axvline(case["first_action_window"], color="#555555", ls=":", lw=1)
                ax.set(xlabel="Window since intervention", ylabel="Count 127 - count 126" if col == 0 else "Pole angle (rad)",
                       title=f"Case {case['label']}: " + ("output margin" if col == 0 else "closed-loop trajectory"))
                ax.axhline(0, color="#BBBBBB", lw=.5)
                if col:
                    ax.axhline(case["angle_limit"], color="#888888", lw=.6, ls=":")
                    ax.axhline(-case["angle_limit"], color="#888888", lw=.6, ls=":")
                    ax.set_ylim(-.22, .22)
        fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
        for ext in ("png", "pdf"):
            target = root / ("process_trajectories." + ext)
            assert not target.exists()
            fig.savefig(target, dpi=220)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), layout="constrained", sharex=True, sharey="col")
        for row, case in enumerate(focus):
            for col, j in enumerate((115, 126)):
                q = [a for a in local if a["case"] == case["label"] and int(a["neuron"]) == j]
                ax = axes[row, col]
                for key, color, ls, mark in zip(("true_pre", "predicted_pre"), colors, ("-", "--"), ("o", "s")):
                    ax.plot([int(a["tick"]) for a in q], [float(a[key]) for a in q],
                            color=color, ls=ls, marker=mark, ms=3, lw=1.2)
                ax.axhline(.4, color="#777777", ls=":", lw=1)
                ax.set(title=f"Case {case['label']}, window {case['first_action_window']}, neuron {j}",
                       xlabel="Internal tick", ylabel="Pre-threshold voltage", xticks=range(1, 8))
        fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
        for ext in ("png", "pdf"):
            target = root / ("first_action_chain." + ext)
            assert not target.exists()
            fig.savefig(target, dpi=220)
        plt.close(fig)
    write(root / "figure_manifest.json", {"matplotlib": matplotlib.__version__,
        "destination": "Internal post-hoc diagnostic, not a journal submission figure",
        "samples": "Two selected K16 error trajectories, not independent replicates",
        "transformations": "Raw saved values; margin=count127-count126; no smoothing or interpolation",
        "trajectory_dotted_lines": "First wrong action and physical pole-angle limits from saved environment parameters",
        "local_dotted_line": "Firing threshold 0.4; only ticks 1-7 of the first wrong-action window shown",
        "files": {p.name: digest(p) for p in root.iterdir() if p.suffix in (".png", ".pdf")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", type=Path)
    args = parser.parse_args()
    if args.plot_only:
        plot(args.plot_only)
    else:
        audit()
