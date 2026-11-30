"""Read-only v42 analyses. Run with Python and NumPy; results go to stdout."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


root = Path(__file__).resolve().parents[2] / "results"
truth = root / "M1_weight_state_cross_holdout_20261119_v1" / "truth"
table = root / "E2_M1_pair_analysis_20261023T055609_207911" / "fixed_readout_windows.csv"


def first_event(spikes):
    delta = spikes[1] - spikes[0]
    at = np.argwhere(np.any(delta != 0, axis=-1))
    if not len(at):
        return None
    w, t = at[0]
    return (int(w), int(t), delta[w, t].tobytes())


def history_pair(key, mode):
    events, windows, effects = [], [], []
    for h in (0, 1):
        spikes, actions, counts = [], [], []
        for d in (0, 1):
            with np.load(truth / f"{key}h{h}d{d}.npz") as z:
                a, c = z[mode + "_actions"], z[mode + "_counts"]
                assert np.array_equal(a, c[:, 1] > c[:, 0])
                actions.append(a)
                counts.append(c.astype(int))
                spikes.append(np.unpackbits(z[mode + "_spikes"], axis=-1,
                                            bitorder="little")[:, :, 8:126].astype(np.int8))
        n = min(map(len, actions))
        ids = np.flatnonzero(actions[0][:n] != actions[1][:n])
        assert len(ids) or len(actions[0]) == len(actions[1])
        windows.append(int(ids[0] + 1) if len(ids) else None)
        events.append(first_event([s[:n] for s in spikes]))
        effects.append(counts[1][:n] - counts[0][:n])
    same_event = events[0] is not None and events[0] == events[1]
    # Under fixed replay all windows share input. Compare count effects across
    # histories only for matched first events and windows with no action flip in either.
    diff_without_flip = False
    if mode == "fixed" and same_event:
        n = min(map(len, effects))
        changed = np.any(effects[0][:n] != effects[1][:n], axis=1)
        for h in (0, 1):
            with np.load(truth / f"{key}h{h}d0.npz") as z0, np.load(truth / f"{key}h{h}d1.npz") as z1:
                changed &= z0["fixed_actions"][:n] == z1["fixed_actions"][:n]
        diff_without_flip = bool(changed.any())
    return same_event, windows, diff_without_flip


keys = sorted(f.stem[:-4] for f in truth.glob("*h0d0.npz"))
assert len(keys) == 32 and len(list(truth.glob("*.npz"))) == 128
report = {}
for mode in ("fixed", "closed"):
    dist, detail = Counter(), {}
    examples = []
    for key in keys:
        same, times, spared = history_pair(key, mode)
        if same:
            detail[key] = times
            label = "different" if times[0] != times[1] else str(times[0])
            dist[label] += 1
            if spared:
                examples.append(key)
    report[mode] = dict(first_action_windows=dict(dist), pair_rows=detail)
    if mode == "fixed":
        report[mode]["different_count_effect_with_neither_action_flipped"] = examples

groups = Counter()
seen = set()
with table.open(encoding="utf-8-sig", newline="") as src:
    for row in csv.DictReader(src):
        key = (row["case_id"], row["window"])
        assert key not in seen
        seen.add(key)
        a, b, c, d = (float(row[k]) for k in
                      ("baseline_count0", "baseline_count1", "count0", "count1"))
        changed = (a, b) != (c, d)
        left = (b > a) != (d > c)
        right = (b >= a) != (d >= c)
        assert changed == (row["counts_changed"] == "True")
        assert left == (row["action_changed"] == "True")
        if changed:
            groups[f"left_flip={int(left)},right_flip={int(right)}"] += 1
assert len(seen) == 9600 and sum(groups.values()) == 1199
assert groups["left_flip=0,right_flip=0"] + groups["left_flip=0,right_flip=1"] == 686
report["readout"] = dict(groups)
print(json.dumps(report, indent=2))
