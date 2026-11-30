"""Read RC1 B truth only; print per-network, per-dose matched action counts."""

import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "results/M1_robustness_RC1_20261116_v1"


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def trace(row, start):
    paths = list((ROOT / "truth" / row["id"]).glob("*/curves.npz"))
    assert len(paths) == 1 and (paths[0].parent / "completion.json").is_file(), row["id"]
    with np.load(paths[0], allow_pickle=False) as f:
        t, a, term, trunc = (f[k] for k in ("elapsed_steps", "actions", "terminated", "truncated"))
        assert len(t) == len(a) == len(term) == len(trunc) == row["steps"]
        assert np.array_equal(t, np.arange(start, start + len(t)))
        assert not np.any(term[:-1] | trunc[:-1])
        assert bool(term[-1]) == row["failed"]
        assert bool(trunc[-1] and not term[-1] and t[-1] == 499) == row["completed"]
        assert row["completed"] != row["failed"]
        return t, a


def main():
    records = read_json("B_truth_rows.json")
    scores = read_json("B_truth_scores.json")
    rows = {(r["network_seed"], r["base_index"], r["dose_index"]): r for r in records}
    assert len(rows) == len(records)
    assert scores["fractions"] == [0.01, 0.05, 0.1, 0.2]
    result = []
    for i, network in enumerate(scores["network_seeds"]):
        bins = [Counter() for _ in scores["fractions"]]
        for b in range(scores["count_each"]):
            base = rows[network, b, 0]
            if not base["completed"]:
                continue
            t0, a0 = trace(base, 0)
            for d, c in enumerate(bins, 1):
                r = rows[network, b, d]
                assert r["baseline_id"] == base["id"] and r["delivered"]
                t, a = trace(r, 20)
                idx = np.searchsorted(t0, t)
                assert np.array_equal(t0[idx], t)
                changed = bool(np.any(a0[idx] != a))
                assert changed or r["completed"], r["id"]
                c.update(N=1, D=int(changed), K=int(changed and r["completed"]), S=int(r["completed"]))
        for d, c in enumerate(bins):
            assert c["S"] == c["N"] - c["D"] + c["K"]
            assert np.isclose(c["S"] / c["N"], scores["rho"][i][d], rtol=0, atol=1e-12)
            result.append([network, scores["fractions"][d], c["N"], c["D"], c["K"], c["S"]])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
