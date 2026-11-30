"""Read sealed RC1 A trajectories only. No dynamics or predictor imports."""
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2] / "results/M1_robustness_RC1_20261116_v1"
DOSES = [0, 1, 5, 10, 20]


def verified(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch: {path}")
    return data


def gate(name):
    path, = (ROOT / name).glob("attempt_*/record.json")
    seal = json.loads(path.with_name("completion.json").read_bytes())
    return json.loads(verified(path, seal["files"]["record.json"]))["records"]


def archive(entry, row):
    unit = ROOT / entry["unit"]
    seal = json.loads(verified(unit / "completion.json", entry["completion_sha256"]))
    record = json.loads(verified(unit / "record.json", seal["files"]["record.json"]))
    assert record["id"] == row["id"] and record["category"] == "primary"
    assert not record["alias"] and record["metrics"]["start_elapsed_steps"] == 20
    assert record["metrics"]["steps"] == row["steps"]
    return np.load(io.BytesIO(verified(unit / "curves.npz", seal["files"]["curves.npz"])))


def audit(job):
    row, truth, fentry, tentry = job
    n = row["steps"]
    with archive(fentry, row) as f, archive(tentry, truth) as t:
        action_match = np.array_equal(f["actions"], t["actions"]) and np.array_equal(
            f["elapsed_steps"], t["elapsed_steps"])
        assert np.array_equal(f["elapsed_steps"], np.arange(20, 20+n))
        u, ref = f["threshold_pre"], f["rc_reference_pre"]
        assert u.shape == ref.shape == (n, 20, 128)
        assert np.isfinite(u).all() and np.isfinite(ref).all()
        u, ref = u[..., 8:126], ref[..., 8:126]
        kept = f["rc_core_packed"] | f["rc_memory_packed"] | f["rc_guard_packed"]
        kept = np.unpackbits(kept, axis=-1, bitorder="little")[..., 8:126]
        diff = np.abs(np.where(u >= .4, 0., u) - np.where(ref >= .4, 0., ref))
        # Only the last internal step of the episode has no successor.
        worst = np.where(kept, 0., diff).max(axis=-1).ravel()[:-1]
        return dict(id=row["id"], network=row["network_seed"], base=row["base_index"],
                    deletion_percent=DOSES[row["dose_index"]], eligible_steps=worst.size,
                    omitted_gt0=int((worst > 0).sum()),
                    omitted_gt1e12neg=int((worst > 1e-12).sum()),
                    max_omitted=float(worst.max()), actions_match=int(action_match))


def summary(rows, key):
    active = [r for r in rows if r[key]]
    shares = [r[key] / r["eligible_steps"] for r in rows]
    return dict(n=len(rows), affected=len(active), correct=sum(r["actions_match"] for r in active),
                all_correct=sum(r["actions_match"] for r in rows),
                steps=sum(r["eligible_steps"] for r in rows), affected_steps=sum(r[key] for r in rows),
                fraction_q25_median_q75=np.quantile(shares, [.25, .50, .75]).tolist())


def main():
    p, t = gate("prediction_gate"), gate("truth_gate")
    rows = json.loads((ROOT / "A_forecast_rows.json").read_bytes())
    truth = {r["id"]: r for r in json.loads((ROOT / "A_truth_rows.json").read_bytes())}
    assert len(rows) == len({r["id"] for r in rows}) == len(truth) == 2560
    jobs = []
    for r in rows:
        if r["dose_index"] == 0:
            continue
        assert r["delivered"] and truth[r["id"]]["delivered"] and r["block"] == "A"
        k = r["id"] + "__primary__full"
        jobs.append((r, truth[r["id"]], p[k], t[k]))
    assert len(jobs) == 2048
    with ThreadPoolExecutor(6) as pool:
        result = []
        for i, answer in enumerate(pool.map(audit, jobs), 1):
            result.append(answer)
            if i % 256 == 0:
                print(i, flush=True)
    with (OUT / "trajectories.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    stats = {}
    for dose in [None, *DOSES[1:]]:
        group = result if dose is None else [r for r in result if r["deletion_percent"] == dose]
        stats[str(dose or "all")] = {k: summary(group, k) for k in ["omitted_gt0", "omitted_gt1e12neg"]}
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats["all"]))


if __name__ == "__main__":
    main()
