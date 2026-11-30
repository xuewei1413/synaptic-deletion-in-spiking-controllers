"""Matched U0/H2 comparison using sealed H2 cases and native U0 rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from . import weight_fullh2_robustness as native


shared = native.shared
np = native.np
PRIOR = native.ROOT
ROOT = native.STUDY / "results/M1_weight_U0_H2_pair_20261119_v1"
PROTOCOL = native.STUDY / "protocols/M1_weight_U0_H2_pair_20261119.md"
NETS, FIELDS, STARTS = native.NETS, native.FIELDS, native.STARTS
DOSES = ("d0", "d05", "d20")
BOOT_SEED = 629190012


def prepare():
    assert {p.name for p in ROOT.iterdir()} <= {"execution.lock"}
    criteria = native.check_prepared()
    parent_model_file = shared.ROOT / "criteria.json"
    specs = shared.read(parent_model_file)["networks"]
    for net in NETS:
        w = original_weights(specs[str(net)]["unit"])
        assert np.all(np.abs(w[w != 0]) == .60)
    h2_seal = PRIOR / "run_seal.json"
    assert shared.read(h2_seal)["inputs_sha256"] == shared.sha(PRIOR / "prepared.json")
    shared.verify_manifest(h2_seal, "files")
    paths = [Path(__file__).resolve(), PROTOCOL, parent_model_file,
             PRIOR / "prepared.json", PRIOR / "criteria.json", h2_seal]
    paths += [Path(s["unit"]) / "curves.npz" for s in specs.values()]
    shared.write_json(ROOT / "criteria.json", {
        "sealed_utc": shared.now(), "sources": {str(p): shared.sha(p) for p in paths},
        "jobs": criteria["jobs"], "network_specs": specs, "bootstrap_seed": BOOT_SEED,
        "max_u0_logical": len(criteria["jobs"]) * STARTS * len(DOSES),
    })


def check():
    phase = shared.read(ROOT / "criteria.json")
    for name, digest in phase["sources"].items():
        assert shared.sha(Path(name)) == digest, name
    prior = native.check_prepared()
    assert phase["jobs"] == prior["jobs"]
    shared.verify_manifest(PRIOR / "run_seal.json", "files")
    return phase


@lru_cache
def original_weights(unit):
    return shared.load_arrays(Path(unit) / "curves.npz")["w0"]


@lru_cache
def encoder():
    return shared.load_encoder(shared.RC1 / "normalization")


def one_field(job, unit):
    tag = job["tag"]
    starts = shared.read(PRIOR / "inputs" / f"{tag}.json")
    sealed = shared.load_arrays(PRIOR / "inputs" / f"{tag}.npz")
    assert len(starts) == STARTS
    w = original_weights(unit)
    assert np.array_equal(np.sign(w), np.sign(sealed["w"]))
    assert np.all(np.abs(w[w != 0]) == .60)
    arrays, rows = {}, []
    for k, snap in enumerate(starts):
        row = {}
        row["d0"], cp, baseline = native.rollout(w, snap, np.zeros(128), encoder(), True)
        traces = {"d0": baseline}
        for dose in DOSES[1:]:
            if cp is None:
                assert not row["d0"]["success"] and row["d0"]["end"] <= 20
                row[dose] = dict(success=False, end=row["d0"]["end"], executed=False)
                continue
            wd = w.copy()
            edges = sealed[f"{dose}_{k}"]
            wd[tuple(edges.T)] = 0.
            assert np.count_nonzero(w != wd) == len(edges)
            row[dose], _, traces[dose] = native.rollout(wd, *cp, encoder())
            np.testing.assert_array_equal(traces[dose][2][0], baseline[2][20])
        for dose, trace in traces.items():
            for key, val in zip(("actions", "counts", "states"), trace):
                arrays[f"b{k}_{dose}_{key}"] = val
        rows.append(row)
    src = ROOT / "u0_fields"
    archive = src / f"{tag}.npz"
    shared.save_arrays(archive, arrays)
    shared.write_json(src / f"{tag}.json", dict(net=job["net"], field=job["field"],
        rows=rows, array_sha256=shared.sha(archive)))
    return tag


def execute(workers):
    c = check()
    src = ROOT / "u0_fields"
    src.mkdir(exist_ok=True)
    assert not (ROOT / "run_seal.json").exists()
    pending = []
    for j in c["jobs"]:
        receipt = src / f"{j['tag']}.json"
        if receipt.exists():
            assert shared.read(receipt)["array_sha256"] == shared.sha(receipt.with_suffix(".npz"))
        else:
            pending.append(j)
    total = len(c["jobs"])
    done = total - len(pending)
    print(f"Resuming: {done}/{total} U0 fields already complete.", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(one_field, j, c["network_specs"][str(j["net"])]["unit"]) for j in pending]
        for task in as_completed(tasks):
            task.result()
            done += 1
            if done % 8 == 0 or done == total:
                print(f"Completed {done}/{total} U0 fields.", flush=True)
    files = [src / f"{j['tag']}.{ext}" for j in c["jobs"] for ext in ("json", "npz")]
    shared.write_json(ROOT / "run_seal.json", dict(sealed_utc=shared.now(),
        criteria_sha256=shared.sha(ROOT / "criteria.json"),
        files={str(p.relative_to(ROOT)): shared.sha(p) for p in files}))


def review():
    c = check()
    run = ROOT / "run_seal.json"
    assert shared.read(run)["criteria_sha256"] == shared.sha(ROOT / "criteria.json")
    shared.verify_manifest(run, "files")
    shape = (len(NETS), FIELDS, STARTS, 2, len(DOSES))
    success, end, executed = (np.zeros(shape, d) for d in (bool, np.int16, bool))
    for j in c["jobs"]:
        i, f = NETS.index(j["net"]), j["field"]
        for w, folder in enumerate((ROOT / "u0_fields", PRIOR / "fields")):
            r = shared.read(folder / f"{j['tag']}.json")
            assert (r["net"], r["field"]) == (j["net"], f) and len(r["rows"]) == STARTS
            for k, row in enumerate(r["rows"]):
                for d, label in enumerate(DOSES):
                    rec = row[label]
                    success[i, f, k, w, d] = rec["success"]
                    end[i, f, k, w, d] = rec["end"]
                    executed[i, f, k, w, d] = rec["executed"]
    assert np.all(executed[..., 0]) and np.all(~success | executed)
    assert np.array_equal(executed[..., 1], end[..., 0] > 20)
    assert np.array_equal(executed[..., 1], executed[..., 2])
    u, h = success[..., 0, :], success[..., 1, :]
    joint = u[..., 0] & h[..., 0]
    cases = {"n": np.ones(joint.shape, dtype=bool), "joint": joint}
    for label, baseline in zip(("U0", "H2"), (u[..., 0], h[..., 0])):
        cases[label + "_only_base"] = baseline & ~joint
    for d, dose in enumerate(DOSES):
        cases.update({f"U0_{dose}": u[..., d], f"H2_{dose}": h[..., d]})
        if not d:
            continue
        cases.update({
            f"joint_both_{dose}": joint & u[..., d] & h[..., d],
            f"joint_U0_only_{dose}": joint & u[..., d] & ~h[..., d],
            f"joint_H2_only_{dose}": joint & ~u[..., d] & h[..., d],
            f"joint_neither_{dose}": joint & ~u[..., d] & ~h[..., d],
        })
        for w, (label, outcomes) in enumerate(zip(("U0", "H2"), (u, h))):
            cases[f"{label}_kept_{dose}"] = outcomes[..., 0] & outcomes[..., d]
            cases[f"{label}_rescue_{dose}"] = ~outcomes[..., 0] & outcomes[..., d]
            cases[f"{label}_joint_end_{dose}"] = joint * end[..., w, d]

    fields = np.stack(list(cases.values()), axis=-1).sum(axis=2)
    total = dict(zip(cases, map(int, fields.sum(axis=(0, 1)))))
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(FIELDS, size=(10000, len(NETS), FIELDS))
    # Preserve the original parent allocation and all four matched starts per weight field.
    weights = (idx + (np.arange(len(NETS)) * FIELDS)[None, :, None]).reshape(len(idx), -1)
    counts = np.zeros_like(weights)
    np.add.at(counts, (np.arange(len(idx))[:, None], weights), 1)
    sampled = dict(zip(cases, (counts @ fields.reshape(-1, fields.shape[-1])).T))
    points = statistics(total)
    bands = {
        name: np.quantile(valid, [.025, .975]).tolist() if valid.size else None
        for name, vec in statistics(sampled).items()
        for valid in [vec[np.isfinite(vec)]]
    }
    per_parent = {}
    for i, net in enumerate(NETS):
        counts_i = dict(zip(cases, map(int, fields[i].sum(axis=0))))
        per_parent[str(net)] = dict(counts=counts_i, joint_fields=int(joint[i].any(axis=1).sum()))
    shared.write_json(ROOT / "summary.json", dict(counts=total,
        estimates={k: float(v) if np.isfinite(v) else None for k, v in points.items()},
        percentile_95_intervals=bands, by_parent=per_parent,
        joint_fields=int(joint.any(axis=2).sum()), joint_parents=int(joint.any(axis=(1, 2)).sum()),
        executed=executed.sum(axis=(0, 1, 2)).tolist(),
        bootstrap_zero_joint=int((sampled["joint"] == 0).sum()),
        source_seal=shared.sha(run), finished_utc=shared.now()))
    print("Counts:", total, flush=True)


def statistics(counts):
    n, joint = counts["n"], counts["joint"]

    def ratio(num, den):
        return np.asarray(num) / np.where(np.asarray(den) > 0, den, np.nan)

    c = counts
    out = {f"H2_minus_U0_{d}": ratio(c[f"H2_{d}"] - c[f"U0_{d}"], n) for d in DOSES}
    for d in DOSES[1:]:
        diff = c[f"joint_H2_only_{d}"] - c[f"joint_U0_only_{d}"]
        out[f"joint_H2_minus_U0_{d}"] = ratio(diff, joint)
        out[f"full_delete_effect_difference_{d}"] = out[f"H2_minus_U0_{d}"] - out["H2_minus_U0_d0"]
        out[f"joint_H2_minus_U0_end_{d}"] = ratio(c[f"H2_joint_end_{d}"] - c[f"U0_joint_end_{d}"], joint)
        for w in ("U0", "H2"):
            out[f"{w}_rho_{d}"] = ratio(c[f"{w}_kept_{d}"], c[f"{w}_d0"])
            out[f"{w}_joint_rho_{d}"] = ratio(c[f"joint_both_{d}"] + c[f"joint_{w}_only_{d}"], joint)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "review"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.phase == "prepare":
        ROOT.mkdir(exist_ok=True)
    with shared.run_lock(ROOT):
        if args.phase == "run":
            execute(args.workers)
        else:
            {"prepare": prepare, "review": review}[args.phase]()
