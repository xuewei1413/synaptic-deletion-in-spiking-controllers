"""Prediction-first closed-loop pilot on naturally formed weighted histories."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

from .robustness_rc1_core import audit, baseline_run, branchpoint, rollout
from .e1_m1.common import complete_unit, load_encoder, verify_unit, np, gym
from .e0_m1.full_io import run_lock, write_json
from .e2_m1.environment import capture
from .e2_lesion.edits import hh_edges
from .generalization_gf2_run import initial_snapshot, state_hash
from .generalization_gf2_seed_audit import nested_seeds
from .robustness_rc1_guard import edge_signature


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
RC1 = STUDY / "results/M1_robustness_RC1_20261116_v1"
ROOT = STUDY / "results/M1_weight_closed_loop_pilot_20261118_v1"
NETWORKS = tuple(range(261300100, 261300108))
CONFIGS = ("U0", "Uminus", "H1", "H2")
DOSES = ("d0", "d05", "d20")
CAP = len(NETWORKS) * len(CONFIGS) * len(DOSES)
SEEDS = tuple((60218101+i, 60218201+i, 60218301+i) for i in range(len(NETWORKS)))


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save_arrays(path, arrays):
    tmp = path.with_name(f"{path.stem}.{uuid4().hex}.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def unit_record(folder):
    unit = complete_unit(folder)
    assert unit is not None
    return unit / "record.json"


def pin_sources(net_specs, records):
    paths = set(records) | {Path(__file__).resolve(), RC1 / "plan.json", RC1 / "normalization/encoder.json",
                            STUDY / "protocols/M1_weight_closed_loop_pilot_20261118.md"}
    for mod in list(sys.modules.values()):
        name, file = getattr(mod, "__name__", ""), getattr(mod, "__file__", None)
        if name.startswith(("snn_mechanism_study.experiments.", "experiments_v2.")) and file:
            path = Path(file).resolve()
            if path.is_relative_to(PROJECT):
                paths.add(path)
    for spec in net_specs.values():
        paths.update(Path(spec["unit"]) / s for s in ("curves.npz", "completion.json"))
    return {str(path): sha(path) for path in sorted(paths)}


def heterogeneous(w0, seed):
    xi = np.zeros_like(w0)
    rng = np.random.default_rng(seed)
    for sign in (1, -1):
        mask = np.sign(w0) == sign
        x = rng.uniform(-1, 1, mask.sum())
        if len(x) > 1:
            x -= x.mean()
            maximum = np.abs(x).max()
            if maximum:
                xi[mask] = x / maximum
    vals = {"U0": w0, "Uminus": np.sign(w0) * .45,
            "H1": w0 * (1 + .25 * xi), "H2": w0 * (1 + .5 * xi)}
    for name, w in vals.items():
        assert np.array_equal(np.sign(w), np.sign(w0))
        if name.startswith("H"):
            assert np.all((np.abs(w[w != 0]) >= .30) & (np.abs(w[w != 0]) <= .90))
            for sign in (1, -1):
                m = np.sign(w0) == sign
                np.testing.assert_allclose(w[m].sum(), w0[m].sum(), rtol=0, atol=1e-12)
    return vals


def prepare():
    assert not list(ROOT.iterdir()) or {p.name for p in ROOT.iterdir()} == {"execution.lock"}
    plan = read(RC1 / "plan.json")
    records = [unit_record(RC1 / key) for key in (
        "registration", "supplemental_guard_freeze", "supplemental_edge_gate_A", "supplemental_edge_gate_B")]
    reg, legacy, recent_a, recent_b = map(read, records)
    known = set(reg["proposed_seed_values"])
    for name, digest in reg["source_sha256"].items():
        path = Path(name)
        if path.suffix == ".json":
            assert sha(path) == digest, name
            known.update(nested_seeds(read(path)))
    seeds = {s for group in SEEDS for s in group}
    assert len(seeds) == 24 and not seeds & known
    nets = {}
    for n in NETWORKS:
        spec = plan["networks"][str(n)]
        unit = Path(plan["network_root"]) / spec["unit"]
        assert sha(unit / "completion.json") == spec["completion_sha256"]
        verify_unit(unit)
        nets[str(n)] = {"unit": str(unit), "completion_sha256": spec["completion_sha256"]}
    snapshots = [unit_record(p) for phase in ("A", "B")
                 for p in sorted((RC1 / "initial_states" / phase).glob("b[0-9]*"))]
    assert len(snapshots) == 128
    pins = pin_sources(nets, records + snapshots)
    criteria = dict(
        timestamp_utc=now(), configs=CONFIGS, doses=DOSES, max_logical_per_phase=CAP,
        seeds=SEEDS, networks=nets, sources=pins, python=sys.version, numpy=np.__version__,
        gymnasium=gym.__version__, checkpoint=20, end=500,
        label="known parent networks; one new D0 per network; new paired weight field and HH edge sets",
        main="automatic, no changes to retention rules; truth starts only after sealed forecasts",
        comparisons=("whole action sequence", "terminal timing and type", "physical trajectory",
                     "both output spike sequences", "deletion-attributable added failures"),
    )
    write_json(ROOT / "criteria.json", criteria)
    seen_states = set(reg["raw_state_hashes"]) | set(reg["transformed_state_hashes"])
    for p in snapshots:
        r = read(p)
        seen_states.update(state_hash(r[key]) for key in ("snapshot", "raw_native_snapshot"))
    for i, n in enumerate(NETWORKS):
        s = str(n)
        env = gym.make("CartPole-v1")
        try:
            obs, _ = env.reset(seed=SEEDS[i][0])
            raw = capture(env, obs)
        finally:
            env.close()
        snap = initial_snapshot(raw, i, "D0")
        states = {state_hash(raw), state_hash(snap)}
        assert not states & seen_states
        seen_states.update(states)
        net = load_arrays(Path(nets[s]["unit"]) / "curves.npz")
        edges = hh_edges(net["a0"])
        order = np.random.default_rng(SEEDS[i][1]).permutation(len(edges))
        known_edges = set(reg["known_edge_combinations"][s]) | set(legacy["known_edges"][s])
        known_edges.update(recent_a["new_edges"][s])
        known_edges.update(recent_b["new_edges"][s])
        arrays = heterogeneous(net["w0"], SEEDS[i][2])
        signatures = {}
        for dose, fraction in (("d05", .05), ("d20", .20)):
            pairs = edges[np.sort(order[:int(fraction * len(edges))])]
            sig = edge_signature(pairs)
            assert pairs.size and sig not in known_edges
            known_edges.add(sig)
            arrays[dose], signatures[dose] = pairs, sig
        path = ROOT / f"input_{n}.npz"
        save_arrays(path, arrays)
        write_json(ROOT / f"input_{n}.json", dict(snapshot=snap, initial_sha256=state_hash(snap),
                  input_sha256=sha(path), HH_count=len(edges), signatures=signatures))
    write_json(ROOT / "prepared.json", dict(
        criteria_sha256=sha(ROOT / "criteria.json"),
        inputs={f"input_{n}.{ext}": sha(ROOT / f"input_{n}.{ext}")
                for n in NETWORKS for ext in ("json", "npz")}))
    print("Prepared and sealed 8 new starts and 16 new HH deletion sets.", flush=True)


def verify_manifest(p, key):
    for path, digest in read(p)[key].items():
        assert sha(p.parent / path) == digest, path


def verify_prepared():
    p = ROOT / "prepared.json"
    data = read(p)
    assert sha(ROOT / "criteria.json") == data["criteria_sha256"]
    verify_manifest(p, "inputs")
    for path, digest in read(ROOT / "criteria.json")["sources"].items():
        assert sha(Path(path)) == digest, path


def ids():
    return [(n, config, dose) for n in NETWORKS for config in CONFIGS for dose in DOSES]


def stem(n, config, dose):
    return f"n{n}_{config}_{dose}"


def saved(dirpath, tag):
    p = dirpath / f"{tag}.json"
    r = read(p)
    if r["executed"]:
        assert sha(dirpath / f"{tag}.npz") == r["arrays_sha256"]
    return r


def phase(prediction):
    verify_prepared()
    prediction_seal = ROOT / "forecast_seal.json"
    if prediction:
        assert not (ROOT / "truth").exists() and not prediction_seal.exists()
    else:
        assert read(prediction_seal)["logical_count"] == CAP
        verify_manifest(prediction_seal, "files")
    name = "forecasts" if prediction else "truth"
    output = ROOT / name
    output.mkdir(exist_ok=True)
    if not (output / "started.json").exists():
        write_json(output / "started.json", {"started_utc": now(), "prediction": prediction})
    enc = load_encoder(RC1 / "normalization")
    enc_meta = read(RC1 / "normalization/encoder.json")
    for index, (n, config, dose) in enumerate(ids(), 1):
        tag = stem(n, config, dose)
        if (output / f"{tag}.json").exists():
            saved(output, tag)
            continue
        data = load_arrays(ROOT / f"input_{n}.npz")
        snapshot = read(ROOT / f"input_{n}.json")["snapshot"]
        w = data[config]
        base_tag = stem(n, config, "d0")
        if dose == "d0":
            wd = w
            initial = np.zeros(128)
            arrays, metrics = baseline_run(w, snapshot, enc, prediction)
        else:
            base = saved(output, base_tag)
            base_arrays = load_arrays(output / f"{base_tag}.npz")
            checkpoint = branchpoint(snapshot, base_arrays)
            if checkpoint is None:
                write_json(output / f"{tag}.json", dict(executed=False, reason="terminated at or before check",
                           reference=base_tag, end=base["end"], failed=base["failed"]))
                print(f"{name} {index}/{CAP}: {tag} not reached", flush=True)
                continue
            snapshot, initial = checkpoint
            wd = w.copy()
            pairs = data[dose]
            wd[tuple(pairs.T)] = 0.
            assert np.count_nonzero(w != wd) == len(pairs)
            arrays, metrics = rollout(w, wd, snapshot, initial, enc, prediction)
        checked = audit(arrays, w, wd, initial, enc_meta, snapshot, prediction)
        path = output / f"{tag}.npz"
        save_arrays(path, arrays)
        write_json(output / f"{tag}.json", dict(executed=True, start=metrics["start_elapsed_steps"],
                   end=metrics["end_elapsed_steps"], failed=metrics["failed"], completed=metrics["completed"],
                   audit=checked, arrays_sha256=sha(path), saved_utc=now()))
        print(f"{name} {index}/{CAP}: {tag} end={metrics['end_elapsed_steps']}", flush=True)
    rows = [saved(output, stem(*item)) for item in ids()]
    write_json(ROOT / ("forecast_seal.json" if prediction else "truth_seal.json"), dict(
        sealed_utc=now(), logical_count=len(rows), executed=sum(bool(r["executed"]) for r in rows),
        files={str(p.relative_to(ROOT)): sha(p) for p in sorted(output.iterdir())
               if p.name == "started.json" or p.stem in {stem(*item) for item in ids()}}))


def review():
    for name in ("forecast", "truth"):
        verify_manifest(ROOT / f"{name}_seal.json", "files")
    pred_dir, truth_dir = ROOT / "forecasts", ROOT / "truth"
    assert read(ROOT / "forecast_seal.json")["sealed_utc"] < read(truth_dir / "started.json")["started_utc"]
    rows = []
    for n, config, dose in ids():
        tag = stem(n, config, dose)
        p, t = (saved(d, tag) for d in (pred_dir, truth_dir))
        base_p, base_t = (saved(d, stem(n, config, "d0")) for d in (pred_dir, truth_dir))
        row = dict(net=n, config=config, dose=dose, pred_ran=p["executed"], ran=t["executed"],
                   end=t["end"], pred_end=p["end"], failed=t["failed"], pred_failed=p["failed"],
                   background_end=base_t["end"], background_failed=base_t["failed"],
                   truth_added_failure=dose!="d0" and t["executed"] and not base_t["failed"] and t["failed"],
                   pred_added_failure=dose!="d0" and p["executed"] and not base_p["failed"] and p["failed"])
        if t["executed"] and p["executed"]:
            a, b = (load_arrays(d / f"{tag}.npz") for d in (pred_dir, truth_dir))
            span = min(len(a["actions"]), len(b["actions"]))
            ca, cb = a["actions"][:span], b["actions"][:span]
            first = np.flatnonzero(ca != cb)
            # Output neurons are bits 6 and 7 in the final little-endian byte.
            sa, sb = (v["spikes_packed"][..., -1] & 0xc0 for v in (a, b))
            row.update(action_exact=bool(np.array_equal(a["actions"], b["actions"])),
                       output_exact=bool(np.array_equal(sa, sb)),
                       output_count_exact=bool(np.array_equal(a["counts"][:, -2:], b["counts"][:, -2:])),
                       environment_exact=bool(np.array_equal(a["environment_state_after"], b["environment_state_after"])),
                       checkpoint_exact=bool(np.array_equal(a["start_v"][0], b["start_v"][0])
                              and np.array_equal(a["environment_states"][0], b["environment_states"][0])),
                       hidden_pre_max=float(abs(a["threshold_pre"][:span,:,8:126]
                                                - b["threshold_pre"][:span,:,8:126]).max()),
                       action_errors_common=int(len(first)),
                       first_wrong_action=None if not len(first) else t["start"] + int(first[0]) + 1)
        rows.append(row)
    write_json(ROOT / "summary.json", dict(
        finished_utc=now(), cases=rows, prediction_first=True, no_refit=True,
        prediction_seal=sha(ROOT / "forecast_seal.json"), truth_seal=sha(ROOT / "truth_seal.json")))
    for c in CONFIGS:
        baseline = [r for r in rows if r["config"] == c and r["dose"] == "d0"]
        lesions = [r for r in rows if r["config"] == c and r["dose"] != "d0"]
        common = [r for r in lesions if r["ran"] and r["pred_ran"]]
        print(c, "baseline completed", sum(not r["failed"] for r in baseline),
              "reached paired", len(common), "actions exact", sum(r["action_exact"] for r in common),
              "output exact", sum(r["output_exact"] for r in common),
              "terminal exact", sum(r["end"] == r["pred_end"] and r["failed"] == r["pred_failed"] for r in common),
              "lesion added failures", sum(r["truth_added_failure"] for r in common), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "forecast", "truth", "review"))
    args = parser.parse_args()
    if args.phase == "prepare":
        ROOT.mkdir(exist_ok=True)
    with run_lock(ROOT):
        {"prepare": prepare, "forecast": lambda: phase(True),
         "truth": lambda: phase(False), "review": review}[args.phase]()
