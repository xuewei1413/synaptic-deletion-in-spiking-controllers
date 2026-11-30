"""Prepare a separate evidence set and reuse the frozen closed-loop phase runner."""

import argparse
from pathlib import Path

from . import weight_closed_loop_pilot as runner


PRIOR = runner.ROOT
ROOT = runner.STUDY / "results/M1_weight_interface_holdout_20261119_v1"
PROTOCOL = runner.STUDY / "protocols/M1_weight_interface_holdout_20261119.md"
CONFIGS = ("H1", "H2", "H2HH")
SEEDS = tuple((60219101+i, 60219201+i, 60219301+i) for i in range(len(runner.NETWORKS)))


def prepare():
    assert {p.name for p in ROOT.iterdir()} <= {"execution.lock"}
    prior = runner.read(PRIOR / "criteria.json")
    past_inputs = [PRIOR / f"input_{n}.json" for n in runner.NETWORKS]
    prior_seal = runner.read(PRIOR / "prepared.json")
    assert runner.sha(PRIOR / "criteria.json") == prior_seal["criteria_sha256"]
    runner.verify_manifest(PRIOR / "prepared.json", "inputs")
    for path, digest in prior["sources"].items():
        assert runner.sha(Path(path)) == digest, path

    paths = [runner.unit_record(runner.RC1 / key) for key in (
        "registration", "supplemental_guard_freeze", "supplemental_edge_gate_A", "supplemental_edge_gate_B")]
    reg, legacy, a, b = map(runner.read, paths)
    known = set(reg["proposed_seed_values"]) | {v for group in prior["seeds"] for v in group}
    for name, digest in reg["source_sha256"].items():
        p = Path(name)
        if p.suffix == ".json":
            assert runner.sha(p) == digest
            known.update(runner.nested_seeds(runner.read(p)))
    seeds = {v for group in SEEDS for v in group}
    assert len(seeds) == 24 and not seeds & known
    old_states = set(reg["raw_state_hashes"]) | set(reg["transformed_state_hashes"])
    old_states.update(runner.read(p)["initial_sha256"] for p in past_inputs)
    rc1_initials = [runner.unit_record(p) for block in ("A", "B")
                    for p in sorted((runner.RC1 / "initial_states" / block).glob("b[0-9]*"))]
    for p in rc1_initials:
        old = runner.read(p)
        old_states.update(runner.state_hash(old[key]) for key in ("snapshot", "raw_native_snapshot"))
    pins = runner.pin_sources(prior["networks"], paths + rc1_initials + past_inputs + [
        Path(__file__).resolve(), PROTOCOL, PRIOR / "criteria.json", PRIOR / "prepared.json"])
    runner.write_json(ROOT / "criteria.json", dict(
        timestamp_utc=runner.now(), configs=CONFIGS, doses=runner.DOSES,
        max_logical_per_phase=runner.CAP, seeds=SEEDS, networks=prior["networks"], sources=pins,
        checkpoint=20, end=500, prediction_first=True, no_refit=True,
        label="global H1, global H2, and the same H2 within hidden-to-hidden connections only",
    ))
    np = runner.np
    for i, n in enumerate(runner.NETWORKS):
        s = str(n)
        initial_seed, lesion_seed, weight_seed = SEEDS[i]
        old = runner.read(PRIOR / f"input_{n}.json")
        env = runner.gym.make("CartPole-v1")
        try:
            obs, _ = env.reset(seed=initial_seed)
            raw = runner.capture(env, obs)
        finally:
            env.close()
        snap = runner.initial_snapshot(raw, i, "D0")
        state_ids = {runner.state_hash(x) for x in (snap, raw)}
        assert not (state_ids & old_states)
        old_states.update(state_ids)

        net = runner.load_arrays(Path(prior["networks"][s]["unit"]) / "curves.npz")
        w0 = net["w0"]
        previous_fields = runner.load_arrays(PRIOR / f"input_{n}.npz")
        all_fields = runner.heterogeneous(w0, weight_seed)
        matrices = {name: all_fields[name] for name in ("H1", "H2")}
        assert all(not np.array_equal(w, previous_fields[name]) for name, w in matrices.items())
        hh_only = w0.copy()
        hh_only[8:126, 8:126] = matrices["H2"][8:126, 8:126]
        assert np.array_equal(np.sign(hh_only), np.sign(w0))
        assert not np.array_equal(hh_only, matrices["H2"]) and not np.array_equal(hh_only, w0)
        matrices["H2HH"] = hh_only

        edges = runner.hh_edges(net["a0"])
        order = np.random.default_rng(lesion_seed).permutation(len(edges))
        known_edges = set(reg["known_edge_combinations"][s]) | set(legacy["known_edges"][s])
        known_edges.update(a["new_edges"][s] + b["new_edges"][s])
        known_edges.update(old["signatures"].values())
        signatures = {}
        for tag, fraction in (("d05", .05), ("d20", .20)):
            pairs = edges[np.sort(order[:int(fraction * len(edges))])]
            sig = runner.edge_signature(pairs)
            assert pairs.size and sig not in known_edges
            known_edges.add(sig)
            matrices[tag], signatures[tag] = pairs, sig
        binary = ROOT / f"input_{n}.npz"
        runner.save_arrays(binary, matrices)
        runner.write_json(ROOT / f"input_{n}.json", dict(
            snapshot=snap, initial_sha256=runner.state_hash(snap),
            raw_initial_sha256=runner.state_hash(raw), input_sha256=runner.sha(binary),
            HH_count=len(edges), signatures=signatures))
    runner.write_json(ROOT / "prepared.json", dict(
        criteria_sha256=runner.sha(ROOT / "criteria.json"),
        inputs={f"input_{n}.{ext}": runner.sha(ROOT / f"input_{n}.{ext}")
                for n in runner.NETWORKS for ext in ("json", "npz")}))
    print("Sealed 8 starts, 8 new weight fields and 16 new deletion sets.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "forecast", "truth", "review"))
    args = parser.parse_args()
    runner.ROOT = ROOT
    runner.CONFIGS = CONFIGS
    runner.CAP = len(runner.NETWORKS) * len(CONFIGS) * len(runner.DOSES)
    if args.phase == "prepare":
        ROOT.mkdir(exist_ok=True)
    with runner.run_lock(ROOT):
        if args.phase == "prepare":
            prepare()
        elif args.phase == "review":
            runner.verify_prepared()
            runner.review()
        else:
            runner.phase(prediction=(args.phase == "forecast"))


if __name__ == "__main__":
    main()
