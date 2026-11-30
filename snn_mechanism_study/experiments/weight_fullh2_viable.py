"""Separate H2 viability screening from sealed closed-loop evaluation."""

import argparse
from pathlib import Path

from . import weight_closed_loop_pilot as run
from .e2_m1.environment import clone
from .e1_m1.dynamics import window


PRIOR = run.ROOT
INTERFACE = run.STUDY / "results/M1_weight_interface_holdout_20261119_v1"
ROOT = run.STUDY / "results/M1_weight_fullH2_viable_20261119_v1"
PROTOCOL = run.STUDY / "protocols/M1_weight_fullH2_viable_20261119.md"
NETS = run.NETWORKS
FIELDS = 24


def receipt():
    return ROOT / "selection_seal.json"


def seasons(i):
    return dict(screen=[60219401 + 10*i + j for j in range(2)],
                holdout=[60219601 + 10*i + j for j in range(2)],
                edge=[60219801 + 10*i + j for j in range(2)],
                fields=[626190000 + 100*i + j for j in range(FIELDS)])


def fresh_snapshot(seed, stratum, old_states):
    env = run.gym.make("CartPole-v1")
    try:
        obs, _ = env.reset(seed=seed)
        raw = run.capture(env, obs)
    finally:
        env.close()
    snap = run.initial_snapshot(raw, stratum, "D0")
    hashes = {run.state_hash(raw), run.state_hash(snap)}
    assert not hashes & old_states
    old_states.update(hashes)
    return snap, sorted(hashes)


def prepare_screen():
    assert {p.name for p in ROOT.iterdir()} <= {"execution.lock"}
    prior = run.read(PRIOR / "criteria.json")
    paths = [run.unit_record(run.RC1 / part) for part in (
        "registration", "supplemental_guard_freeze", "supplemental_edge_gate_A", "supplemental_edge_gate_B")]
    reg = run.read(paths[0])
    known_seeds = set(reg["proposed_seed_values"])
    for name, digest in reg["source_sha256"].items():
        path = Path(name)
        if path.suffix == ".json":
            assert run.sha(path) == digest
            known_seeds.update(run.nested_seeds(run.read(path)))
    known_states = set(reg["raw_state_hashes"]) | set(reg["transformed_state_hashes"])
    for phase in ("A", "B"):
        initial_files = [run.unit_record(p) for p in
                         sorted((run.RC1 / "initial_states" / phase).glob("b[0-9]*"))]
        assert len(initial_files) == 64
        paths.extend(initial_files)
        for path in initial_files:
            raw = run.read(path)
            known_states.update(run.state_hash(raw[k]) for k in ("snapshot", "raw_native_snapshot"))
    for root in (PRIOR, INTERFACE):
        assert run.sha(root / "criteria.json") == run.read(root / "prepared.json")["criteria_sha256"]
        run.verify_manifest(root / "prepared.json", "inputs")
        paths.extend((root / "criteria.json", root / "prepared.json"))
        known_seeds.update(v for group in run.read(root / "criteria.json")["seeds"] for v in group)
        for n in NETS:
            path = root / f"input_{n}.json"
            raw = run.read(path)
            known_states.add(raw["initial_sha256"])
            if "raw_initial_sha256" in raw:
                known_states.add(raw["raw_initial_sha256"])
            paths.append(path)
    seasonal = {str(n): seasons(i) for i, n in enumerate(NETS)}
    planned = [v for net_seeds in seasonal.values() for group in net_seeds.values() for v in group]
    assert len(planned) == len(set(planned)) == len(NETS)*(FIELDS+6)
    assert not known_seeds & set(planned)
    sources = run.pin_sources(prior["networks"], paths + [Path(__file__).resolve(), PROTOCOL])
    run.write_json(ROOT / "screen_criteria.json", dict(
        sealed_utc=run.now(), sources=sources, networks=prior["networks"], seeds=seasonal,
        old_state_sha256=sorted(known_states), registration_records=[str(p) for p in paths[:4]],
        max_unlesioned_screen_rollouts=len(NETS)*FIELDS*2, max_logical_holdout=48,
        field_count_per_network=FIELDS, selection="maximum completions (at least one); tie: lower field index",
    ))
    snapshots = {}
    for i, n in enumerate(NETS):
        snapshots[str(n)] = [
            dict(snapshot=snap, hashes=hashes) for j, seed in enumerate(seasonal[str(n)]["screen"])
            for snap, hashes in [fresh_snapshot(seed, (i+3*j) % 8, known_states)]
        ]
    run.write_json(ROOT / "screen_inputs.json", snapshots)
    run.write_json(ROOT / "screen_inputs_seal.json", dict(
        files={k: run.sha(ROOT/k) for k in ("screen_criteria.json", "screen_inputs.json")}))


def completion(w, snap, enc):
    env, obs = clone(snap)
    v = run.np.zeros(128)
    try:
        for step in range(1, 501):
            act, _, v, _ = window(w, enc, v, obs)
            obs, _, failed, truncated, _ = env.step(act)
            if failed or truncated:
                return dict(steps=step, failed=bool(failed), completed=bool(step == 500 and not failed))
    finally:
        env.close()
    raise AssertionError("Original 500-step horizon did not terminate")


def verify_screen():
    run.verify_manifest(ROOT / "screen_inputs_seal.json", "files")
    criteria = run.read(ROOT / "screen_criteria.json")
    for path, digest in criteria["sources"].items():
        assert run.sha(Path(path)) == digest, path
    return criteria


def screen():
    criteria = verify_screen()
    assert not receipt().exists() and not (ROOT/"forecasts").exists() and not (ROOT/"truth").exists()
    snaps = run.read(ROOT / "screen_inputs.json")
    enc = run.load_encoder(run.RC1 / "normalization")
    directory = ROOT / "screen"
    directory.mkdir(exist_ok=True)
    winners, counts, files = {}, {}, {}
    for n in NETS:
        s = str(n)
        w0 = run.load_arrays(Path(criteria["networks"][s]["unit"]) / "curves.npz")["w0"]
        rows = []
        for j, seed in enumerate(criteria["seeds"][s]["fields"]):
            path = directory / f"n{n}_f{j:02d}.json"
            if not path.exists():
                w = run.heterogeneous(w0, seed)["H2"]
                assert (w[:126,:8] != w0[:126,:8]).any()
                assert (w[8:126,8:126] != w0[8:126,8:126]).any()
                assert (w[126:,8:126] != w0[126:,8:126]).any()
                episodes = [completion(w, case["snapshot"], enc) for case in snaps[s]]
                run.write_json(path, dict(net=n, field=j, seed=seed, episodes=episodes,
                               successes=sum(x["completed"] for x in episodes)))
            value = run.read(path)
            assert (value["net"], value["field"], value["seed"]) == (n, j, seed)
            assert value["successes"] == sum(x["completed"] for x in value["episodes"])
            rows.append(value)
            files[str(path.relative_to(ROOT))] = run.sha(path)
        eligible = sorted((r for r in rows if r["successes"]), key=lambda r: (-r["successes"], r["field"]))
        counts[s] = dict(qualified=len(eligible), both=sum(r["successes"]==2 for r in eligible))
        if eligible:
            winners[s] = eligible[0]
        print(n, "screened", len(rows), "eligible", len(eligible),
              "selected", winners.get(s,{}).get("field"), flush=True)
    run.write_json(receipt(), dict(
        sealed_utc=run.now(), screen_arrays_seal_sha256=run.sha(ROOT/"screen_inputs_seal.json"),
        files=files, winners=winners, counts=counts, total_fields=len(files), screen_rollouts=2*len(files)))


def verify_selection():
    criteria = verify_screen()
    selected = run.read(receipt())
    assert selected["screen_arrays_seal_sha256"] == run.sha(ROOT/"screen_inputs_seal.json")
    run.verify_manifest(receipt(), "files")
    assert selected["total_fields"] == len(NETS)*FIELDS
    return criteria, selected


def holdout():
    criteria, selected = verify_selection()
    assert not (ROOT/"criteria.json").exists() and selected["winners"]
    np = run.np
    reg, legacy, a, b = (run.read(Path(p)) for p in criteria["registration_records"])
    prior = run.read(ROOT/"screen_inputs.json")
    old_states = set(criteria["old_state_sha256"])
    old_states.update(h for cases in prior.values() for case in cases for h in case["hashes"])
    frozen = dict(criteria["sources"])
    for p in (ROOT/"screen_criteria.json", ROOT/"screen_inputs_seal.json", receipt()):
        frozen[str(p)] = run.sha(p)
    cases = {}
    for i, n in enumerate(NETS):
        s = str(n)
        if s not in selected["winners"]:
            continue
        w0_path = Path(criteria["networks"][s]["unit"]) / "curves.npz"
        net = run.load_arrays(w0_path)
        w = run.heterogeneous(net["w0"], selected["winners"][s]["seed"])["H2"]
        edges = run.hh_edges(net["a0"])
        known = set(reg["known_edge_combinations"][s]) | set(legacy["known_edges"][s])
        known.update(a["new_edges"][s] + b["new_edges"][s])
        for root in (PRIOR, INTERFACE):
            known.update(run.read(root/f"input_{n}.json")["signatures"].values())
        for j, (seed, edge_seed) in enumerate(zip(criteria["seeds"][s]["holdout"], criteria["seeds"][s]["edge"])):
            cid = n*10+j
            snap, hashes = fresh_snapshot(seed, (i+3*j+1) % 8, old_states)
            order = np.random.default_rng(edge_seed).permutation(len(edges))
            data, signatures = {"H2": w}, {}
            for dose, f in (("d05", .05), ("d20", .20)):
                chosen = edges[np.sort(order[:int(len(edges)*f)])]
                sig = run.edge_signature(chosen)
                assert chosen.size and sig not in known
                known.add(sig)
                data[dose], signatures[dose] = chosen, sig
            path = ROOT/f"input_{cid}.npz"
            run.save_arrays(path, data)
            run.write_json(ROOT/f"input_{cid}.json", dict(
                snapshot=snap, state_sha256=hashes, input_sha256=run.sha(path), signatures=signatures,
                parent=n, holdout_index=j, field=selected["winners"][s]["field"]))
            cases[str(cid)] = dict(parent=n, holdout_index=j)
    run.write_json(ROOT/"criteria.json", dict(
        sources=frozen, cases=cases, prediction_first_for_heldout=True, no_refit=True,
        logical_count=3*len(cases), selection_sha256=run.sha(receipt())))
    run.write_json(ROOT/"prepared.json", dict(
        criteria_sha256=run.sha(ROOT/"criteria.json"),
        inputs={f"input_{c}.{e}": run.sha(ROOT/f"input_{c}.{e}") for c in cases for e in ("npz","json")}))
    print("Holdout cases", cases, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "screen", "holdout", "forecast", "truth", "review"))
    args = parser.parse_args()
    if args.phase == "prepare":
        ROOT.mkdir(exist_ok=True)
    with run.run_lock(ROOT):
        if args.phase in ("prepare", "screen", "holdout"):
            {"prepare": prepare_screen, "screen": screen, "holdout": holdout}[args.phase]()
        else:
            run.ROOT = ROOT
            run.NETWORKS = tuple(map(int, run.read(ROOT/"criteria.json")["cases"]))
            run.CONFIGS = ("H2",)
            run.CAP = len(run.NETWORKS)*len(run.DOSES)
            if args.phase == "review":
                run.verify_prepared()
                run.review()
            else:
                run.phase(prediction=(args.phase=="forecast"))


if __name__ == "__main__":
    main()
