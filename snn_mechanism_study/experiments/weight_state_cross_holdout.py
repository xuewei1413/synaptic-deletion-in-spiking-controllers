"""Prospective weight/state cross on separately registered H2 draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import weight_state_cross as x


s, np = x.s, x.np
DEVELOPMENT = x.ROOT
ROOT = x.pair.native.STUDY / "results/M1_weight_state_cross_holdout_20261119_v1"
PROTOCOL = x.pair.native.STUDY / "protocols/M1_weight_state_cross_holdout_20261119.md"
FORMULA = x.pair.native.STUDY / "whitepaper/prediction_formula_weights_v3_zh.md"


def make_candidates():
    assert {p.name for p in ROOT.iterdir()} <= {"execution.lock"}
    dev = x.check()
    assert len(dev["cases"]) == len(x.pair.NETS)
    prior = x.pair.check()
    known = {n: set() for n in x.pair.NETS}
    init = set()
    old_w = {n: [] for n in x.pair.NETS}
    seeds = {seed for j in prior["jobs"] for seed in
             (j["weight_seed"], *j["initial_seeds"], *j["edge_seeds"])}
    for j in prior["jobs"]:
        stem = x.pair.PRIOR/"inputs"/j["tag"]
        a = s.load_arrays(stem.with_suffix(".npz"))
        old_w[j["net"]].append(a["w"])
        known[j["net"]].update(s.edge_signature(a[f"{dose}_{k}"])
                               for k in range(x.pair.STARTS) for dose in ("d05","d20"))
        init.update(s.state_hash(v) for v in s.read(stem.with_suffix(".json")))
    registry = s.read(s.unit_record(s.RC1/"registration"))
    seeds.update(registry["proposed_seed_values"])
    init.update(registry["raw_state_hashes"])
    init.update(registry["transformed_state_hashes"])
    older = [s.read(s.unit_record(s.RC1/key)) for key in
             ("supplemental_guard_freeze","supplemental_edge_gate_A","supplemental_edge_gate_B")]
    for n in x.pair.NETS:
        key = str(n)
        known[n].update(registry["known_edge_combinations"][key])
        known[n].update(older[0]["known_edges"][key])
        for a in older[1:]:
            known[n].update(a["new_edges"][key])
    for phase in ("A","B"):
        for path in (s.RC1/"initial_states"/phase).glob("b[0-9]*"):
            old = s.read(s.unit_record(path))
            init.update(s.state_hash(old[k]) for k in ("snapshot", "raw_native_snapshot"))
    viable = x.pair.native.STUDY/"results/M1_weight_fullH2_viable_20261119_v1"
    interface = x.pair.native.STUDY/"results/M1_weight_interface_holdout_20261119_v1"
    for root in (s.ROOT, interface, viable):
        for path in root.glob("input_*.json"):
            r = s.read(path)
            parent = r.get("parent", int(path.stem.split("_")[1]))
            known[parent].update(r["signatures"].values())
            init.update(r.get("state_sha256",[]))
            init.update(r[k] for k in ("initial_sha256","raw_initial_sha256") if k in r)
    for rows in s.read(viable/"screen_inputs.json").values():
        init.update(k for r in rows for k in r["hashes"])
    screen = s.read(viable/"screen_criteria.json")["seeds"]
    for row in screen.values():
        for seq in row.values():
            seeds.update(seq)
    paths = [Path(__file__).resolve(), FORMULA, PROTOCOL, DEVELOPMENT/"prepared.json",
             DEVELOPMENT/"forecast_seal.json", DEVELOPMENT/"truth_seal.json", x.pair.PRIOR/"prepared.json"]
    pins = dict(dev["sources"])
    pins.update(s.pin_sources(prior["network_specs"],paths))
    out = ROOT/"candidates"
    out.mkdir()
    registration = []
    for i,n in enumerate(x.pair.NETS):
        w0 = x.pair.original_weights(prior["network_specs"][str(n)]["unit"])
        edges = s.hh_edges((w0!=0).astype(np.uint8))
        for historical in (s.ROOT,interface):
            old_w[n].append(s.load_arrays(historical/f"input_{n}.npz")["H2"])
        old_w[n].extend(s.heterogeneous(w0,z)["H2"] for z in screen[str(n)]["fields"])
        for j in range(4):
            cid = n*10+j
            base = 632910000+i*1000+j*10
            ws, ss, es = base, base+1, base+2
            assert not {ws,ss,es}&seeds
            seeds.update((ws,ss,es))
            w = s.heterogeneous(w0,ws)["H2"]
            assert not any(np.array_equal(w,v) for v in old_w[n])
            old_w[n].append(w)
            env = s.gym.make("CartPole-v1")
            try:
                obs,_ = env.reset(seed=ss)
                snap = s.capture(env,obs)
            finally:
                env.close()
            h = s.state_hash(snap)
            assert h not in init
            init.add(h)
            ed = edges[np.sort(np.random.default_rng(es).permutation(len(edges))[:len(edges)//20])]
            sig = s.edge_signature(ed)
            assert sig not in known[n] and len(ed)
            known[n].add(sig)
            registration.append(dict(net=cid,parent=n,index=j,weight_seed=ws,initial_seed=ss,edge_seed=es,
                                     initial_hash=h,edge_hash=sig))
            s.save_arrays(out/f"candidate_{cid}.npz",dict(weights=np.stack((w0,w)),edges=ed))
            s.write_json(out/f"candidate_{cid}.json",snap)
    s.write_json(ROOT/"registration.json",dict(candidates=registration,sources=pins,registered_utc=s.now()))
    files = [ROOT/"registration.json",*sorted(out.iterdir())]
    s.write_json(ROOT/"registration_seal.json",dict(files={str(p.relative_to(ROOT)):s.sha(p) for p in files}))
    print("Registered", len(registration), "fresh candidates.", flush=True)


def prefix(w,snap):
    env,obs = x.clone(snap)
    v = np.zeros(128)
    try:
        for step in range(1,21):
            action,_,v,_ = x.window(w,x.pair.encoder(),v,obs)
            obs,_,failed,truncated,_ = env.step(action)
            if failed or truncated:
                return step,None,None
        return None,s.capture(env,obs),v
    finally:
        env.close()


def future_input(w,snap,v):
    env,obs = x.clone(snap)
    actor = x.AutomaticMemory(w,w,v,"automatic")
    fixed = []
    steps = 0
    try:
        for steps in range(1,11):
            fixed.append(obs.copy())
            a,_,_ = actor.forward(x.pair.encoder().encode(obs)/5.)
            obs,_,failed,truncated,_ = env.step(a)
            if failed or truncated:
                break
    finally:
        env.close()
    fixed.extend(fixed[-1].copy() for _ in range(10-len(fixed)))
    return np.array(fixed),10-steps


def prepare():
    s.verify_manifest(ROOT/"registration_seal.json","files")
    assert not (ROOT/"prepared.json").exists()
    reg = s.read(ROOT/"registration.json")
    for f,h in reg["sources"].items():
        assert s.sha(Path(f))==h
    selected, screen = [], []
    for c in reg["candidates"]:
        cid = c["net"]
        src = ROOT/"candidates"/f"candidate_{cid}"
        ip = s.load_arrays(src.with_suffix(".npz"))
        start = s.read(src.with_suffix(".json"))
        eq,het = (prefix(w,start) for w in ip["weights"])
        eligible = eq[0] is None and het[0] is None
        use = eligible and sum(k["parent"]==c["parent"] for k in selected)<2
        screen.append(dict(**c, eligible=eligible, selected=use, pre20_stop=[eq[0],het[0]]))
        if not use:
            continue
        assert np.array_equal(np.sign(ip["weights"][0]),np.sign(ip["weights"][1]))
        st = np.stack((eq[2],eq[2]))
        st[1,x.HIDDEN] = het[2][x.HIDDEN]
        fixed, pad = future_input(ip["weights"][0],eq[1],eq[2])
        s.save_arrays(ROOT/f"input_{cid}.npz",dict(**ip,voltages=st,fixed=fixed))
        s.write_json(ROOT/f"input_{cid}.json",eq[1])
        selected.append(dict(**c,fixed_padding_windows=pad))
    assert selected
    s.write_json(ROOT/"screen.json",screen)
    s.write_json(ROOT/"criteria.json",dict(cases=selected,max_each=256,fixed_windows=10,
        sources=dict(reg["sources"],**{str(ROOT/"registration_seal.json"):s.sha(ROOT/"registration_seal.json")}),
        sealed_utc=s.now()))
    files = [ROOT/"criteria.json",ROOT/"screen.json",*sorted(ROOT.glob("input_*"))]
    s.write_json(ROOT/"prepared.json",dict(files={p.name:s.sha(p) for p in files},sealed_utc=s.now()))
    print("Selected",len(selected),"out of",len(screen),"registered; eligible",sum(z["eligible"] for z in screen),flush=True)


def worker(cid,arm,phase):
    x.ROOT = ROOT
    return x.task(cid,arm,phase)


def execute(phase,workers):
    assert x.ROOT == ROOT
    criteria = x.check()
    seal = ROOT/(phase+"_seal.json")
    assert not seal.exists()
    previous = ROOT/"forecast_seal.json"
    if phase=="truth":
        s.verify_manifest(previous,"files")
        assert s.read(previous)["prepared_sha256"]==s.sha(ROOT/"prepared.json")
    else:
        assert not (ROOT/"truth").exists()
    folder = ROOT/phase
    folder.mkdir(exist_ok=True)
    arms = [(c["net"],arm) for c in criteria["cases"] for arm in x.ARMS]
    pending = []
    for cid,arm in arms:
        p = folder/(x.name(cid,arm)+".json")
        if p.exists():
            assert s.read(p)["array_sha256"]==s.sha(p.with_suffix(".npz"))
        else:
            pending.append((cid,arm))
    done = len(arms)-len(pending)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut = [pool.submit(worker,cid,arm,phase) for cid,arm in pending]
        for future in as_completed(fut):
            future.result()
            done += 1
            if done%8==0 or done==len(arms):
                print(f"{phase}: {done}/{len(arms)} paired modes.",flush=True)
    files = [folder/(x.name(cid,arm)+"."+ext) for cid,arm in arms for ext in ("npz","json")]
    s.write_json(seal,dict(files={str(f.relative_to(ROOT)):s.sha(f) for f in files},
        prepared_sha256=s.sha(ROOT/"prepared.json"),sealed_utc=s.now(),
        forecast_sha256=s.sha(previous) if phase=="truth" else None))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("register","prepare","forecast","truth","review"))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    if args.phase=="register":
        ROOT.mkdir(exist_ok=True)
    with s.run_lock(ROOT):
        if args.phase=="register":
            make_candidates()
        elif args.phase=="prepare":
            prepare()
        else:
            x.ROOT = ROOT
            if args.phase=="review":
                x.review()
            else:
                execute(args.phase,args.workers)
