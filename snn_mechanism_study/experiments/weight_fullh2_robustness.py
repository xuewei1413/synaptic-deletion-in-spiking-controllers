"""Estimate retention in an unselected cohort of full-network H2 weight fields."""

import argparse
from pathlib import Path

from . import weight_closed_loop_pilot as shared
from .e1_m1.dynamics import window
from .e2_m1.environment import capture, clone
from .generalization_g1_review import env_after


np = shared.np
STUDY = shared.STUDY
ROOT = STUDY / "results/M1_weight_fullH2_robustness_20261119_v1"
PROTOCOL = STUDY / "protocols/M1_weight_fullH2_robustness_20261119.md"
NETS = shared.NETWORKS
FIELDS = 32
STARTS = 4
DOSES = (("d05", .05), ("d20", .20))
BOOT_SEED = 629190011


def job(i, f):
    base = 629200000 + 100000*i + 100*f
    return dict(tag=f"n{NETS[i]}_f{f:02d}", net=NETS[i], field=f, weight_seed=base,
                initial_seeds=[base+1+j for j in range(STARTS)],
                edge_seeds=[base+11+j for j in range(STARTS)])


def prepare():
    assert {p.name for p in ROOT.iterdir()} <= {"execution.lock"}
    old = shared.read(shared.ROOT / "criteria.json")
    records = [shared.unit_record(shared.RC1 / k) for k in (
        "registration", "supplemental_guard_freeze", "supplemental_edge_gate_A", "supplemental_edge_gate_B")]
    reg, legacy, a, b = map(shared.read, records)
    used_seeds = set(reg["proposed_seed_values"])
    known_states = set(reg["raw_state_hashes"]) | set(reg["transformed_state_hashes"])
    known_edges = {str(n): set(reg["known_edge_combinations"][str(n)]) | set(legacy["known_edges"][str(n)])
                   | set(a["new_edges"][str(n)]) | set(b["new_edges"][str(n)]) for n in NETS}
    for phase in ("A", "B"):
        units = [shared.unit_record(p) for p in sorted((shared.RC1/"initial_states"/phase).glob("b[0-9]*"))]
        assert len(units)==64
        records.extend(units)
        for p in units:
            r = shared.read(p)
            known_states.update(shared.state_hash(r[key]) for key in ("snapshot", "raw_native_snapshot"))
    for path, digest in reg["source_sha256"].items():
        p = Path(path)
        if p.suffix == ".json":
            assert shared.sha(p) == digest
            used_seeds.update(shared.nested_seeds(shared.read(p)))
    weight_roots = (
        shared.ROOT,
        STUDY/"results/M1_weight_interface_holdout_20261119_v1",
        STUDY/"results/M1_weight_fullH2_viable_20261119_v1",
    )
    for root in weight_roots:
        shared.verify_manifest(root/"prepared.json", "inputs")
        records.append(root/"prepared.json")
        for name in ("criteria.json","screen_criteria.json","screen_inputs.json"):
            path = root/name
            if path.exists():
                records.append(path)
                content = shared.read(path)
                if name == "screen_inputs.json":
                    known_states.update(h for rows in content.values() for case in rows for h in case["hashes"])
                else:
                    used_seeds.update(shared.nested_seeds(content))
                    if name == "screen_criteria.json":
                        used_seeds.update(v for per_net in content["seeds"].values() for seq in per_net.values() for v in seq)
        for path in sorted(root.glob("input_*.json")):
            records.append(path)
            row=shared.read(path)
            if "state_sha256" in row:
                known_states.update(row["state_sha256"])
            for key in ("initial_sha256","raw_initial_sha256"):
                if key in row:
                    known_states.add(row[key])
            parent=row["parent"] if "parent" in row else int(path.stem.split("_")[1])
            known_edges[str(parent)].update(row["signatures"].values())
    prior_fields = {str(n): [] for n in NETS}
    for root in weight_roots[:2]:
        for n in NETS:
            prior_fields[str(n)].append(shared.load_arrays(root/f"input_{n}.npz")["H2"])
    screen=shared.read(weight_roots[2]/"screen_criteria.json")
    jobs=[job(i,f) for i in range(len(NETS)) for f in range(FIELDS)]
    seeds = [v for j in jobs for v in [j["weight_seed"],*j["initial_seeds"],*j["edge_seeds"]]]
    assert len(seeds)==len(set(seeds)) and not set(seeds+[BOOT_SEED]) & used_seeds
    pins=shared.pin_sources(old["networks"], records+[Path(__file__).resolve(),PROTOCOL])
    shared.write_json(ROOT/"criteria.json", dict(jobs=jobs, sources=pins,
        parents=NETS, fields_per_parent=FIELDS, starts_per_field=STARTS, bootstrap_seed=BOOT_SEED,
        max_baselines=len(jobs)*STARTS, max_logical=len(jobs)*STARTS*3,
        selection="none", predictor_used=False, sealed_utc=shared.now()))
    inputs=ROOT/"inputs"
    inputs.mkdir()
    original={}
    for n in NETS:
        s=str(n)
        net=shared.load_arrays(Path(old["networks"][s]["unit"])/"curves.npz")
        w0=net["w0"]
        original[n]=(w0, shared.hh_edges(net["a0"]))
        prior_fields[s].extend(shared.heterogeneous(w0, seed)["H2"] for seed in screen["seeds"][s]["fields"])
    for j in jobs:
        w0, edges=original[j["net"]]
        w=shared.heterogeneous(w0,j["weight_seed"])["H2"]
        assert np.all(w[w0!=0]!=w0[w0!=0])
        prior=prior_fields[str(j["net"])]
        assert not any(np.array_equal(w,p) for p in prior)
        prior.append(w)
        data={"w":w}
        starts=[]
        for k,(ss, es) in enumerate(zip(j["initial_seeds"],j["edge_seeds"])):
            env=shared.gym.make("CartPole-v1")
            try:
                obs,_=env.reset(seed=ss)
                snap=capture(env,obs)
            finally:
                env.close()
            signature=shared.state_hash(snap)
            assert signature not in known_states
            known_states.add(signature)
            starts.append(snap)
            order=np.random.default_rng(es).permutation(len(edges))
            for tag,f in DOSES:
                pairs=edges[np.sort(order[:int(f*len(edges))])]
                signature=shared.edge_signature(pairs)
                known=known_edges[str(j["net"])]
                assert len(pairs) and signature not in known
                known.add(signature)
                data[f"{tag}_{k}"]=pairs
        shared.save_arrays(inputs/f"{j['tag']}.npz", data)
        shared.write_json(inputs/f"{j['tag']}.json", starts)
    files=[ROOT/"criteria.json", *sorted(inputs.iterdir())]
    shared.write_json(ROOT/"prepared.json",dict(sealed_utc=shared.now(),
                      files={str(p.relative_to(ROOT)):shared.sha(p) for p in files}))
    print("Sealed",len(jobs),"unselected fields and",len(jobs)*STARTS,"initial conditions.",flush=True)


def rollout(w, snap, initial, enc, save_checkpoint=False):
    env,obs=clone(snap)
    clock=snap["wrappers"][0]["fields"]["_elapsed_steps"]
    voltage=initial.copy()
    actions, counts, states=[],[],[snap["state"]]
    checkpoint=None
    try:
        for step in range(clock+1,501):
            act,count,voltage,_=window(w,enc,voltage,obs)
            obs,_,failed,truncated,_=env.step(act)
            actions.append(act)
            counts.append(count[-2:])
            states.append(np.asarray(env.unwrapped.state).copy())
            if step==20 and save_checkpoint and not failed and not truncated:
                checkpoint=(capture(env,obs),voltage.copy())
            if failed or truncated:
                break
    finally:
        env.close()
    actions=np.asarray(actions,dtype=np.uint8)
    counts=np.asarray(counts,dtype=np.uint8)
    states=np.asarray(states)
    np.testing.assert_array_equal(actions,np.argmax(counts,axis=-1))
    np.testing.assert_array_equal(env_after(states[:-1],actions),states[1:])
    crossed=(abs(states[1:,0])>2.4)|(abs(states[1:,2])>12*np.pi/180)
    assert not crossed[:-1].any() and bool(crossed[-1])==bool(failed)
    assert step==500 or failed
    return dict(end=step, success=bool(step==500 and not failed), executed=True), checkpoint, (
        actions,counts,states)


def check_prepared():
    shared.verify_manifest(ROOT/"prepared.json","files")
    c=shared.read(ROOT/"criteria.json")
    for path,h in c["sources"].items():
        assert shared.sha(Path(path))==h,path
    return c


def execute():
    c=check_prepared()
    enc=shared.load_encoder(shared.RC1/"normalization")
    inputs=ROOT/"inputs"
    results=ROOT/"fields"
    results.mkdir(exist_ok=True)
    assert not (ROOT/"run_seal.json").exists()
    for index,j in enumerate(c["jobs"],1):
        tag=j["tag"]
        receipt=results/f"{tag}.json"
        archive=results/f"{tag}.npz"
        if receipt.exists():
            assert shared.read(receipt)["array_sha256"]==shared.sha(archive)
            continue
        bases=shared.read(inputs/f"{tag}.json")
        data=shared.load_arrays(inputs/f"{tag}.npz")
        w=data["w"]
        rows,arrays=[],{}
        for k,snap in enumerate(bases):
            row={}
            row["d0"],cp,trace=rollout(w,snap,np.zeros(128),enc,True)
            for name,value in zip(("actions","counts","states"),trace):
                arrays[f"b{k}_d0_{name}"]=value
            for dose,_ in DOSES:
                if cp is None:
                    assert not row["d0"]["success"] and row["d0"]["end"]<=20
                    row[dose]=dict(success=False,end=row["d0"]["end"],executed=False)
                    continue
                wd=w.copy()
                edges=data[f"{dose}_{k}"]
                wd[tuple(edges.T)]=0.
                assert np.count_nonzero(w!=wd)==len(edges)
                row[dose],_,trace=rollout(wd,*cp,enc)
                for name,value in zip(("actions","counts","states"),trace):
                    arrays[f"b{k}_{dose}_{name}"]=value
            rows.append(row)
        shared.save_arrays(archive,arrays)
        shared.write_json(receipt,dict(net=j["net"], field=j["field"], rows=rows,
                                      array_sha256=shared.sha(archive)))
        if index%8==0 or index==len(c["jobs"]):
            print(f"Completed {index}/{len(c['jobs'])} fields.",flush=True)
    shared.write_json(ROOT/"run_seal.json",dict(sealed_utc=shared.now(),fields=len(c["jobs"]),
        inputs_sha256=shared.sha(ROOT/"prepared.json"),
        files={str(p.relative_to(ROOT)):shared.sha(p) for p in sorted(results.iterdir())}))


def numeric(block):
    # Leads with denominators so undefined retention stays explicit.
    n, r0, r5, r20, keep5, keep20, loss5, loss20 = block.sum(axis=(-3,-2))
    return dict(n=int(n), success0=int(r0),
        success_deleted=[int(r5),int(r20)], kept=[int(keep5),int(keep20)],
        new_failure=[int(r0-keep5),int(r0-keep20)],
        rescue=[int(r5-keep5),int(r20-keep20)],
        both_failed=[int(n-r0-r5+keep5),int(n-r0-r20+keep20)],
        p0=float(r0/n), p_deleted=[float(x/n) for x in (r5,r20)],
        rho=[float(x/r0) if r0 else None for x in (keep5,keep20)],
        mean_lost_steps=[float(x/r0) if r0 else None for x in (loss5,loss20)])


def intervals(table):
    rng=np.random.default_rng(BOOT_SEED)
    trials=10000
    indices=rng.integers(0,FIELDS,size=(trials,len(NETS),FIELDS))
    sampled=table[np.arange(len(NETS))[None,:,None],indices]
    n,b,p5,p20,k5,k20,l5,l20=sampled.sum(axis=(1,2)).T
    valid=b>0
    a=k5[valid]/b[valid]
    c=k20[valid]/b[valid]
    stats=(b/n,p5/n,p20/n,a,c,c-a)
    names=("p0","p05","p20","rho05","rho20","rho20_minus_rho05")
    return {name: np.quantile(x,[.025,.975]).tolist() if len(x) else None
            for name,x in zip(names,stats)}, int((~valid).sum())


def review():
    c=check_prepared()
    run=shared.read(ROOT/"run_seal.json")
    assert run["inputs_sha256"]==shared.sha(ROOT/"prepared.json")
    shared.verify_manifest(ROOT/"run_seal.json","files")
    table=np.zeros((len(NETS),FIELDS,8),dtype=np.int64)
    executed=np.zeros(2,dtype=np.int64)
    success_fields=np.zeros(len(NETS),dtype=np.int64)
    for j in c["jobs"]:
        i=NETS.index(j["net"])
        r=shared.read(ROOT/"fields"/f"{j['tag']}.json")
        assert (r["net"],r["field"])==(j["net"],j["field"])
        baselines=[a["d0"]["success"] for a in r["rows"]]
        assert len(baselines)==STARTS
        success_fields[i]+=any(baselines)
        for a in r["rows"]:
            b=a["d0"]["success"]
            s5, s20=(a[k]["success"] for k,_ in DOSES)
            executed += [a[k]["executed"] for k,_ in DOSES]
            assert not b or (a["d05"]["executed"] and a["d20"]["executed"])
            table[i,j["field"]]+=[1,b,s5,s20,b and s5,b and s20,
                                  500-a["d05"]["end"] if b else 0,
                                  500-a["d20"]["end"] if b else 0]
    pooled=numeric(table)
    per={str(n): dict(numeric(table[i:i+1]),success_fields=int(success_fields[i]))
         for i,n in enumerate(NETS)}
    valid=[p["rho"] for p in per.values() if p["success0"]]
    ranges,undefined=intervals(table)
    shared.write_json(ROOT/"summary.json",dict(
        pooled=pooled,percentile_95_intervals=ranges,by_parent=per,
        eligible_parent_macro_rho=np.mean(valid,axis=0).tolist() if valid else [None,None],
        eligible_parents=len(valid),fields_with_success=int(success_fields.sum()),
        executed_deleted=executed.tolist(),unexecuted_deleted=(pooled["n"]-executed).tolist(),
        zero_denominator_bootstrap_count=undefined,bootstrap_replicates=10000,
        actual_native_trajectories=pooled["n"]+int(executed.sum()),
        source_seal=shared.sha(ROOT/"run_seal.json"), finished_utc=shared.now()))
    print("Pooled:",pooled,"95% intervals:",ranges,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","run","review"))
    args=parser.parse_args()
    if args.phase=="prepare":
        ROOT.mkdir(exist_ok=True)
    with shared.run_lock(ROOT):
        {"prepare":prepare,"run":execute,"review":review}[args.phase]()
