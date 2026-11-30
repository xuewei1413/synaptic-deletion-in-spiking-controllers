"""Margin-enriched, single-output-edge pressure test of the frozen predictor."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import weight_state_cross_holdout as hold
from . import robustness_rc1_core as rc


x, s, np = hold.x, hold.s, hold.np
SOURCE = hold.ROOT
ROOT = x.pair.native.STUDY / "results/M1_weight_margin_pressure_20261119_v1"
PROTOCOL = x.pair.native.STUDY / "protocols/M1_weight_margin_pressure_20261119.md"
BASE_ARM = (1,0,1)
ARMS = ("base","target","control")


def source_cases():
    x.ROOT = SOURCE
    return x.check()


def setup(cid):
    ip = s.load_arrays(SOURCE/f"input_{cid}.npz")
    w = ip["weights"][1].copy()
    w[tuple(ip["edges"].T)] = 0.
    return ip["weights"][0], w, ip["voltages"][0], s.read(SOURCE/f"input_{cid}.json")


def choices(w, s0, margin):
    uses = s0[:19].sum(axis=0)
    loser = 0 if margin>0 else 1
    nearby = []
    for output,sign in ((127-loser,1),(126+loser,-1)):
        weights = w[output]
        active = np.flatnonzero((uses>0)&(np.sign(weights)==sign))
        inactive = np.flatnonzero((uses==0)&(np.sign(weights)==sign))
        if not len(inactive):
            continue
        for j in active:
            if not 8<=j<126:
                continue
            c = min((int(k) for k in inactive if 8<=k<126),
                    key=lambda k:(abs(weights[k]-weights[j]),k), default=None)
            if c is not None:
                nearby.append((-float(abs(weights[j])*uses[j]), output, int(j), c))
    return sorted(nearby)[:8]


def observation(snap, tr, i):
    return np.asarray(snap["observation"] if i==0 else tr["environment"][i-1],np.float32)


def forecast_before(w0,w,v,snap,tr,i):
    actor = x.AutomaticMemory(w0,w,v,"automatic")
    for j in range(i):
        a,c,_ = actor.forward(x.pair.encoder().encode(observation(snap,tr,j))/5.)
        assert a==tr["actions"][j]
        np.testing.assert_array_equal(c[-2:],tr["counts"][j])
    return actor.state()


def one_prediction(w0,w,v,obs):
    model = x.AutomaticMemory(w0,w,v,"automatic")
    a, c, data = model.forward(x.pair.encoder().encode(obs)/5.)
    return int(a), [int(k) for k in c[-2:]], data["dense_spikes"]


def screen():
    assert {f.name for f in ROOT.iterdir()} <= {"execution.lock"}
    old = source_cases()
    manifest = SOURCE/"forecast_seal.json"
    s.verify_manifest(manifest,"files")
    assert s.read(manifest)["prepared_sha256"]==s.sha(SOURCE/"prepared.json")
    saved = {}
    paths = [Path(__file__).resolve(), PROTOCOL, hold.FORMULA, SOURCE/"prepared.json",manifest]
    for c in old["cases"]:
        cid = c["net"]
        tr = x.read_arm(cid,BASE_ARM,"forecast")[0]["closed"]
        saved[cid] = (c["parent"], *setup(cid), tr, x.spikes(tr))
        paths.extend((SOURCE/f"input_{cid}.npz",SOURCE/f"input_{cid}.json"))
    rows, missing = [], []
    for n in x.pair.NETS:
        for m in (-1,0,1):
            found = None
            for i in range(4,64):
                for cid,(net,w0,w,v,snap,tr,events) in sorted(saved.items()):
                    if n!=net or i>=len(events):
                        continue
                    c0,c1 = map(int,tr["counts"][i])
                    if c1-c0!=m:
                        continue
                    options = choices(w,events[i],m)
                    if options:
                        found=(cid,i,options)
                        break
                if found:
                    break
            if not found:
                missing.append([n,m])
                continue
            cid,i,options=found
            _,w0,w,v,snap,tr,_=saved[cid]
            sv=forecast_before(w0,w,v,snap,tr,i)
            obs=observation(snap,tr,i)
            original,counts,_=one_prediction(w0,w,sv,obs)
            fresh_margin=counts[1]-counts[0]
            probes=[]
            for _,out,j,c in options:
                wd=w.copy()
                wd[out,j]=0.
                a,p,_=one_prediction(w0,wd,sv,obs)
                move=(p[1]-p[0]-fresh_margin)*(1 if m<=0 else -1)
                probes.append(dict(edge=[out,j],control=[out,c],first_counts=p,first_action=a,
                                   toward=move,flips_toward=(a==int(m<=0) and original!=a)))
            best=max(probes,key=lambda r:(r["flips_toward"],r["toward"]))
            rows.append(dict(id=f"n{n}_m{m+1}",net=n,cid=cid,index=i,screen_margin=m,
                             restart_counts=counts,target=best["edge"],control=best["control"],probes=probes))
    assert rows and len(rows)<=24
    pins={**old["sources"],**{str(p):s.sha(p) for p in paths}}
    s.write_json(ROOT/"selection.json",dict(rows=rows,missing=missing,sources=pins,sealed_utc=s.now()))
    print("Sealed",len(rows),"selected windows and",sum(len(r["probes"]) for r in rows),"probes.",flush=True)


def prepare():
    plan=s.read(ROOT/"selection.json")
    assert not (ROOT/"prepared.json").exists()
    for p,d in plan["sources"].items():
        assert s.sha(Path(p))==d,p
    old=source_cases()
    seal=SOURCE/"truth_seal.json"
    s.verify_manifest(seal,"files")
    paths=[]
    for row in plan["rows"]:
        cid,i=row["cid"],row["index"]
        w0,w,v,snap=setup(cid)
        env,obs=x.clone(snap)
        tr=x.read_arm(cid,BASE_ARM,"truth")[0]["closed"]
        try:
            for j in range(i):
                a,c,v,_=x.window(w,x.pair.encoder(),v,obs)
                assert a==tr["actions"][j]
                np.testing.assert_array_equal(c[-2:],tr["counts"][j])
                obs,_,failed,truncated,_=env.step(a)
                assert not failed and not truncated
                np.testing.assert_array_equal(env.unwrapped.state,tr["environment"][j])
            new=s.capture(env,obs)
            assert env._elapsed_steps==20+i
        finally:
            env.close()
        p=ROOT/f"input_{row['id']}.npz"
        s.save_arrays(p,dict(reference=w0,weight=w,voltage=v))
        s.write_json(p.with_suffix(".json"),new)
        paths.extend((p,p.with_suffix(".json")))
    s.write_json(ROOT/"prepared.json",dict(files={p.name:s.sha(p) for p in [ROOT/"selection.json",*paths]},
                 checkpoint_source_sha256=s.sha(seal),sealed_utc=s.now()))
    assert len(old["cases"])==16


def one_arm(row,variant,phase):
    p=ROOT/f"input_{row['id']}.npz"
    data=s.load_arrays(p)
    snap=s.read(p.with_suffix(".json"))
    w0,w,v=(data[k] for k in ("reference","weight","voltage"))
    wd=w.copy()
    if variant!="base":
        wd[tuple(row[variant])]=0.
        assert np.count_nonzero(w!=wd)==1
    tr,meta=rc.rollout(w0,wd,snap,v,x.pair.encoder(),phase=="forecast")
    vals={k:tr[k] for k in ("actions","spikes_packed","environment_state_after")}
    vals.update(counts=tr["counts"][:,-2:], first_pre=tr["threshold_pre"][0],first_v=tr["start_v"][0])
    np.testing.assert_array_equal(vals["actions"],vals["counts"].argmax(axis=1))
    np.testing.assert_array_equal(x.env_after(tr["environment_states"],vals["actions"]),vals["environment_state_after"])
    np.testing.assert_array_equal(vals["first_v"],v)
    np.testing.assert_array_equal(tr["environment_states"][0],snap["state"])
    q=ROOT/phase/f"{row['id']}_{variant}.npz"
    s.save_arrays(q,vals)
    s.write_json(q.with_suffix(".json"),dict(end=meta["end_elapsed_steps"],success=meta["completed"],sha256=s.sha(q)))


def plan():
    s.verify_manifest(ROOT/"prepared.json","files")
    p=s.read(ROOT/"selection.json")
    for name,d in p["sources"].items():
        assert s.sha(Path(name))==d
    return p


def run(phase,workers):
    p=plan()
    seal=ROOT/(phase+"_seal.json")
    assert not seal.exists()
    fore=ROOT/"forecast_seal.json"
    if phase=="truth":
        s.verify_manifest(fore,"files")
        assert s.read(fore)["prepared_sha256"]==s.sha(ROOT/"prepared.json")
    else:
        assert not (ROOT/"truth").exists()
    folder=ROOT/phase
    folder.mkdir(exist_ok=True)
    pairs=[(row,arm) for row in p["rows"] for arm in ARMS]
    pending=[]
    for row,arm in pairs:
        q=folder/f"{row['id']}_{arm}.json"
        if q.exists():
            assert s.read(q)["sha256"]==s.sha(q.with_suffix(".npz"))
        else:
            pending.append((row,arm))
    i=len(pairs)-len(pending)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(one_arm,r,a,phase) for r,a in pending]):
            f.result()
            i+=1
            if i%8==0 or i==len(pairs):
                print(f"{phase} {i}/{len(pairs)}.",flush=True)
    files=[folder/f"{r['id']}_{a}.{ext}" for r,a in pairs for ext in ("npz","json")]
    s.write_json(seal,dict(files={str(q.relative_to(ROOT)):s.sha(q) for q in files},
         sealed_utc=s.now(),prepared_sha256=s.sha(ROOT/"prepared.json"),
         forecast_sha256=s.sha(fore) if phase=="truth" else None))


def review():
    p=plan()
    for phase in ("forecast","truth"):
        s.verify_manifest(ROOT/(phase+"_seal.json"),"files")
    assert s.read(ROOT/"truth_seal.json")["forecast_sha256"]==s.sha(ROOT/"forecast_seal.json")
    rows=[]
    for row in p["rows"]:
        out={}
        for a in ARMS:
            data,met=[],[]
            for phase in ("forecast","truth"):
                q=ROOT/phase/f"{row['id']}_{a}.npz"
                data.append(s.load_arrays(q))
                met.append(s.read(q.with_suffix(".json")))
            pred,t=data
            first=x.first(pred["actions"],t["actions"])
            if first is not None:
                assert len(first)==1
                i=first[0]
                np.testing.assert_array_equal(pred["environment_state_after"][:i],t["environment_state_after"][:i])
            else:
                np.testing.assert_array_equal(pred["environment_state_after"],t["environment_state_after"])
            out[a]=dict(first_counts=[d["counts"][0].tolist() for d in data],
                first_actions=[int(d["actions"][0]) for d in data],
                first_spike_error=x.first(x.spikes({"spikes":pred["spikes_packed"]}),x.spikes({"spikes":t["spikes_packed"]})),
                first_count_error=x.first(pred["counts"],t["counts"]),first_action_error=first,
                first_error_counts=[d["counts"][first[0]].tolist() for d in data] if first else None,
                end=[d["end"] for d in met],success=[d["success"] for d in met])
        rows.append(dict(**row,results=out))
    s.write_json(ROOT/"summary.json",dict(rows=rows,missing=p["missing"],reviewed_utc=s.now()))
    print("Reviewed",len(rows)*3,"matched prediction and native branches.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("screen","prepare","forecast","truth","review"))
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.phase=="screen":
        ROOT.mkdir(exist_ok=True)
    with s.run_lock(ROOT):
        if args.phase in ("forecast","truth"):
            run(args.phase,args.workers)
        else:
            {"screen":screen,"prepare":prepare,"review":review}[args.phase]()
