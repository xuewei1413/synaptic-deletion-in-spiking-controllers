"""Frozen predictions and native tests of a matched weight/state cross."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

from . import weight_u0_h2_pair as pair
from .robustness_rc1_core import AutomaticMemory, clone, window, env_after


s = pair.shared
np = s.np
ROOT = pair.native.STUDY / "results/M1_weight_state_cross_20261119_v1"
PROTOCOL = pair.native.STUDY / "protocols/M1_weight_state_cross_20261119.md"
PREFERRED = ("neither", "H2", "U0", "both", "no_h2_baseline", "both", "neither", "U0")
ARMS = tuple(product(range(2), repeat=3))
HIDDEN = slice(8, 126)


def read_case(src, tag):
    p = src / f"{tag}.json"
    r = s.read(p)
    assert r["array_sha256"] == s.sha(p.with_suffix(".npz"))
    return r["rows"]


def prefix(w, start, archive, k):
    env, obs = clone(start)
    np.testing.assert_array_equal(start["state"], archive[f"b{k}_d0_states"][0])
    v = np.zeros(128)
    try:
        for idx in range(20):
            action, counts, v, _ = window(w, pair.encoder(), v, obs)
            assert action == archive[f"b{k}_d0_actions"][idx]
            np.testing.assert_array_equal(counts[-2:], archive[f"b{k}_d0_counts"][idx])
            obs, _, terminal, truncated, _ = env.step(action)
            np.testing.assert_array_equal(env.unwrapped.state, archive[f"b{k}_d0_states"][idx+1])
            assert not terminal and not truncated
        return s.capture(env, obs), v
    finally:
        env.close()


def prepare():
    assert {p.name for p in ROOT.iterdir()} <= {"execution.lock"}
    c = pair.check()
    pair_seal = pair.ROOT / "run_seal.json"
    s.verify_manifest(pair_seal, "files")
    assert s.read(pair_seal)["criteria_sha256"] == s.sha(pair.ROOT / "criteria.json")
    sources = [Path(__file__).resolve(), PROTOCOL, pair_seal, pair.ROOT/"criteria.json",
               pair.PRIOR/"prepared.json", pair.PRIOR/"run_seal.json"]
    cases = []
    for net, target in zip(pair.NETS, PREFERRED, strict=True):
        pool = []
        for j in (j for j in c["jobs"] if j["net"] == net):
            tag = j["tag"]
            u = read_case(pair.ROOT/"u0_fields", tag)
            h = read_case(pair.PRIOR/"fields", tag)
            for k, (a, b) in enumerate(zip(u, h, strict=True)):
                if not (a["d0"]["success"] and b["d05"]["executed"]):
                    continue
                typ = {(True, True):"both", (True, False):"U0", (False, True):"H2",
                       (False, False):"neither"}[a["d05"]["success"], b["d05"]["success"]]
                if not b["d0"]["success"]:
                    typ = "no_h2_baseline"
                pool.append((tag, k, typ))
        tag, k, typ = min(pool, key=lambda item: (item[2] != target, item[2] == "no_h2_baseline"))
        cases.append(dict(net=net, source=tag, start_index=k, preferred=target, category=typ))
        p = pair.PRIOR/"inputs"/f"{tag}.npz"
        ufile = pair.ROOT/"u0_fields"/f"{tag}.npz"
        hfile = pair.PRIOR/"fields"/f"{tag}.npz"
        network = c["network_specs"][str(net)]["unit"]
        sources.extend((p, p.with_suffix(".json"), ufile, hfile, Path(network)/"curves.npz"))
        start = s.read(p.with_suffix(".json"))[k]
        data = s.load_arrays(p)
        w0 = pair.original_weights(network)
        wh = data["w"]
        np.testing.assert_array_equal(np.sign(w0), np.sign(wh))
        vu, vh = s.load_arrays(ufile), s.load_arrays(hfile)
        snap, v0 = prefix(w0, start, vu, k)
        _, v1 = prefix(wh, start, vh, k)
        states = np.stack((v0, v0.copy()))
        states[1, HIDDEN] = v1[HIDDEN]
        fixed = vu[f"b{k}_d0_states"][20:30].astype(np.float32)
        assert fixed.shape == (10, 4)
        np.testing.assert_array_equal(fixed[0], snap["observation"])
        s.save_arrays(ROOT/f"input_{net}.npz",
                      dict(weights=np.stack((w0, wh)), voltages=states, fixed=fixed, edges=data[f"d05_{k}"]))
        s.write_json(ROOT/f"input_{net}.json", snap)
    pins = s.pin_sources(c["network_specs"], sources)
    s.write_json(ROOT/"criteria.json", dict(cases=cases, sources=pins, max_each=128,
                 words=("U0", "H2"), fixed_windows=10, sealed_utc=s.now()))
    files = [ROOT/"criteria.json"] + sorted(ROOT.glob("input_*"))
    s.write_json(ROOT/"prepared.json", dict(files={p.name: s.sha(p) for p in files}, sealed_utc=s.now()))
    print("Prepared:", cases, flush=True)


def check():
    s.verify_manifest(ROOT/"prepared.json", "files")
    c = s.read(ROOT/"criteria.json")
    for p, digest in c["sources"].items():
        assert s.sha(Path(p)) == digest, p
    return c


def trajectory(w0, wd, initial, snap, fixed, forecast):
    actor = AutomaticMemory(w0, wd, initial, "automatic") if forecast else None
    enc = pair.encoder()
    v, rows = initial.copy(), {}
    env, obs = clone(snap) if fixed is None else (None, None)
    failed = False
    try:
        for i in range(480 if fixed is None else len(fixed)):
            if env is None:
                obs = fixed[i]
            sv = actor.state() if actor else v.copy()
            if actor:
                a, c, tr = actor.forward(enc.encode(obs)/5.)
                fired, pre, effective = tr["dense_spikes"], tr["dense_v_pre"], tr["effective_v_post"]
            else:
                a, c, v, tr = window(wd, enc, v, obs, record=True)
                fired, pre, effective = tr["spikes"], tr["v_pre"], tr["v_post"]
            vals = dict(actions=a, counts=c[-2:].astype(np.uint8),
                        spikes=np.packbits(fired.astype(np.uint8), axis=-1, bitorder="little"))
            if env is None:
                vals.update(pre=pre, effective=effective, start=sv)
            else:
                obs, _, failed, truncated, _ = env.step(a)
                vals["environment"] = np.asarray(env.unwrapped.state).copy()
            for name, val in vals.items():
                rows.setdefault(name, []).append(val)
            if env is not None and (failed or truncated):
                break
    finally:
        if env is not None:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    n = len(data["actions"])
    np.testing.assert_array_equal(data["actions"], np.argmax(data["counts"], axis=1))
    np.testing.assert_array_equal(data["counts"], spikes(data)[:, :, -2:].sum(axis=1))
    if env is None:
        assert n == len(fixed)
        np.testing.assert_array_equal(data["start"][0], initial)
        np.testing.assert_array_equal(data["start"][1:], data["effective"][:-1, -1])
        np.testing.assert_array_equal(data["pre"] >= .4, spikes(data))
        return data, dict(windows=n)
    start = np.vstack((snap["state"], data["environment"][:-1]))
    np.testing.assert_array_equal(env_after(start, data["actions"]), data["environment"])
    crossed = (abs(data["environment"][:, 0]) > 2.4) | (abs(data["environment"][:, 2]) > 12*np.pi/180)
    assert not crossed[:-1].any() and bool(crossed[-1]) == failed and (failed or n == 480)
    return data, dict(windows=n, end=n+20, success=(n == 480 and not failed))


def spikes(data):
    return np.unpackbits(data["spikes"], axis=-1, bitorder="little").astype(bool)


def name(net, arm):
    return f"n{net}_w{arm[0]}h{arm[1]}d{arm[2]}"


def task(net, arm, phase):
    snap = s.read(ROOT/f"input_{net}.json")
    ip = s.load_arrays(ROOT/f"input_{net}.npz")
    w, h, delete = arm
    wd = ip["weights"][w].copy()
    if delete:
        wd[tuple(ip["edges"].T)] = 0.
        assert np.count_nonzero(wd != ip["weights"][w]) == len(ip["edges"])
    arrays, info = {}, {}
    for fmt, fixed in (("fixed", ip["fixed"]), ("closed", None)):
        t, info[fmt] = trajectory(ip["weights"][0], wd, ip["voltages"][h], snap, fixed, phase=="forecast")
        arrays.update({fmt+"_"+k: val for k, val in t.items()})
    p = ROOT/phase/(name(net, arm)+".npz")
    s.save_arrays(p, arrays)
    s.write_json(p.with_suffix(".json"), dict(net=net, arm=arm, modes=info, array_sha256=s.sha(p)))
    return p.stem


def execute(phase, workers):
    cases = check()["cases"]
    seal = ROOT/(phase+"_seal.json")
    assert not seal.exists()
    if phase == "forecast":
        assert not (ROOT/"truth").exists()
    else:
        forecast_seal = ROOT/"forecast_seal.json"
        s.verify_manifest(forecast_seal, "files")
        assert s.read(forecast_seal)["prepared_sha256"] == s.sha(ROOT/"prepared.json")
    folder = ROOT/phase
    folder.mkdir(exist_ok=True)
    all_cases = [(case["net"], arm) for case in cases for arm in ARMS]
    pending = []
    for net, arm in all_cases:
        p = folder/(name(net, arm)+".json")
        if p.exists():
            assert s.read(p)["array_sha256"] == s.sha(p.with_suffix(".npz"))
        else:
            pending.append((net, arm))
    done = len(all_cases)-len(pending)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task, net, arm, phase) for net, arm in pending]
        for f in as_completed(futures):
            f.result()
            done += 1
            if done % 8 == 0:
                print(f"{phase}: {done}/{len(all_cases)} paired modes.", flush=True)
    files = [folder/(name(n, a)+"."+ext) for n,a in all_cases for ext in ("npz","json")]
    s.write_json(seal, dict(prepared_sha256=s.sha(ROOT/"prepared.json"), sealed_utc=s.now(),
        forecast_sha256=s.sha(ROOT/"forecast_seal.json") if phase=="truth" else None,
        files={str(p.relative_to(ROOT)):s.sha(p) for p in files}))


def previous(data):
    v = np.concatenate((data["start"][:,None,:], data["effective"][:,:-1,:]), axis=1)
    fire = spikes(data)
    prev = np.concatenate((np.zeros_like(fire[:,:1]), fire[:,:-1]), axis=1).astype(float)
    return v, prev


def w5(ref, data, w0, wt, edge, delete):
    v0, s0 = previous(ref)
    vt, st = previous(data)
    e, h = np.zeros_like(w0), wt-w0
    if delete:
        e[tuple(edge.T)] = w0[tuple(edge.T)]
        h[tuple(edge.T)] = 0.
    result = .8*(vt-v0) - s0@e.T + s0@h.T + (st-s0)@(w0-e+h).T
    residual = np.max(abs(result-(data["pre"]-ref["pre"])))
    assert residual <= 1e-11
    return float(residual)


def first(a, b):
    n = min(len(a), len(b))
    hit = np.argwhere(a[:n] != b[:n])
    if hit.size:
        return hit[0].tolist()
    return None if len(a) == len(b) else [n, "length"]


def read_arm(net, arm, phase):
    p = ROOT/phase/(name(net, arm)+".npz")
    tracks = s.load_arrays(p)
    split = {fmt: {k[len(fmt)+1:]:v for k,v in tracks.items() if k.startswith(fmt+"_")}
             for fmt in ("fixed","closed")}
    return split, s.read(p.with_suffix(".json"))["modes"]


def review():
    cases = check()["cases"]
    for phase in ("forecast", "truth"):
        s.verify_manifest(ROOT/(phase+"_seal.json"), "files")
    assert s.read(ROOT/"truth_seal.json")["forecast_sha256"] == s.sha(ROOT/"forecast_seal.json")
    results = {}
    for case in cases:
        net = case["net"]
        ip = s.load_arrays(ROOT/f"input_{net}.npz")
        forecasts, truth = ({a:read_arm(net, a, phase) for a in ARMS} for phase in ("forecast", "truth"))
        ref = truth[(0,0,0)][0]["fixed"]
        rows = {}
        for arm in ARMS:
            f, fm = forecasts[arm]
            t, tm = truth[arm]
            w, h, d = arm
            row = dict(arm=arm, forecast=fm, truth=tm,
                       w5_residual=w5(ref, t["fixed"], ip["weights"][0], ip["weights"][w], ip["edges"], d))
            for fmt in ("fixed","closed"):
                fs, ts = spikes(f[fmt]), spikes(t[fmt])
                diff = first(fs, ts)
                row[fmt] = dict(first_spike=diff, first_output=first(fs[:,:,-2:], ts[:,:,-2:]),
                    first_count=first(f[fmt]["counts"], t[fmt]["counts"]),
                    first_action=first(f[fmt]["actions"], t[fmt]["actions"]))
                if fmt=="fixed" and diff is not None:
                    key = tuple(diff)
                    row[fmt]["first_spike_pre"] = [float(z[fmt]["pre"][key]) for z in (f,t)]
                    i,j,k = key
                    row[fmt]["previous_effective"] = [
                        float(z[fmt]["effective"][i,j-1,k] if j else z[fmt]["start"][i,k]) for z in (f,t)]
                if d:
                    bf = forecasts[(w,h,0)][0][fmt]
                    bt = truth[(w,h,0)][0][fmt]
                    for field in ("hidden", "output", "counts", "actions"):
                        cv = (lambda z: spikes(z)[:,:,HIDDEN]) if field=="hidden" else (
                            (lambda z: spikes(z)[:,:,-2:]) if field=="output" else (lambda z: z[field]))
                        row[fmt]["deletion_"+field] = [first(cv(base),cv(pert)) for base,pert in ((bf,f[fmt]),(bt,t[fmt]))]
            rows[name(net,arm)] = row
        results[str(net)] = dict(case=case, arms=rows)
    s.write_json(ROOT/"summary.json", dict(results=results, outputs_each=len(cases)*len(ARMS)*2, reviewed_utc=s.now()))
    print("Reviewed", len(cases)*len(ARMS)*2, "trajectories per stage.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare","forecast","truth","review"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.phase == "prepare":
        ROOT.mkdir(exist_ok=True)
    with s.run_lock(ROOT):
        if args.phase in ("forecast","truth"):
            execute(args.phase, args.workers)
        else:
            {"prepare":prepare, "review":review}[args.phase]()
