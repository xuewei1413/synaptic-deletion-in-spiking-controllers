"""Retrospective equal-delivered-cost prefix comparison, not a policy retest."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_repeated import Pulse, endpoints, replay


def run(source, reference, changed, root):
    request = sealed_request(source)
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        plan = {"scope": "retrospective matched delivered pulse prefixes",
                "inputs": {str(p): sha(p / "summary.json") for p in (reference, changed)},
                "source_plan": sha(source / "plan.json"), "code": sha(Path(__file__)), "groups": []}
        inputs = {}
        for b in read(reference / "summary.json"):
            gid = b["group"]
            old = complete(reference / "cases" / gid)
            dense = complete(changed / "cases" / (gid + "_every_step"))
            sparse = [d["selected"] for d in read(old / "decisions.json") if d.get("selected")]
            frequent = read(dense / "pulses.json")
            assert all(abs(p["delta"]) == .6 for p in sparse + frequent)
            assert len(sparse) == b["pulse_count"]
            k = min(len(sparse), len(frequent))
            plan["groups"].append({"id": gid, "count": k, "five": sparse[:k], "one": frequent[:k]})
            g = next(x for x in request["groups"] if x["id"] == gid)
            raw, enc, snap = context(source, g)
            inputs[gid] = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
        path = root / "plan.json"
        if path.exists():
            assert read(path) == plan
        else:
            write_json(path, plan)
        refs = {}
        for g in plan["groups"]:
            for arm in ("five", "one"):
                key = g["id"] + "_" + arm
                p = tuple(Pulse(**d) for d in g[arm])
                dest = root / "forecasts" / key
                u = complete(dest)
                if not u:
                    assert not (root / "truth").exists()
                    u = save_unit(dest, {}, replay(*inputs[g["id"]], p, prediction=True))
                refs[key] = sha(u / "completion.json")
        gate = {"plan": sha(path), "forecasts": refs}
        u = complete(root / "prediction_gate")
        if u:
            assert read(u / "gate.json") == gate
        else:
            assert not (root / "truth").exists()
            save_unit(root / "prediction_gate", {"gate.json": gate})
        result = []
        for g in plan["groups"]:
            gid, rows = g["id"], {}
            for arm in ("five", "one"):
                key = gid + "_" + arm
                args = inputs[gid]
                p = tuple(Pulse(**d) for d in g[arm])
                dest = root / "truth" / key
                u = complete(dest) or save_unit(dest, {}, replay(*args, p, prediction=False))
                truth, pred = arrays(u), arrays(complete(root / "forecasts" / key))
                rows[arm] = {**endpoints(truth, args[-1], 500),
                             "actions_exact": np.array_equal(truth["actions"], pred["actions"]),
                             "outputs_exact": np.array_equal(truth["dense_spikes"][..., -2:],
                                                             pred["dense_spikes"][..., -2:])}
                assert rows[arm]["pulse_count"] == g["count"]
            result.append({**g, "outcomes": rows})
            print(gid, g["count"], rows["five"]["steps"], rows["one"]["steps"], flush=True)
        write_json(root / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "reference", "changed", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(*(getattr(a, name).resolve() for name in ("source", "reference", "changed", "output")))
