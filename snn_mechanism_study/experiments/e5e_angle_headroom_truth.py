"""Run only the distinct branches in the sealed angle-headroom forecast."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import Pulse, replay


def run(sealed, output):
    gate = complete(sealed / "prediction_gate")
    assert gate is not None
    data = read(gate / "gate.json")
    plan = data["plan"]
    source = sealed.parent / plan["source"]
    assert sha(source / "normalization" / "encoder.json") == plan["encoder_sha256"]
    for name, digest in plan["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    for name, digest in plan["collections"].items():
        assert sha(sealed.parent / name / "collection_summary.json") == digest
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    request = {"gate_sha256": sha(gate / "gate.json"), "code_sha256": sha(Path(__file__))}
    with run_lock(output):
        old = complete(output / "request")
        if old:
            assert read(old / "request.json") == request
        else:
            assert not (output / "truth").exists()
            save_unit(output / "request", {"request.json": request})
        rows = []
        for case in data["selected"]:
            collection = case["collection"]
            trial = case["trial"]
            record = check_ref(sealed.parent / collection, case["record"])
            raw, cp = arrays(record), read(record / "environment.json")
            args = raw["w0"], raw["wd"], raw["checkpoint_v"], enc, cp
            assert set(case["branches"]) == {str(i) for i in case["choices"].values()}
            for key, branch in case["branches"].items():
                pulses = (Pulse(**branch["pulse"]),) if branch["pulse"] else ()
                dest = output / "truth" / collection / trial / key
                unit = complete(dest) or save_unit(dest, {}, replay(
                    *args, pulses, prediction=False, horizon=case["horizon"],
                    assist_steps=case["assist_steps"]))
                curves = arrays(unit)
                truth = endpoint(curves["environment_state_after"], bool(curves["terminated"][-1]),
                                 cp["parameters"])
                result = {"collection": collection, "trial": trial, "branch": key,
                          "strategies": [k for k, i in case["choices"].items() if str(i) == key],
                          "pulse": branch["pulse"], "prediction": branch["prediction"], "truth": truth,
                          "actions_exact": np.array_equal(curves["actions"], branch["actions"]),
                          "endpoint_exact": truth == branch["prediction"], "record": receipt(unit, output)}
                rows.append(result)
                print(trial, truth["steps"], result["actions_exact"], result["endpoint_exact"], flush=True)
        write_json(output / "summary.json", {"request": request, "branches": len(rows), "results": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sealed", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.sealed.resolve(), a.output.resolve())
