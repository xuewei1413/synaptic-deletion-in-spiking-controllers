"""Regression checks against sealed E5-D records, without writing to them."""

import argparse
from pathlib import Path

import numpy as np

from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, check_ref, complete, context, read
from .e5e_repeated import Pulse, endpoints, replay, schedule


def audit(root):
    request = sealed_request(root)
    by_id = {c["id"]: c for c in request["cases"]}
    decisions = read(complete(root / "analysis") / "decisions.json")
    cases = [d for d in decisions if d["improved"] and not d["rescued"]]
    assert len(cases) == 12
    for d in cases:
        g = next(g for g in request["groups"] if g["id"] == d["group_id"])
        raw, enc, snap = context(root, g)
        args = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
        cap = 500 - snap["wrappers"][0]["fields"]["_elapsed_steps"]
        op = d["selected_operation"]
        pulse = Pulse(*(op[k] for k in ("window", "target", "delta", "tick")))
        for cid, pulses in ((g["id"] + "__z", ()), (d["selected_case_id"], (pulse,))):
            for prediction in (False, True):
                unit = check_ref(root, by_id[cid]["record"]) if prediction else complete(root / "truth" / cid)
                expected = arrays(unit)
                got = replay(*args, pulses, prediction=prediction, horizon=cap, assist_steps=cap)
                assert set(got) == set(expected)
                for key in expected:
                    np.testing.assert_array_equal(got[key], expected[key], err_msg=cid + "/" + key)
        print(g["id"], "zero and single replay exact", flush=True)
        if g["id"] == "c09":
            second = Pulse(pulse.window + 2, pulse.target, pulse.delta, pulse.tick)
            schedule((pulse, second), 1000, 500)
            results = [replay(*args, (pulse, second), prediction=p) for p in (False, True)]
            for result in results:
                assert endpoints(result, snap, 500)["pulse_count"] == 2
                np.testing.assert_array_equal(result["voltage_injection"][second.window, second.tick, second.target], second.delta)
            print("two-pulse engineering replay", {
                "native_steps": len(results[0]["actions"]), "predicted_steps": len(results[1]["actions"]),
                "actions_exact": np.array_equal(results[0]["actions"], results[1]["actions"]),
                "output_spikes_exact": np.array_equal(results[0]["dense_spikes"][..., -2:], results[1]["dense_spikes"][..., -2:]),
            }, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root.resolve())
