"""Teacher-forced safe-path audit, not an autonomous SNN control experiment."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_repeated import native_window, predicted_window
from .e5e_two_boundary_search import context


def run(safe, output):
    summary = safe / "summary.json"
    paths = read(summary)
    search = safe.parent / "E5E_M1_two_boundary_search_20261104_v1"
    search_gate = complete(search / "prediction_gate") / "gate.json"
    assert sha(search_gate) == paths["plan"]["source_gate_sha256"]
    source = safe.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    assert sha(Path(__file__).with_name("e5e_action_recoverability.py")) == paths["plan"]["code_sha256"]
    prior = read(search_gate)
    for name, digest in prior["plan"]["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    enc = encoder(source)
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"scope": "unoperated damaged SNN on externally delivered safe actions; not autonomous",
                "safe_summary_sha256": sha(summary), "source_gate_sha256": sha(search_gate),
                "encoder_sha256": sha(source / "normalization/encoder.json"),
                "code_sha256": sha(Path(__file__)), "horizon": 64}
        old = complete(output / "plan")
        if old:
            assert read(old / "plan.json") == plan
        else:
            assert not (output / "baseline").exists()
            save_unit(output / "plan", {"plan.json": plan})
        results = []
        for path in paths["results"]:
            name = path["trial"]
            case = next(c for c in prior["results"] if c["trial"] == name)
            rec = check_ref(safe.parent / case["collection"], case["input_record"])
            safe_curves = arrays(check_ref(safe, path["replay_record"]))
            args = arrays(rec), read(rec / "start.json"), read(rec / "result.json"), enc
            ctx = context(*args)
            env, obs, actor, previous = ctx["env"], ctx["obs"], ctx["actor"], ctx["prior"]
            raw = args[0]
            try:
                assert ctx["checkpoint"] == case["checkpoint"]
                state = ctx["native_v"]
                native, predicted, rows = {}, {}, []
                for i, delivered in enumerate(path["actions"]):
                    start_v, model_start = state.copy(), actor.state().copy()
                    action, counts, trace, state = native_window(state, raw["wd"], enc.encode(obs) / 5., None)
                    pa, pc, pt, actor = predicted_window(actor, previous, *ctx["args"][:4], obs, None)
                    previous = pt
                    gap = int(counts[-2 + delivered] - counts[-1 - delivered])
                    forced = i in ctx["forced"]
                    rows.append({"window": i, "step": i + 1, "native_action": action,
                                 "safe_action": delivered, "forced_preparation": forced,
                                 "mismatch": action != delivered, "output_counts": counts[-2:].astype(int).tolist(),
                                 "desired_count_gap": gap, "model_action_exact": pa == action,
                                 "model_counts_exact": bool(np.array_equal(pc[-2:], counts[-2:])),
                                 "model_output_spikes_exact": bool(np.array_equal(pt["dense_spikes"][:, -2:],
                                                                                trace["dense_spikes"][:, -2:]))})
                    for dest, values in ((native, {"observations": obs.copy(), "start_v": start_v,
                                                  "actions": action, "counts": counts, **trace}),
                                         (predicted, {"observations": obs.copy(), "start_v": model_start,
                                                      "actions": pa, "counts": pc, **pt})):
                        for key, value in values.items():
                            dest.setdefault(key, []).append(value)
                    obs, _, term, trunc, _ = env.step(delivered)
                    assert not (term or trunc)
                    np.testing.assert_array_equal(env.unwrapped.state, safe_curves["states"][i])
                native = {k: np.asarray(v) for k, v in native.items()}
                predicted = {k: np.asarray(v) for k, v in predicted.items()}
                for key, value in (("native", native), ("model", predicted)):
                    dest = output / "baseline" / name / key
                    unit = complete(dest)
                    if unit:
                        saved = arrays(unit)
                        assert saved.keys() == value.keys()
                        for k in value:
                            np.testing.assert_array_equal(saved[k], value[k])
                    else:
                        save_unit(dest, {}, value)
                result = {"trial": name, "collection": case["collection"], "input_record": case["input_record"],
                          "rows": rows, "safe_actions": path["actions"],
                          "native_record": receipt(complete(output / "baseline" / name / "native"), output),
                          "model_record": receipt(complete(output / "baseline" / name / "model"), output),
                          "model_initial_v": raw["initial"].tolist(),
                          "nonforced_mismatch_windows": [r["window"] for r in rows if r["mismatch"] and not r["forced_preparation"]],
                          "all_mismatch_windows": [r["window"] for r in rows if r["mismatch"]]}
                results.append(result)
                print(name, len(result["nonforced_mismatch_windows"]), "nonforced mismatches", flush=True)
            finally:
                env.close()
        write_json(output / "summary.json", {"plan": plan, "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("safe", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.safe.resolve(), a.output.resolve())
