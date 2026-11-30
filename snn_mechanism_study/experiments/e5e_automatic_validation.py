"""Eight new episode/deletion conditions; freeze all24 forecasts before native truth."""

import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_automatic_protection_model import VARIANTS
from .e5e_automatic_validation_core import rollout, evaluate_gate
from .e5e_boundary_protection import COMPARE, freeze
from .e5e_cost_holdout import prepare
from .e5e_extended_recovery_validation import reference
from .e5e_portfolio_validation import context, history_registry


def run(development, source, output):
    dev = read(development / "summary.json")
    rule_unit = complete(development / "frozen_rule")
    assert rule_unit and read(complete(development / "analysis") / "review.json")["development_passed"]
    rule = read(rule_unit / "rule.json")
    assert rule["summary_sha256"] == sha(development / "summary.json")
    pinned = dict(dev["protocol"]["source_files"])
    study = Path(__file__).resolve().parents[1]
    for name in ("e5e_automatic_validation.py", "e5e_automatic_validation_core.py", "test_e5e_automatic_validation.py"):
        p = Path(__file__).with_name(name).resolve()
        pinned[str(p)] = sha(p)
    doc = study / "docs/plans/2026-11-05-e5e-automatic-prospective-validation.md"
    pinned[str(doc)] = sha(doc)
    pinned[str(rule_unit / "rule.json")] = sha(rule_unit / "rule.json")
    parent_root = source.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    inv = complete(parent_root / "inventory")
    parents = read(inv / "inventory.json")["networks"]
    assert len(parents) == 8
    pinned[str(inv / "inventory.json")] = sha(inv / "inventory.json")
    trials = [{"id": f"p{i:02d}", "network_seed": p["network_seed"], "episode": 61264001 + i,
               "deletion": 71264001 + i, "parent_reference": p["reference"]} for i, p in enumerate(parents)]
    seen, history, draws = history_registry(output.parent, output, parent_root)
    assert not seen.intersection(t[k] for t in trials for k in ("episode", "deletion"))
    assert all(sha(Path(p)) == h for p, h in pinned.items())
    protocol = {"scope": "8 known mothers, each new episode and new20%HH deletion; no training here",
        "trials": trials, "variants": list(VARIANTS), "primary": "automatic", "assistance": 256, "horizon": 512,
        "native_limit": 24, "preparation_records": 8, "history": history, "source_files": pinned,
        "frozen_rule": receipt(rule_unit, development), "rule_sha256": sha(rule_unit / "rule.json"),
        "gate": {"primary_whole_output_and_actions_required": 8, "duration_and_failure_required": 8,
                 "regressions_max": 0, "actual_survival_harms_max": 0, "active_guard_cases_min": 1},
        "authorization": {"new_conditions": "按8新条件、三组24条真值验证（推荐）",
                          "new_parents_conditional": "通过后按8新网上限推进（推荐）",
                          "new_parent_target": 8, "attempts_max": 12, "training_cap_each": 20000,
                          "new_parent_truth_limit": 24, "screening_extra": True},
        "new_parents_only_after_numeric_gate_and_independent_review": True,
        "no_refit_retune_replacement": True}
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        freeze(output / "validation_manifest", "manifest.json", protocol)
        freeze(output / "collection_plan", "plan.json", protocol)
        for p, digest in pinned.items():
            path = Path(p)
            if path.suffix == ".py" and path.is_relative_to(study):
                dest = output / "execution_sources" / path.relative_to(study)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(path, dest)
                assert sha(dest) == digest
        (output / "normalization").mkdir(exist_ok=True)
        norm = source / "normalization/encoder.json"
        dest = output / "normalization/encoder.json"
        if not dest.exists():
            shutil.copy2(norm, dest)
        assert sha(dest) == sha(norm)
        enc = encoder(output)
        old = read(source / "summary.json")
        ocase = next(c for c in old["cases"] if c["id"] == "v04")
        odec = next(d for d in old["decisions"] if d["case"] == "v04")
        cal = complete(output / "calibration")
        if not cal:
            oi = check_ref(source, ocase["input"])
            ctx = context(oi, enc)
            try:
                ref = read(check_ref(source, ocase["reference"]) / "reference.json")["actions"]
                _, curves = rollout(ctx, arrays(oi), enc, ref, "original", False)
                saved = arrays(check_ref(source, odec["candidate_forecasts"]["legacy"]))
                for key in COMPARE:
                    np.testing.assert_array_equal(curves[key], saved[key])
                save_unit(output / "calibration", {"check.json": {"old512_forecast_bitwise_original": True,
                    "source": odec["candidate_forecasts"]["legacy"], "not_new_condition": True}})
            finally:
                ctx["env"].close()
        contexts, raws, refs, cases, forecasts = {}, {}, {}, [], {}
        try:
            for t in trials:
                name = t["id"]
                unit = complete(output / "inputs" / name)
                if not unit:
                    w0 = arrays(check_ref(parent_root, t["parent_reference"]))["w0"]
                    adjacency = (w0 != 0).astype(np.uint8)
                    n = int(.2 * len(hh_edges(adjacency)))
                    edges = sample_edges(adjacency, n, t["deletion"])
                    wd = w0.copy()
                    wd[tuple(edges.T)] = 0.
                    signature = hashlib.sha256(wd.tobytes()).hexdigest()
                    known = set()
                    for seed in draws.get(t["network_seed"], set()):
                        past = w0.copy()
                        past[tuple(sample_edges(adjacency, n, seed).T)] = 0.
                        known.add(hashlib.sha256(past.tobytes()).hexdigest())
                    for group in read(parent_root / "plan.json")["groups"]:
                        if group["network_seed"] == t["network_seed"]:
                            known.add(hashlib.sha256(arrays(check_ref(parent_root, group["input_reference"]))["wd"].tobytes()).hexdigest())
                    assert signature not in known
                    snap, initial, anchor = prepare(w0, enc, t["episode"])
                    env, obs = clone(snap)
                    env._max_episode_steps = env._elapsed_steps + 512
                    cp = capture(env, obs)
                    env.close()
                    unit = save_unit(output / "inputs" / name, {"input.json": {**t, "checkpoint": cp,
                        "requested_anchor": 80, "actual_anchor": anchor, "wd_sha256": signature,
                        "registered_edge_draws_compared": len(known), "distinct_registered_edge_set": True,
                        "actual_deletion_fraction": n / len(hh_edges(adjacency)), "rule_sha256": protocol["rule_sha256"]}},
                        {"w0": w0, "wd": wd, "initial_v": initial, "edges": edges})
                raws[name] = arrays(unit)
                ctx = contexts[name] = context(unit, enc)
                ref, ru = reference(ctx, output / "references" / name)
                refs[name] = ref["actions"]
                cases.append({**t, "input": receipt(unit, output), "reference": receipt(ru, output),
                              "reference_available": ref["found"]})
                for variant in VARIANTS:
                    key = name + "_" + variant
                    pu = complete(output / "forecasts" / key)
                    if not pu:
                        report, curves = rollout(ctx, raws[name], enc, refs[name], variant, False)
                        pu = save_unit(output / "forecasts" / key, {"report.json": report}, curves)
                    forecasts[key] = {"case": name, "variant": variant, "record": receipt(pu, output),
                                      "metrics": read(pu / "report.json")["metrics"]}
                    write_json(output / "status.json", {"stage": "predictions", "completed": len(forecasts), "planned": 24})
                    print("forecast", key, forecasts[key]["metrics"]["steps"], flush=True)
            assert len(forecasts) == 24
            freeze(output / "prediction_gate", "gate.json", {"protocol": protocol, "cases": cases, "forecasts": forecasts})
            results = {}
            for t in trials:
                name = t["id"]
                for variant in VARIANTS:
                    key = name + "_" + variant
                    pu = check_ref(output, forecasts[key]["record"])
                    pr, pred = read(pu / "report.json"), arrays(pu)
                    tu = complete(output / "truth" / key)
                    if not tu:
                        report, curves = rollout(contexts[name], raws[name], enc, refs[name], variant, True)
                        tu = save_unit(output / "truth" / key, {"report.json": report}, curves)
                    tr, actual = read(tu / "report.json"), arrays(tu)
                    results[key] = {"case": name, "variant": variant, "prediction": pr["metrics"], "truth": tr["metrics"],
                        "record": receipt(tu, output), "whole_actions_exact": bool(np.array_equal(pred["actions"], actual["actions"])),
                        "whole_outputs_exact": bool(np.array_equal(pred["output_spikes"], actual["output_spikes"])),
                        "whole_environment_exact": bool(np.array_equal(pred["environment_states"], actual["environment_states"])),
                        "operating_choices_exact": [r["pulse"] for r in pr["ledger"]] == [r["pulse"] for r in tr["ledger"]]}
                    print("truth", key, tr["metrics"]["steps"], results[key]["whole_actions_exact"], flush=True)
                    write_json(output / "status.json", {"stage": "truth", "completed": len(results), "planned": 24})
            assert all(sha(Path(p)) == h for p, h in pinned.items())
            write_json(output / "summary.json", {"protocol": protocol, "cases": cases, "forecasts": forecasts, "results": results})
            verdict = evaluate_gate(results)
            freeze(output / "numeric_verdict", "verdict.json", {**verdict, "summary_sha256": sha(output / "summary.json")})
            write_json(output / "status.json", {"status": "completed_pending_independent_review", "forecasts": 24,
                "native_truth": 24, "numeric_gate_passed": verdict["passed"], "new_training": 0})
            print("NUMERIC GATE", verdict, flush=True)
        finally:
            for ctx in contexts.values():
                ctx["env"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("development", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.development.resolve(), args.source.resolve(), args.output.resolve())
