"""Eight fresh conditions after freezing the three-candidate portfolio rule."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_action_recoverability import restore
from .e5e_cost_holdout import prepare
from .e5e_extended_recovery_core import branch as legacy_branch
from .e5e_extended_recovery_validation import reference, seed_values
from .e5e_feasible_neural_core import beneficial, native_branch, plan as joint_plan, survival_score
from .e5e_portfolio_selection import freeze, select
from .e5e_repeated import VoltageMemory


POLICIES = ("none", "legacy", "joint")


def dictionaries(value):
    if isinstance(value, dict):
        yield value
        for v in value.values():
            yield from dictionaries(v)
    elif isinstance(value, list):
        for v in value:
            yield from dictionaries(v)


def history_registry(results, output, source):
    files = set(results.glob("E5E*/collection_plan/attempt_*/plan.json"))
    files.update(results.glob("E5E*/plan/attempt_*/plan.json"))
    files.update(results.glob("E5E*/plan.json"))
    files.update(results.glob("E5E*/frozen_rule/attempt_*/rule.json"))
    files.add(source / "plan.json")
    files = sorted(p for p in files if not p.resolve().is_relative_to(output.resolve()))
    seen, history, draws = set(), {}, {}
    for p in files:
        value = read(p)
        seed_values(value, seen)
        history[p.relative_to(results).as_posix()] = sha(p)
        for d in dictionaries(value):
            parent = d.get("network_seed")
            seed = next((d[k] for k in ("deletion", "deletion_seed", "edge_seed")
                         if type(d.get(k)) is int), None)
            if type(parent) is int and seed is not None:
                draws.setdefault(parent, set()).add(seed)
    return seen, history, draws


def context(input_unit, enc):
    raw, meta = arrays(input_unit), read(input_unit / "input.json")
    env, obs = restore(meta["checkpoint"])
    return {"env": env, "obs": obs, "actor": VoltageMemory(raw["w0"], raw["wd"], raw["initial_v"]),
            "prior": None, "native_v": raw["initial_v"], "forced": {}, "checkpoint": meta["checkpoint"],
            "args": (raw["w0"], raw["wd"], raw["initial_v"], enc, meta["checkpoint"])}


def run(rule_root, output):
    rule_unit = complete(rule_root / "frozen_rule")
    assert rule_unit is not None
    rule = read(rule_unit / "rule.json")
    assert sha(Path(__file__).with_name("e5e_portfolio_selection.py")) == rule["selector_sha256"]
    for n, digest in rule["shared_code"].items():
        assert sha(Path(__file__).with_name(n)) == digest
    assert sha(rule_root / "development_summary.json") == rule["development_summary_sha256"]
    results = output.parent
    old = results / "E5E_M1_extended_recovery_validation_20261104_v1"
    old_plan = read(old / "summary.json")["plan"]
    for n, digest in old_plan["code"].items():
        assert sha(Path(__file__).with_name(n)) == digest
    source = results / "E5D_M1_new_parents_20261030T101447_337f88"
    assert sha(source / "normalization/encoder.json") == old_plan["encoder_sha256"]
    enc = encoder(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    assert len(parents) == 8
    trials = [{"id": f"v{i:02d}", "network_seed": p["network_seed"],
               "episode": 61263001 + i, "deletion": 71263001 + i} for i, p in enumerate(parents)]
    seen, history, draws = history_registry(results, output, source)
    assert not seen.intersection(t[k] for t in trials for k in ("episode", "deletion"))
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        code_names = ("e5e_portfolio_validation.py", "e5e_portfolio_selection.py",
                      "e5e_feasible_neural_core.py", "e5e_extended_recovery_core.py",
                      "e5e_extended_recovery_validation.py", "e5e_safe_action_closed_loop.py",
                      "e5e_safe_action_inverse.py", "e5e_repeated.py", "e5e_action_recoverability.py")
        protocol = {"scope": "8 new episode-lesion conditions in known parents; no new-parent claim",
                    "frozen_rule_root": rule_root.name, "frozen_rule": receipt(rule_unit, rule_root),
                    "rule_sha256": sha(rule_unit / "rule.json"), "trials": trials, "history": history,
                    "assistance": 256, "observation": 512, "raw_policies": list(POLICIES),
                    "logical_arms": ["none", "legacy_gate", "joint_gate", "portfolio"],
                    "truth_limit": 24, "logical_branches": 32, "preparation_records": 8,
                    "new_training": 0, "replacement_allowed": False,
                    "encoder_sha256": sha(source / "normalization/encoder.json"),
                    "code": {n: sha(Path(__file__).with_name(n)) for n in code_names}}
        freeze(output / "validation_manifest", "manifest.json", protocol)
        cases, contexts, references, forecasts, decisions = [], {}, {}, {}, []
        try:
            for t, parent in zip(trials, parents):
                name = t["id"]
                dest = output / "inputs" / name
                unit = complete(dest)
                if not unit:
                    w0 = arrays(check_ref(source, parent["reference"]))["w0"]
                    adjacency = (w0 != 0).astype(np.uint8)
                    count = int(.2 * len(hh_edges(adjacency)))
                    edges = sample_edges(adjacency, count, t["deletion"])
                    wd = w0.copy()
                    wd[tuple(edges.T)] = 0.
                    signature = hashlib.sha256(wd.tobytes()).hexdigest()
                    known = set()
                    for seed in draws.get(t["network_seed"], set()):
                        past = w0.copy()
                        past[tuple(sample_edges(adjacency, count, seed).T)] = 0.
                        known.add(hashlib.sha256(past.tobytes()).hexdigest())
                    for group in read(source / "plan.json")["groups"]:
                        if group["network_seed"] == t["network_seed"]:
                            past = arrays(check_ref(source, group["input_reference"]))["wd"]
                            known.add(hashlib.sha256(past.tobytes()).hexdigest())
                    assert signature not in known
                    start, initial, anchor = prepare(w0, enc, t["episode"])
                    env, obs = clone(start)
                    env._max_episode_steps = env._elapsed_steps + 512
                    cp = capture(env, obs)
                    env.close()
                    unit = save_unit(dest, {"input.json": {**t, "requested_anchor": 80, "actual_anchor": anchor,
                                                          "checkpoint": cp, "rule_sha256": protocol["rule_sha256"],
                                                          "wd_sha256": signature, "distinct_registered_edge_set": True,
                                                          "registered_edge_draws_compared": len(known),
                                                          "actual_deletion_fraction": count / len(hh_edges(adjacency))}},
                                     {"w0": w0, "wd": wd, "initial_v": initial, "edges": edges})
                raw, meta = arrays(unit), read(unit / "input.json")
                assert meta["episode"] == t["episode"] and meta["deletion"] == t["deletion"]
                assert meta["rule_sha256"] == protocol["rule_sha256"]
                assert hashlib.sha256(raw["wd"].tobytes()).hexdigest() == meta["wd_sha256"]
                ctx = contexts[name] = context(unit, enc)
                ref, ref_unit = reference(ctx, output / "legacy_references" / name)
                references[name] = ref["actions"]
                cases.append({**t, "actual_anchor": meta["actual_anchor"], "input": receipt(unit, output),
                              "reference": receipt(ref_unit, output), "reference_available": ref["found"]})
                candidate_metrics, candidate_refs = {}, {}
                for policy in POLICIES:
                    dest = output / "forecasts" / name / policy
                    pred_unit = complete(dest)
                    if not pred_unit:
                        if policy == "joint":
                            def progress(window, live, queries):
                                write_json(output / "status.json", {"stage": "joint_prediction", "case": name,
                                                                     "window": window, "live_paths": live,
                                                                     "queries": queries, "prepared": len(cases)})
                                if window % 64 == 1 or not live:
                                    print("planning", name, window, live, flush=True)
                            report, curves = joint_plan(ctx, progress)
                        else:
                            report, curves = legacy_branch(ctx, references[name] if policy == "legacy" else None,
                                                           policy == "legacy", False)
                        pred_unit = save_unit(dest, {"report.json": report}, curves)
                    report = read(pred_unit / "report.json")
                    candidate_metrics[policy] = report["metrics"]
                    candidate_refs[policy] = receipt(pred_unit, output)
                    forecasts[name, policy] = {"metrics": report["metrics"], "record": candidate_refs[policy]}
                    print("forecast", name, policy, report["metrics"]["steps"], flush=True)
                choice = select(candidate_metrics)
                selected = {"none": "none",
                            "legacy_gate": "legacy" if beneficial(candidate_metrics["legacy"], candidate_metrics["none"]) else "none",
                            "joint_gate": "joint" if beneficial(candidate_metrics["joint"], candidate_metrics["none"]) else "none",
                            "portfolio": choice["choice"]}
                decisions.append({"case": name, "candidate_metrics": candidate_metrics,
                                  "candidate_forecasts": candidate_refs, "portfolio_decision": choice,
                                  "logical_selection": selected})
            assert len(forecasts) == 24 and len(decisions) == 8
            freeze(output / "prediction_gate", "gate.json",
                   {"protocol": protocol, "cases": cases, "decisions": decisions})
            native_results = {}
            for t in trials:
                name = t["id"]
                for policy in POLICIES:
                    pred_unit = check_ref(output, forecasts[name, policy]["record"])
                    predicted = arrays(pred_unit)
                    dest = output / "truth" / name / policy
                    unit = complete(dest)
                    if not unit:
                        if policy == "joint":
                            report, curves = native_branch(contexts[name], predicted["actions"])
                        else:
                            report, curves = legacy_branch(contexts[name], references[name] if policy == "legacy" else None,
                                                           policy == "legacy", True)
                        unit = save_unit(dest, {"report.json": report}, curves)
                    report, curves = read(unit / "report.json"), arrays(unit)
                    pred_report = read(pred_unit / "report.json")
                    assert np.array_equal(curves["actions"], curves["controller_actions"])
                    assert np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])
                    assert not curves["injection"][256:].any()
                    assert np.count_nonzero(curves["injection"]) == report["metrics"]["pulse_count"]
                    native_results[name + "_" + policy] = {
                        "case": name, "policy": policy, "prediction": forecasts[name, policy]["metrics"],
                        "truth": report["metrics"], "record": receipt(unit, output),
                        "whole_actions_exact": np.array_equal(curves["actions"], predicted["actions"]),
                        "whole_environment_states_exact": np.array_equal(curves["environment_states"], predicted["environment_states"]),
                        "whole_output_spikes_exact": np.array_equal(curves["output_spikes"], predicted["output_spikes"]),
                        "decisions_exact": [r["pulse"] for r in report["ledger"]] ==
                                           [r["pulse"] for r in pred_report["ledger"]]}
                    write_json(output / "status.json", {"stage": "truth", "completed": len(native_results), "planned": 24})
                    print("truth", name, policy, report["metrics"]["steps"], flush=True)
            logical = []
            for d in decisions:
                name = d["case"]
                base = native_results[name + "_none"]["truth"]
                best_score = max(survival_score(native_results[name + "_" + p]["truth"]) for p in POLICIES)
                for arm, chosen in d["logical_selection"].items():
                    result = native_results[name + "_" + chosen]
                    logical.append({"case": name, "arm": arm, "selected_policy": chosen, "native": result,
                                    "improved": survival_score(result["truth"]) > survival_score(base),
                                    "harmed": survival_score(result["truth"]) < survival_score(base),
                                    "survival_regret_in_tested_candidates": survival_score(result["truth"]) < best_score})
            assert len(native_results) == 24 and len(logical) == 32
            write_json(output / "summary.json", {"protocol": protocol, "cases": cases, "decisions": decisions,
                                               "raw_results": native_results, "results": logical})
            write_json(output / "status.json", {"status": "completed", "new_conditions": 8,
                                               "native_branches": 24, "logical_branches": 32,
                                               "preparation_records": 8, "new_training": 0})
        finally:
            for ctx in contexts.values():
                ctx["env"].close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rule_root", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    run(a.rule_root.resolve(), a.output.resolve())
