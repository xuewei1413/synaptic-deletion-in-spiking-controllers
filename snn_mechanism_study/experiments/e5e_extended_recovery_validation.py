"""Approved 28-branch development followed by frozen 16-branch condition validation."""

import argparse
from copy import copy, deepcopy
import hashlib
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_action_recoverability import restore
from .e5e_cost_holdout import prepare
from .e5e_extended_recovery_core import ASSIST, HORIZON, branch, plan_actions
from .e5e_repeated import VoltageMemory
from .e5e_two_boundary_search import context


PERTURBATIONS = (
    ("zero", 0, 0.), ("x_minus", 0, -.0001), ("x_plus", 0, .0001),
    ("theta_minus", 2, -float(np.deg2rad(.01))), ("theta_plus", 2, float(np.deg2rad(.01))),
)


def frozen_unit(parent, name, value):
    old = complete(parent)
    if old:
        assert read(old / name) == value
        return old
    return save_unit(parent, {name: value})


def changed_context(ctx, coordinate, delta):
    env = deepcopy(ctx["env"])
    state = np.asarray(env.unwrapped.state).copy()
    state[coordinate] += delta
    env.unwrapped.state = state
    obs = state.astype(np.float32)
    env._max_episode_steps = env._elapsed_steps + HORIZON
    return {**ctx, "env": env, "obs": obs, "actor": copy(ctx["actor"]),
            "native_v": ctx["native_v"].copy(), "checkpoint": capture(env, obs)}


def reference(ctx, dest):
    old = complete(dest)
    if old:
        return read(old / "reference.json"), old
    attempts = []
    actions = None
    for width in (256, 4096):
        result = plan_actions(ctx["checkpoint"], ctx["forced"], width)
        attempts.append(result)
        if result["found"]:
            actions = result["actions"]
            break
    # Reconstruct every successful plan in the unmodified native environment.
    if actions is not None:
        env, _ = restore(ctx["checkpoint"])
        try:
            for i, action in enumerate(actions):
                assert i not in ctx["forced"] or action == ctx["forced"][i]
                _, _, term, trunc, _ = env.step(action)
                assert not (term or trunc)
            np.testing.assert_array_equal(env.unwrapped.state, attempts[-1]["final_state"])
        finally:
            env.close()
    value = {"actions": actions, "found": actions is not None, "attempts": attempts,
             "snapshot": ctx["checkpoint"], "forced": ctx["forced"]}
    unit = save_unit(dest, {"reference.json": value})
    return value, unit


def run_phase(root, phase, cases, contexts, definitions, rule_receipt=None):
    forecasts = []
    for definition in definitions:
        key, case_id, arm = definition["id"], definition["case"], definition["arm"]
        ctx = contexts[case_id]
        dest = root / phase / "forecasts" / key
        unit = complete(dest)
        if not unit:
            report, curves = branch(ctx, definition["reference"], arm != "none", False)
            unit = save_unit(dest, {"report.json": report}, curves)
        report = read(unit / "report.json")
        forecasts.append({"id": key, "case": case_id, "arm": arm, "record": receipt(unit, root),
                          "metrics": report["metrics"]})
        write_json(root / "status.json", {"phase": phase, "stage": "predictions",
                                          "completed": len(forecasts), "planned": len(definitions)})
        print(phase, "forecast", key, report["metrics"]["steps"], report["metrics"]["assistance_survived"], flush=True)
    seal = {"cases": cases, "definitions": definitions, "forecasts": forecasts, "frozen_rule": rule_receipt}
    frozen_unit(root / phase / "prediction_gate", "gate.json", seal)
    results = []
    for f, definition in zip(forecasts, definitions):
        assert f["id"] == definition["id"]
        key = f["id"]
        dest = root / phase / "truth" / key
        unit = complete(dest)
        if not unit:
            report, curves = branch(contexts[f["case"]], definition["reference"], f["arm"] != "none", True)
            unit = save_unit(dest, {"report.json": report}, curves)
        report, curves = read(unit / "report.json"), arrays(unit)
        pu = check_ref(root, f["record"])
        pred, pr = arrays(pu), read(pu / "report.json")
        ctx = contexts[f["case"]]
        nonforced = [i for i in range(len(curves["actions"])) if i not in ctx["forced"]]
        assert np.array_equal(curves["actions"][nonforced], curves["controller_actions"][nonforced])
        assert np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])
        assert not curves["injection"][ASSIST:].any()
        assert np.count_nonzero(curves["injection"]) == report["metrics"]["pulse_count"]
        result = {"id": key, "case": f["case"], "arm": f["arm"], "prediction": f["metrics"],
                  "truth": report["metrics"], "record": receipt(unit, root),
                  "whole_actions_exact": np.array_equal(curves["actions"], pred["actions"]),
                  "whole_environment_states_exact": np.array_equal(curves["environment_states"], pred["environment_states"]),
                  "whole_output_spikes_exact": np.array_equal(curves["output_spikes"], pred["output_spikes"]),
                  "decisions_exact": [r["pulse"] for r in report["ledger"]] == [r["pulse"] for r in pr["ledger"]]}
        results.append(result)
        write_json(root / "status.json", {"phase": phase, "stage": "truth",
                                          "completed": len(results), "planned": len(definitions)})
        print(phase, "truth", key, report["metrics"]["steps"], report["metrics"]["assistance_survived"],
              report["metrics"]["pulse_count"], flush=True)
    write_json(root / phase / "summary.json", {"cases": cases, "results": results})
    return results


def seed_values(value, found):
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("episode", "episode_seed", "deletion", "deletion_seed", "edge_seed") and type(v) is int:
                found.add(v)
            else:
                seed_values(v, found)
    elif isinstance(value, list):
        for v in value:
            seed_values(v, found)


def run(results, root):
    safe = results / "E5E_M1_action_recoverability_20261104_v1"
    inverse = results / "E5E_M1_safe_action_inverse_20261104_v1"
    closed = results / "E5E_M1_safe_action_closed_loop_20261104_v1"
    search = results / "E5E_M1_two_boundary_search_20261104_v1"
    source = results / "E5D_M1_new_parents_20261030T101447_337f88"
    old = read(complete(search / "prediction_gate") / "gate.json")
    assert sha(Path(__file__).with_name("e5e_safe_action_closed_loop.py")) == read(closed / "summary.json")["plan"]["code_sha256"]
    assert sha(Path(__file__).with_name("e5e_safe_action_inverse.py")) == read(inverse / "summary.json")["plan"]["code_sha256"]
    for name, digest in old["plan"]["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    enc = encoder(source)
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    assert len(parents) == 8
    holdout = [{"id": f"h{i:02d}", "network_seed": p["network_seed"],
                "episode": 61261001 + i, "deletion": 71261001 + i} for i, p in enumerate(parents)]
    historical = set()
    history = {}
    for path in sorted(results.glob("E5E*/collection_plan/attempt_*/plan.json")):
        seed_values(read(path), historical)
        history[str(path.relative_to(results))] = sha(path)
    seed_values(read(source / "plan.json"), historical)
    assert not historical.intersection(t[k] for t in holdout for k in ("episode", "deletion"))
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        code_names = ("e5e_extended_recovery_validation.py", "e5e_extended_recovery_core.py",
                      "e5e_action_recoverability.py", "e5e_safe_action_closed_loop.py",
                      "e5e_safe_action_inverse.py", "e5e_repeated.py", "e5e_two_boundary_search.py")
        plan = {"approved": "44 distinct branches; 28 development then 16 frozen-condition validation",
                "assistance": ASSIST, "observation": HORIZON, "perturbations": list(PERTURBATIONS),
                "holdout": holdout, "history": history,
                "code": {n: sha(Path(__file__).with_name(n)) for n in code_names},
                "policy_reference_sha256": sha(closed / "summary.json"),
                "source_gate_sha256": sha(complete(search / "prediction_gate") / "gate.json"),
                "encoder_sha256": sha(source / "normalization/encoder.json"),
                "max_operations_per_window": 1, "max_operations_per_branch": ASSIST,
                "max_total_amplitude": ASSIST * 1.8, "ref_search_widths": [256, 4096],
                "holdout_training": 0, "replacement_allowed": False,
                "native_hidden_state_injected_into_predictor": False,
                "freeze_after_development_even_if_unsuccessful": True}
        # JSON normalization keeps tuple-valued protocol fields identical on resume.
        plan["perturbations"] = [list(p) for p in PERTURBATIONS]
        frozen_unit(root / "plan", "plan.json", plan)
        contexts, cases, definitions = {}, [], []
        try:
            for name in ("s091", "s204"):
                c = next(c for c in old["results"] if c["trial"] == name)
                rec = check_ref(results / c["collection"], c["input_record"])
                ctx0 = context(arrays(rec), read(rec / "start.json"), read(rec / "result.json"), enc)
                nominal_ctx = changed_context(ctx0, 0, 0.)
                try:
                    nominal, nominal_unit = reference(nominal_ctx, root / "development/references" / name / "zero")
                    for label, coordinate, delta in PERTURBATIONS:
                        case_id = name + "_" + label
                        ctx = changed_context(ctx0, coordinate, delta)
                        contexts[case_id] = ctx
                        replanned, ref_unit = (nominal, nominal_unit) if label == "zero" else reference(
                            ctx, root / "development/references" / name / label)
                        input_unit = frozen_unit(root / "development/inputs" / case_id, "input.json",
                                                 {"checkpoint": ctx["checkpoint"], "forced": ctx["forced"],
                                                  "native_v": ctx["native_v"].tolist(), "source_record": c["input_record"],
                                                  "coordinate": coordinate, "delta": delta})
                        cases.append({"id": case_id, "parent_case": name, "perturbation": label,
                                      "input": receipt(input_unit, root), "nominal_reference": receipt(nominal_unit, root),
                                      "replanned_reference": receipt(ref_unit, root),
                                      "reference_available": replanned["found"]})
                        arms = ["none", "replanned"] if label == "zero" else ["none", "fixed", "replanned"]
                        for arm in arms:
                            ref = None if arm == "none" else nominal["actions"] if arm == "fixed" else replanned["actions"]
                            definitions.append({"id": case_id + "_" + arm, "case": case_id, "arm": arm,
                                                "reference": ref})
                        print("prepared development", case_id, replanned["found"], flush=True)
                finally:
                    ctx0["env"].close()
                    nominal_ctx["env"].close()
            assert len(definitions) == 28
            run_phase(root, "development", cases, contexts, definitions)
        finally:
            for ctx in contexts.values():
                ctx["env"].close()
        freeze_value = {"plan": plan, "development_summary_sha256": sha(root / "development/summary.json"),
                        "rule": "same initial-state planner and online inverse without tuning",
                        "no_holdout_truth_or_references_used": True}
        rule_unit = frozen_unit(root / "frozen_rule", "rule.json", freeze_value)
        write_json(root / "status.json", {"phase": "holdout", "stage": "rule_frozen"})
        contexts, cases, definitions = {}, [], []
        try:
            for t, parent in zip(holdout, parents):
                name = t["id"]
                assert t["network_seed"] == parent["network_seed"]
                dest = root / "holdout/inputs" / name
                unit = complete(dest)
                if not unit:
                    w0 = arrays(check_ref(source, parent["reference"]))["w0"]
                    adj = (w0 != 0).astype(np.uint8)
                    edges = sample_edges(adj, int(.2 * len(hh_edges(adj))), t["deletion"])
                    wd = w0.copy()
                    wd[tuple(edges.T)] = 0.
                    start, v, actual_anchor = prepare(w0, enc, t["episode"])
                    env, obs = clone(start)
                    env._max_episode_steps = env._elapsed_steps + HORIZON
                    cp = capture(env, obs)
                    env.close()
                    unit = save_unit(dest, {"input.json": {**t, "requested_anchor": 80, "actual_anchor": actual_anchor,
                                                          "checkpoint": cp, "frozen_rule": receipt(rule_unit, root)}},
                                     {"w0": w0, "wd": wd, "initial_v": v, "edges": edges})
                raw, meta = arrays(unit), read(unit / "input.json")
                assert meta["episode"] == t["episode"] and meta["deletion"] == t["deletion"]
                assert meta["frozen_rule"] == receipt(rule_unit, root)
                env, obs = restore(meta["checkpoint"])
                ctx = {"env": env, "obs": obs, "actor": VoltageMemory(raw["w0"], raw["wd"], raw["initial_v"]),
                       "prior": None, "native_v": raw["initial_v"], "forced": {}, "checkpoint": meta["checkpoint"],
                       "args": (raw["w0"], raw["wd"], raw["initial_v"], enc, meta["checkpoint"])}
                contexts[name] = ctx
                ref, ru = reference(ctx, root / "holdout/references" / name)
                cases.append({**t, "actual_anchor": meta["actual_anchor"], "input": receipt(unit, root),
                              "reference": receipt(ru, root), "reference_available": ref["found"]})
                definitions.extend({"id": name + "_" + arm, "case": name, "arm": arm,
                                    "reference": None if arm == "none" else ref["actions"]} for arm in ("none", "replanned"))
                print("prepared holdout", name, ref["found"], flush=True)
            assert len(definitions) == 16
            run_phase(root, "holdout", cases, contexts, definitions, receipt(rule_unit, root))
        finally:
            for ctx in contexts.values():
                ctx["env"].close()
        write_json(root / "summary.json", {"plan": plan, "development": read(root / "development/summary.json"),
                                           "holdout": read(root / "holdout/summary.json"),
                                           "frozen_rule": receipt(rule_unit, root)})
        write_json(root / "status.json", {"status": "completed", "development_branches": 28, "holdout_branches": 16})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    run(a.results.resolve(), a.output.resolve())
