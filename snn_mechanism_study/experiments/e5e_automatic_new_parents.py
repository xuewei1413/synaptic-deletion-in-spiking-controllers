"""Conditional, generation-resumable new mothers and frozen24-branch validation."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.storage import PROJECT, arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e6_joint_holdout.storage import collect_seeds
from .e6_new_networks.training import train, accepted, max_generations
from .e5e_automatic_protection_model import VARIANTS
from .e5e_automatic_validation_core import rollout, evaluate_gate
from .e5e_boundary_protection import freeze
from .e5e_cost_holdout import prepare as prepare_start
from .e5e_extended_recovery_validation import reference
from .e5e_portfolio_validation import context, history_registry


def configuration(previous):
    cfg = dict(previous)
    cfg.update(schema="E5E-automatic-new-mothers-v1", target_networks=8, training_budget_cap=20000,
        evolution_seeds=list(range(261300100, 261300112)), train_seeds=list(range(261301000, 261301100)),
        selection_seeds=list(range(261302000, 261302010)), screen_seeds=list(range(261303000, 261303020)),
        record_seeds=list(range(61265001, 61265009)), deletion_seeds=list(range(71265001, 71265009)),
        requested_steps=[80] * 8, screen_mean_minimum=450., models=list(VARIANTS), primary_model="automatic",
        validation_truth_limit=24, prediction_limit=24, normalization_refit=False, prediction_refit=False)
    assert max_generations(cfg) == 166 and cfg["pop_size"] * cfg["episodes_per_candidate"] == 120
    return cfg


def verify(root):
    m = read(root / "manifest.json")
    assert sha(root / "config.json") == m["config_sha256"]
    assert sha(root / "normalization/encoder.json") == m["encoder_sha256"]
    assert all(sha(Path(p)) == h for p, h in m["pinned"].items())
    release = check_ref(Path(m["previous_validation"]), m["previous_training_release"])
    assert read(release / "release.json")["authorized_target"] == 8
    return read(root / "config.json")


def prepare(validation, development, root):
    if (root / "manifest.json").exists():
        verify(root)
        return
    release = complete(validation / "training_release")
    assert release is not None, "Prior numeric gate plus independent review must release training"
    previous_review = read(complete(validation / "analysis") / "review.json")
    assert previous_review["passed"] and previous_review["training_released"]
    old_root = root.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    cfg = configuration(read(old_root / "config.json"))
    history, seen = {}, set()
    paths = set(root.parent.glob("*/config.json")) | set(root.parent.glob("*/plan.json"))
    paths |= set(root.parent.glob("E5E*/collection_plan/attempt_*/plan.json"))
    for p in sorted(paths):
        if p.resolve().is_relative_to(root.resolve()):
            continue
        history[str(p.resolve())] = sha(p)
        seen.update(collect_seeds(read(p)))
    groups = [set(cfg[k]) for k in ("evolution_seeds", "train_seeds", "selection_seeds", "screen_seeds", "record_seeds", "deletion_seeds")]
    assert all(not(s & seen) and all(not(s & earlier) for earlier in groups[:i]) for i, s in enumerate(groups))
    study = Path(__file__).resolve().parents[1]
    pinned = dict(read(validation / "summary.json")["protocol"]["source_files"])
    for rel, digest in read(old_root / "manifest.json")["source_sha256"].items():
        pinned[str(PROJECT / rel)] = digest
    for name in ("e5e_automatic_new_parents.py", "test_e5e_automatic_new_parents.py", "e5e_automatic_validation_review.py"):
        p = Path(__file__).with_name(name)
        pinned[str(p.resolve())] = sha(p)
    doc = study / "docs/plans/2026-11-05-e5e-automatic-new-parent-pipeline.md"
    pinned[str(doc)] = sha(doc)
    pinned.update(history)
    for unit in (release, complete(validation / "analysis"), complete(development / "frozen_rule")):
        for p in unit.iterdir():
            if p.is_file():
                pinned[str(p.resolve())] = sha(p)
    assert all(sha(Path(p)) == h for p, h in pinned.items())
    old_weights = {}
    for p in root.parent.glob("*/networks/*/attempt_*/network.json"):
        meta = read(p)
        if "weights_sha256" in meta:
            old_weights[meta["weights_sha256"]] = meta["network_seed"]
    assert old_weights
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", cfg)
    (root / "normalization").mkdir(exist_ok=True)
    shutil.copy2(validation / "normalization/encoder.json", root / "normalization/encoder.json")
    manifest = {"schema": cfg["schema"], "pinned": pinned, "config_sha256": sha(root / "config.json"),
        "encoder_sha256": sha(root / "normalization/encoder.json"), "previous_validation": str(validation),
        "previous_training_release": receipt(release, validation), "development": str(development),
        "old_parent_weights": [{"network_seed": seed, "weights_sha256": h} for h, seed in sorted(old_weights.items())]}
    write_json(root / "manifest.json", manifest)
    for p, h in pinned.items():
        path = Path(p)
        if path.suffix == ".py" and path.is_relative_to(PROJECT):
            dest = root / "execution_sources" / path.relative_to(PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            assert sha(dest) == h
    save_unit(root / "authorization", {"authorization.json": {"target": 8, "attempts_max": 12,
        "training_cap_each": 20000, "training_full_generation_cap_each": 19920,
        "selection_screening_extra": True, "native_truth_limit": 24, "no_prediction_selection": True,
        "previous_release": receipt(release, validation), "human_answer": "通过后按8新网上限推进（推荐）"}})
    status(root, "prepared")


def status(root, stage):
    cfg = read(root / "config.json")
    generations = list((root / "training").glob("*/generations/*/attempt_*/completion.json"))
    attempts = [seed for seed in cfg["evolution_seeds"] if complete(root / "training" / f"n{seed}" / "result")]
    pending = next((seed for seed in cfg["evolution_seeds"] if seed not in attempts), cfg["evolution_seeds"][-1])
    current = list((root / "training" / f"n{pending}" / "generations").glob("*/attempt_*/completion.json"))
    write_json(root / "status.json", {"status": stage, "accepted_networks": len(accepted(root, cfg)), "target": 8,
        "attempts_finished": len(attempts), "attempts_max": 12, "current_network_seed": pending,
        "current_generation": len(current), "generations_per_attempt": 166,
        "training_generations_complete": len(generations), "training_episodes_complete": 120 * len(generations),
        "formal_native_complete": len(list((root / "truth").glob("*/attempt_*/completion.json"))), "formal_native_limit": 24})


def validate(root):
    cfg = verify(root)
    tg = read(complete(root / "training_gate") / "gate.json")
    assert tg["status"] == "eligible_networks_frozen"
    networks = accepted(root, cfg)
    assert len(networks) == 8
    freeze(root / "inventory", "inventory.json", {"networks": networks, "selected_on_original_task_only": True})
    manifest = read(root / "manifest.json")
    development = Path(manifest["development"])
    rule_unit = complete(development / "frozen_rule")
    trials = [{"id": f"n{i:02d}", "network_seed": n["network_seed"], "episode": cfg["record_seeds"][i],
               "deletion": cfg["deletion_seeds"][i], "parent_reference": n["reference"]} for i, n in enumerate(networks)]
    # This seed index is immutable and excluded from its own historical registry.
    freeze(root / "test_plan", "plan.json", {"trials": trials})
    if not (root / "plan.json").exists():
        write_json(root / "plan.json", {"trials": trials})
    seen, history, draws = history_registry(root.parent, root, root)
    assert not seen.intersection(t[k] for t in trials for k in ("episode", "deletion"))
    protocol = {"scope": "8 entirely new mothers after task-only selection", "new_mothers": True,
        "parent_root": str(root), "trials": trials, "variants": list(VARIANTS), "primary": "automatic",
        "assistance": 256, "horizon": 512, "native_limit": 24, "history": history,
        "source_files": manifest["pinned"], "frozen_rule": receipt(rule_unit, development),
        "rule_sha256": sha(rule_unit / "rule.json"), "no_refit_retune_replacement": True}
    freeze(root / "validation_manifest", "manifest.json", protocol)
    freeze(root / "collection_plan", "plan.json", protocol)
    enc = encoder(root)
    contexts, raws, refs, cases, forecasts = {}, {}, {}, [], {}
    try:
        for t in trials:
            name = t["id"]
            unit = complete(root / "inputs" / name)
            if not unit:
                raw = arrays(check_ref(root, t["parent_reference"]))
                w0, adjacency = raw["w0"], raw["a0"]
                edges = sample_edges(adjacency, int(.2 * len(hh_edges(adjacency))), t["deletion"])
                wd = w0.copy()
                wd[tuple(edges.T)] = 0.
                snap, initial, anchor = prepare_start(w0, enc, t["episode"])
                env, obs = clone(snap)
                env._max_episode_steps = env._elapsed_steps + 512
                cp = capture(env, obs)
                env.close()
                unit = save_unit(root / "inputs" / name, {"input.json": {**t, "checkpoint": cp,
                    "actual_anchor": anchor, "requested_anchor": 80, "wd_sha256": hashlib.sha256(wd.tobytes()).hexdigest(),
                    "distinct_registered_edge_set": True, "actual_deletion_fraction": len(edges) / len(hh_edges(adjacency)),
                    "rule_sha256": protocol["rule_sha256"]}}, {"w0": w0, "wd": wd, "initial_v": initial, "edges": edges})
            ctx = contexts[name] = context(unit, enc)
            raws[name] = arrays(unit)
            ref, ru = reference(ctx, root / "references" / name)
            refs[name] = ref["actions"]
            cases.append({**t, "input": receipt(unit, root), "reference": receipt(ru, root), "reference_available": ref["found"]})
            for variant in VARIANTS:
                key = name + "_" + variant
                pu = complete(root / "forecasts" / key)
                if not pu:
                    report, curves = rollout(ctx, raws[name], enc, refs[name], variant, False)
                    pu = save_unit(root / "forecasts" / key, {"report.json": report}, curves)
                forecasts[key] = {"case": name, "variant": variant, "record": receipt(pu, root),
                                  "metrics": read(pu / "report.json")["metrics"]}
                write_json(root / "status.json", {"stage": "new_parent_predictions", "completed": len(forecasts), "planned": 24})
                print("new parent forecast", key, flush=True)
        freeze(root / "prediction_gate", "gate.json", {"protocol": protocol, "cases": cases, "forecasts": forecasts})
        results = {}
        for t in trials:
            name = t["id"]
            for variant in VARIANTS:
                key = name + "_" + variant
                pu = check_ref(root, forecasts[key]["record"])
                pr, pred = read(pu / "report.json"), arrays(pu)
                tu = complete(root / "truth" / key)
                if not tu:
                    report, curves = rollout(contexts[name], raws[name], enc, refs[name], variant, True)
                    tu = save_unit(root / "truth" / key, {"report.json": report}, curves)
                tr, actual = read(tu / "report.json"), arrays(tu)
                results[key] = {"case": name, "variant": variant, "prediction": pr["metrics"], "truth": tr["metrics"],
                    "record": receipt(tu, root), "whole_actions_exact": bool(np.array_equal(pred["actions"], actual["actions"])),
                    "whole_outputs_exact": bool(np.array_equal(pred["output_spikes"], actual["output_spikes"])),
                    "whole_environment_exact": bool(np.array_equal(pred["environment_states"], actual["environment_states"])),
                    "operating_choices_exact": [d["pulse"] for d in pr["ledger"]] == [d["pulse"] for d in tr["ledger"]]}
                write_json(root / "status.json", {"stage": "new_parent_truth", "completed": len(results), "planned": 24})
                print("new parent truth", key, tr["metrics"]["steps"], flush=True)
        write_json(root / "summary.json", {"protocol": protocol, "cases": cases, "forecasts": forecasts, "results": results})
        freeze(root / "numeric_verdict", "verdict.json", {**evaluate_gate(results), "summary_sha256": sha(root / "summary.json")})
        from .e5e_automatic_validation_review import run as review
        review(root, development)
    finally:
        for ctx in contexts.values():
            ctx["env"].close()


def drive(root):
    (root / "driver_lock").mkdir(exist_ok=True)
    with run_lock(root / "driver_lock"):
        while True:
            cfg = verify(root)
            gate = complete(root / "training_gate")
            if gate and read(gate / "gate.json")["status"] != "eligible_networks_frozen":
                status(root, "insufficient_networks_no_extension")
                return
            if complete(root / "analysis"):
                return
            phase = "validate" if gate else "train"
            proc = subprocess.Popen([sys.executable, "-m", "snn_mechanism_study.experiments.e5e_automatic_new_parents",
                                     phase, "--root", str(root), "--limit", "4"], cwd=PROJECT)
            write_json(root / "driver.json", {"phase": phase, "pid": os.getpid(), "worker_pid": proc.pid})
            while proc.poll() is None:
                if phase == "train":
                    status(root, "training")
                time.sleep(10)
            if proc.returncode:
                raise RuntimeError("Worker failed; preserve records and do not change seeds/rules")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "train", "drive", "validate", "launch"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.command == "prepare":
            prepare(args.validation.resolve(), args.development.resolve(), root)
        elif args.command == "drive":
            drive(root)
        elif args.command == "launch":
            verify(root)
            out = (root / "driver.stdout.log").open("ab")
            err = (root / "driver.stderr.log").open("ab")
            proc = subprocess.Popen([sys.executable, "-u", "-m", "snn_mechanism_study.experiments.e5e_automatic_new_parents",
                "drive", "--root", str(root)], cwd=PROJECT, stdout=out, stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            out.close()
            err.close()
            write_json(root / "launch.json", {"pid": proc.pid, "hidden": True, "source_sha256": sha(Path(__file__))})
            print("launched", proc.pid)
        else:
            with run_lock(root):
                cfg = verify(root)
                if args.command == "train":
                    train(root, cfg, args.limit)
                    status(root, "training_batch_saved")
                else:
                    validate(root)
    except BaseException:
        if root.exists():
            write_json(root / "failure.json", {"command": args.command, "traceback": traceback.format_exc(), "records_preserved": True})
        raise


if __name__ == "__main__":
    main()
