"""Approved G0/G1 only: source gates, resumable forecasts, then native truth."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import unittest

import numpy as np
from .e0_m1.full_io import run_lock
from .e1_m1.common import gym, load_encoder, scaffold, ControllerProtocol, UnifiedSNNController
from .e1_m1.dynamics import window
from .e2_m1.environment import capture
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit, write_json
from .e5d_new_parents.storage import arrays, receipt, check_ref
from .e5e_automatic_protection_model import AutomaticMemory
from .generalization_g1_core import DISTRIBUTIONS, transformed_snapshot, run_branch, equal_arrays
from .generalization_g1_budget import BranchBudget


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY / "results/M1_generalization_G0_G1_20261111_v1"
STEM = "M1_generalization_initial_composition_v1_20261111"
PARAMS = STUDY / "protocols" / (STEM + ".params.json")
SOURCE = STUDY / "results/E5E_M1_automatic_new_parents_20261105_v1"
LEGACY = STUDY / "results/M1_shared_mechanism_cross_20261109_v1"
NEW_FILES = ("generalization_g1_run.py", "generalization_g1_core.py", "generalization_g1_budget.py",
             "generalization_g1_review.py", "test_generalization_g1.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def frozen(parent, record, data=None):
    old = complete(parent)
    if old:
        if read(old / "record.json") != record:
            raise ValueError("Frozen record differs: " + str(parent))
        if data is not None:
            equal_arrays(arrays(old), data)
        return old
    return save_unit(parent, {"record.json": record}, data)


def tree_bytes(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def space(root, initial=False):
    free = shutil.disk_usage(root).free
    if free < (44 if initial else 12) * 2**30:
        raise RuntimeError("Insufficient reserved disk space; stop without deleting data")
    if not initial and tree_bytes(root) + 64 * 2**20 >= 32 * 2**30:
        raise RuntimeError("Per-stage disk quota reached")


def count(root, mode, repeats=False):
    parent = root / "repeats" / mode if repeats else root / mode
    return len(list(parent.glob("*/attempt_*/completion.json")))


def status(root, stage, **fields):
    value = dict(stage=stage, updated_utc=now(), pid=os.getpid(),
        forecasts=count(root, "forecasts"), forecast_repeats=count(root, "forecasts", True),
        native_truth=count(root, "truth"), truth_repeats=count(root, "truth", True),
        formal_limit_each=512, conservative_attempt_cap_each=544,
        new_training=0, G2_G4_started=False, **fields)
    write_json(root / "status.json", value)


def sources():
    index = read(STUDY / "docs/plans" / (STEM + ".design_sources.json"))
    pins = {str((PROJECT / rel).resolve()): digest for rel, digest in index.items()}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        p = Path(name).resolve()
        if p.suffix == ".py" and (p.is_relative_to(STUDY) or p.is_relative_to(PROJECT / "code")):
            pins[str(p)] = sha(p)
    for name in NEW_FILES:
        p = Path(__file__).with_name(name)
        pins[str(p.resolve())] = sha(p)
    for rel in ("protocols/M1_generalization_G0_G1_execution_v1_20261111.md",
                "protocols/" + STEM + ".params.json", "protocols/" + STEM + ".md",
                "docs/plans/" + STEM + ".design_review.json"):
        p = STUDY / rel
        pins[str(p.resolve())] = sha(p)
    return pins


def verify(root):
    manifest = read(root / "manifest.json")
    if not all(sha(Path(p)) == h for p, h in manifest["pinned"].items()):
        raise ValueError("Frozen execution source changed; do not resume with edited code")
    if sha(root / "plan.json") != manifest["plan_sha256"] or sha(root / "config.json") != manifest["config_sha256"]:
        raise ValueError("Frozen G1 plan/config changed")
    if sha(root / "normalization/encoder.json") != manifest["encoder_sha256"]:
        raise ValueError("Frozen encoder changed")
    return read(root / "plan.json")


def preflight(root):
    if complete(root / "preflight"):
        record = read(complete(root / "preflight") / "record.json")
        assert all(sha(Path(p)) == h for p, h in record["source_sha256"].items())
        return record
    root.mkdir(parents=True, exist_ok=True)
    space(root, initial=True)
    from . import test_generalization_g1
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_generalization_g1)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError("G1 logic tests failed before numerical checks")
    counter_path = root / "preflight_window_budget.json"
    if counter_path.exists():
        raise ValueError("Interrupted numerical preflight preserved; inspect before retrying")
    counters = dict(synthetic_window_evaluations=0, legacy_window_replays=0)

    def charge(kind):
        counters[kind] += 1
        if counters[kind] > (128 if kind == "synthetic_window_evaluations" else 16):
            raise ValueError("Short engineering window cap exhausted")
        write_json(counter_path, counters)

    p = read(PARAMS)
    inventory = read(SOURCE / p["inventory_unit"] / "inventory.json")["networks"]
    encoder = load_encoder(SOURCE / "normalization")
    legacy_refs = []
    for i, item in enumerate(inventory):
        w = arrays(check_ref(SOURCE, item["reference"]))["w0"]
        for obs in (np.zeros(4, np.float32), np.array([.01, -.02, .03, -.04], np.float32)):
            charge("synthetic_window_evaluations")
            action, counts, v, tr = window(w, encoder, np.zeros(128), obs, True)
            charge("synthetic_window_evaluations")
            actor = AutomaticMemory(w, w, np.zeros(128), "automatic")
            ap, cp, tp = actor.forward(encoder.encode(obs) / 5.)
            assert action == ap
            np.testing.assert_array_equal(counts, cp)
            np.testing.assert_array_equal(tr["spikes"], tp["dense_spikes"])
            np.testing.assert_array_equal(tr["v_pre"], tp["dense_v_pre"])
            np.testing.assert_array_equal(v, actor.state())
            charge("synthetic_window_evaluations")
            archive = arrays(check_ref(SOURCE, item["reference"]))
            original = UnifiedSNNController(scaffold(item["network_seed"]), archive["a0"], encoder, ControllerProtocol())
            ao, co, so = original.forward(obs, return_trace=True)
            assert ao == action
            np.testing.assert_array_equal(co, counts)
            np.testing.assert_array_equal(so, tr["spikes"])
            np.testing.assert_array_equal(original.v, v)
        unit = complete(LEGACY / "truth" / f"g{2*i:02d}_native_original")
        if not unit:
            raise ValueError("Missing existing native engineering reference")
        legacy_refs.append(receipt(unit, LEGACY))
        with np.load(unit / "curves.npz", allow_pickle=False) as z:
            old = {k: z[k][:2].copy() for k in ("observations", "start_v", "counts", "actions", "dense_v_pre", "dense_spikes", "window_final_v")}
        for wi in range(2):
            charge("legacy_window_replays")
            a, c, v, tr = window(w, encoder, old["start_v"][wi], old["observations"][wi], True)
            assert a == old["actions"][wi]
            for x, y in ((c, old["counts"][wi]), (v, old["window_final_v"][wi]),
                         (tr["v_pre"], old["dense_v_pre"][wi]), (tr["spikes"], old["dense_spikes"][wi])):
                np.testing.assert_array_equal(x, y)
    pins = sources()
    for ref in legacy_refs:
        unit = check_ref(LEGACY, ref)
        for path in unit.iterdir():
            if path.is_file():
                pins[str(path.resolve())] = sha(path)
    record = dict(passed=True, logic_tests=result.testsRun, **counters,
        legacy_references=legacy_refs, source_sha256=pins, environment_steps=0,
        new_rollouts=0, no_new_training=True)
    frozen(root / "preflight", record)
    print("PREFLIGHT", result.testsRun, counters, flush=True)
    return record


def prepare(root):
    if (root / "manifest.json").exists():
        return verify(root)
    check = preflight(root)
    p = read(PARAMS)
    pins = dict(check["source_sha256"])
    assert all(sha(Path(path)) == h for path, h in pins.items())
    inventory = read(SOURCE / p["inventory_unit"] / "inventory.json")["networks"]
    root.mkdir(parents=True, exist_ok=True)
    space(root, initial=True)
    (root / "normalization").mkdir(exist_ok=True)
    shutil.copy2(SOURCE / "normalization/encoder.json", root / "normalization/encoder.json")
    config = dict(schema="M1-G0-G1-initial-generalization-v1", execution_authorized=True,
        authorization="2026-11-11 user: 启动首批G0/G1", source_params_sha256=sha(PARAMS),
        G1=p["G1"], sampling=p["sampling"], model=p["model"], environment=p["environment"],
        only_stages=["G0", "G1"], new_training=0, G2_G4_authorized=False,
        actual_unique_initial_draws=16, source_networks=inventory,
        predictor="AutomaticMemory automatic, unchanged full original reference", numeric_threads=1)
    existing_config = root / "config.json"
    if existing_config.exists():
        assert read(existing_config) == config
    else:
        write_json(existing_config, config)
    for b, seed in enumerate(p["sampling"]["development_episode_seeds"]):
        if complete(root / "initial_states" / f"b{b:02d}"):
            continue
        env = gym.make("CartPole-v1")
        try:
            observation, _ = env.reset(seed=seed)
            base = capture(env, observation)
        finally:
            env.close()
        record = dict(base_index=b, seed=seed, raw_native_snapshot=base,
            distributions={d: transformed_snapshot(base, b, d) for d in DISTRIBUTIONS},
            preparation_environment_steps=0)
        frozen(root / "initial_states" / f"b{b:02d}", record)
    branches = [dict(id=f"n{n['network_seed']}_b{b:02d}_{d}", network_seed=n["network_seed"],
        network_reference=n["reference"], base_index=b, distribution=d)
        for n in inventory for b in range(16) for d in DISTRIBUTIONS]
    repeats = [b["id"] for b in branches if b["base_index"] == 0 and b["distribution"] in ("D0", "Dtheta")]
    assert len(branches) == 512 and len(repeats) == 16
    initial_refs = {f"b{b:02d}": receipt(complete(root / "initial_states" / f"b{b:02d}"), root) for b in range(16)}
    plan = dict(branches=branches, repeats=repeats, initial_references=initial_refs,
        source_network_root=str(SOURCE.resolve()), only_G0_G1=True,
        full_forecasts_before_truth=True, novel_combinations_generated=False)
    write_json(root / "plan.json", plan)
    for name, digest in pins.items():
        path = Path(name)
        if path.suffix == ".py" and path.is_relative_to(PROJECT):
            dest = root / "execution_sources" / path.relative_to(PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            assert sha(dest) == digest
    write_json(root / "manifest.json", dict(pinned=pins, plan_sha256=sha(root / "plan.json"),
        config_sha256=sha(root / "config.json"), encoder_sha256=sha(root / "normalization/encoder.json"),
        python=sys.version, numpy=np.__version__, gymnasium=gym.__version__))
    frozen(root / "authorization", dict(authorized=True, stages=["G0", "G1"],
        formal_each=512, repeat_each=16, interrupted_retry_each=16,
        conservative_attempt_cap_each=544, new_training=0, G2_G4=False,
        user_answer="启动首批G0/G1"))
    status(root, "prepared")
    write_json(root / "G0_audit.json", dict(source_receipts_passed=True, initial_states=16,
        distributions=list(DISTRIBUTIONS), holdout_states_generated=0, environment_preparation_steps=0,
        source_params_preserved=True, network_ids=[n["network_seed"] for n in inventory]))
    return plan


def prediction_gate(root):
    unit = complete(root / "prediction_gate")
    if not unit:
        raise ValueError("All 512 forecasts and 16 repeat checks must be sealed first")
    record = read(unit / "record.json")
    assert len(record["records"]) == 512 and len(record["repeats"]) == 16
    return record


@lru_cache(maxsize=8)
def weights(unit):
    with np.load(Path(unit) / "curves.npz", allow_pickle=False) as z:
        return z["w0"].copy()


def run_phase(root, mode, limit=None):
    plan = verify(root)
    if mode == "truth":
        prediction_gate(root)
    elif mode != "forecasts":
        raise ValueError("Unknown execution phase")
    budget = BranchBudget(root, mode)
    encoder = load_encoder(root / "normalization")
    jobs = [(b, False) for b in plan["branches"]]
    jobs += [(b, True) for b in plan["branches"] if b["id"] in plan["repeats"]]
    added = 0
    for branch, repeat in jobs:
        key = branch["id"] + ("__repeat" if repeat else "")
        parent = root / "repeats" / mode / branch["id"] if repeat else root / mode / key
        if complete(parent):
            continue
        if limit is not None and added >= limit:
            break
        space(root)
        source_unit = check_ref(SOURCE, branch["network_reference"])
        start_unit = check_ref(root, plan["initial_references"][f"b{branch['base_index']:02d}"])
        snapshot = read(start_unit / "record.json")["distributions"][branch["distribution"]]
        identity = dict(case_id=branch["id"], config_sha256=sha(root / "config.json"),
            initial_completion=sha(start_unit / "completion.json"), network_completion=sha(source_unit / "completion.json"))
        reservation = budget.reserve(key, identity)

        def heartbeat(windows):
            if shutil.disk_usage(root).free < 12 * 2**30:
                raise RuntimeError("Free space threshold reached")
            status(root, mode, current_case=key, current_case_windows=windows, budget=budget.counts())

        status(root, mode, current_case=key, current_case_windows=0, budget=budget.counts())
        data, metrics = run_branch(weights(str(source_unit)), snapshot, encoder, mode == "forecasts", heartbeat)
        record = dict(**branch, repeat=repeat, metrics=metrics, reservation=receipt(reservation, root),
            input_identity=identity, native_truth=mode == "truth", original_reference_computed=mode == "forecasts")
        unit = frozen(parent, record, data)
        if repeat:
            equal_arrays(arrays(complete(root / mode / branch["id"])), data)
        if mode == "truth":
            equal_arrays(arrays(complete(root / "forecasts" / branch["id"])), data, bitwise=False)
        added += 1
        status(root, mode, last_completed=key, budget=budget.counts())
        print(mode.upper(), count(root, mode), "repeats", count(root, mode, True), key, metrics["steps"], f"{metrics['seconds']:.3f}s", flush=True)
    if count(root, mode) == 512 and count(root, mode, True) == 16:
        records = {b["id"]: receipt(complete(root / mode / b["id"]), root) for b in plan["branches"]}
        repeats = {key: receipt(complete(root / "repeats" / mode / key), root) for key in plan["repeats"]}
        frozen(root / ("prediction_gate" if mode == "forecasts" else "truth_gate"),
            dict(records=records, repeats=repeats, conservative_budget=budget.counts(), all_required_records_complete=True))
        status(root, mode + "_complete", budget=budget.counts())
    return added


def repeat_prefix(root):
    """Cross-process repeats of already complete registered repeat cases."""
    plan = verify(root)
    before = {key: sha(complete(root / "forecasts" / key) / "completion.json")
              for key in plan["repeats"] if complete(root / "forecasts" / key)}
    budget, encoder = BranchBudget(root, "forecasts"), load_encoder(root / "normalization")
    for branch in plan["branches"]:
        if branch["id"] not in before or complete(root / "repeats/forecasts" / branch["id"]):
            continue
        source_unit = check_ref(SOURCE, branch["network_reference"])
        start_unit = check_ref(root, plan["initial_references"][f"b{branch['base_index']:02d}"])
        snapshot = read(start_unit / "record.json")["distributions"][branch["distribution"]]
        original = read(complete(root / "forecasts" / branch["id"]) / "record.json")
        reserve = budget.reserve(branch["id"] + "__repeat", original["input_identity"])
        data, metrics = run_branch(weights(str(source_unit)), snapshot, encoder, True)
        equal_arrays(arrays(complete(root / "forecasts" / branch["id"])), data)
        frozen(root / "repeats/forecasts" / branch["id"],
            dict(**branch, repeat=True, metrics=metrics, reservation=receipt(reserve, root),
                 input_identity=original["input_identity"], native_truth=False, original_reference_computed=True), data)
    assert before == {key: sha(complete(root / "forecasts" / key) / "completion.json") for key in before}
    frozen(root / "resume_checkpoint", dict(passed=True, first_forecast_receipts=before,
        repeated_cases=list(before), all_arrays_bitwise=True, separate_process_pid=os.getpid()))
    status(root, "resume_checked")


def drive(root):
    verify(root)
    if not complete(root / "resume_checkpoint"):
        raise ValueError("Real cross-process forecast repetition is required before background drive")
    with run_lock(root / "driver_lock"):
        write_json(root / "driver.json", dict(stage="running", pid=os.getpid(), started_utc=now(), command=sys.argv))
        try:
            while not complete(root / "truth_gate"):
                mode = "forecasts" if not complete(root / "prediction_gate") else "truth"
                args = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g1_run", mode,
                        "--root", str(root), "--limit", "4"]
                result = subprocess.run(args, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    raise RuntimeError("Batch worker failed with exit " + str(result.returncode))
            args = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g1_review", "--root", str(root)]
            result = subprocess.run(args, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode:
                raise RuntimeError("Saved-record review failed")
            write_json(root / "driver.json", dict(stage="completed", pid=os.getpid(), ended_utc=now()))
        except Exception:
            write_json(root / "driver_failure.json", dict(time=now(), pid=os.getpid(), traceback=traceback.format_exc()))
            status(root, "stopped_preserving_records")
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "prepare", "forecasts", "truth", "repeat-prefix", "drive", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise ValueError("Run root outside intended results workspace")
    root.mkdir(parents=True, exist_ok=True)
    (root / "driver_lock").mkdir(exist_ok=True)
    if args.command == "drive":
        drive(root)
        return
    with run_lock(root):
        if args.command == "preflight": preflight(root)
        elif args.command == "prepare": prepare(root)
        elif args.command in ("forecasts", "truth"): run_phase(root, args.command, args.limit)
        elif args.command == "repeat-prefix": repeat_prefix(root)
        else:
            verify(root)
            print("G1 frozen inputs and execution sources verified; no new computation")


if __name__ == "__main__":
    main()
