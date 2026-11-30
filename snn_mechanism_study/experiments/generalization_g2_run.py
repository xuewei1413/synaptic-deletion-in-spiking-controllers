"""Authorized G2 only: freeze histories, forecast first, then native hybrid truth."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
import numpy as np
from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit, write_json
from .e5d_new_parents.storage import arrays, receipt, check_ref
from .generalization_g1_core import equal_arrays
from .generalization_g1_run import sources as inherited_sources, verify as verify_g1, weights
from .generalization_g2_core import ROLES, LOCAL, checkpoint, initial_state, recipient, natural_arrays, rollout
from .generalization_g2_budget import BranchBudget


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY/"results/M1_generalization_G2_20261111_v1"
G1 = STUDY/"results/M1_generalization_G0_G1_20261111_v1"
NETWORKS = STUDY/"results/E5E_M1_automatic_new_parents_20261105_v1"
PROTOCOL = STUDY/"protocols/M1_generalization_G2_execution_v1_20261111.md"
PARAMS = STUDY/"protocols/M1_generalization_initial_composition_v1_20261111.params.json"
FILES = ("generalization_g2_core.py", "generalization_g2_budget.py", "generalization_g2_run.py",
         "generalization_g2_review.py", "test_generalization_g2.py")
DISTS = ("Dtheta", "Domega", "Dv")
MODES = ("fixed_input", "closed_loop")
CODES = dict(zip(LOCAL, ("I", "H", "O", "N")))


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze(parent, record, data=None):
    unit = complete(parent)
    if unit:
        if read(unit/"record.json") != record:
            raise ValueError("Frozen G2 record changed: " + str(parent))
        if data is not None:
            equal_arrays(arrays(unit), data)
        return unit
    return save_unit(parent, {"record.json": record}, data)


def number(root, phase, category="primary"):
    parent = root/phase if category == "primary" else root/category/phase
    return len(list(parent.glob("*/attempt_*/completion.json")))


def status(root, stage, **fields):
    write_json(root/"status.json", dict(stage=stage, updated_utc=now(), pid=os.getpid(),
        forecasts=number(root, "forecasts"), native_truth=number(root, "truth"),
        forecast_repeats=number(root, "forecasts", "repeat"), truth_repeats=number(root, "truth", "repeat"),
        engineering_truth=number(root, "truth", "engineering"),
        natural_truth_logical_references=number(root, "references"),
        primary_forecast_limit=576, primary_native_truth_limit=384,
        new_training=0, G3_G4_started=False, **fields))


def space(root, initial=False):
    if shutil.disk_usage(root).free < (44 if initial else 12)*2**30:
        raise RuntimeError("Reserved free space insufficient; preserve records and stop")
    if not initial and sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) + 64*2**20 >= 32*2**30:
        raise RuntimeError("G2 stage storage limit reached")


def pin_unit(unit, pins):
    for name in read(unit/"completion.json")["files"]:
        pins[str((unit/name).resolve())] = sha(unit/name)
    pins[str((unit/"completion.json").resolve())] = sha(unit/"completion.json")


def sources():
    pins = inherited_sources()
    for name in FILES:
        p = Path(__file__).with_name(name)
        pins[str(p)] = sha(p)
    pins[str(PROTOCOL)] = sha(PROTOCOL)
    for name in ("manifest.json", "plan.json", "summary.json", "config.json"):
        pins[str(G1/name)] = sha(G1/name)
    return pins


def verify(root):
    m = read(root/"manifest.json")
    for p, digest in m["pinned"].items():
        if sha(Path(p)) != digest:
            raise ValueError("Frozen G2 source changed: " + p)
    for name in ("plan.json", "config.json", "normalization/encoder.json"):
        if sha(root/name) != m["root_files"][name]:
            raise ValueError("Frozen G2 plan/config/encoder changed")
    return read(root/"plan.json")


def preflight(root):
    old = complete(root/"preflight")
    if old:
        r = read(old/"record.json")
        if any(sha(Path(p)) != h for p, h in r["source_sha256"].items()):
            raise ValueError("Source changed after G2 acceptance checks")
        return r
    verify_g1(G1)
    from . import test_generalization_g2
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_generalization_g2))
    if not result.wasSuccessful():
        raise RuntimeError("G2 logic checks failed; numerical checks not started")
    pins = sources()
    plan = read(G1/"plan.json")
    source = check_ref(NETWORKS, plan["branches"][0]["network_reference"])
    pin_unit(source, pins)
    enc = load_encoder(G1/"normalization")
    base = read(check_ref(G1, plan["initial_references"]["b00"])/"record.json")["distributions"]["D0"]
    ledger_path = root/"preflight_window_budget.json"
    if ledger_path.exists():
        raise RuntimeError("Interrupted engineering checks require review, not automatic extra windows")
    charges = []
    # Eight synthetic one-window stimuli, native/reference separately charged.
    for j in range(8):
        v = (np.arange(128, dtype=float)%7-3)*(.09*j)
        obs = np.array([[.01*j, -.02*j, .005*(j-3), .01*(4-j)]], dtype=np.float32)
        pair = []
        for prediction in (False, True):
            charges.append(dict(fixture=j, prediction=prediction, windows=1))
            write_json(ledger_path, dict(G1_synthetic_windows=48, G2_reserved_windows=len(charges),
                combined_synthetic_cap=128, legacy_window_checks_reused=16, new_legacy_checks=0, charges=charges))
            data, _ = rollout(weights(str(source)), base, v, obs, enc, "fixed_input", prediction)
            pair.append(data)
        equal_arrays(*pair, bitwise=False)
    assert len(charges) == 16
    record = dict(passed=True, logic_checks=result.testsRun, synthetic_windows=16,
        combined_G1_G2_synthetic_windows=64, new_environment_steps=0, new_legacy_windows=0,
        source_sha256=pins, python=sys.version, numpy=np.__version__)
    freeze(root/"preflight", record)
    return record


def prepare(root):
    if (root/"manifest.json").exists():
        return verify(root)
    space(root, initial=True)
    check = preflight(root)
    pins = dict(check["source_sha256"])
    g1plan, gate = read(G1/"plan.json"), read(complete(G1/"truth_gate")/"record.json")
    bunit = check_ref(G1, g1plan["initial_references"]["b00"])
    pin_unit(bunit, pins)
    base = read(bunit/"record.json")["distributions"]
    branches0 = {b["id"]: b for b in g1plan["branches"]}
    contexts, jobs, missing = {}, [], []
    for seed in range(261300100, 261300108):
        id0 = f"n{seed}_b00_D0"
        netref = branches0[id0]["network_reference"]
        pin_unit(check_ref(NETWORKS, netref), pins)
        for dist in DISTS:
            ids = {"E0": id0, "ED": f"n{seed}_b00_{dist}"}
            units = {key: check_ref(G1, gate["records"][value]) for key, value in ids.items()}
            for u in units.values():
                pin_unit(u, pins)
            raw = {key: arrays(u) for key, u in units.items()}
            for t in (20, 80):
                cid = f"n{seed}_{dist}_t{t:03d}"
                lengths = {key: len(value["actions"]) for key, value in raw.items()}
                if any(t >= length for length in lengths.values()):
                    missing.append(dict(id=cid, source_lengths=lengths, reason="donor ended; no replacement"))
                    continue
                states = dict(v0=raw["E0"]["start_v"][t].copy(), vd=raw["ED"]["start_v"][t].copy(),
                    fixed_E0=raw["E0"]["observations"][t:t+20].copy(),
                    fixed_ED=raw["ED"]["observations"][t:t+20].copy())
                delta = states["v0"]-states["vd"]
                record = dict(id=cid, network_seed=seed, network_reference=netref, distribution=dist,
                    base_index=0, completed_steps=t,
                    snapshots={"E0": checkpoint(base["D0"], raw["E0"], t),
                               "ED": checkpoint(base[dist], raw["ED"], t)},
                    sources={key: gate["records"][value] for key, value in ids.items()},
                    initial_delta_l1=dict(input=float(abs(delta[:8]).sum()), hidden=float(abs(delta[8:126]).sum()),
                                          output=float(abs(delta[126:]).sum())),
                    rng_rule="CartPole step has no random sampling; exact captured reset RNG retained")
                cunit = freeze(root/"contexts"/cid, record, states)
                contexts[cid] = receipt(cunit, root)
                for role in ROLES + (LOCAL if t == 20 else ()):
                    for mode in MODES:
                        code = CODES.get(role, role)
                        key = cid+"_"+code+("_F" if mode == "fixed_input" else "_C")
                        branch = dict(id=key, context=cid, network_seed=seed, distribution=dist,
                            completed_steps=t, role=role, mode=mode,
                            natural=role in ("E0_H0", "ED_HD"), recipient=recipient(role))
                        jobs.append(branch)
                        if branch["natural"]:
                            ref = dict(**branch, source=record["sources"][recipient(role)], source_root=str(G1),
                                slice_start=t, fixed_input_limit=20, new_simulation=False)
                            freeze(root/"references"/key, ref)
    repeats = [j["id"] for j in jobs if j["distribution"] == "Dtheta" and j["completed_steps"] == 20
               and j["role"] == "ED_H0" and j["mode"] == "closed_loop"]
    engineering = [j["id"] for j in jobs if j["distribution"] == "Dtheta" and j["completed_steps"] == 20
                   and j["role"] == "E0_H0" and j["mode"] == "closed_loop"]
    # Registered repeated cases run first so actual cross-process recovery can be checked early.
    jobs.sort(key=lambda b: (b["id"] not in repeats, b["id"]))
    assert len(jobs) <= 576 and sum(not b["natural"] for b in jobs) <= 384
    assert len(repeats) <= 8 and len(engineering) <= 8
    (root/"normalization").mkdir(exist_ok=True)
    shutil.copy2(G1/"normalization/encoder.json", root/"normalization/encoder.json")
    config = dict(schema="M1-G2-history-cross-v1", execution_authorized=True, only_stage="G2",
        authorization="2026-11-11 user: G2历史状态交叉，检验这些差异是否来自历史积分的作用",
        source_params_sha256=sha(PARAMS), G2=read(PARAMS)["G2"],
        predictor="AutomaticMemory automatic; own hybrid state and identical W imply full unchanged reference",
        numeric_threads=1, new_training=0, G3_G4_authorized=False,
        fixed_inputs="Known recipient G1 stimuli; no autonomous future-input claim",
        hybrid_states="Artificial same-network interventions, not natural generalization rates")
    plan = dict(branches=jobs, contexts=contexts, missing=missing, repeats=repeats, engineering=engineering,
        G1_source_root=str(G1), network_root=str(NETWORKS), forecasts_before_new_truth=True,
        logical_natural_references=sum(b["natural"] for b in jobs),
        unique_natural_references=len({(b["network_seed"], b["completed_steps"], b["mode"],
            "D0" if b["recipient"] == "E0" else b["distribution"]) for b in jobs if b["natural"]}))
    for name, value in (("plan.json", plan), ("config.json", config)):
        if (root/name).exists():
            assert read(root/name) == value
        else:
            write_json(root/name, value)
    for name, digest in pins.items():
        p = Path(name)
        assert sha(p) == digest
        if p.suffix == ".py" and p.is_relative_to(PROJECT):
            dest = root/"execution_sources"/p.relative_to(PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    write_json(root/"manifest.json", dict(pinned=pins,
        root_files={name: sha(root/name) for name in ("plan.json", "config.json", "normalization/encoder.json")},
        prepared_utc=now(), python=sys.version, numpy=np.__version__))
    freeze(root/"authorization", dict(only_G2=True, new_training=0, G3_G4=False,
        primary_forecasts=576, primary_new_truth=384, forecast_attempt_cap=592, truth_attempt_cap=408,
        actual_branches=len(jobs), actual_new_truth=sum(not b["natural"] for b in jobs)))
    status(root, "prepared", expected_forecasts=len(jobs), expected_new_truth=sum(not b["natural"] for b in jobs))
    print("PREPARED", len(jobs), "forecasts", sum(not b["natural"] for b in jobs), "new truth", flush=True)
    return plan


@lru_cache(maxsize=8)
def source_arrays(unit):
    return arrays(Path(unit))


def inputs(root, plan, branch):
    unit = check_ref(root, plan["contexts"][branch["context"]])
    meta, raw = read(unit/"record.json"), arrays(unit)
    net = check_ref(NETWORKS, meta["network_reference"])
    identity = dict(case_id=branch["id"], context_completion=sha(unit/"completion.json"),
        network_completion=sha(net/"completion.json"), config_sha256=sha(root/"config.json"))
    return meta, raw, net, identity


def expected_natural(meta, branch):
    unit = check_ref(G1, meta["sources"][branch["recipient"]])
    return natural_arrays(source_arrays(str(unit)), branch["completed_steps"], branch["mode"])


def gate(root, name):
    unit = complete(root/name)
    if not unit:
        raise ValueError("Required complete gate missing: " + name)
    return read(unit/"record.json")


def run_phase(root, mode, limit=None, prefix=False):
    plan = verify(root)
    if mode == "truth":
        gate(root, "prediction_gate")
    budget, enc = BranchBudget(root, mode), load_encoder(root/"normalization")
    byid = {b["id"]: b for b in plan["branches"]}
    if mode == "forecasts":
        jobs = [(b, "primary") for b in plan["branches"]]
        jobs += [(byid[key], "repeat") for key in plan["repeats"]]
        if prefix:
            jobs = [(byid[key], "repeat") for key in plan["repeats"] if complete(root/"forecasts"/key)]
    else:
        jobs = [(byid[key], "engineering") for key in plan["engineering"]]
        jobs += [(b, "primary") for b in plan["branches"] if not b["natural"]]
        jobs += [(byid[key], "repeat") for key in plan["repeats"]]
    added = 0
    for branch, category in jobs:
        parent = root/mode/branch["id"] if category == "primary" else root/category/mode/branch["id"]
        if any(parent.glob("attempt_*/completion.json")):
            continue
        if limit is not None and added >= limit:
            break
        space(root)
        meta, raw, net, identity = inputs(root, plan, branch)
        v = initial_state(raw["v0"], raw["vd"], branch["role"])
        snapshot = meta["snapshots"][branch["recipient"]]
        fixed = raw["fixed_"+branch["recipient"]]
        key = branch["id"]+"__"+category
        reservation = budget.reserve(key, identity, category)

        def beat(windows):
            if shutil.disk_usage(root).free < 12*2**30:
                raise RuntimeError("Free space gate reached")
            status(root, mode, current_case=key, current_case_windows=windows, budget=budget.counts())

        beat(0)
        data, result = rollout(weights(str(net)), snapshot, v, fixed, enc, branch["mode"], mode == "forecasts", beat)
        np.testing.assert_array_equal(data["start_v"][0], v)
        if branch["natural"]:
            equal_arrays(expected_natural(meta, branch), data, bitwise=False)
        if mode == "truth":
            equal_arrays(arrays(complete(root/"forecasts"/branch["id"])), data, bitwise=False)
        if category == "repeat":
            equal_arrays(arrays(complete(root/mode/branch["id"])), data)
        freeze(parent, dict(**branch, category=category, metrics=result,
            input_identity=identity, reservation=receipt(reservation, root),
            prediction_is_full_unchanged_reference=mode == "forecasts"), data)
        added += 1
        status(root, mode, last_completed=key, budget=budget.counts())
        print(mode.upper(), number(root, mode), "repeat", number(root, mode, "repeat"),
              "engineering", number(root, mode, "engineering"), key, result["steps"], f"{result['seconds']:.3f}s", flush=True)
    required = plan["branches"] if mode == "forecasts" else [b for b in plan["branches"] if not b["natural"]]
    if number(root, mode) == len(required) and number(root, mode, "repeat") == len(plan["repeats"]):
        refs = {b["id"]: receipt(complete(root/mode/b["id"]), root) for b in required}
        reps = {key: receipt(complete(root/"repeat"/mode/key), root) for key in plan["repeats"]}
        eng = {key: receipt(complete(root/"engineering/truth"/key), root) for key in plan["engineering"]} if mode == "truth" else {}
        freeze(root/("prediction_gate" if mode == "forecasts" else "truth_gate"),
            dict(records=refs, repeats=reps, engineering=eng, budget=budget.counts(), new_truth_sealed_after_forecasts=True))
        status(root, mode+"_complete", budget=budget.counts())
    return added


def repeat_prefix(root):
    plan = verify(root)
    before = {key: receipt(complete(root/"forecasts"/key), root) for key in plan["repeats"] if complete(root/"forecasts"/key)}
    if not before:
        raise ValueError("First registered forecast must complete and exit before repeat")
    pids = {read(check_ref(root, ref)/"record.json")["input_identity"]["case_id"]: ref for ref in before.values()}
    run_phase(root, "forecasts", prefix=True)
    assert before == {key: receipt(complete(root/"forecasts"/key), root) for key in before}
    freeze(root/"resume_checkpoint", dict(passed=True, original_receipts=before,
        repeated_cases=list(pids), separate_process_pid=os.getpid(), all_arrays_byte_identical=True))
    status(root, "resume_checked")


def drive(root):
    verify(root)
    gate(root, "resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json", dict(stage="running", pid=os.getpid(), started_utc=now(), command=sys.argv))
        try:
            while not complete(root/"truth_gate"):
                mode = "forecasts" if not complete(root/"prediction_gate") else "truth"
                command = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g2_run", mode,
                           "--root", str(root), "--limit", "4"]
                if subprocess.run(command, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                    raise RuntimeError("G2 worker failed; no automatic extra retry")
            command = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g2_review", "--root", str(root)]
            if subprocess.run(command, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                raise RuntimeError("G2 saved-record review failed")
            write_json(root/"driver.json", dict(stage="completed", pid=os.getpid(), ended_utc=now()))
        except Exception:
            write_json(root/"driver_failure.json", dict(time=now(), pid=os.getpid(), traceback=traceback.format_exc()))
            status(root, "stopped_preserving_records")
            raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("preflight", "prepare", "forecasts", "truth", "repeat-prefix", "drive", "verify"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    root = a.root.resolve()
    if not root.is_relative_to((STUDY/"results").resolve()):
        raise ValueError("G2 output must stay inside results workspace")
    if a.limit is not None and a.limit <= 0:
        raise ValueError("Batch limit must be positive")
    root.mkdir(parents=True, exist_ok=True)
    (root/"driver_lock").mkdir(exist_ok=True)
    if a.command == "drive":
        drive(root)
        return
    with run_lock(root):
        if a.command == "preflight": preflight(root)
        elif a.command == "prepare": prepare(root)
        elif a.command in ("forecasts", "truth"): run_phase(root, a.command, a.limit)
        elif a.command == "repeat-prefix": repeat_prefix(root)
        else:
            verify(root)
            print("G2 source, input and plan hashes verified; no new simulation")


if __name__ == "__main__":
    main()
