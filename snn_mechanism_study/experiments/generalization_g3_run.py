"""G3 only: outcome-blind route gates, sealed forecasts, and resumable native truth."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
import numpy as np
from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e1_m1.dynamics import window
from .e3c_formula_audit_v2.run import complete, read, save_unit, sha, write_json
from .e5d_new_parents.storage import arrays, receipt, check_ref
from .e5e_automatic_protection_model import AutomaticMemory
from .generalization_g1_core import equal_arrays
from .generalization_g1_run import verify as verify_g1, sources as inherited_sources
from .generalization_g2_run import freeze, pin_unit, space
from .generalization_g3_budget import BranchBudget
from .generalization_g3_selection import BASES, choose, local_arithmetic
from .generalization_g3_core import ROLES, common, natural, rollout, schedule


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY/"results/M1_generalization_G3_20261111_v1"
G1 = STUDY/"results/M1_generalization_G0_G1_20261111_v1"
NETWORKS = STUDY/"results/E5E_M1_automatic_new_parents_20261105_v1"
PARAMS = STUDY/"protocols/M1_generalization_initial_composition_v1_20261111.params.json"
PROTOCOL = STUDY/"protocols/M1_generalization_G3_execution_v1_20261111.md"
FILES = ("generalization_g3_selection.py", "generalization_g3_core.py", "generalization_g3_budget.py",
         "generalization_g3_run.py", "generalization_g3_review.py", "test_generalization_g3.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def count(root, phase, category="primary"):
    parent = root/phase if category == "primary" else root/category/phase
    return len(list(parent.glob("*/attempt_*/completion.json")))


def status(root, stage, **fields):
    write_json(root/"status.json", dict(stage=stage, updated_utc=now(), pid=os.getpid(),
        forecasts=count(root, "forecasts"), native_truth=count(root, "truth"),
        forecast_repeats=count(root, "forecasts", "repeat"), truth_repeats=count(root, "truth", "repeat"),
        engineering_truth=count(root, "truth", "engineering"), natural_logical_references=count(root, "references"),
        primary_forecast_cap=576, primary_truth_cap=576, new_training=0, G4_started=False, **fields))


def sources():
    pins = inherited_sources()
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            p = Path(name).resolve()
            if p.suffix == ".py" and (p.is_relative_to(STUDY) or p.is_relative_to(PROJECT/"code")):
                pins[str(p)] = sha(p)
    for name in FILES:
        p = Path(__file__).with_name(name)
        pins[str(p)] = sha(p)
    pins[str(PROTOCOL)] = sha(PROTOCOL)
    for name in ("manifest.json", "plan.json", "config.json", "summary.json"):
        pins[str(G1/name)] = sha(G1/name)
    return pins


def verify(root):
    m = read(root/"manifest.json")
    for p, digest in m["pinned"].items():
        if sha(Path(p)) != digest: raise ValueError("Frozen G3 source changed: " + p)
    for name, digest in m["root_files"].items():
        if sha(root/name) != digest: raise ValueError("Frozen G3 plan/config changed: " + name)
    return read(root/"plan.json")


def preflight(root):
    old = complete(root/"preflight")
    if old:
        r = read(old/"record.json")
        assert all(sha(Path(p)) == h for p, h in r["source_sha256"].items())
        return r
    verify_g1(G1)
    from . import test_generalization_g3
    from .generalization_g3_review import audit
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_generalization_g3))
    if not result.wasSuccessful(): raise RuntimeError("G3 logic checks failed before numerical execution")
    pins = sources()
    enc = load_encoder(G1/"normalization")
    plan = read(G1/"plan.json")
    base_unit = check_ref(G1, plan["initial_references"]["b00"])
    pin_unit(base_unit, pins)
    snapshot = read(base_unit/"record.json")["distributions"]["D0"]
    ledger = root/"preflight_window_budget.json"
    if ledger.exists(): raise RuntimeError("Interrupted G3 short checks require review, not automatic extra calls")
    charges = []

    def charge(kind, fixture, role):
        charges.append(dict(kind=kind, fixture=fixture, role=role, windows=1))
        assert len(charges) <= 32
        write_json(ledger, dict(G1_G2_previous_synthetic_windows=64, G3_reserved_windows=len(charges),
            combined_synthetic_limit=128, new_legacy_windows=0, legacy_checks_reused=16, charges=charges))

    for fixture in range(2):
        w = np.zeros((128, 128))
        w[8, 0] = .6
        w[9, 8] = w[10, 8] = .6 if fixture == 0 else -.6
        w[126, 9] = w[126, 10] = .6
        spec = dict(anchor_window=0, tick=3, output=126, target=9, source=8, matched_target=10, late_tick=6)
        replay = np.array([[.01, -.03, .02, -.04]], np.float32)
        zero = None
        for role in ROLES:
            pair = []
            for prediction in (False, True):
                charge("predictor" if prediction else "native", fixture, role)
                data, _ = rollout(w, snapshot, enc, spec, role, "fixed_input", prediction, replay)
                pair.append(data)
            equal_arrays(common(pair[0], "fixed_input"), common(pair[1], "fixed_input"), bitwise=False)
            for k in ("edit_current", "selected_direct_current", "selected_output_current"):
                np.testing.assert_array_equal(pair[0][k], pair[1][k])
            enc_values = read(G1/"normalization/encoder.json")
            for prediction in (False, True):
                audit(pair[int(prediction)], w, enc_values, snapshot, spec,
                      dict(role=role, mode="fixed_input"), prediction)
            if role == "N": zero = pair
        charge("original_native_window", fixture, "N")
        a, c, v, tr = window(w, enc, np.zeros(128), replay[0], True)
        np.testing.assert_array_equal(zero[0]["threshold_pre"][0], tr["v_pre"])
        np.testing.assert_array_equal(zero[0]["spikes_packed"][0], np.packbits(tr["spikes"], axis=-1, bitorder="little"))
        np.testing.assert_array_equal(zero[0]["counts"][0], c)
        charge("frozen_automatic_window", fixture, "N")
        a, c, tr = AutomaticMemory(w, w, np.zeros(128), "automatic").forward(enc.encode(replay[0])/5.)
        np.testing.assert_array_equal(zero[1]["threshold_pre"][0], tr["dense_v_pre"])
        for k in ("reference_pre", "reference_post", "effective_v_post", "memory_before", "memory_after"):
            np.testing.assert_array_equal(zero[1][k][0], tr[k])
    assert len(charges) == 32
    r = dict(passed=True, logic_tests=result.testsRun, synthetic_windows=32,
        combined_G1_G2_G3_synthetic_windows=96, new_legacy_checks=0, new_environment_steps=0,
        source_sha256=pins, python=sys.version, numpy=np.__version__)
    freeze(root/"preflight", r)
    return r


def prepare(root):
    if (root/"manifest.json").exists(): return verify(root)
    space(root, initial=True)
    pins = dict(preflight(root)["source_sha256"])
    old_plan, gate = read(G1/"plan.json"), read(complete(G1/"truth_gate")/"record.json")
    lookup = {b["id"]: b for b in old_plan["branches"]}
    contexts, branches, engineering, repeats, missing = {}, [], [], [], []
    for seed in range(261300100, 261300108):
        net_ref = lookup[f"n{seed}_b00_D0"]["network_reference"]
        nu = check_ref(NETWORKS, net_ref)
        pin_unit(nu, pins)
        with np.load(nu/"curves.npz", allow_pickle=False) as z:
            w, types = z["w0"].copy(), z["types"].copy()
        for dist, base_index in BASES.items():
            cid = f"n{seed}_{dist}_b{base_index:02d}"
            bu = check_ref(G1, old_plan["initial_references"][f"b{base_index:02d}"])
            pin_unit(bu, pins)
            snapshots = read(bu/"record.json")["distributions"]
            ids = dict(D0=f"n{seed}_b{base_index:02d}_D0", OOD=f"n{seed}_b{base_index:02d}_{dist}")
            refs = {side: gate["records"][key] for side, key in ids.items()}
            units = {side: check_ref(G1, ref) for side, ref in refs.items()}
            for u in units.values(): pin_unit(u, pins)
            raw = {side: arrays(u) for side, u in units.items()}
            selected = choose(w, types, raw["D0"], raw["OOD"])
            spec = selected["spec"]
            if spec is not None:
                for side in ("D0", "OOD"):
                    parent = root/"local_checks"/(cid+"_"+side)
                    if not complete(parent):
                        prior = list((root/"local_check_budget").glob("*/attempt_*/completion.json"))
                        if len(prior) >= 48: raise RuntimeError("G3 local arithmetic check cap reached")
                        reserve = save_unit(root/"local_check_budget"/f"r{len(prior):02d}",
                            {"record.json": dict(context=cid, side=side, charge=1, matrix_evaluations=2)})
                        measured = local_arithmetic(w, raw[side], spec, require_flip=side == "OOD")
                        freeze(parent, dict(**measured, reservation=receipt(reserve, root)))
            roles = ["P", "R", "B", "RB"] if spec else []
            if spec and spec["matched_target"] is not None: roles.append("M")
            if spec and spec["late_tick"] is not None: roles.append("L")
            record = dict(id=cid, network_seed=seed, distribution=dist, base_index=base_index,
                network_reference=net_ref, baseline_sources=refs, selection=selected,
                snapshots={"D0": snapshots["D0"], "OOD": snapshots[dist]}, available_roles=roles,
                missing_roles=[role for role in ROLES[1:] if role not in roles])
            cdata = {"fixed_"+side: a["observations"][:80].copy() for side, a in raw.items()}
            cu = freeze(root/"contexts"/cid, record, cdata)
            contexts[cid] = receipt(cu, root)
            if record["missing_roles"]: missing.append(dict(context=cid, roles=record["missing_roles"], eligible=spec is not None))
            for side in ("D0", "OOD"):
                for mode in ("fixed_input", "closed_loop"):
                    suffix = "_F" if mode == "fixed_input" else "_C"
                    for role in ("N",)+tuple(roles):
                        branch = dict(id=cid+"_"+side+"_"+role+suffix, context=cid,
                            network_seed=seed, distribution=dist, base_index=base_index, side=side, role=role, mode=mode)
                        if role == "N":
                            freeze(root/"references"/branch["id"], dict(**branch, baseline_reference=refs[side],
                                source_root=str(G1), reused_G1=True))
                            if dist == "Dtheta" and side == "OOD": engineering.append(branch)
                        else:
                            branches.append(branch)
                            if dist == "Dtheta" and side == "OOD" and role == "P" and mode == "closed_loop": repeats.append(branch["id"])
    branches.sort(key=lambda b: (b["id"] not in repeats, b["id"]))
    assert len(branches) <= 576 and len(engineering) == 16 and len(repeats) <= 8
    (root/"normalization").mkdir(exist_ok=True)
    shutil.copy2(G1/"normalization/encoder.json", root/"normalization/encoder.json")
    config = dict(schema="M1-G3-scheduled-pathway-v1", execution_authorized=True,
        authorization="2026-11-11 user: 启动下一步G3", only_stage="G3", new_training=0, G4_authorized=False,
        G3=read(PARAMS)["G3"], predictor="Frozen ScheduledMemory/AutomaticMemory automatic, full original reference plus sparse corrections",
        selection_uses_G1=True, known_development_data=True, synthetic_short_calls=32, numerical_threads=1,
        source_params_sha256=sha(PARAMS), source_G1_summary_sha256=sha(G1/"summary.json"))
    plan = dict(branches=branches, contexts=contexts, engineering=engineering, repeats=repeats,
        missing=missing, network_root=str(NETWORKS), source_root=str(G1), new_truth_after_all_forecasts=True,
        natural_logical_references=96, selected_route_count=sum(read(check_ref(root, ref)/"record.json")["selection"]["eligible"] for ref in contexts.values()))
    for name, value in (("config.json", config), ("plan.json", plan)):
        if (root/name).exists(): assert read(root/name) == value
        else: write_json(root/name, value)
    for path, digest in pins.items():
        p = Path(path)
        assert sha(p) == digest
        if p.suffix == ".py" and p.is_relative_to(PROJECT):
            dest = root/"execution_sources"/p.relative_to(PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    write_json(root/"manifest.json", dict(pinned=pins,
        root_files={name: sha(root/name) for name in ("plan.json", "config.json", "normalization/encoder.json")},
        prepared_utc=now(), numpy=np.__version__, python=sys.version))
    freeze(root/"authorization", dict(only_G3=True, primary_forecast_cap=576, primary_truth_cap=576,
        forecast_total_cap=600, truth_total_cap=616, actual_primary=len(branches), new_training=0, G4=False))
    status(root, "prepared", expected_forecasts=len(branches), expected_truth=len(branches),
        routes=plan["selected_route_count"], missing_controls=missing)
    print("G3 PREPARED", len(branches), "primary each;", plan["selected_route_count"], "routes", flush=True)
    return plan


def gate(root, name):
    u = complete(root/name)
    if not u: raise ValueError("G3 gate not sealed: " + name)
    return read(u/"record.json")


def inputs(root, plan, b):
    cu = check_ref(root, plan["contexts"][b["context"]])
    meta, data = read(cu/"record.json"), arrays(cu)
    nu = check_ref(NETWORKS, meta["network_reference"])
    with np.load(nu/"curves.npz", allow_pickle=False) as z: w = z["w0"].copy()
    identity = dict(case_id=b["id"], context_completion=sha(cu/"completion.json"),
                    network_completion=sha(nu/"completion.json"), config_sha256=sha(root/"config.json"))
    return meta, data, w, identity


def run_phase(root, phase, limit=None, prefix=False):
    plan = verify(root)
    if phase == "truth": gate(root, "prediction_gate")
    byid = {b["id"]: b for b in plan["branches"]}
    if phase == "forecasts":
        jobs = [(b, "primary") for b in plan["branches"]]+[(byid[key], "repeat") for key in plan["repeats"]]
        if prefix: jobs = [(byid[key], "repeat") for key in plan["repeats"] if complete(root/"forecasts"/key)]
    else:
        jobs = [(b, "engineering") for b in plan["engineering"]]
        jobs += [(b, "primary") for b in plan["branches"]]+[(byid[key], "repeat") for key in plan["repeats"]]
    budget, enc, added = BranchBudget(root, phase), load_encoder(root/"normalization"), 0
    for b, category in jobs:
        parent = root/phase/b["id"] if category == "primary" else root/category/phase/b["id"]
        if any(parent.glob("attempt_*/completion.json")): continue
        if limit is not None and added >= limit: break
        space(root)
        meta, raw, w, identity = inputs(root, plan, b)
        reserve = budget.reserve(b["id"]+"__"+category, identity, category)

        def beat(windows):
            if shutil.disk_usage(root).free < 12*2**30: raise RuntimeError("G3 remaining disk threshold reached")
            status(root, phase, current_case=b["id"], category=category, current_case_windows=windows, budget=budget.counts())

        beat(0)
        data, result = rollout(w, meta["snapshots"][b["side"]], enc, meta["selection"]["spec"], b["role"],
            b["mode"], phase == "forecasts", raw["fixed_"+b["side"]], beat)
        if category == "engineering":
            source = check_ref(G1, meta["baseline_sources"][b["side"]])
            equal_arrays(common(data, b["mode"]), natural(arrays(source), b["mode"]), bitwise=True)
        if category == "repeat": equal_arrays(arrays(complete(root/phase/b["id"])), data, bitwise=True)
        freeze(parent, dict(**b, category=category, metrics=result, pid=os.getpid(), reservation=receipt(reserve, root),
            input_identity=identity, truth_outcome_does_not_filter_remaining_jobs=True), data)
        added += 1
        status(root, phase, last_completed=b["id"], category=category, budget=budget.counts())
        print(phase.upper(), count(root, phase), "repeat", count(root, phase, "repeat"),
            "engineering", count(root, phase, "engineering"), b["id"], result["steps"], f"{result['seconds']:.3f}s", flush=True)
    if count(root, phase) == len(plan["branches"]) and count(root, phase, "repeat") == len(plan["repeats"]):
        eng = {b["id"]: receipt(complete(root/"engineering/truth"/b["id"]), root) for b in plan["engineering"]} if phase == "truth" else {}
        freeze(root/("prediction_gate" if phase == "forecasts" else "truth_gate"),
            dict(records={b["id"]: receipt(complete(root/phase/b["id"]), root) for b in plan["branches"]},
                 repeats={key: receipt(complete(root/"repeat"/phase/key), root) for key in plan["repeats"]},
                 engineering=eng, budget=budget.counts()))
        status(root, phase+"_complete", budget=budget.counts())
    return added


def repeat_prefix(root):
    plan = verify(root)
    done = {key: receipt(complete(root/"forecasts"/key), root) for key in plan["repeats"] if complete(root/"forecasts"/key)}
    if plan["repeats"] and not done: raise ValueError("Complete one registered forecast and exit first")
    for ref in done.values():
        if read(check_ref(root, ref)/"record.json")["pid"] == os.getpid():
            raise ValueError("Resume check must use a different process")
    run_phase(root, "forecasts", prefix=True)
    assert done == {key: receipt(complete(root/"forecasts"/key), root) for key in done}
    freeze(root/"resume_checkpoint", dict(passed=True, first_receipts=done, checked_pid=os.getpid(),
        repeated_registered_cases=list(done), no_replacement_if_no_registered_target=True))
    status(root, "resume_checked")


def drive(root):
    verify(root)
    gate(root, "resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json", dict(stage="running", pid=os.getpid(), started_utc=now(), command=sys.argv))
        try:
            while not complete(root/"truth_gate"):
                phase = "forecasts" if not complete(root/"prediction_gate") else "truth"
                args = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g3_run", phase,
                        "--root", str(root), "--limit", "4"]
                if subprocess.run(args, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                    raise RuntimeError("G3 batch failed; preserved records, no automatic retry")
            args = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g3_review", "--root", str(root)]
            if subprocess.run(args, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                raise RuntimeError("G3 saved-record review failed")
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
    if not root.is_relative_to((STUDY/"results").resolve()): raise ValueError("G3 root outside results workspace")
    if a.limit is not None and a.limit <= 0: raise ValueError("Positive batch size required")
    root.mkdir(parents=True, exist_ok=True)
    (root/"driver_lock").mkdir(exist_ok=True)
    if a.command == "drive": return drive(root)
    with run_lock(root):
        if a.command == "preflight": preflight(root)
        elif a.command == "prepare": prepare(root)
        elif a.command in ("forecasts", "truth"): run_phase(root, a.command, a.limit)
        elif a.command == "repeat-prefix": repeat_prefix(root)
        else:
            verify(root)
            print("G3 frozen sources and plan verified; no new computation")


if __name__ == "__main__":
    main()
