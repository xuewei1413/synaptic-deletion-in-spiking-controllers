"""Approved G4-B: sealed warm-state predictions, then native counterfactuals."""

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
import gymnasium
from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import complete, read, sha, write_json
from .e5d_new_parents.storage import arrays, receipt, check_ref
from .generalization_g1_core import equal_arrays
from .generalization_g2_core import checkpoint
from .generalization_g2_run import freeze as sealed, pin_unit, space
from .generalization_g4_run import verify as verify_g4, snapshot as original_snapshot
from .generalization_g4b_selection import groups, choose
from .generalization_g4b_core import rollout, baseline
from .generalization_g4b_budget import BranchBudget


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY/"results/M1_generalization_G4B_20261113_v1"
G4 = STUDY/"results/M1_generalization_G4_20261112_v1"
PROTOCOL = STUDY/"protocols/M1_generalization_G4B_execution_v1_20261113.md"
PROPOSAL = STUDY/"docs/plans/2026-11-13-G4B-late-action-sensitive-pathway-proposal.md"
FILES = ("generalization_g4b_selection.py", "generalization_g4b_core.py", "generalization_g4b_budget.py",
         "generalization_g4b_run.py", "generalization_g4b_review.py", "test_generalization_g4b.py")
MODES = ("fixed_input", "closed_loop")
SIDES = ("D0", "DC")
EXPECTED = {(100, 0): (365, 4, 14, 35, 126), (100, 12): (365, 3, 14, 89, 126),
    (101, 0): (191, 2, 49, 121, 126), (102, 0): (171, 3, 34, 109, 127),
    (103, 0): (336, 2, 20, 32, 126), (103, 9): (336, 2, 21, 48, 126),
    (104, 0): (402, 3, 61, 62, 126), (104, 3): (403, 3, 36, 62, 126),
    (104, 4): (114, 2, 68, 46, 126), (104, 5): (362, 3, 61, 62, 126),
    (104, 13): (396, 3, 61, 62, 126), (104, 14): (373, 5, 36, 114, 126),
    (104, 15): (350, 5, 17, 10, 126), (105, 0): (163, 3, 86, 85, 126),
    (105, 11): (161, 2, 123, 58, 127), (106, 0): (215, 2, 125, 74, 127),
    (106, 6): (219, 2, 14, 44, 126), (106, 10): (288, 2, 14, 44, 126),
    (107, 0): (403, 2, 120, 26, 126), (107, 2): (405, 2, 55, 28, 126),
    (107, 13): (80, 2, 120, 26, 126)}


def now():
    return datetime.now(timezone.utc).isoformat()


def count(root, phase, category="primary"):
    parent = root/phase if category == "primary" else root/category/phase
    return len(list(parent.glob("*/attempt_*/completion.json")))


def status(root, stage, **fields):
    write_json(root/"status.json", dict(stage=stage, updated_utc=now(), pid=os.getpid(),
        forecasts=count(root, "forecasts"), native_truth=count(root, "truth"),
        forecast_repeats=count(root, "forecasts", "repeat"), truth_repeats=count(root, "truth", "repeat"),
        engineering_truth=count(root, "truth", "engineering"), formal_each=514,
        new_training=0, known_case_development=True, **fields))


def gate(root, name):
    u = complete(root/name)
    if u is None:
        raise ValueError("Required G4-B gate missing: "+name)
    return read(u/"record.json")


@lru_cache(maxsize=8)
def weights(folder):
    with np.load(Path(folder)/"curves.npz", allow_pickle=False) as z:
        return z["w0"].copy(), z["types"].copy()


def sources():
    pins = dict(read(G4/"manifest.json")["pinned"])
    for name in ("manifest.json", "plan.json", "summary.json", "natural_results.json"):
        pins[str(G4/name)] = sha(G4/name)
    pin_unit(complete(G4/"saved_record_review"), pins)
    for name in FILES:
        p = Path(__file__).with_name(name)
        pins[str(p)] = sha(p)
    for p in (PROTOCOL, PROPOSAL):
        pins[str(p)] = sha(p)
    return pins


def verify(root):
    fr = gate(root, "criteria_freeze")
    if sha(root/"manifest.json") != fr["manifest_sha256"]:
        raise ValueError("G4-B manifest changed")
    m = read(root/"manifest.json")
    if m["python"] != sys.version or m["numpy"] != np.__version__ or m["gymnasium"] != gymnasium.__version__:
        raise ValueError("Execution runtime differs from the sealed G4-B runtime")
    for path, digest in m["pinned"].items():
        if sha(Path(path)) != digest:
            raise ValueError("Frozen G4-B source changed: "+path)
    for path, digest in m["root_files"].items():
        if sha(root/path) != digest:
            raise ValueError("Frozen G4-B root file changed: "+path)
    plan = read(root/"plan.json")
    for ref in plan["contexts"].values():
        check_ref(root, ref)
    return plan


def preflight(root):
    u = complete(root/"preflight")
    if u:
        return read(u/"record.json")
    verify_g4(G4)
    if read(G4/"driver.json")["stage"] != "completed":
        raise ValueError("G4 is not completed")
    from . import test_generalization_g4b
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_generalization_g4b)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("G4-B pure checks failed")
    record = dict(passed=True, logic_tests=result.testsRun, new_forward_calls=0,
        new_environment_steps=0, new_short_fixtures=0, prior_short_fixtures_used=128,
        calibration="Frozen kernels; registered N engineering branches after global prediction seal",
        source_sha256=sources())
    sealed(root/"preflight", record)
    return record


def job(cid, seed, side, role, mode):
    return dict(id=cid+"_"+side+"_"+role+("_F" if mode == "fixed_input" else "_C"),
        context=cid, network_seed=seed, side=side, role=role, mode=mode,
        family="action" if role == "A" else "path")


def prepare(root):
    if complete(root/"criteria_freeze"):
        return verify(root)
    if count(root, "forecasts") or count(root, "truth"):
        raise ValueError("Cannot prepare after numerical execution")
    space(root, initial=True)
    checked = preflight(root)
    pins = dict(checked["source_sha256"])
    for p, digest in pins.items():
        if sha(Path(p)) != digest:
            raise ValueError("Sources changed since preflight")
    old = verify_g4(G4)
    rows = read(G4/"natural_results.json")
    index = {(r["network_seed"], r["base_index"], r["distribution"]): r for r in rows}
    contexts, branches, references, missing, repeats, engineering = {}, [], [], [], [], []
    seen_mothers = set()
    for g in groups(rows):
        seed, b = g["network_seed"], g["base_index"]
        cid = f"c_n{seed}_b{b:02d}"
        netref = old["networks"][str(seed)]
        nu = check_ref(Path(old["network_root"]), netref)
        pin_unit(nu, pins)
        w, types = weights(str(nu))
        base_refs, data = {}, {}
        for side in SIDES:
            natural_id = index[seed, b, side]["id"]
            units = {phase: complete(G4/phase/natural_id) for phase in ("forecasts", "truth")}
            baseline_arrays = {phase: arrays(u) for phase, u in units.items()}
            equal_arrays(baseline_arrays["forecasts"], baseline_arrays["truth"], bitwise=True)
            data[side] = baseline_arrays["forecasts"]
            base_refs[side] = {phase: receipt(u, G4) for phase, u in units.items()}
            for u in units.values():
                pins[str(u/"completion.json")] = sha(u/"completion.json")
        selection = choose(w, types, data["D0"], data["DC"], *g["search_window"])
        spec = selection["spec"]
        if not spec:
            if (seed, b) != (261300100, 4):
                raise ValueError("Unexpected missing checkpoint; do not replace")
            missing.append(dict(**g, reason=selection["reason"]))
            continue
        expected = EXPECTED.get((seed-261300000, b))
        actual = tuple(spec[k] for k in ("absolute_window", "tick", "source", "target", "output"))
        if actual != expected:
            raise ValueError("Checkpoint disagrees with approved saved-data inventory")
        offset = spec["absolute_window"]
        raw, snapshots, forced = {}, {}, {}
        for side in SIDES:
            a = data[side]
            np.testing.assert_array_equal(a["uncompressed_start_v"], a["start_v"])
            snapshots[side] = checkpoint(original_snapshot(G4, b, side), a, offset)
            raw["initial_"+side] = a["start_v"][offset].copy()
            raw["fixed_"+side] = a["observations"][offset:offset+20].copy()
            forced[side] = 1-int(a["actions"][offset])
        meta = dict(id=cid, **g, network_reference=netref, baseline_references=base_refs,
            selection=selection, snapshots=snapshots, forced_actions=forced,
            donor_verified_bitwise=True, known_outcome_enrichment=True)
        cu = sealed(root/"contexts"/cid, meta, raw)
        contexts[cid] = receipt(cu, root)
        for side in SIDES:
            for mode in MODES:
                references.append(job(cid, seed, side, "N", mode))
                for role in ("P", "M", "L", "R", "B", "RB"):
                    if role == "M" and spec["matched_target"] is None:
                        continue
                    if role == "L" and spec["late_tick"] is None:
                        continue
                    branches.append(job(cid, seed, side, role, mode))
            branches.append(job(cid, seed, side, "A", "closed_loop"))
        if seed not in seen_mothers:
            seen_mothers.add(seed)
            repeats.append(job(cid, seed, "DC", "P", "closed_loop"))
            engineering.extend(job(cid, seed, "DC", "N", mode) for mode in MODES)
    assert len(contexts) == 21 and len(branches) == 514 and len(references) == 84
    assert sum(b["family"] == "action" for b in branches) == 42
    assert len(repeats) == 8 and len(engineering) == 16 and len(missing) == 1
    assert len({b["id"] for b in branches}) == 514
    first = repeats[0]["id"]
    branches.sort(key=lambda b: b["id"] != first)
    plan = dict(contexts=contexts, branches=branches, references=references, repeats=repeats,
        engineering=engineering, missing=missing, G4_root=str(G4), network_root=old["network_root"],
        networks=old["networks"], formal_each=514, path_each=472, action_each=42,
        all_forecasts_before_any_truth=True, first_registered_case=first)
    config = dict(schema="M1-G4B-late-path-development-v1", execution_authorized=True,
        authorization="2026-11-13 user approved 514 complete scheme", known_cases_only=True,
        new_training=0, new_short_fixtures=0, forecast_cap=538, truth_cap=554,
        selection="Approved 21 saved-data contexts; no reselection",
        prediction_model="Frozen ScheduledMemory 20+16+boundary guard", numerical_threads=1,
        fixed_windows=20, closed_original_cutoff=500, no_retuning=True)
    (root/"normalization").mkdir(exist_ok=True)
    source_encoder = G4/"normalization/encoder.json"
    shutil.copy2(source_encoder, root/"normalization/encoder.json")
    for name, value in (("plan.json", plan), ("config.json", config)):
        if (root/name).exists():
            assert read(root/name) == value
        else:
            write_json(root/name, value)
    for path, digest in pins.items():
        p = Path(path)
        assert sha(p) == digest
        if p.suffix == ".py" and p.is_relative_to(PROJECT):
            dest = root/"execution_sources"/p.relative_to(PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    manifest = dict(pinned=pins, root_files={n: sha(root/n) for n in
        ("plan.json", "config.json", "normalization/encoder.json")}, python=sys.version,
        numpy=np.__version__, gymnasium=gymnasium.__version__, prepared_utc=now())
    write_json(root/"manifest.json", manifest)
    sealed(root/"criteria_freeze", dict(manifest_sha256=sha(root/"manifest.json"),
        formal_each=514, known_case_development=True, context_initial_states_verified=42,
        new_model_calls=0, new_environment_steps=0))
    status(root, "prepared", contexts=21)
    print("G4-B PREPARED: 472 paths + 42 applied-action controls each", flush=True)
    return plan


def context(root, p, b):
    u = check_ref(root, p["contexts"][b["context"]])
    return read(u/"record.json"), arrays(u)


def expected_baseline(root, p, b):
    meta, _ = context(root, p, b)
    u = check_ref(Path(p["G4_root"]), meta["baseline_references"][b["side"]]["truth"])
    return baseline(arrays(u), meta["selection"]["spec"]["absolute_window"], b["mode"])


def payload(root, p, b, phase, heartbeat=None):
    meta, raw = context(root, p, b)
    nu = check_ref(Path(p["network_root"]), p["networks"][str(b["network_seed"])])
    w, _ = weights(str(nu))
    side = b["side"]
    return rollout(w, meta["snapshots"][side], raw["initial_"+side], load_encoder(root/"normalization"),
        meta["selection"]["spec"], b["role"], b["mode"], phase == "forecasts", raw["fixed_"+side],
        meta["forced_actions"][side] if b["role"] == "A" else None, heartbeat)


def validate_sources(root, p):
    if complete(root/"source_validation_gate"):
        return
    checks = {}
    for b in p["engineering"]:
        u = complete(root/"engineering/truth"/b["id"])
        a, expected = arrays(u), expected_baseline(root, p, b)
        equal_arrays({k: a[k] for k in expected}, expected, bitwise=True)
        checks[b["id"]] = receipt(u, root)
    sealed(root/"source_validation_gate", dict(passed=True, engineering=checks,
        verified_original_warm_suffix=True, no_donor_substitution=True))


def phase_complete(root, p, phase):
    if not all(complete(root/phase/b["id"]) for b in p["branches"]):
        return
    if not all(complete(root/"repeat"/phase/b["id"]) for b in p["repeats"]):
        return
    if phase == "truth":
        gate(root, "source_validation_gate")
    sealed(root/("prediction_gate" if phase == "forecasts" else "truth_gate"), dict(
        records={b["id"]: receipt(complete(root/phase/b["id"]), root) for b in p["branches"]},
        repeats={b["id"]: receipt(complete(root/"repeat"/phase/b["id"]), root) for b in p["repeats"]},
        budget=BranchBudget(root, phase).counts(), formal=514))
    status(root, phase+"_complete")


def run_phase(root, phase, limit=None):
    p = verify(root)
    if phase == "truth":
        gate(root, "prediction_gate")
    if phase == "truth" and not complete(root/"source_validation_gate"):
        jobs = [(b, "engineering") for b in p["engineering"]]
    else:
        jobs = [(b, "primary") for b in p["branches"]]+[(b, "repeat") for b in p["repeats"]]
    budget, added = BranchBudget(root, phase), 0
    for b, category in jobs:
        parent = root/phase/b["id"] if category == "primary" else root/category/phase/b["id"]
        if complete(parent):
            continue
        if limit is not None and added >= limit:
            break
        if category == "repeat" and read(complete(root/phase/b["id"])/"record.json")["pid"] == os.getpid():
            break
        space(root)
        identity = dict(case_id=b["id"], plan_sha=sha(root/"plan.json"),
            criteria_sha=sha(complete(root/"criteria_freeze")/"completion.json"), context=p["contexts"][b["context"]])
        reserve = budget.reserve(b["id"]+"__"+category, identity, category)

        def beat(windows):
            if shutil.disk_usage(root).free < 12*2**30:
                raise RuntimeError("Remaining disk threshold reached")
            status(root, phase, current_case=b["id"], current_case_windows=windows,
                   category=category, family=b["family"], budget=budget.counts())

        beat(0)
        data, metrics = payload(root, p, b, phase, beat)
        u = sealed(parent, dict(**b, category=category, metrics=metrics, pid=os.getpid(),
            reservation=receipt(reserve, root), input_identity=identity), data)
        if category == "repeat":
            equal_arrays(arrays(complete(root/phase/b["id"])), data, bitwise=True)
        if category == "engineering":
            expected = expected_baseline(root, p, b)
            equal_arrays({k: data[k] for k in expected}, expected, bitwise=True)
        added += 1
        status(root, phase, last_completed=b["id"], category=category, family=b["family"], budget=budget.counts())
        print(phase.upper(), count(root, phase), category, b["id"], metrics["steps"], flush=True)
    if phase == "truth" and not complete(root/"source_validation_gate"):
        if all(complete(root/"engineering/truth"/b["id"]) for b in p["engineering"]):
            validate_sources(root, p)
    if phase != "truth" or complete(root/"source_validation_gate"):
        phase_complete(root, p, phase)
    return added


def resume_check(root):
    p = verify(root)
    b = next(b for b in p["branches"] if b["id"] == p["first_registered_case"])
    u = complete(root/"forecasts"/b["id"])
    if u is None or read(u/"record.json")["pid"] == os.getpid():
        raise ValueError("Complete the registered first forecast and exit before checking")
    from .generalization_g4b_review import audit
    meta, raw = context(root, p, b)
    nu = check_ref(Path(p["network_root"]), p["networks"][str(b["network_seed"])])
    w, _ = weights(str(nu))
    nr, er = audit(arrays(u), w, read(root/"normalization/encoder.json"),
        meta["snapshots"][b["side"]], raw["initial_"+b["side"]], meta["selection"]["spec"], b, True, None)
    sealed(root/"resume_checkpoint", dict(passed=True, read_only_cross_process=True,
        first_forecast=receipt(u, root), neural_residual=nr, environment_residual=er,
        new_model_calls=0, new_environment_steps=0, registered_repeats_deferred=True))
    status(root, "resume_checked_read_only")


def drive(root):
    verify(root)
    gate(root, "resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json", dict(stage="running", pid=os.getpid(), started_utc=now()))
        try:
            while not complete(root/"truth_gate"):
                phase = "forecasts" if not complete(root/"prediction_gate") else "truth"
                cmd = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g4b_run",
                       phase, "--root", str(root), "--limit", "4"]
                if subprocess.run(cmd, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                    raise RuntimeError("G4-B worker stopped; preserve all records")
            cmd = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_g4b_review", "--root", str(root)]
            if subprocess.run(cmd, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                raise RuntimeError("G4-B saved-record review failed")
            write_json(root/"driver.json", dict(stage="completed", pid=os.getpid(), ended_utc=now()))
        except Exception:
            write_json(root/"driver_failure.json", dict(time=now(), traceback=traceback.format_exc()))
            status(root, "stopped_preserving_records")
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "forecasts", "truth", "resume-check", "drive", "verify"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    root = a.root.resolve()
    if not root.is_relative_to((STUDY/"results").resolve()) or (a.limit is not None and a.limit <= 0):
        raise ValueError("Invalid root or batch limit")
    root.mkdir(parents=True, exist_ok=True)
    (root/"driver_lock").mkdir(exist_ok=True)
    if a.command == "drive":
        return drive(root)
    with run_lock(root):
        if a.command == "prepare":
            prepare(root)
        elif a.command in ("forecasts", "truth"):
            run_phase(root, a.command, a.limit)
        elif a.command == "resume-check":
            resume_check(root)
        else:
            verify(root)
            print("G4-B frozen sources and plan verified; no simulation")


if __name__ == "__main__":
    main()
