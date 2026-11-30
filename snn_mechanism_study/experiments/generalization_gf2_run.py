"""GF2 independent sample blocks: freeze A scores before B draws and any truth."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
import numpy as np
import scipy
import gymnasium as gym
from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e2_m1.environment import capture
from .e3c_formula_audit_v2.run import read, sha, complete, write_json
from .e5d_new_parents.storage import arrays, receipt, check_ref
from .e6_joint_holdout.storage import collect_seeds
from .generalization_g1_core import equal_arrays
from .generalization_g2_run import freeze as sealed, pin_unit, space
from .generalization_g4_core import initial_snapshot as old_initial_snapshot, natural_run, DISTRIBUTIONS
from .generalization_g4_run import verify as verify_g4
from .generalization_gf2_budget import BranchBudget
from .generalization_gf2_scores import tensor, score_summary, NETWORKS, BOOTSTRAP_SEED


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY/"results/M1_generalization_GF2_20261113_v1"
G1 = STUDY/"results/M1_generalization_G0_G1_20261111_v1"
G4 = STUDY/"results/M1_generalization_G4_20261112_v1"
G4B = STUDY/"results/M1_generalization_G4B_20261113_v1"
GF1 = STUDY/"results/M1_generalization_GF1_20261113_v1"
PROTOCOL = STUDY/"protocols/M1_generalization_GF2_execution_v1_20261113.md"
PROPOSAL = STUDY/"docs/plans/2026-11-13-GF2-finer-generalization-evaluation-proposal.md"
IMPLEMENTATION = STUDY/"docs/plans/2026-11-13-GF2-implementation-plan.md"
FILES = ("generalization_gf2_budget.py", "generalization_gf2_scores.py", "generalization_gf2_run.py",
         "generalization_gf2_review.py", "test_generalization_gf2.py")
SEEDS = {"A": list(range(61275001, 61275065)), "B": list(range(61276001, 61276065))}


def initial_snapshot(base, index, distribution):
    if type(index) is not int or not 0 <= index < 64:
        raise ValueError("Unregistered GF2 base index")
    return old_initial_snapshot(base, index % 16, distribution)


def now():
    return datetime.now(timezone.utc).isoformat()


def runtime():
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, gymnasium=gym.__version__)


def count(root, phase, category="primary", block=None):
    parent = root/phase if category == "primary" else root/category/phase
    return len(list(parent.glob((block+"_*" if block else "*")+"/attempt_*/completion.json")))


def status(root, stage, **fields):
    write_json(root/"status.json", dict(stage=stage, updated_utc=now(), pid=os.getpid(),
        forecasts=count(root, "forecasts"), native_truth=count(root, "truth"),
        A_truth=count(root, "truth", block="A"), B_truth=count(root, "truth", block="B"),
        forecast_repeats=count(root, "forecasts", "repeat"), truth_repeats=count(root, "truth", "repeat"),
        A_draws=len(list((root/"initial_states/A").glob("*/attempt_*/completion.json"))),
        B_draws=len(list((root/"initial_states/B").glob("*/attempt_*/completion.json"))),
        forecast_limit=2560, truth_limit=5120, new_training=0, no_interventions=True, **fields))


def gate(root, name):
    u = complete(root/name)
    if u is None:
        raise ValueError("Required GF2 gate missing: "+name)
    return read(u/"record.json")


def verify(root):
    fr = gate(root, "criteria_freeze")
    if sha(root/"manifest.json") != fr["manifest_sha256"]:
        raise ValueError("GF2 manifest changed")
    m = read(root/"manifest.json")
    if runtime() != m["runtime"]:
        raise ValueError("Runtime differs from sealed GF2 runtime")
    for path, digest in m["pinned"].items():
        if sha(Path(path)) != digest:
            raise ValueError("Frozen GF2 source changed: "+path)
    for path, digest in m["root_files"].items():
        if sha(root/path) != digest:
            raise ValueError("Frozen GF2 plan/config changed: "+path)
    config = read(root/"config.json")
    if config["schema"] != "M1-GF2-independent-score-validation-v1" \
            or config["forecast_cap"] != 2656 or config["truth_cap"] != 5216:
        raise ValueError("Not the authorized GF2 configuration")
    return read(root/"plan.json")


@lru_cache(maxsize=8)
def weights(folder):
    with np.load(Path(folder)/"curves.npz", allow_pickle=False) as z:
        return z["w0"].copy()


def state_hash(snapshot):
    return hashlib.sha256(np.asarray(snapshot["state"], np.float64).tobytes()).hexdigest()


def sources():
    pins = dict(read(G4/"manifest.json")["pinned"])
    for previous in (G4, G4B, GF1):
        for name in ("manifest.json", "plan.json", "summary.json"):
            pins[str(previous/name)] = sha(previous/name)
        pin_unit(complete(previous/"saved_record_review"), pins)
    pins.update(read(GF1/"manifest.json")["pinned"])
    for name in ("config.json", "baselines.json", "normalization/encoder.json", "RESULTS_ZH.md", "independent_score_analysis.json"):
        pins[str(GF1/name)] = sha(GF1/name)
    pin_unit(complete(GF1/"A_scores_sealed"), pins)
    for name in FILES:
        p = Path(__file__).with_name(name)
        pins[str(p)] = sha(p)
    for p in (PROTOCOL, PROPOSAL, IMPLEMENTATION):
        pins[str(p)] = sha(p)
    return pins


def registries(root):
    files = set()
    for pattern in ("*/plan.json", "*/config.json", "*/context_plan.json",
                    "*/validation_inventory/attempt_*/plan.json", "*/criteria_freeze/attempt_*/record.json"):
        files.update(p for p in (STUDY/"results").glob(pattern) if not p.is_relative_to(root))
    known, pins = set(), {}
    for path in sorted(files):
        known.update(collect_seeds(read(path)))
        pins[str(path.resolve())] = sha(path)
    if (set(SEEDS["A"]) | set(SEEDS["B"])) & known or set(SEEDS["A"]) & set(SEEDS["B"]):
        raise ValueError("Proposed GF2 seed already registered; no replacement permitted")
    raw, transformed = set(), set()
    for previous in (G1, G4):
        for parent in sorted((previous/"initial_states").glob("b[0-9]*")):
            u = complete(parent)
            if u is None:
                raise ValueError("Missing previous initial-state unit")
            pin_unit(u, pins)
            r = read(u/"record.json")
            raw.add(state_hash(r["raw_native_snapshot"]))
            transformed.update(state_hash(s) for s in r["distributions"].values())
    for block in ("A", "B"):
        for parent in sorted((GF1/"initial_states"/block).glob("b[0-9]*")):
            u = complete(parent)
            if u is None:
                raise ValueError("Missing completed GF1 initial state")
            pin_unit(u, pins)
            r = read(u/"record.json")
            raw.add(state_hash(r["raw_native_snapshot"]))
            transformed.update(state_hash(s) for s in r["distributions"].values())
    return dict(seed_registry_files=len(files), registered_seed_values=len(known),
        proposed_SEEDS=SEEDS, raw_state_hashes=sorted(raw), transformed_state_hashes=sorted(transformed),
        source_sha256=pins, new_draws=0, new_environment_steps=0)


def preflight(root):
    u = complete(root/"preflight")
    if u:
        return read(u/"record.json")
    verify_g4(G4)
    from .generalization_g4b_run import verify as verify_g4b
    verify_g4b(G4B)
    from .generalization_gf1_run import verify as verify_gf1
    verify_gf1(GF1)
    for previous in (G4, G4B, GF1):
        if read(previous/"driver.json")["stage"] != "completed":
            raise ValueError("Previous generalization stage not completed")
    from . import test_generalization_gf2
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_generalization_gf2)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("GF2 pure checks failed")
    record = dict(passed=True, logic_tests=result.testsRun, source_sha256=sources(),
        new_forward_calls=0, new_environment_steps=0, new_short_fixtures=0,
        previous_short_fixtures_used=128, reuse_frozen_natural_kernels=True)
    sealed(root/"preflight", record)
    return record


def freeze_rules(root):
    if complete(root/"criteria_freeze"):
        return verify(root)
    if list((root/"initial_states").glob("*/*/attempt_*/completion.json")) or count(root, "forecasts") or count(root, "truth"):
        raise ValueError("GF2 criteria must precede draws and rollouts")
    space(root, initial=True)
    checked = preflight(root)
    pins = dict(checked["source_sha256"])
    for path, digest in pins.items():
        if sha(Path(path)) != digest:
            raise ValueError("Source changed after GF2 preflight")
    registry = registries(root)
    pins.update(registry["source_sha256"])
    ru = sealed(root/"registration", registry)
    pin_unit(ru, pins)
    old = verify_g4(G4)
    for reference in old["networks"].values():
        pin_unit(check_ref(Path(old["network_root"]), reference), pins)
    branches = {block: [dict(id=f"{block}_n{seed}_b{b:02d}_{d}", block=block,
        network_seed=seed, base_index=b, distribution=d)
        for seed in NETWORKS for b in range(64) for d in DISTRIBUTIONS] for block in ("A", "B")}
    repeats_f = [b for b in branches["A"] if b["base_index"] in (0, 63) and b["distribution"] in ("D0", "DC")]
    repeats_t = [b for block in ("A", "B") for b in branches[block]
                 if b["base_index"] in (0, 63) and b["distribution"] == ("D0" if block == "A" else "DC")]
    assert len(repeats_f) == len(repeats_t) == 32
    plan = dict(branches=branches, forecast_repeats=repeats_f, truth_repeats=repeats_t,
        network_root=old["network_root"], networks=old["networks"], sampling_seeds=SEEDS,
        first_registered_case=branches["A"][0]["id"], primary_distribution="DC",
        B_has_episode_forecasts=False, B_score_forecast_source="Frozen A score unit",
        all_A_forecasts_and_scores_before_B_draws_and_any_truth=True)
    old_p = read(G4/"summary.json")["natural_statistics"]["per_mother_completion"]
    baselines = dict(source=str(G4), network_seeds=list(NETWORKS), distributions=list(DISTRIBUTIONS),
        old_same_distribution=old_p,
        old_D0=[[row[0]]*5 for row in old_p],
        GF1_A=read(complete(GF1/"A_scores_sealed")/"record.json")["scores"]["probabilities"],
        GF1_A_source=receipt(complete(GF1/"A_scores_sealed"), GF1), fitted_on_GF2=False)
    config = dict(schema="M1-GF2-independent-score-validation-v1", execution_authorized=True,
        authorization="2026-11-13 user approved GF2 64+64 complete independent sample blocks", no_interventions=True,
        new_training=0, base_draws=128, preparation_environment_steps=0, horizon=500,
        failure_at_500_is_failure=True, forecast_primary=2560, truth_primary=5120,
        forecast_cap=2656, truth_cap=5216, additional_dynamic_fixtures=0,
        primary="DC score MAE across fixed eight known networks", shifted_weights=[.25]*4,
        bootstrap_replicates=10000, bootstrap_seed=BOOTSTRAP_SEED,
        conservative_interval_alpha=.05, current_panel_not_resampled=True,
        uncompressed_original_reference_computed=True, no_retuning_or_resampling=True,
        repeats_each_phase=32, retries_each_phase=64, sign_strata=8,
        draws_each_stratum=8, secondary_horizons=[100, 250, 500],
        pairwise_family_size=56, simultaneous_alpha=.05,
        native_and_shifted_support_unchanged=True)
    (root/"normalization").mkdir(exist_ok=True)
    shutil.copy2(G4/"normalization/encoder.json", root/"normalization/encoder.json")
    for name, value in (("plan.json", plan), ("config.json", config), ("baselines.json", baselines)):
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
    write_json(root/"manifest.json", dict(pinned=pins, runtime=runtime(), prepared_utc=now(),
        root_files={n: sha(root/n) for n in ("plan.json", "config.json", "baselines.json", "normalization/encoder.json")}))
    sealed(root/"criteria_freeze", dict(manifest_sha256=sha(root/"manifest.json"),
        realized_new_draws=0, sampling_seeds=SEEDS, prediction_primary=2560, truth_primary=5120))
    status(root, "rules_frozen_no_draws")
    return plan


def draw_block(root, block):
    if block not in SEEDS:
        raise ValueError("Unregistered GF2 sample block")
    p = verify(root)
    if block == "B":
        gate(root, "prediction_gate")
    if complete(root/("initial_gate_"+block)):
        return
    registry = gate(root, "registration")
    raw_used, transformed_used = set(registry["raw_state_hashes"]), set(registry["transformed_state_hashes"])
    for previous_block in ("A", "B"):
        for parent in sorted((root/"initial_states"/previous_block).glob("b[0-9]*")):
            u = complete(parent)
            if u:
                r = read(u/"record.json")
                raw_used.add(state_hash(r["raw_native_snapshot"]))
                transformed_used.update(state_hash(s) for s in r["distributions"].values())
    for b, seed in enumerate(p["sampling_seeds"][block]):
        parent = root/"initial_states"/block/f"b{b:02d}"
        if complete(parent):
            continue
        reservation = root/"draw_reservations"/block/f"b{b:02d}"
        if complete(reservation):
            raise ValueError("Interrupted GF2 reset draw: preserve reservation and stop for review")
        ru = sealed(reservation, dict(block=block, base_index=b, seed=seed, draws=1,
            environment_steps=0, criteria_sha=sha(complete(root/"criteria_freeze")/"completion.json")))
        env = gym.make("CartPole-v1")
        try:
            observation, _ = env.reset(seed=seed)
            raw = capture(env, observation)
        finally:
            env.close()
        transformed = {d: initial_snapshot(raw, b, d) for d in DISTRIBUTIONS}
        if state_hash(raw) in raw_used or any(state_hash(s) in transformed_used for s in transformed.values()):
            raise ValueError("Duplicate GF2 physical initial state; do not replace the draw")
        sealed(parent, dict(block=block, base_index=b, seed=seed, raw_native_snapshot=raw,
            distributions=transformed, preparation_environment_steps=0, draw_reservation=receipt(ru, root)))
        raw_used.add(state_hash(raw))
        transformed_used.update(state_hash(s) for s in transformed.values())
    sealed(root/("initial_gate_"+block), dict(block=block, draws=64, environment_steps=0,
        records={f"b{b:02d}": receipt(complete(root/"initial_states"/block/f"b{b:02d}"), root) for b in range(64)}))
    status(root, "initial_"+block+"_sealed")


def snapshot(root, b):
    refs = gate(root, "initial_gate_"+b["block"])["records"]
    u = check_ref(root, refs[f"b{b['base_index']:02d}"])
    return read(u/"record.json")["distributions"][b["distribution"]]


def rows_from_records(root, branches, phase):
    rows = []
    for b in branches:
        r = read(complete(root/phase/b["id"])/"record.json")
        rows.append(dict(**b, steps=r["metrics"]["steps"], failed=r["metrics"]["failed"],
                         completed=r["metrics"]["completed"]))
    return rows


def seal_prediction(root, p):
    if not all(any((root/"forecasts"/b["id"]).glob("attempt_*/completion.json")) for b in p["branches"]["A"]):
        return
    if not all(any((root/"repeat/forecasts"/b["id"]).glob("attempt_*/completion.json")) for b in p["forecast_repeats"]):
        return
    if count(root, "truth") or list((root/"initial_states/B").glob("*/attempt_*/completion.json")):
        raise ValueError("A forecast and score seal must precede B states and all truth")
    y, lengths = tensor(rows_from_records(root, p["branches"]["A"], "forecasts"), "A")
    scores = sealed(root/"A_scores_sealed", dict(scores=score_summary(y, lengths),
        no_B_realized_states=True, no_new_truth=True), dict(outcomes=y, lengths=lengths))
    sealed(root/"prediction_gate", dict(
        records={b["id"]: receipt(complete(root/"forecasts"/b["id"]), root) for b in p["branches"]["A"]},
        repeats={b["id"]: receipt(complete(root/"repeat/forecasts"/b["id"]), root) for b in p["forecast_repeats"]},
        A_scores=receipt(scores, root), budget=BranchBudget(root, "forecasts").counts(), formal=2560))
    status(root, "forecasts_and_scores_complete")


def run_phase(root, phase, limit=None):
    p = verify(root)
    gate(root, "initial_gate_A")
    if phase == "truth":
        gate(root, "prediction_gate")
        gate(root, "initial_gate_B")
    if phase == "forecasts":
        jobs = [(b, "primary") for b in p["branches"]["A"]]+[(b, "repeat") for b in p["forecast_repeats"]]
    else:
        jobs = [(b, "primary") for block in ("A", "B") for b in p["branches"][block]]
        jobs += [(b, "repeat") for b in p["truth_repeats"]]
    budget, added = BranchBudget(root, phase), 0
    for b, category in jobs:
        parent = root/phase/b["id"] if category == "primary" else root/"repeat"/phase/b["id"]
        if any(parent.glob("attempt_*/completion.json")):
            continue
        if limit is not None and added >= limit:
            break
        if category == "repeat" and read(complete(root/phase/b["id"])/"record.json")["pid"] == os.getpid():
            break
        space(root)
        initial_ref = gate(root, "initial_gate_"+b["block"])["records"][f"b{b['base_index']:02d}"]
        identity = dict(case_id=b["id"], plan_sha=sha(root/"plan.json"), initial_reference=initial_ref,
            criteria_sha=sha(complete(root/"criteria_freeze")/"completion.json"))
        reserve = budget.reserve(b["id"]+"__"+category, identity, category)

        def beat(windows):
            if shutil.disk_usage(root).free < 12*2**30:
                raise RuntimeError("Remaining disk threshold reached")
            status(root, phase, current_case=b["id"], block=b["block"], category=category,
                   current_case_windows=windows, budget=budget.counts())

        beat(0)
        nu = check_ref(Path(p["network_root"]), p["networks"][str(b["network_seed"])])
        data, metrics = natural_run(weights(str(nu)), snapshot(root, b), load_encoder(root/"normalization"), phase == "forecasts", beat)
        sealed(parent, dict(**b, category=category, metrics=metrics, pid=os.getpid(),
            reservation=receipt(reserve, root), input_identity=identity), data)
        if category == "repeat":
            equal_arrays(arrays(complete(root/phase/b["id"])), data, bitwise=True)
        added += 1
        status(root, phase, last_completed=b["id"], block=b["block"], category=category, budget=budget.counts())
        print(phase.upper(), count(root, phase), category, b["id"], metrics["steps"], flush=True)
    if phase == "forecasts":
        seal_prediction(root, p)
    elif all(any((root/"truth"/b["id"]).glob("attempt_*/completion.json")) for block in ("A", "B") for b in p["branches"][block]) \
            and all(any((root/"repeat/truth"/b["id"]).glob("attempt_*/completion.json")) for b in p["truth_repeats"]):
        sealed(root/"truth_gate", dict(formal=5120, budget=budget.counts(),
            records={b["id"]: receipt(complete(root/"truth"/b["id"]), root) for block in ("A", "B") for b in p["branches"][block]},
            repeats={b["id"]: receipt(complete(root/"repeat/truth"/b["id"]), root) for b in p["truth_repeats"]}))
        status(root, "truth_complete")
    return added


def resume_check(root):
    p = verify(root)
    b = p["branches"]["A"][0]
    u = complete(root/"forecasts"/b["id"])
    if u is None or read(u/"record.json")["pid"] == os.getpid():
        raise ValueError("Complete the first registered forecast and exit before checking")
    from .generalization_g1_review import audit_native
    a = arrays(u)
    nu = check_ref(Path(p["network_root"]), p["networks"][str(b["network_seed"])])
    measured = audit_native(a, weights(str(nu)), read(root/"normalization/encoder.json"))
    np.testing.assert_array_equal(a["environment_states"][0], snapshot(root, b)["state"])
    np.testing.assert_array_equal(a["uncompressed_start_v"], a["start_v"])
    sealed(root/"resume_checkpoint", dict(passed=True, read_only_cross_process=True,
        first_forecast=receipt(u, root), measured=measured, new_model_calls=0,
        new_environment_steps=0, numerical_repeats_deferred_to_registered_phase=True))
    status(root, "resume_checked_read_only")


def drive(root):
    verify(root)
    gate(root, "resume_checkpoint")
    with run_lock(root/"driver_lock"):
        write_json(root/"driver.json", dict(stage="running", pid=os.getpid(), started_utc=now()))
        try:
            while not complete(root/"truth_gate"):
                if not complete(root/"prediction_gate"):
                    command = ["forecasts", "--limit", "4"]
                elif not complete(root/"initial_gate_B"):
                    command = ["draw-B"]
                else:
                    command = ["truth", "--limit", "4"]
                cmd = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_gf2_run", *command, "--root", str(root)]
                if subprocess.run(cmd, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                    raise RuntimeError("GF2 worker stopped; preserve records")
            cmd = [sys.executable, "-m", "snn_mechanism_study.experiments.generalization_gf2_review", "--root", str(root)]
            if subprocess.run(cmd, cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
                raise RuntimeError("GF2 saved-record score review failed")
            write_json(root/"driver.json", dict(stage="completed", pid=os.getpid(), ended_utc=now()))
        except Exception:
            write_json(root/"driver_failure.json", dict(time=now(), traceback=traceback.format_exc()))
            status(root, "stopped_preserving_records")
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("prepare", "draw-B", "forecasts", "truth", "resume-check", "drive", "verify"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    root = a.root.resolve()
    if not root.is_relative_to((STUDY/"results").resolve()) or (a.limit is not None and a.limit <= 0):
        raise ValueError("Invalid GF2 root/batch")
    root.mkdir(parents=True, exist_ok=True)
    (root/"driver_lock").mkdir(exist_ok=True)
    if a.command == "drive":
        return drive(root)
    with run_lock(root):
        if a.command == "prepare":
            freeze_rules(root)
            draw_block(root, "A")
        elif a.command == "draw-B":
            draw_block(root, "B")
        elif a.command in ("forecasts", "truth"):
            run_phase(root, a.command, a.limit)
        elif a.command == "resume-check":
            resume_check(root)
        else:
            verify(root)
            print("GF2 frozen source/config/runtime verified; no simulation")


if __name__ == "__main__":
    main()

