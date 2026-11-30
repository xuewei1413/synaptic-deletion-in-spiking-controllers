"""Immutable source archives, untreated snapshots and resumable branch units."""

from datetime import datetime, timezone
from functools import lru_cache
import importlib
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, now, read_json, sha256, verify_unit, complete_unit,
    new_unit, seal, npz, load_encoder, scaffold, UnifiedSNNController,
)
from snn_mechanism_study.experiments.e2_m1.environment import reconstruct
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import SEEDS, CALIBRATION_EPISODE, cases_for, select_anchors
from .kernel import simulate
from .checks import reference, quality

SOURCE = STUDY / "results/E1_M1_pilot_20261022T033243_0d8923"
PROTOCOL = STUDY / "protocols/E3_A_M1_boundary_calibration_v1_20261026.md"


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def prepare(kind="calibration", calibration=None):
    if kind not in ("calibration", "measurement"):
        raise ValueError("Unknown run kind")
    if (np.__version__, gym.__version__) != ("1.26.4", "1.2.2"):
        raise ValueError("Original numerical runtime required")
    if kind == "measurement":
        if calibration is None or read_json(Path(calibration)/"progress.json")["status"] != "calibration_completed":
            raise ValueError("Completed calibration and separate approval required")
        verify_run(Path(calibration))
    if read_json(SOURCE/"progress.json")["accepted"] != list(SEEDS):
        raise ValueError("Mother network inventory changed")
    for rel, digest in read_json(SOURCE/"manifest.json")["source_sha256"].items():
        if sha256(PROJECT/rel) != digest:
            raise ValueError("Original numerical source changed: " + rel)
    source_records, networks = [], {}
    for seed in SEEDS:
        selected = complete_unit(SOURCE/"attempts"/str(seed)/"selected")
        if selected is None:
            raise ValueError("Missing original network")
        networks[str(seed)] = selected
        for episode in range(261026000, 261026010):
            record = complete_unit(SOURCE/"attempts"/str(seed)/"records"/str(episode))
            if record is None:
                raise ValueError("Missing untreated episode")
            with np.load(record/"trajectory.npz", allow_pickle=False) as z:
                states = z["environment_states"].copy()
            source_records.append(dict(network_seed=seed, episode_seed=episode, states=states,
                                       steps=len(states), record_unit=record.relative_to(PROJECT).as_posix()))
    measured, coverage = select_anchors(source_records)
    calibrated = []
    for record in source_records:
        if record["episode_seed"] == CALIBRATION_EPISODE:
            seed = record["network_seed"]
            calibrated.append(dict(id="n{}_e{}_a020".format(seed, CALIBRATION_EPISODE), network_seed=seed,
                episode_seed=CALIBRATION_EPISODE, completed_environment_steps=20,
                record_unit=record["record_unit"], original_episode_steps=record["steps"], role="engineering_only"))
    anchors = calibrated if kind == "calibration" else measured
    cases = [c for a in anchors for c in cases_for(a, calibration=kind=="calibration")]
    cases.sort(key=lambda c: not c["is_sham"])
    if len(cases) != (184 if kind == "calibration" else 2688):
        raise ValueError("Unexpected budget")
    root = STUDY/"results"/("E3_A_M1_boundary_"+kind+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid4().hex[:6])
    root.mkdir()
    archived = {}

    def copy_unit(source, destination):
        receipt = verify_unit(source)
        for name in (*receipt["files"], "completion.json"):
            target = root/destination/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source/name, target)
            archived[target.relative_to(root).as_posix()] = dict(source=(source/name).relative_to(PROJECT).as_posix(), sha256=sha256(source/name))
        return destination

    normalization = copy_unit(complete_unit(SOURCE/"normalization"), "inputs/normalization")
    network_links = {seed: copy_unit(folder, "inputs/networks/"+seed) for seed, folder in networks.items()}
    record_links = {}
    for record in source_records:
        rel = record["record_unit"]
        record_links[rel] = copy_unit(PROJECT/rel, "inputs/records/n{}_e{}".format(record["network_seed"], record["episode_seed"]))
    plan = dict(schema="E3-A-M1-boundary-v1", kind=kind, created_at_utc=now(), study_date="2026-10-26",
        authorization="User: 先落实第一组; calibration and engineering only" if kind=="calibration" else "requires separate measurement start confirmation",
        independent_confirmation=False, new_training=False, anchors=anchors, cases=cases, planned_branches=len(cases),
        measurement_candidates=measured, untreated_coverage=coverage, network_links=network_links,
        record_links=record_links, normalization=normalization, source_inputs=archived,
        calibration_episode_excluded_from_measurement=CALIBRATION_EPISODE, fixed_input_windows=20,
        source_calibration=None if calibration is None else str(Path(calibration).resolve()),
        minimum_free_bytes=5*1024**3, numeric_threads=1, protocol_sha256=sha256(PROTOCOL),
        operation_timing="after native leak, synaptic and encoded input; before threshold; output cells only",
        common_control="fixed signed 0.8 per output, direction reference, not energy matched",
        dense_recording="all 128 neurons, all ticks, all surviving windows")
    write_json(root/"plan.json", plan)
    write_json(root/"measurement_candidate.json", dict(status="not_started", approved_for_execution=False,
               anchors=measured, fixed_input_branches=1312, closed_loop_branches=1376, total_branches=2688,
               calibration_episode_excluded=CALIBRATION_EPISODE, coverage=coverage))
    files = common.source_files()+list(Path(__file__).parent.glob("*.py"))
    files += list((STUDY/"experiments/e3_b_closed_loop").glob("*.py"))
    files += [STUDY/"experiments/e2_m1/environment.py", STUDY/"experiments/e3_m1/io.py", PROTOCOL, Path(__file__).parent/"README.md"]
    hashes = {}
    for file in sorted(set(files)):
        rel = file.relative_to(PROJECT)
        target = root/"execution_sources"/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel.as_posix()] = sha256(file)
    # Include transitive imports of the reused closed-loop audit.
    for file in (STUDY/"experiments/e3_b_pilot").glob("*.py"):
        rel = file.relative_to(PROJECT)
        target = root/"execution_sources"/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel.as_posix()] = sha256(file)
    write_json(root/"manifest.json", dict(created_at_utc=now(), python=sys.version, numpy=np.__version__,
        gymnasium=gym.__version__, source_sha256=hashes, plan_sha256=sha256(root/"plan.json"),
        candidate_sha256=sha256(root/"measurement_candidate.json")))
    dependencies = {}
    for name in ("gymnasium.core", "gymnasium.envs.classic_control.cartpole", "gymnasium.wrappers.common",
                 "gymnasium.envs.registration", "gymnasium.utils.passive_env_checker"):
        source = Path(importlib.import_module(name).__file__).resolve()
        target = root/"execution_dependencies"/(name+".py")
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source,target)
        dependencies[name] = dict(path=str(source), archive=target.relative_to(root).as_posix(), sha256=sha256(source))
    manifest = read_json(root/"manifest.json")
    manifest["dependency_sources"] = dependencies
    write_json(root/"manifest.json",manifest)
    for name in ("snapshots", "branches", "startup_checks", "control_requests", "analysis", "verification", "logs"):
        (root/name).mkdir()
    write_json(root/"progress.json", dict(status="prepared", kind=kind, planned_branches=len(cases), completed_branches=0,
        sessions=[], current=None, error=None, updated_at_utc=now()))
    for anchor in anchors:
        prepare_snapshot(root, plan, anchor)
    verify_run(root)
    return root


def prepare_snapshot(root, plan, anchor):
    parent = root/"snapshots"/anchor["id"]
    if complete_unit(parent) is not None:
        return
    record = arrays(root/plan["record_links"][anchor["record_unit"]]/"trajectory.npz")
    metadata = read_json(root/plan["record_links"][anchor["record_unit"]]/"episode.json")
    index = anchor["completed_environment_steps"]
    snapshot = reconstruct(record, metadata, index)
    rates = np.zeros((2, 128))
    decay = np.exp(-1.0/np.array([5.0, 20.0]))[:, None]
    for sp in record["spikes"][:index].reshape(-1, 128):
        rates = decay*rates + (1-decay)*sp
    unit = new_unit(parent)
    npz(unit/"initial_state.npz", v=record["start_v"][index], filters=rates,
        previous_spikes=np.zeros(128), window_counts=np.zeros(128))
    write_json(unit/"environment.json", snapshot)
    write_json(unit/"anchor.json", anchor)
    seal(unit)


@lru_cache(maxsize=2)
def context(root_text, aid):
    root = Path(root_text)
    plan = read_json(root/"plan.json")
    anchor = next(a for a in plan["anchors"] if a["id"] == aid)
    initial_unit = complete_unit(root/"snapshots"/aid)
    if initial_unit is None:
        raise ValueError("Missing snapshot")
    initial = arrays(initial_unit/"initial_state.npz")
    snapshot = read_json(initial_unit/"environment.json")
    network_path = root/plan["network_links"][str(anchor["network_seed"])]/"network.npz"
    stored = arrays(network_path)
    encoder = load_encoder(root/plan["normalization"])
    sc = scaffold(anchor["network_seed"])
    np.testing.assert_array_equal(sc.neuron_types, stored["neuron_types"])
    weights = UnifiedSNNController(sc, stored["adjacency"], encoder).W
    record = arrays(root/plan["record_links"][anchor["record_unit"]]/"trajectory.npz")
    for value in (*initial.values(), weights, *record.values()):
        value.flags.writeable = False
    return weights, encoder, initial, snapshot, record, anchor["completed_environment_steps"]


def verify_run(root):
    root = Path(root)
    m, p = read_json(root/"manifest.json"), read_json(root/"plan.json")
    if (m["python"], m["numpy"], m["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Numerical environment changed")
    if sha256(root/"plan.json") != m["plan_sha256"] or sha256(root/"measurement_candidate.json") != m["candidate_sha256"]:
        raise ValueError("Plan changed")
    for rel, digest in m["source_sha256"].items():
        if sha256(PROJECT/rel) != digest or sha256(root/"execution_sources"/rel) != digest:
            raise ValueError("Source changed: " + rel)
    for entry in m["dependency_sources"].values():
        if sha256(entry["path"]) != entry["sha256"] or sha256(root/entry["archive"]) != entry["sha256"]:
            raise ValueError("Installed environment source changed")
    for rel, entry in p["source_inputs"].items():
        if sha256(root/rel) != entry["sha256"] or sha256(PROJECT/entry["source"]) != entry["sha256"]:
            raise ValueError("Input changed: " + rel)
    for anchor in p["anchors"]:
        unit = complete_unit(root/"snapshots"/anchor["id"])
        if unit is None or read_json(unit/"anchor.json") != anchor:
            raise ValueError("Snapshot identity differs")
    for case in p["cases"]:
        unit = complete_unit(root/"branches"/case["id"])
        if unit is not None and read_json(unit/"case.json") != case:
            raise ValueError("Branch identity differs")
    return p


def execute_case(root, plan, case):
    parent = root/"branches"/case["id"]
    previous = complete_unit(parent)
    if previous is not None:
        return previous
    if list(parent.glob("attempt_*/failure.json")):
        raise ValueError("Prior failure needs review")
    if shutil.disk_usage(root).free < plan["minimum_free_bytes"]:
        raise RuntimeError("Less than 5 GiB free; no branch started")
    weights, encoder, initial, snapshot, record, index = context(str(root), case["anchor_id"])
    unit, start = new_unit(parent), time.perf_counter()
    write_json(unit/"case.json", case)
    try:
        ref = reference(record, index, case["mode"])
        kwargs = dict(snapshot=snapshot) if case["mode"] == "closed_loop" else dict(inputs=record["observations"][index:index+20])
        data, ending = simulate(weights, encoder, initial, case["operation"], **kwargs)
        metrics = quality(data, ending, weights, encoder, initial, snapshot, case["operation"], ref)
        npz(unit/"trajectory.npz", **data)
        write_json(unit/"ending.json", ending)
        write_json(unit/"metrics.json", metrics)
        elapsed = time.perf_counter()-start
        write_json(unit/"runtime.json", dict(elapsed_seconds=elapsed, trajectory_bytes=(unit/"trajectory.npz").stat().st_size))
        seal(unit)
    except Exception:
        write_json(unit/"failure.json", dict(at_utc=now(), traceback=traceback.format_exc()))
        raise
    return unit
