"""New inventories, strict source receipts, and prediction-only input access."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import shutil
import sys
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import (
    PROJECT, STUDY, SOURCE, Sources, read, sha, save_unit, complete, verify_unit, write_json)
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import arrays, receipt, check_ref, structure_source
from snn_mechanism_study.experiments.e2_lesion.edits import sample_edges, apply

PROTOCOL = STUDY / "protocols/E6_M1_joint_holdout_v1_20261027.md"
DEVELOPMENT = STUDY / "results/E6_M1_risk_retention_20261027T025102_3dfde4"
DEVELOPMENT_PLAN_SHA = "96afa95dce9bd84b44dfdc17bca9e96cb51c084cbd610054a4f1f29177b21948"
DEVELOPMENT_DELIVERY_SHA = "062297d22c46166a35705123c8757292c754e23dd8d4da63d6c78ea6d6651ca0"
MODELS = ("risk16", "original_k16", "magnitude32")
EPISODES = (261028100, 261028101, 261028102, 261028103)
STEPS = (40, 120, 240, 320)
FRACTIONS = (.01, .05, .10, .20)
SCHEMA = "E6-M1-joint-holdout-v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def signature(selected):
    pairs = sorted(tuple(map(int, v)) for v in np.asarray(selected).reshape(-1, 2))
    if len(set(pairs)) != len(pairs):
        raise AssertionError("Repeated edge in one combination")
    return hashlib.sha256(np.asarray(pairs, dtype="<i8").reshape(-1, 2).tobytes()).hexdigest()


def collect_seeds(value, key=""):
    if isinstance(value, dict):
        result = set()
        for k, v in value.items():
            result.update(collect_seeds(v, k))
        return result
    if isinstance(value, list):
        result = set()
        for v in value:
            result.update(collect_seeds(v, key))
        return result
    return {value} if "seed" in key.lower() and isinstance(value, int) and not isinstance(value, bool) else set()


def anchor_step(requested, total):
    if total < 1:
        raise ValueError("Empty original episode")
    return min(requested, max(0, total - 20))


def historical_inventory():
    paths = sorted(set((STUDY / "results").glob("*/plan.json")) |
                   set((STUDY / "results").glob("*/config.json")))
    seeds, known, files = set(), {}, {}
    for path in paths:
        value = read(path)
        if value.get("schema") == SCHEMA:
            raise AssertionError("This version already has a run; resume it")
        seeds.update(collect_seeds(value))
        files[str(path)] = sha(path)
        root = path.parent
        for key, parent in (("variants", "structures"), ("reserved_variants", "reserved_structures")):
            for v in value.get(key, []):
                if not isinstance(v, dict) or not v.get("deletion_count"):
                    continue
                location = root / parent / v["id"]
                if root == SOURCE:
                    location = root / "variants" / v["id"]
                folder = complete(location)
                if folder is None:
                    continue
                name = "structure.npz" if (folder / "structure.npz").is_file() else "curves.npz"
                with np.load(folder / name, allow_pickle=False) as z:
                    field = "selected_target_source" if "selected_target_source" in z else "selected"
                    selected = z[field]
                known.setdefault(v["network_seed"], set()).add(signature(selected))
                files[str(folder / "completion.json")] = sha(folder / "completion.json")
                files[str(folder / name)] = sha(folder / name)
    if any(e in seeds for e in EPISODES):
        raise AssertionError("Proposed new episode seed was already registered")
    return seeds, known, files


def prepare(tests):
    _, known, historical = historical_inventory()
    source = Sources()
    if sha(DEVELOPMENT / "plan.json") != DEVELOPMENT_PLAN_SHA:
        raise AssertionError("Development plan changed")
    delivery = complete(DEVELOPMENT / "delivery")
    if delivery is None or sha(delivery / "completion.json") != DEVELOPMENT_DELIVERY_SHA:
        raise AssertionError("Development delivery changed")
    scoring = complete(DEVELOPMENT / "scores")
    verdict = read(scoring / "verdicts.json")
    if verdict["recommended_candidate"] != "risk16":
        raise AssertionError("Primary candidate differs from frozen development")
    seeds = sorted({v["network_seed"] for v in source.plan["network_sources"]})
    if seeds != list(range(261022100, 261022104)):
        raise AssertionError("Unexpected parent networks")
    root = STUDY / "results" / ("E6_M1_joint_holdout_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    plan = {"schema": SCHEMA, "created_utc": now(), "models": list(MODELS), "primary_model": "risk16",
        "authorization": "User confirmed 544 truths plus 16 originals and 1632 predictions, 2026-10-27",
        "development_plan_sha256": DEVELOPMENT_PLAN_SHA,
        "new_training": 0, "new_parent_networks": 0, "test_scope": "new edge combinations and new episode states on four seen M1 parents",
        "originals_planned": 16, "truth_planned": 544, "predictions_planned": 1632,
        "variants": [], "anchors": [], "originals": [], "cases": [],
        "gate": {"fixed_output_precision_recall_min": .90, "closed_whole_actions_min": .90,
            "closed_loss_mae_max": .05, "failure_misses_max": 0, "failure_false_alarms_max": 0,
            "actual_failures_min": 10, "failure_parent_networks_min": 2,
            "actual_nonfailures_min": 10, "nonfailure_parent_networks_min": 2}}
    novelty = []
    for i, seed in enumerate(seeds):
        raw = structure_source(source, seed)
        a0, w0, types, modules = (raw[k] for k in ("original_adjacency", "original_weights", "neuron_types", "module_labels"))
        used = set(known.get(seed, set()))
        historical_count = len(used)
        for dose in range(5):
            count = 0 if dose == 0 else next(v["deletion_count"] for v in source.plan["variants"]
                if v["network_seed"] == seed and v.get("dose_index") == dose - 1)
            for replicate in range(1 if dose == 0 else 4):
                rng = None if dose == 0 else 261028600 + i * 100 + (dose - 1) * 10 + replicate
                retries = 0
                while True:
                    selected = sample_edges(a0, count, rng)
                    sig = signature(selected)
                    if dose == 0 or sig not in used:
                        break
                    rng += 10000
                    retries += 1
                    if retries > 100:
                        raise AssertionError("Unable to sample an unused combination")
                if dose:
                    used.add(sig)
                ad, wd, quality = apply(a0, w0, types, selected)
                v = {"id": f"n{seed}_joint_d{dose}_r{replicate}", "network_seed": seed,
                    "dose": 0. if dose == 0 else FRACTIONS[dose - 1], "replicate": replicate,
                    "deletion_count": count, "actual_fraction": quality["actual_fraction"],
                    "random_seed": rng, "duplicate_retries": retries, "combination_sha256": sig}
                folder = save_unit(root / "structures" / v["id"], {"variant.json": v, "quality.json": quality},
                    {"a0": a0, "w0": w0, "ad": ad, "wd": wd, "types": types, "modules": modules, "selected": selected})
                plan["variants"].append({**v, "reference": receipt(folder, root)})
                if dose:
                    novelty.append({"variant_id": v["id"], "network_seed": seed, "historical_combinations": historical_count,
                                    "new_complete_combination": True, "individual_edges_may_overlap": True})
        for episode, step in zip(EPISODES, STEPS):
            oid = f"n{seed}_e{episode}"
            anchor = {"id": oid + f"_p{step:03d}", "original_id": oid, "network_seed": seed,
                      "episode_seed": episode, "requested_step": step}
            plan["originals"].append({"id": oid, "network_seed": seed, "episode_seed": episode})
            plan["anchors"].append(anchor)
            for v in [v for v in plan["variants"] if v["network_seed"] == seed]:
                for mode in ("fixed_input", "closed_loop"):
                    plan["cases"].append({"id": anchor["id"] + "_" + v["id"] + "_" + mode,
                        "anchor_id": anchor["id"], "original_id": oid, "variant_id": v["id"],
                        "network_seed": seed, "episode_seed": episode, "mode": mode,
                        "dose": v["dose"], "deletion_count": v["deletion_count"]})
    plan["cases"].sort(key=lambda c: (bool(c["deletion_count"]), c["id"]))
    validate_inventory(plan)
    write_json(root / "plan.json", plan)
    files = {PROJECT / p for p in read(DEVELOPMENT / "manifest.json")["source_sha256"]}
    files.update(Path(__file__).parent.glob("*.py"))
    files.add(PROTOCOL)
    hashes = {}
    for path in sorted(files):
        rel = path.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[rel] = sha(path)
    historical[str(DEVELOPMENT / "plan.json")] = DEVELOPMENT_PLAN_SHA
    historical[str(delivery / "completion.json")] = DEVELOPMENT_DELIVERY_SHA
    write_json(root / "manifest.json", {"plan_sha256": sha(root / "plan.json"), "source_sha256": hashes,
        "python": sys.version, "numpy": np.__version__, "historical_files": historical, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "novelty.json": novelty, "source.json": source.reverify()})
    progress(root, "prepared", 0, 0, 0)
    return root


def validate_inventory(plan):
    cases = plan["cases"]
    if len(cases) != 544 or len({c["id"] for c in cases}) != 544 or len(plan["anchors"]) != 16:
        raise AssertionError("Joint validation inventory differs")
    if len(plan["originals"]) != 16 or len(plan["variants"]) != 68:
        raise AssertionError("Original/structure budget differs")
    if sum(not c["deletion_count"] for c in cases) != 32:
        raise AssertionError("Zero reference count differs")
    if any(sum(c["mode"] == m for c in cases) != 272 for m in ("fixed_input", "closed_loop")):
        raise AssertionError("Mode count differs")
    if plan["models"] != list(MODELS) or plan["primary_model"] != "risk16":
        raise AssertionError("Frozen model roles changed")
    for seed in range(261022100, 261022104):
        block = [c for c in cases if c["network_seed"] == seed]
        if len(block) != 136 or {c["episode_seed"] for c in block} != set(EPISODES):
            raise AssertionError("Parent/episode coverage differs")


def verify_run(root):
    if not root.resolve().is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Run outside results workspace")
    m = read(root / "manifest.json")
    if (m["python"], m["numpy"], m["plan_sha256"]) != (sys.version, np.__version__, sha(root / "plan.json")):
        raise AssertionError("Frozen runtime or plan changed")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen numerical source changed: " + rel)
    for name, expected in m["historical_files"].items():
        if sha(name) != expected:
            raise AssertionError("Historical source changed: " + name)
    plan = read(root / "plan.json")
    validate_inventory(plan)
    return plan


def counts(root, parent):
    return len(list((root / parent).glob("*/attempt_*/completion.json")))


def progress(root, status, predictions=None, truths=None, originals=None, **extra):
    value = {"status": status, "predictions_complete": counts(root, "predictions") if predictions is None else predictions,
        "predictions_planned": 1632, "truth_complete": counts(root, "truth") if truths is None else truths,
        "truth_planned": 544, "originals_complete": counts(root, "originals") if originals is None else originals,
        "originals_planned": 16, "new_training": 0, "new_parent_networks": 0, "updated_utc": now(), **extra}
    write_json(root / "progress.json", value)


def space(root):
    if shutil.disk_usage(root).free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB free; stop without deleting past artifacts")


def inputs(root, plan, case):
    v = next(v for v in plan["variants"] if v["id"] == case["variant_id"])
    raw = arrays(check_ref(root, v["reference"]))
    af = complete(root / "anchors" / case["anchor_id"])
    if af is None:
        raise AssertionError("Anchor has not been sealed")
    a = arrays(af)
    replay = a["fixed_inputs"] if case["mode"] == "fixed_input" else None
    return raw, a["initial_v"], read(af / "environment.json"), replay


def zero_reference(root, case):
    af = complete(root / "anchors" / case["anchor_id"])
    meta = read(af / "anchor.json")
    original = arrays(complete(root / "originals" / case["original_id"]))
    lo = meta["actual_step"]
    hi = lo + meta["fixed_windows"] if case["mode"] == "fixed_input" else len(original["actions"])
    neural = {"observations", "start_v", "counts", "actions", "window_final_v", "dense_v_pre", "dense_v_post",
              "dense_synaptic", "dense_spikes", "dense_counts_after"}
    return {k: a[lo:hi] if case["mode"] == "closed_loop" or k in neural else np.asarray([])
            for k, a in original.items()}
