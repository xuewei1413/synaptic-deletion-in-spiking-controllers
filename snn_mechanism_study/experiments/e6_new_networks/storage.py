"""Immutable configuration, source pins, and validation inventory."""

from pathlib import Path
from datetime import datetime, timezone
import shutil
import sys
from uuid import uuid4
import numpy as np
import scipy
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import (
    PROJECT, STUDY, SOURCE, Sources, read, sha, save_unit, complete, verify_unit, write_json)
from snn_mechanism_study.experiments.e1_m1.common import config as old_config, load_encoder
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import arrays, receipt, check_ref
from snn_mechanism_study.experiments.e6_joint_holdout.storage import collect_seeds, signature, anchor_step, inputs, zero_reference
from snn_mechanism_study.experiments.e2_lesion.edits import hh_edges, sample_edges, apply

PROTOCOL = STUDY / "protocols/E6_2_M1_new_networks_v1_20261027.md"
PRIOR = STUDY / "results/E6_M1_joint_holdout_20261027T063806_694cb8"
PRIOR_DELIVERY = "5192546e743da50d9a32b4b297bf936621db61620bb901b648e8bb0db69414ff"
SCHEMA = "E6.2-M1-new-networks-v1"
MODELS = ("risk16", "original_k16", "magnitude32")
PROCESS_TOKEN = uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat()


def configuration():
    base = old_config()
    keys = ("pop_size", "elite", "tournament", "mutation_lambda", "episodes_per_candidate",
            "rotation_generations", "archive_limit", "edge_count", "training_budget_cap")
    return {**{k: base[k] for k in keys}, "schema": SCHEMA, "target_networks": 8,
        "evolution_seeds": list(range(261030100, 261030112)),
        "train_seeds": list(range(261031000, 261031100)),
        "selection_seeds": list(range(261032000, 261032010)),
        "screen_seeds": list(range(261033000, 261033020)),
        "record_seeds": list(range(261034100, 261034104)), "requested_steps": [40, 120, 240, 320],
        "edge_seed_base": 261040000, "screen_mean_minimum": 450., "deletion_fractions": [.01, .05, .1, .2],
        "edge_replicates": 2, "models": list(MODELS), "primary_model": "risk16",
        "gate": {"fixed_output_precision_recall_min": .9, "closed_whole_actions_min": .9,
            "closed_loss_mae_max": .05, "failure_misses_max": 0, "failure_false_alarms_max": 0,
            "actual_failures_min": 10, "failure_parent_networks_min": 2,
            "actual_nonfailures_min": 10, "nonfailure_parent_networks_min": 2,
            "per_network_whole_actions_min": .9, "per_network_loss_mae_max": .05},
        "validation_truth_limit": 576, "prediction_limit": 1728, "originals_limit": 32,
        "normalization_refit": False, "prediction_refit": False, "numeric_threads": 1}


def check_configuration(cfg, historical_seeds):
    names = ("evolution_seeds", "train_seeds", "selection_seeds", "screen_seeds", "record_seeds")
    groups = [set(cfg[n]) for n in names]
    if any(len(set(cfg[n])) != len(cfg[n]) for n in names):
        raise AssertionError("Duplicate seed within one purpose")
    edge_seeds = {cfg["edge_seed_base"] + 100 * i + 10 * d + r
                  for i in range(len(cfg["evolution_seeds"])) for d in range(4) for r in range(2)}
    groups.append(edge_seeds)
    for i, group in enumerate(groups):
        if group & historical_seeds or any(group & other for other in groups[:i]):
            raise AssertionError("New random-seed purposes overlap history or each other")
    if cfg["target_networks"] != 8 or len(cfg["evolution_seeds"]) != 12 or cfg["training_budget_cap"] != 20000:
        raise AssertionError("Approved training budget differs")
    if cfg["models"] != list(MODELS) or cfg["primary_model"] != "risk16" or cfg["prediction_refit"]:
        raise AssertionError("Frozen predictor choice differs")
    if (cfg["validation_truth_limit"], cfg["prediction_limit"], cfg["originals_limit"], cfg["edge_replicates"]) != (576, 1728, 32, 2):
        raise AssertionError("Approved validation budget differs")


def prepare(tests):
    historical, history_files = set(), {}
    for path in sorted(set((STUDY / "results").glob("*/plan.json")) | set((STUDY / "results").glob("*/config.json"))):
        value = read(path)
        if value.get("schema") == SCHEMA:
            raise AssertionError("This version already has a run; resume it")
        historical.update(collect_seeds(value))
        history_files[str(path)] = sha(path)
    cfg = configuration()
    check_configuration(cfg, historical)
    source = Sources()
    old_delivery = complete(PRIOR / "delivery")
    if old_delivery is None or sha(old_delivery / "completion.json") != PRIOR_DELIVERY:
        raise AssertionError("Prior independent delivery differs")
    if read(old_delivery / "verdicts.json")["primary_status"] != "passed":
        raise AssertionError("Prior primary validation was not passed")
    norm = PROJECT / source.plan["normalization"]
    enc = load_encoder(norm)
    root = STUDY / "results" / ("E6_2_M1_new_networks_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    write_json(root / "config.json", cfg)
    folder = root / "normalization"
    folder.mkdir()
    shutil.copy2(norm / "encoder.json", folder / "encoder.json")
    old_weights = []
    for v in source.plan["variants"]:
        if not v["deletion_count"]:
            w0, _ = source.structure(v["id"])
            old_weights.append({"network_seed": v["network_seed"], "weights_sha256": weight_signature(w0)})
    files = {PROJECT / rel for rel in read(PRIOR / "manifest.json")["source_sha256"]}
    files.update(Path(__file__).parent.glob("*.py"))
    files.update((STUDY / "experiments/e1_m1").glob("*.py"))
    files.add(PROTOCOL)
    hashes = {}
    for file in sorted(files):
        rel = file.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel] = sha(file)
    history_files[str(norm / "encoder.json")] = sha(norm / "encoder.json")
    history_files[str(old_delivery / "completion.json")] = PRIOR_DELIVERY
    write_json(root / "manifest.json", {"schema": SCHEMA, "source_sha256": hashes,
        "config_sha256": sha(root / "config.json"), "encoder_sha256": sha(folder / "encoder.json"),
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "historical_files": history_files,
        "old_parent_weights": old_weights, "encoder_stats_hash": enc.stats_hash(), "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "sources.json": source.reverify(),
        "authorization.json": {"target": 8, "attempts_max": 12, "training_cap_each": 20000,
            "training_full_generation_cap_each": 19920, "validation_truths_max": 576, "predictions_max": 1728,
            "originals_max": 32, "historical_seed_count": len(historical)}})
    progress(root, "prepared")
    return root


def weight_signature(w):
    import hashlib
    return hashlib.sha256(np.asarray(w, dtype="<f8", order="C").tobytes()).hexdigest()


def verify_run(root):
    if not root.resolve().is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Run outside results workspace")
    m = read(root / "manifest.json")
    if (m["python"], m["numpy"], m["scipy"], m["config_sha256"]) != (sys.version, np.__version__, scipy.__version__, sha(root / "config.json")):
        raise AssertionError("Frozen runtime or configuration changed")
    if sha(root / "normalization/encoder.json") != m["encoder_sha256"]:
        raise AssertionError("Frozen encoder changed")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen source changed: " + rel)
    for path, expected in m["historical_files"].items():
        if sha(path) != expected:
            raise AssertionError("Historical source changed: " + path)
    return read(root / "config.json")


def enc(root):
    return load_encoder(root / "normalization")


def count(root, name):
    return len(list((root / name).glob("*/attempt_*/completion.json")))


def progress(root, status, **extra):
    cfg = read(root / "config.json")
    network_count = count(root, "networks")
    generations = len(list((root / "training").glob("*/generations/*/attempt_*/completion.json")))
    training_episodes = generations * cfg["pop_size"] * cfg["episodes_per_candidate"]
    write_json(root / "progress.json", {"status": status, "accepted_networks": network_count, "target_networks": 8,
        "training_attempts_max": 12, "training_generations_complete": generations, "training_episodes_complete": training_episodes,
        "originals_complete": count(root, "originals"), "originals_planned": 32,
        "predictions_complete": count(root, "predictions"), "predictions_planned": 1728,
        "truth_complete": count(root, "truth"), "truth_planned": 576, "updated_utc": now(), **extra})


def space(root):
    if shutil.disk_usage(root).free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB free; no historical files will be deleted")


def plan_inventory(cfg, networks):
    if len(networks) != 8:
        raise AssertionError("Validation requires all eight prespecified eligible networks")
    return {"schema": SCHEMA + "-validation", "models": list(MODELS), "primary_model": "risk16",
        "network_seeds": [n["network_seed"] for n in networks], "gate": cfg["gate"],
        "test_scope": "eight newly evolved eligible M1 parents with frozen encoding and prediction rules",
        "training_eligibility_only": True, "networks": networks, "variants": [], "anchors": [], "originals": [], "cases": []}


def prepare_validation(root, cfg):
    if complete(root / "validation_inventory"):
        return validation_plan(root)
    tg = complete(root / "training_gate")
    if tg is None or read(tg / "gate.json")["status"] != "eligible_networks_frozen":
        raise AssertionError("Eight eligible networks must be frozen first")
    networks = read(tg / "gate.json")["networks"]
    plan = plan_inventory(cfg, networks)
    for item in networks:
        seed = item["network_seed"]
        raw = arrays(check_ref(root, item["reference"]))
        w0, a0, types = raw["w0"], raw["a0"], raw["types"]
        used = set()
        for dose in range(5):
            fraction = 0. if dose == 0 else cfg["deletion_fractions"][dose - 1]
            n = int(len(hh_edges(a0)) * fraction)
            for rep in range(1 if dose == 0 else 2):
                rng = None if dose == 0 else cfg["edge_seed_base"] + 100 * cfg["evolution_seeds"].index(seed) + 10 * (dose - 1) + rep
                retries = 0
                while True:
                    selected = sample_edges(a0, n, rng)
                    sig = signature(selected)
                    if dose == 0 or sig not in used:
                        break
                    rng += 10000
                    retries += 1
                    if retries > 100:
                        raise AssertionError("Duplicate edge-combination retries exhausted")
                used.add(sig)
                ad, wd, q = apply(a0, w0, types, selected)
                v = {"id": f"n{seed}_newparent_d{dose}_r{rep}", "network_seed": seed, "dose": fraction,
                    "replicate": rep, "deletion_count": n, "actual_fraction": q["actual_fraction"],
                    "random_seed": rng, "combination_sha256": sig, "duplicate_retries": retries}
                folder = complete(root / "structures" / v["id"])
                if folder is None:
                    folder = save_unit(root / "structures" / v["id"], {"variant.json": v, "quality.json": q},
                        {**raw, "wd": wd, "ad": ad, "selected": selected})
                if read(folder / "variant.json") != v:
                    raise AssertionError("Existing validation structure differs")
                plan["variants"].append({**v, "reference": receipt(folder, root)})
        for episode, step in zip(cfg["record_seeds"], cfg["requested_steps"]):
            oid = f"n{seed}_e{episode}"
            a = {"id": oid + f"_p{step:03d}", "original_id": oid, "network_seed": seed,
                "episode_seed": episode, "requested_step": step}
            plan["anchors"].append(a)
            plan["originals"].append({"id": oid, "network_seed": seed, "episode_seed": episode})
            for v in [v for v in plan["variants"] if v["network_seed"] == seed]:
                for mode in ("fixed_input", "closed_loop"):
                    plan["cases"].append({"id": a["id"] + "_" + v["id"] + "_" + mode,
                        "anchor_id": a["id"], "original_id": oid, "variant_id": v["id"], "network_seed": seed,
                        "episode_seed": episode, "dose": v["dose"], "deletion_count": v["deletion_count"], "mode": mode})
    plan["cases"].sort(key=lambda c: (bool(c["deletion_count"]), c["id"]))
    validate_inventory(plan)
    save_unit(root / "validation_inventory", {"plan.json": plan, "freeze.json": {
        "created_utc": now(), "config_sha256": sha(root / "config.json"), "training_gate": receipt(tg, root),
        "predictions_count": count(root, "predictions"), "truth_count": count(root, "truth")}})
    progress(root, "validation_inventory_frozen")
    return plan


def validate_inventory(plan):
    if len(plan["network_seeds"]) != 8 or len(set(plan["network_seeds"])) != 8:
        raise AssertionError("Eight distinct parent identities required")
    if len(plan["cases"]) != 576 or len({c["id"] for c in plan["cases"]}) != 576:
        raise AssertionError("Validation case budget differs")
    if len(plan["variants"]) != 72 or len(plan["anchors"]) != 32 or len(plan["originals"]) != 32:
        raise AssertionError("Structure or anchor budget differs")
    if sum(not c["deletion_count"] for c in plan["cases"]) != 64:
        raise AssertionError("Zero truth count differs")
    if any(sum(c["mode"] == m for c in plan["cases"]) != 288 for m in ("fixed_input", "closed_loop")):
        raise AssertionError("Validation mode balance differs")
    for seed in plan["network_seeds"]:
        if sum(c["network_seed"] == seed for c in plan["cases"]) != 72:
            raise AssertionError("Per-parent coverage differs")
        for mode in ("fixed_input", "closed_loop"):
            block = [c for c in plan["cases"] if c["network_seed"] == seed and c["mode"] == mode]
            if len(block) != 36 or sum(not c["deletion_count"] for c in block) != 4:
                raise AssertionError("Per-parent mode or zero coverage differs")
    if plan["models"] != list(MODELS) or plan["primary_model"] != "risk16":
        raise AssertionError("Model roles changed")


def validation_plan(root):
    folder = complete(root / "validation_inventory")
    if folder is None:
        raise AssertionError("Validation plan is not frozen")
    freeze = read(folder / "freeze.json")
    if freeze["config_sha256"] != sha(root / "config.json") or freeze["truth_count"] or freeze["predictions_count"]:
        raise AssertionError("Validation freeze order differs")
    plan = read(folder / "plan.json")
    validate_inventory(plan)
    return plan
