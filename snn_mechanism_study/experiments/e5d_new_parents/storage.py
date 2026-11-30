"""Separate approved cohort, immutable sources, budgets and authoritative status."""

from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
import scipy
from ..e5c_truth.storage import (PROJECT, STUDY, read, sha, write_json, complete, save_unit,
    arrays, receipt, check_ref, now, pin, count, space, load_encoder, gym)
from ..e6_new_networks.storage import configuration as previous_config, weight_signature
from ..e6_joint_holdout.storage import collect_seeds

TOKEN = uuid4().hex
SCHEMA = "E5D-M1-new-parents-v1"
PRIOR = STUDY / "results/E5C_M1_truth_20261030T070152_cd057f"
OLD_NEW = STUDY / "results/E6_2_M1_new_networks_20261027T113211_a8ad38"
AUDIT = STUDY / "results/E5C_M1_recovery_audit_20261030T095141_680d3e"
DOCS = ("protocols/E5D_M1_new_parents_v1_20261030.md", "docs/plans/2026-10-30-e5d-new-parent-design.md",
    "docs/plans/2026-10-30-e5d-implementation-plan.md")


def configuration():
    cfg = previous_config()
    cfg.update(schema=SCHEMA, evolution_seeds=list(range(261200100, 261200112)),
        train_seeds=list(range(261201000, 261201100)), selection_seeds=list(range(261202000, 261202010)),
        screen_seeds=list(range(261203000, 261203020)), record_seeds=[261204100, 261204101],
        requested_steps=[40, 120], edge_seed_base=261205000, deletion_fractions=[.2], edge_replicates=2,
        models=["memory_rebuild"], primary_model="memory_rebuild", contexts=32,
        single_window_limit=2048, prediction_limit=384, validation_truth_limit=384, originals_limit=16,
        new_truth_authorized=True)
    cfg["gate"] = {"per_network_whole_actions_min": .9, "per_network_duration_mae_max": .05,
        "actual_failures_min": 10, "failure_parent_networks_min": 2,
        "actual_nonfailures_min": 10, "nonfailure_parent_networks_min": 2,
        "improving_parent_networks_min": 2}
    return cfg


def validate_config(cfg, historical):
    groups = [set(cfg[k]) for k in ("evolution_seeds", "train_seeds", "selection_seeds", "screen_seeds", "record_seeds")]
    groups.append({cfg["edge_seed_base"]+100*i+r for i in range(12) for r in range(2)})
    assert all(not (s & historical) and all(not (s & t) for t in groups[:i]) for i, s in enumerate(groups))
    assert len(cfg["evolution_seeds"]) == 12 and cfg["target_networks"] == 8
    assert (cfg["training_budget_cap"], cfg["originals_limit"], cfg["contexts"], cfg["single_window_limit"], cfg["prediction_limit"], cfg["validation_truth_limit"]) == (20000,16,32,2048,384,384)
    assert not cfg["normalization_refit"] and not cfg["prediction_refit"]
    assert cfg["models"] == ["memory_rebuild"] and cfg["new_truth_authorized"]


def prepare(tests):
    assert not list((STUDY/"results").glob("E5D_M1_new_parents_*/manifest.json")), "Resume the existing E5-D root"
    from ..e5c_truth.storage import verify as verify_prior
    verify_prior(PRIOR, historical=True)
    history, seeds = {}, set()
    paths = set((STUDY/"results").glob("*/plan.json")) | set((STUDY/"results").glob("*/config.json"))
    paths |= set((STUDY/"results").glob("*/context_plan.json")) | set((STUDY/"results").glob("*/validation_inventory/attempt_*/plan.json"))
    for path in sorted(paths):
        seeds.update(collect_seeds(read(path)))
        history[str(path)] = sha(path)
    cfg = configuration()
    validate_config(cfg, seeds)
    root = STUDY/"results"/("E5D_M1_new_parents_"+now().replace("-", "").replace(":", "").split(".")[0]+"_"+uuid4().hex[:6])
    root.mkdir()
    space(root)
    sources = set()
    for old in (PRIOR, OLD_NEW):
        manifest = read(old/"manifest.json")
        sources.update(PROJECT/p for p in manifest["source_sha256"])
        history.update(manifest["historical_files"])
        history[str(old/"manifest.json")] = sha(old/"manifest.json")
        pin(complete(old/"delivery"), history)
    pin(complete(AUDIT/"delivery"), history)
    pin(complete(AUDIT/"analysis"), history)
    sources.update(Path(__file__).parent.glob("*.py"))
    sources.add(STUDY/"experiments/e5c_recovery_audit.py")
    sources.update(STUDY/p for p in DOCS)
    hashes = {}
    for source in sorted(sources):
        rel = source.relative_to(PROJECT).as_posix()
        target = root/"execution_sources"/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[rel] = sha(source)
    (root/"normalization").mkdir()
    shutil.copy2(PRIOR/"normalization/encoder.json", root/"normalization/encoder.json")
    known = {}
    for g in read(PRIOR/"plan.json")["groups"]:
        iu = check_ref(PRIOR, g["input_reference"])
        pin(iu, history)
        known[g["network_seed"]] = weight_signature(arrays(iu)["w0"])
    for path in (STUDY/"results").glob("*/networks/n*/attempt_*/network.json"):
        meta = read(path)
        known[meta["network_seed"]] = meta["weights_sha256"]
        history[str(path)] = sha(path)
    write_json(root/"config.json", cfg)
    write_json(root/"manifest.json", {"schema": SCHEMA, "python": sys.version, "numpy": np.__version__,
        "scipy": scipy.__version__, "gymnasium": gym.__version__, "source_sha256": hashes,
        "historical_files": history, "registered_files": {p:sha(root/p) for p in ("config.json","normalization/encoder.json")},
        "old_parent_weights": [{"network_seed":s,"weights_sha256":h} for s,h in sorted(known.items())], "created_utc": now()})
    save_unit(root/"startup", {"tests.json":tests, "authorization.json": {"authorized":True,
        "human_answer":"按8个新网完整方案推进（推荐）", "training_attempts_max":12,
        "training_cap_each":20000, "full_generation_training_cap_each":19920, "target_networks":8,
        "contexts":32,"single_window_limit":2048,"full_predictions_limit":384,"native_truth_limit":384,
        "originals_limit":16,"native_only_after_all_predictions_sealed":True,"no_retuning_or_refill":True,
        "historical_seed_count":len(seeds),"old_parent_count":len(known),"created_utc":now()}})
    progress(root,"prepared")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY/"results").resolve())
    m = read(root/"manifest.json")
    assert (sys.version,np.__version__,scipy.__version__,gym.__version__) == (m["python"],m["numpy"],m["scipy"],m["gymnasium"])
    for rel,h in m["source_sha256"].items():
        assert sha(PROJECT/rel) == sha(root/"execution_sources"/rel) == h, rel
    for rel,h in m["registered_files"].items():
        assert sha(root/rel) == h, rel
    if historical:
        assert all(sha(p)==h for p,h in m["historical_files"].items())
    cp = complete(root/"contexts")
    if cp:
        if not (root/"context_plan.json").exists():
            write_json(root/"context_plan.json",read(cp/"context_plan.json"))
        assert sha(root/"context_plan.json") == sha(cp/"context_plan.json")
    sp = complete(root/"screening")
    if sp:
        if not (root/"plan.json").exists():
            write_json(root/"plan.json",read(sp/"plan.json"))
        assert sha(root/"plan.json") == sha(sp/"plan.json")
    return read(root/"config.json")


def encoder(root):
    return load_encoder(root/"normalization")


def context(root, group):
    u = check_ref(root,group["input_reference"])
    return arrays(u),encoder(root),read(u/"environment.json")


def progress(root, status, **extra):
    cfg = read(root/"config.json")
    selected = complete(root/"shortlist")
    final = complete(root/"choices")
    generations = len(list((root/"training").glob("*/generations/*/attempt_*/completion.json")))
    value = {"status":status,"accepted_networks":count(root,"networks"),"target_networks":cfg["target_networks"],
        "training_attempts_complete":len(list((root/"training").glob("*/result/attempt_*/completion.json"))),
        "training_attempts_max":len(cfg["evolution_seeds"]),"training_generations_complete":generations,
        "training_episodes_complete":generations*cfg["pop_size"]*cfg["episodes_per_candidate"],
        "originals_complete":count(root,"originals"),"originals_planned":cfg["originals_limit"],
        "engineering_zero_reviews":count(root,"zero_checks"),"baseline_reviews":count(root,"baseline_reviews"),
        "baselines_planned":cfg["contexts"],"probe_reviews":count(root,"probe_reviews"),
        "probes_planned":len(read(root/"plan.json")["cases"]) if (root/"plan.json").exists() else None,
        "primary_reviews":count(root,"forecast_reviews"),
        "primary_planned":len(read(selected/"shortlist.json")["cases"]) if selected else None,
        "control_reviews":count(root,"control_reviews"),"truth_reviews":count(root,"reviews"),
        "formal_cases_planned":len(read(final/"final_plan.json")["cases"]) if final else None,
        "new_truth_authorized":True,"updated_utc":now(),**extra}
    write_json(root/"status.json",value)
    return value
