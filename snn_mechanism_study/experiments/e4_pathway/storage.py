"""Read-only pathway selection, same-source snapshots and immutable receipts."""

from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from .model import ROLES
from ..e7_unseen_intervention.storage import (PROJECT, STUDY, CROSS, FINE, read, sha, write_json,
    save_unit, complete, verify_unit, arrays, receipt, check_ref, now, pin, count, space,
    full_context, load_encoder, gym)
from ..e3d_fine_output.storage import verify as verify_fine
from ..e2_m1.environment import clone, capture
from ..e6_risk_retention.model import output_distance

E7 = STUDY / "results/E7_M1_unseen_intervention_20261029T110214_afcb23"
PROTOCOL = STUDY / "protocols/E4_M1_pathway_v1_20261030.md"
DESIGN = STUDY / "docs/plans/2026-10-30-e4-pathway-design.md"
TOKEN = uuid4().hex
CHOSEN = (("A", "a03", "n261022100_s05r2", 1), ("B", "a03", "n261022100_s20r1", 3),
          ("C", "a05", "n261022101_s20r1", 3), ("D", "a13", "n261022103_s05r2", 1))


def matched_edges(w0, wd, previous, target, restore):
    types = np.array([np.sign(w0[:, j][w0[:, j] != 0][0]) if np.any(w0[:, j]) else 0 for j in range(128)])
    distances, indegree, outdegree = output_distance(wd), (wd != 0).sum(1), (wd != 0).sum(0)
    chosen, metadata = [], []
    for _, original_source in restore:
        sign = w0[target, original_source]
        pool = [(j, i) for j in range(8, 126) for i in range(8, 126) if j != target and j != i
                and types[j] == types[target] and [j, i] not in chosen and wd[j, i] == 0
                and w0[j, i] == sign and previous[i]]
        pool.sort(key=lambda p: (abs(int(distances[p[0]]) - int(distances[target])), int(p[1] != original_source),
            abs(int(indegree[p[0]]) - int(indegree[target])) + abs(int(outdegree[p[0]]) - int(outdegree[target])), p))
        assert pool, "No eligible matched original removed edge"
        j, i = pool[0]
        chosen.append([j, i])
        metadata.append({"target": j, "source": i, "weight": float(w0[j, i]), "source_active": bool(previous[i]),
            "same_source": i == original_source, "same_receiver_type": True,
            "distance_to_output": int(distances[j]), "target_distance": int(distances[target]),
            "indegree_difference": int(indegree[j] - indegree[target]),
            "outdegree_difference": int(outdegree[j] - outdegree[target])})
    return chosen, metadata


def prepare(tests):
    assert not list((STUDY / "results").glob("E4_M1_pathway_*/manifest.json")), "Resume existing E4 root"
    verify_fine(FINE, historical=True)
    old = read(complete(FINE / "boundary_audit") / "structure_contrasts.json")
    root = STUDY / "results" / ("E4_M1_pathway_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    pins = dict(read(E7 / "manifest.json")["historical_files"])
    for parent in (FINE, E7):
        pins[str(parent / "manifest.json")] = sha(parent / "manifest.json")
        pin(complete(parent / "delivery"), pins)
    pin(complete(FINE / "boundary_audit"), pins)
    (root / "normalization").mkdir()
    shutil.copy2(CROSS / "normalization/encoder.json", root / "normalization/encoder.json")
    specs = []
    for label, aid, vid, duration in CHOSEN:
        contrast = next(c for c in old if c["anchor_id"] == aid and c["variant_id"] == vid and c["duration"] == duration)
        contributors = contrast["first_output_event_ledger"]["contributors"]
        assert len(contributors) == 1
        hidden = contributors[0]["hidden_ledger"]
        assert hidden["tick"] == 3 and contrast["first_output_spike_difference"][1:] == [4, 126]
        offset, target = hidden["window"] - 1, hidden["neuron"]
        cid = aid + "__" + vid.split("_")[-1] + f"__j{contrast['index']:02d}d{contrast['direction']}w{duration}__c"
        source = complete(FINE / "closed/branches" / cid)
        pin(source, pins)
        data = arrays(source)
        assert len(data["observations"][offset:offset + 20]) == 20
        wd, _, _, oldenv, _ = full_context(FINE, aid, vid)
        w0 = full_context(FINE, aid, vid.split("_")[0] + "_s00")[0]
        restore = [[e["target"], e["source"]] for e in hidden["active_deleted_edges"]]
        previous = data["dense_spikes"][offset, 1]
        assert all(previous[s] and wd[t, s] == 0 and w0[t, s] != 0 for t, s in restore)
        matched, match_details = matched_edges(w0, wd, previous, target, restore)
        # Only replay already-recorded past environment actions, never new neural dynamics.
        env, obs = clone(oldenv)
        try:
            for j in range(offset):
                np.testing.assert_array_equal(obs, data["observations"][j])
                obs, _, terminated, truncated, _ = env.step(int(data["actions"][j]))
                assert not (terminated or truncated)
                np.testing.assert_array_equal(env.unwrapped.state, data["environment_state_after"][j])
            np.testing.assert_array_equal(obs, data["observations"][offset])
            snapshot = capture(env, obs)
        finally:
            env.close()
        spec = {"id": label, "network_seed": int(vid.split("_")[0][1:]), "source_case": cid,
            "source_offset": offset, "anchor_id": aid, "variant_id": vid, "target": target,
            "restore": restore, "matched": matched, "matching": match_details, "downstream": [126, target],
            "source_reference": receipt(source, FINE), "source_contrast": contrast,
            "elapsed_steps": snapshot["wrappers"][0]["fields"]["_elapsed_steps"],
            "branching_at_window_boundary": True, "event_tick_one_based": 3, "output_tick_one_based": 4}
        u = save_unit(root / "inputs" / label, {"spec.json": spec, "environment.json": snapshot},
                      {"w0": w0, "wd": wd, "initial_v": data["start_v"][offset],
                       "fixed_inputs": data["observations"][offset:offset + 20]})
        specs.append({**spec, "reference": receipt(u, root)})
    cases = [{"id": s["id"] + "__" + role + "__" + mode[0], "spec_id": s["id"], "role": role, "mode": mode}
             for s in specs for role in ROLES for mode in ("fixed_input", "closed_loop")]
    cases.sort(key=lambda c: (c["role"] != "baseline", c["id"]))
    assert len(cases) == len({c["id"] for c in cases}) == 48
    plan = {"schema": "E4-M1-pathway-v1", "specs": specs, "cases": cases, "predictions": 48, "truth": 48,
        "new_intervention_truth": 40, "seen_baseline_truth": 8, "mother_networks": 3, "new_training": 0,
        "primary_model": "memory_rebuild_20_plus_16_known_gates", "created_utc": now()}
    write_json(root / "plan.json", plan)
    paths = {PROJECT / p for p in read(E7 / "manifest.json")["source_sha256"]}
    paths.update(Path(__file__).parent.glob("*.py"))
    paths.update((DESIGN, PROTOCOL))
    hashes = {}
    for f in sorted(paths):
        rel = f.relative_to(PROJECT).as_posix()
        destination = root / "execution_sources" / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, destination)
        hashes[rel] = sha(f)
    write_json(root / "manifest.json", {"python": sys.version, "numpy": np.__version__, "gymnasium": gym.__version__,
        "source_sha256": hashes, "historical_files": pins,
        "registered_files": {n: sha(root / n) for n in ("plan.json", "normalization/encoder.json")}, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "scope.json": {"new_neural_simulations_preparation": 0,
        "known_environment_prefixes_replayed": 4, "old_results_modified": False}})
    progress(root, "prepared")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    for rel, h in m["registered_files"].items():
        assert sha(root / rel) == h
    for rel, h in m["source_sha256"].items():
        assert sha(PROJECT / rel) == sha(root / "execution_sources" / rel) == h, rel
    if historical:
        for p, h in m["historical_files"].items():
            assert sha(p) == h, p
    p = read(root / "plan.json")
    for s in p["specs"]:
        check_ref(root, s["reference"])
    return p


def context(root, plan, case):
    spec = next(s for s in plan["specs"] if s["id"] == case["spec_id"])
    u = check_ref(root, spec["reference"])
    with np.load(u / "curves.npz", allow_pickle=False) as z:
        raw = {k: z[k] for k in ("w0", "wd", "initial_v")}
        raw["replay"] = z["fixed_inputs"] if case["mode"] == "fixed_input" else None
    return spec, raw, load_encoder(root / "normalization"), read(u / "environment.json")


def progress(root, status, **extra):
    write_json(root / "progress.json", {"status": status, "predictions_complete": count(root, "predictions"),
        "prediction_reviews_complete": count(root, "prediction_reviews"), "predictions_planned": 48,
        "truth_complete": count(root, "truth"), "truth_reviews_complete": count(root, "truth_reviews"),
        "truth_planned": 48, "updated_utc": now(), **extra})
