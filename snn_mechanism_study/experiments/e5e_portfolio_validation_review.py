"""Source, novelty, selection and native-outcome audit for the frozen portfolio."""

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import unittest

import numpy as np
import scipy
import gymnasium

from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.storage import arrays, check_ref, complete, read, receipt, save_unit, sha
from .e5e_feasible_neural_core import beneficial, survival_score
from .e5e_portfolio_selection import select
from . import test_e5e_portfolio_selection as selector_tests


def register(root):
    unit = complete(root / "validation_manifest")
    assert unit is not None
    manifest = read(unit / "manifest.json")
    value = {"plan.json": manifest, "registry_note.json": {
        "purpose": "register immutable validation seeds in the existing collection-plan history index",
        "authoritative_manifest": receipt(unit, root), "manifest_sha256": sha(unit / "manifest.json")}}
    old = complete(root / "collection_plan")
    if old:
        for n, v in value.items():
            assert read(old / n) == v
        return old
    return save_unit(root / "collection_plan", value)


def run(root):
    registry = register(root)
    engineering = unittest.TestResult()
    unittest.defaultTestLoader.loadTestsFromModule(selector_tests).run(engineering)
    assert engineering.wasSuccessful()
    data = read(root / "summary.json")
    p = data["protocol"]
    for name, digest in p["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    rule_root = root.parent / p["frozen_rule_root"]
    rule_unit = check_ref(rule_root, p["frozen_rule"])
    rule = read(rule_unit / "rule.json")
    assert sha(rule_unit / "rule.json") == p["rule_sha256"]
    assert sha(Path(__file__).with_name("e5e_portfolio_selection.py")) == rule["selector_sha256"]
    assert len(data["cases"]) == 8 and len(data["raw_results"]) == 24 and len(data["results"]) == 32
    first_input = min(f.stat().st_mtime for f in (root / "inputs").rglob("completion.json"))
    assert (rule_unit / "completion.json").stat().st_mtime < first_input
    gate = complete(root / "prediction_gate")
    assert max(f.stat().st_mtime for f in (root / "forecasts").rglob("completion.json")) < (gate / "completion.json").stat().st_mtime
    assert (gate / "completion.json").stat().st_mtime < min(
        f.stat().st_mtime for f in (root / "truth").rglob("completion.json"))
    cases = {c["id"]: c for c in data["cases"]}
    used_seeds, registered_draws = set(), {}
    for rel, digest in p["history"].items():
        source_file = root.parent / rel
        assert sha(source_file) == digest
        stack = [read(source_file)]
        while stack:
            value = stack.pop()
            if isinstance(value, list):
                stack.extend(value)
            elif isinstance(value, dict):
                for k, v in value.items():
                    if k in ("episode", "episode_seed", "deletion", "deletion_seed", "edge_seed") and type(v) is int:
                        used_seeds.add(v)
                    elif isinstance(v, (dict, list)):
                        stack.append(v)
                parent = value.get("network_seed")
                seed = next((value[k] for k in ("deletion", "deletion_seed", "edge_seed")
                             if type(value.get(k)) is int), None)
                if type(parent) is int and seed is not None:
                    registered_draws.setdefault(parent, set()).add(seed)
    source = root.parent / "E5D_M1_new_parents_20261030T101447_337f88"
    parents = read(complete(source / "inventory") / "inventory.json")["networks"]
    parent_by_seed = {v["network_seed"]: v for v in parents}
    old_groups = read(source / "plan.json")["groups"]
    for c in data["cases"]:
        unit = check_ref(root, c["input"])
        raw, meta = arrays(unit), read(unit / "input.json")
        edges = raw["edges"]
        assert meta["episode"] == c["episode"] and meta["deletion"] == c["deletion"]
        assert c["episode"] not in used_seeds and c["deletion"] not in used_seeds
        parent = parent_by_seed[c["network_seed"]]
        np.testing.assert_array_equal(raw["w0"], arrays(check_ref(source, parent["reference"]))["w0"])
        assert meta["distinct_registered_edge_set"]
        assert len(edges) == int(.2 * len(hh_edges((raw["w0"] != 0).astype(np.uint8))))
        expected = raw["w0"].copy()
        expected[tuple(edges.T)] = 0.
        np.testing.assert_array_equal(expected, raw["wd"])
        adjacency = (raw["w0"] != 0).astype(np.uint8)
        np.testing.assert_array_equal(edges, sample_edges(adjacency, len(edges), c["deletion"]))
        signature = hashlib.sha256(raw["wd"].tobytes()).hexdigest()
        assert signature == meta["wd_sha256"]
        for seed in registered_draws.get(c["network_seed"], set()):
            past = raw["w0"].copy()
            past[tuple(sample_edges(adjacency, len(edges), seed).T)] = 0.
            assert hashlib.sha256(past.tobytes()).hexdigest() != signature
        for group in old_groups:
            if group["network_seed"] == c["network_seed"]:
                past = arrays(check_ref(source, group["input_reference"]))["wd"]
                assert hashlib.sha256(past.tobytes()).hexdigest() != signature
    raw_reviews = {}
    for key, row in data["raw_results"].items():
        unit = check_ref(root, row["record"])
        report, curves = read(unit / "report.json"), arrays(unit)
        d = next(d for d in data["decisions"] if d["case"] == row["case"])
        pred_unit = check_ref(root, d["candidate_forecasts"][row["policy"]])
        pred, pred_report = arrays(pred_unit), read(pred_unit / "report.json")
        assert pred_report["metrics"] == d["candidate_metrics"][row["policy"]]
        assert row["truth"] == report["metrics"]
        for field, array in (("whole_actions_exact", "actions"), ("whole_environment_states_exact", "environment_states"),
                             ("whole_output_spikes_exact", "output_spikes")):
            assert row[field] == bool(np.array_equal(curves[array], pred[array]))
        assert row["decisions_exact"] == ([r["pulse"] for r in report["ledger"]] ==
                                         [r["pulse"] for r in pred_report["ledger"]])
        assert np.array_equal(curves["actions"], curves["controller_actions"])
        assert np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])
        q = curves["injection"]
        assert not q[256:].any() and np.all(np.count_nonzero(q, axis=(1, 2)) <= 1)
        assert not q[:, :, :8].any() and not q[:, :, 126:].any()
        assert all(abs(float(v)) in (.6, 1.8) for v in q[q != 0])
        assert int(np.count_nonzero(q)) == report["metrics"]["pulse_count"]
        assert abs(float(np.abs(q).sum()) - report["metrics"]["total_amplitude"]) < 1e-8
        input_unit = check_ref(root, cases[row["case"]]["input"])
        initial = arrays(input_unit)["initial_v"]
        np.testing.assert_array_equal(curves["start_v"][0], initial)
        raw_reviews[key] = {k: row[k] for k in ("whole_actions_exact", "whole_environment_states_exact",
                                               "whole_output_spikes_exact", "decisions_exact")}
        raw_reviews[key].update(
            first_prediction_action_error=report["metrics"]["first_prediction_action_error"],
            first_unrealized_target=next((d["window"] for d in report["ledger"]
                                         if d["desired_action"] is not None and d["window"] < 256
                                         and d["actual_controller_action"] != d["desired_action"]), None))
    for d in data["decisions"]:
        expected = select(d["candidate_metrics"])
        assert expected == d["portfolio_decision"]
        expected_sources = {"none": "none",
                            "legacy_gate": "legacy" if beneficial(d["candidate_metrics"]["legacy"],
                                                                 d["candidate_metrics"]["none"]) else "none",
                            "joint_gate": "joint" if beneficial(d["candidate_metrics"]["joint"],
                                                               d["candidate_metrics"]["none"]) else "none",
                            "portfolio": expected["choice"]}
        assert d["logical_selection"] == expected_sources
        for row in [r for r in data["results"] if r["case"] == d["case"]]:
            assert row["selected_policy"] == expected_sources[row["arm"]]
            assert row["native"] == data["raw_results"][d["case"] + "_" + row["selected_policy"]]
    aggregate = {}
    for arm in p["logical_arms"]:
        rows = [r for r in data["results"] if r["arm"] == arm]
        aggregate[arm] = {"n": len(rows),
                          "assistance_survived": sum(r["native"]["truth"]["assistance_survived"] for r in rows),
                          "completed512": sum(not r["native"]["truth"]["failed"] and r["native"]["truth"]["steps"] == 512 for r in rows),
                          "improved": sum(r["improved"] for r in rows), "harmed": sum(r["harmed"] for r in rows),
                          "missed_best_survival": sum(r["survival_regret_in_tested_candidates"] for r in rows),
                          "total_steps": sum(r["native"]["truth"]["steps"] for r in rows),
                          "total_pulses": sum(r["native"]["truth"]["pulse_count"] for r in rows),
                          "total_amplitude": sum(r["native"]["truth"]["total_amplitude"] for r in rows),
                          "nonzero_without_survival_gain": sum(
                              r["selected_policy"] != "none" and not r["improved"] for r in rows),
                          "selection_counts": {policy: sum(r["selected_policy"] == policy for r in rows)
                                               for policy in ("none", "legacy", "joint")}}
    study = Path(__file__).resolve().parents[1]
    norm_source = source / "normalization/encoder.json"
    assert sha(norm_source) == p["encoder_sha256"]
    norm_archive = root / "normalization/encoder.json"
    if not norm_archive.exists():
        norm_archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(norm_source, norm_archive)
    assert sha(norm_archive) == p["encoder_sha256"]
    files = {Path(__file__).with_name(n).resolve() for n in p["code"]}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path:
            source = Path(path).resolve()
            if source.suffix == ".py" and source.is_relative_to(study):
                files.add(source)
    archive = {}
    for source in sorted(files):
        rel = source.relative_to(study)
        dest = root / "review_sources" / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        assert sha(source) == sha(dest)
        archive[rel.as_posix()] = sha(source)
    review = {"new_conditions": 8, "raw_native_trajectories": 24, "logical_branches": 32,
              "rule_frozen_before_inputs": True, "all_forecasts_sealed_before_truth": True,
              "selection_decisions_recomputed": 24, "registry": receipt(registry, root),
              "engineering_selector_tests": {"tests_run": engineering.testsRun, "passed": True,
                                             "synthetic_checks_are_not_validation_samples": True},
              "raw_reviews": raw_reviews, "aggregate": aggregate,
              "environment": {"python": sys.version, "numpy": np.__version__,
                              "scipy": scipy.__version__, "gymnasium": gymnasium.__version__},
              "post_run_source_archive": archive, "review_sha256": sha(Path(__file__))}
    unit = complete(root / "analysis")
    if unit:
        assert read(unit / "review.json") == review
    else:
        unit = save_unit(root / "analysis", {"review.json": review})
    print(aggregate)
    print(unit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(register(args.root.resolve())) if args.register_only else run(args.root.resolve())
