"""Sources, freshness, phase order, native equations, and a separate gate check."""

import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np

from .e2_lesion.edits import hh_edges, sample_edges
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_automatic_protection_model import AutomaticMemory
from .e5e_portfolio_validation import history_registry
from .e5e_repeated import Pulse
from .e5e_v04_independent_review import physical_update


def score(metrics):
    return not metrics["failed"] and metrics["steps"] >= 512, metrics["steps"]


def run(root, development):
    summary = read(root / "summary.json")
    p = summary["protocol"]
    for name, digest in p["source_files"].items():
        assert sha(Path(name)) == digest
    rule_unit = check_ref(development, p["frozen_rule"])
    assert sha(rule_unit / "rule.json") == p["rule_sha256"]
    assert (rule_unit / "completion.json").stat().st_mtime < min(f.stat().st_mtime for f in (root / "inputs").rglob("completion.json"))
    gate_unit = complete(root / "prediction_gate")
    assert max(f.stat().st_mtime for f in (root / "forecasts").rglob("completion.json")) < (gate_unit / "completion.json").stat().st_mtime
    assert (gate_unit / "completion.json").stat().st_mtime < min(f.stat().st_mtime for f in (root / "truth").rglob("completion.json"))
    assert len(summary["results"]) == len(list((root / "truth").glob("*/attempt_*/completion.json"))) == 24
    parent_root = Path(p.get("parent_root", str(root.parent / "E5D_M1_new_parents_20261030T101447_337f88")))
    new_mothers = p.get("new_mothers", False)
    if new_mothers:
        training_gate = read(complete(parent_root / "training_gate") / "gate.json")
        assert training_gate["status"] == "eligible_networks_frozen" and len(training_gate["networks"]) == 8
        config = read(parent_root / "config.json")
        assert config["target_networks"] == 8 and len(config["evolution_seeds"]) == 12 and config["training_budget_cap"] == 20000
        old_signatures = {v["weights_sha256"] for v in read(parent_root / "manifest.json")["old_parent_weights"]}
        for item in training_gate["networks"]:
            unit = check_ref(parent_root, item["reference"])
            meta = read(unit / "network.json")
            assert meta["screen_mean"] >= 450 and meta["training_episodes"] <= 20000
            assert meta["weights_sha256"] not in old_signatures and not meta["selected_using_prediction_accuracy"]
    seen, history, draws = history_registry(root.parent, root, parent_root)
    assert history == p["history"]
    assert not seen.intersection(t[k] for t in p["trials"] for k in ("episode", "deletion"))
    cases = {c["id"]: c for c in summary["cases"]}
    inputs = {}
    for name, c in cases.items():
        unit = check_ref(root, c["input"])
        raw, meta = arrays(unit), read(unit / "input.json")
        inputs[name] = raw, meta
        canonical = arrays(check_ref(parent_root, c["parent_reference"]))["w0"]
        np.testing.assert_array_equal(raw["w0"], canonical)
        adjacency = (canonical != 0).astype(np.uint8)
        n = int(.2 * len(hh_edges(adjacency)))
        expected_edges = sample_edges(adjacency, n, c["deletion"])
        np.testing.assert_array_equal(raw["edges"], expected_edges)
        expected = canonical.copy()
        expected[tuple(expected_edges.T)] = 0.
        np.testing.assert_array_equal(raw["wd"], expected)
        signature = hashlib.sha256(expected.tobytes()).hexdigest()
        assert signature == meta["wd_sha256"]
        for seed in draws.get(c["network_seed"], set()):
            old = canonical.copy()
            old[tuple(sample_edges(adjacency, n, seed).T)] = 0.
            assert hashlib.sha256(old.tobytes()).hexdigest() != signature
        assert meta["distinct_registered_edge_set"]
    enc = encoder(root)
    reviewed = {}
    aggregate = {v: {"n": 0, "whole_outputs_exact": 0, "whole_actions_exact": 0,
                     "failure_duration_exact": 0, "completed512": 0, "guard_used": 0,
                     "guard_active_cases": 0, "pulse_count": 0, "total_amplitude": 0., "steps_sum": 0}
                 for v in p["variants"]}
    for key, row in summary["results"].items():
        raw, meta = inputs[row["case"]]
        pu = check_ref(root, summary["forecasts"][key]["record"])
        tu = check_ref(root, row["record"])
        pred, actual = arrays(pu), arrays(tu)
        pr, tr = read(pu / "report.json"), read(tu / "report.json")
        assert pr["metrics"] == row["prediction"] and tr["metrics"] == row["truth"]
        for field, name in (("whole_actions_exact", "actions"), ("whole_outputs_exact", "output_spikes"), ("whole_environment_exact", "environment_states")):
            assert row[field] == bool(np.array_equal(pred[name], actual[name]))
        assert row["operating_choices_exact"] == ([r["pulse"] for r in pr["ledger"]] == [r["pulse"] for r in tr["ledger"]])
        np.testing.assert_array_equal(actual["start_v"][0], raw["initial_v"])
        np.testing.assert_array_equal(actual["post_v"][:-1], actual["start_v"][1:])
        np.testing.assert_array_equal(actual["model_post_v"][:-1], actual["model_start_v"][1:])
        np.testing.assert_array_equal(actual["native_spikes"], actual["native_v_pre"] >= .4)
        native_post = np.where(actual["native_spikes"], 0., actual["native_v_pre"])
        np.testing.assert_array_equal(native_post[:, -1], actual["post_v"])
        np.testing.assert_array_equal(actual["native_spikes"][:, :, -2:].sum(axis=1), actual["output_counts"])
        np.testing.assert_array_equal(np.argmax(actual["output_counts"], axis=1), actual["actions"])
        np.testing.assert_array_equal(actual["actions"], actual["controller_actions"])
        assert not actual["injection"][256:].any()
        assert not actual["injection"][:, :, :8].any() and not actual["injection"][:, :, 126:].any()
        assert np.all(np.count_nonzero(actual["injection"], axis=(1, 2)) <= 1)
        assert all(abs(float(v)) in (.6, 1.8) for v in actual["injection"][actual["injection"] != 0])
        assert np.all(actual["guard_active_mask"].sum(axis=(1, 2)) <= 1)
        assert np.all(actual["guard_incoming_mask"].sum(axis=(1, 2)) <= 1)
        np.testing.assert_array_equal(actual["guard_incoming_mask"][1:, 0], actual["guard_active_mask"][:-1, -1])
        assert not actual["guard_active_mask"][:, :19].any() and not actual["guard_incoming_mask"][:, 1:].any()
        actor = AutomaticMemory(raw["w0"], raw["wd"], raw["initial_v"], row["variant"])
        neural_residual, physical_residual = 0., 0.
        params = meta["checkpoint"]["parameters"]
        for i, obs in enumerate(actual["observations"]):
            np.testing.assert_array_equal(actor.state(), actual["model_start_v"][i])
            entry = tr["ledger"][i]["pulse"]
            pulse = Pulse(**entry) if entry else None
            _, counts, trace = actor.forward(enc.encode(obs) / 5., pulse)
            np.testing.assert_array_equal(actor.state(), actual["model_post_v"][i])
            np.testing.assert_array_equal(trace["dense_spikes"][:, -2:], actual["model_output_spikes"][i])
            np.testing.assert_array_equal(trace["guard_active_mask"], actual["guard_active_mask"][i])
            np.testing.assert_array_equal(trace["guard_incoming_mask"], actual["guard_incoming_mask"][i])
            np.testing.assert_array_equal(counts[-2:], actual["model_counts"][i])
            state, previous = actual["start_v"][i], np.zeros(128)
            drive = enc.encode(obs) / 5.
            for tick in range(20):
                expected = .8 * state
                expected += raw["wd"] @ previous if previous.any() else np.zeros(128)
                expected[:8] += drive
                expected += actual["injection"][i, tick]
                neural_residual = max(neural_residual, float(np.abs(expected - actual["native_v_pre"][i, tick]).max()))
                state, previous = native_post[i, tick], actual["native_spikes"][i, tick].astype(float)
            before = np.asarray(meta["checkpoint"]["state"]) if i == 0 else actual["environment_states"][i - 1]
            expected_physical = physical_update(before, int(actual["actions"][i]), params)
            physical_residual = max(physical_residual, float(np.abs(expected_physical - actual["environment_states"][i]).max()))
        assert neural_residual < 1e-12 and physical_residual < 1e-12
        assert actor.events == tr["guard_events"]
        assert int(actual["guard_incoming_mask"].sum()) == tr["metrics"]["guards_used"]
        assert len(actor.events) == tr["metrics"]["guards_saved"]
        item = aggregate[row["variant"]]
        item["n"] += 1
        item["whole_outputs_exact"] += row["whole_outputs_exact"]
        item["whole_actions_exact"] += row["whole_actions_exact"]
        item["failure_duration_exact"] += (row["prediction"]["failed"], row["prediction"]["steps"]) == (row["truth"]["failed"], row["truth"]["steps"])
        item["completed512"] += not row["truth"]["failed"] and row["truth"]["steps"] == 512
        item["guard_used"] += row["truth"]["guards_used"]
        item["guard_active_cases"] += row["truth"]["guards_used"] > 0
        item["pulse_count"] += row["truth"]["pulse_count"]
        item["total_amplitude"] += row["truth"]["total_amplitude"]
        item["steps_sum"] += row["truth"]["steps"]
        reviewed[key] = {"neural_update_residual": neural_residual, "physical_update_residual": physical_residual,
                         "guard_events": actor.events, "native_state_untouched_by_guard": True}
        print("review", len(reviewed), key, flush=True)
    bad, harmed, active, exact, durations = [], [], [], [], []
    for case in sorted(cases):
        original, auto = summary["results"][case + "_original"], summary["results"][case + "_automatic"]
        correct = auto["whole_outputs_exact"] and auto["whole_actions_exact"]
        if correct:
            exact.append(case)
        if (auto["prediction"]["failed"], auto["prediction"]["steps"]) == (auto["truth"]["failed"], auto["truth"]["steps"]):
            durations.append(case)
        if original["whole_outputs_exact"] and original["whole_actions_exact"] and not correct:
            bad.append(case)
        if score(auto["truth"]) < score(original["truth"]):
            harmed.append(case)
        if auto["truth"]["guards_used"]:
            active.append(case)
    passed = len(exact) == len(durations) == 8 and not bad and not harmed and bool(active)
    numeric = read(complete(root / "numeric_verdict") / "verdict.json")
    assert passed == numeric["passed"] and bad == numeric["new_regressions"] and harmed == numeric["actual_survival_harmed_cases"]
    assert active == numeric["guard_actually_used_cases"]
    own = Path(__file__)
    archive = root / "review_sources" / own.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(own, archive)
    assert sha(archive) == sha(own)
    result = {"passed": bool(passed), "reviewed_native": 24, "known_mothers": 8, "aggregate": aggregate,
              "reviewed": reviewed, "regressions": bad, "actual_harms": harmed, "active_cases": active,
              "all_predictions_precede_truth": True, "rule_precedes_new_inputs": True,
              "new_episode_and_full_deletion_draw_checks": True, "source_sha256": sha(own),
              "training_released": bool(passed and not new_mothers), "new_mothers": new_mothers,
              "no_retuning_or_replacement": True}
    old = complete(root / "analysis")
    if old:
        assert read(old / "review.json") == result
    else:
        old = save_unit(root / "analysis", {"review.json": result})
    if passed and not new_mothers:
        release = {"independent_review": receipt(old, root), "numeric_gate": receipt(complete(root / "numeric_verdict"), root),
                   "authorized_target": 8, "attempts_max": 12, "training_cap_each": 20000, "truth_limit": 24}
        existing = complete(root / "training_release")
        if existing:
            assert read(existing / "release.json") == release
        else:
            save_unit(root / "training_release", {"release.json": release})
    write_json(root / "status.json", {"status": "completed_passed" if passed else "completed_gate_not_met",
                                      "new_native_truth": 24, "new_training": 8 if new_mothers else 0,
                                      "training_released": bool(passed and not new_mothers)})
    print(aggregate)
    print("PASSED", passed, "active", active, "regressions", bad, "harms", harmed)
    print(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("development", type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.development.resolve())
