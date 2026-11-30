"""Recompute boundary selection and recorded-output scores independently."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e5d_new_parents.storage import arrays, check_ref, complete, read, receipt, save_unit, sha


def distance_to_output(w):
    distance = np.full(128, 129, int)
    distance[126:] = 0
    queue = [126, 127]
    for node in queue:
        for source in np.flatnonzero(w[node]):
            if distance[source] == 129:
                distance[source] = distance[node] + 1
                queue.append(int(source))
    return distance


def run(root, source):
    summary = read(root / "summary.json")
    protocol = summary["protocol"]
    for p, digest in protocol["source_files"].items():
        assert sha(Path(p)) == digest
    assert len(summary["results"]) == 24
    assert len(list((root / "replays").glob("*/*/attempt_*/completion.json"))) == 72
    row_definitions = {r["id"]: r for r in protocol["rows"]}
    aggregate = {v: {"whole_outputs_exact": 0, "whole_actions_exact": 0, "output_event_errors": 0,
                     "action_errors": 0, "guards": 0, "guards_used": 0,
                     "selected_own_resets_that_native_did_not_fire": 0} for v in protocol["variants"]}
    details = {}
    for key, row in summary["results"].items():
        raw = arrays(check_ref(source, row_definitions[key]["input"]))
        truth = arrays(check_ref(source, row_definitions[key]["truth"]))
        native = arrays(check_ref(root, summary["native_replays"][key]))
        distance = distance_to_output(raw["wd"])
        reach = np.where(distance < 129, 1. / (1. + distance), 0.)
        for variant, item in row.items():
            unit = check_ref(root, item["record"])
            data, report = arrays(unit), read(unit / "report.json")
            assert report == item["report"]
            np.testing.assert_array_equal(data["post_v"][:-1], data["start_v"][1:])
            np.testing.assert_array_equal(data["guard_incoming"][1:], data["guard_after"][:-1])
            assert not data["guard_incoming"][0].any()
            assert np.all(data["guard_after"].sum(axis=1) <= 1)
            assert int(data["information_slots_peak"].max()) <= 37
            assert np.all(data["core_slots_peak"] <= 20) and np.all(data["cache_slots_peak"] <= 16)
            falsely_assumed_reset = 0
            for i in range(len(data["actions"])):
                post, reference = data["boundary_raw"][i], data["boundary_reference"][i]
                fired = data["boundary_fired"][i]
                core, cache = data["boundary_core"][i], data["boundary_cache"][i]
                delta = post - reference
                if variant == "original":
                    expected = None
                elif variant == "automatic":
                    pool = [j for j in range(8, 126) if fired[j] and not (core[j] or cache[j])
                            and abs(delta[j]) > 1e-12 and reach[j] > 0]
                    expected = min(pool, key=lambda j: (-abs(float(delta[j])) * float(reach[j]), -abs(float(delta[j])), j)) if pool else None
                else:
                    score = .8 * np.abs(delta) * reach / .4
                    score[data["boundary_memory_before"][i] != 0] *= 2.
                    pool = [j for j in range(8, 126) if not core[j] and delta[j] != 0]
                    order = sorted(pool, key=lambda j: (-float(score[j]), -abs(float(delta[j])), j))
                    assert set(np.flatnonzero(cache)) == set(order[:16])
                    expected = next((j for j in order if not cache[j]), None)
                actual = np.flatnonzero(data["guard_after"][i]).tolist()
                assert actual == ([] if expected is None else [expected])
                effective = np.where(core | cache, post, reference)
                if expected is not None:
                    effective[expected] = post[expected]
                    if variant == "automatic":
                        assert post[expected] == 0.
                        falsely_assumed_reset += int(not native["native_spikes"][i, -1, expected])
                assert float(np.abs(effective - data["boundary_effective"][i]).max()) < 1e-12
            ps, ts = data["output_spikes"], truth["output_spikes"]
            out_correct = bool(np.array_equal(ps, ts))
            act_correct = bool(np.array_equal(data["actions"], truth["actions"]))
            events = int(np.count_nonzero(ps != ts))
            action_errors = int(np.count_nonzero(data["actions"] != truth["actions"]))
            assert out_correct == report["whole_outputs_exact"] and act_correct == report["whole_actions_exact"]
            assert events == report["output_false_spikes"] + report["output_missed_spikes"]
            assert action_errors == report["action_errors"]
            assert int(data["guard_after"].sum()) == report["guard_count"] == len(report["guard_events"])
            aggregate[variant]["whole_outputs_exact"] += out_correct
            aggregate[variant]["whole_actions_exact"] += act_correct
            aggregate[variant]["output_event_errors"] += events
            aggregate[variant]["action_errors"] += action_errors
            aggregate[variant]["guards"] += report["guard_count"]
            aggregate[variant]["guards_used"] += int(data["guard_incoming"].sum())
            aggregate[variant]["selected_own_resets_that_native_did_not_fire"] += falsely_assumed_reset
            details[key + "_" + variant] = {"own_predicted_reset_not_native_reset": falsely_assumed_reset,
                                            "guards_saved": report["guard_count"], "guards_used": int(data["guard_incoming"].sum())}
    gate = read(complete(root / "development_gate") / "gate.json")
    base_correct = [key for key, row in summary["results"].items() if row["original"]["report"]["whole_outputs_exact"] and row["original"]["report"]["whole_actions_exact"]]
    regressions = [key for key in base_correct if not(summary["results"][key]["automatic"]["report"]["whole_outputs_exact"] and summary["results"][key]["automatic"]["report"]["whole_actions_exact"])]
    target = summary["results"]["v04_legacy"]["automatic"]["report"]
    repaired = target["whole_outputs_exact"] and target["whole_actions_exact"]
    passed = bool(repaired and not regressions and aggregate["automatic"]["output_event_errors"] < aggregate["original"]["output_event_errors"] and base_correct)
    assert passed == gate["passed"] and regressions == gate["automatic_regressions"]
    for variant, expected in summary["aggregate"].items():
        for field, value in expected.items():
            assert aggregate[variant][field] == value
    if passed:
        rule_unit = complete(root / "frozen_rule")
        assert rule_unit is not None
        rule = read(rule_unit / "rule.json")
        assert sha(Path(__file__).with_name("e5e_automatic_protection_model.py")) == rule["model_sha256"]
        assert max(p.stat().st_mtime for p in (root / "replays").rglob("completion.json")) < (rule_unit / "completion.json").stat().st_mtime
    else:
        assert complete(root / "frozen_rule") is None
    own = Path(__file__)
    archive = root / "review_sources" / own.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(own, archive)
    assert sha(archive) == sha(own)
    result = {"development_passed": passed, "reviewed_replays": 72, "cases": 8, "known_parent_networks": 8,
              "aggregate": aggregate, "per_record_guard_audit": details, "automatic_regressions": regressions,
              "target_repaired": bool(repaired), "new_truth_or_environment_steps": 0,
              "selection_uses_own_state_only": True, "source_sha256": sha(own)}
    old = complete(root / "analysis")
    if old:
        assert read(old / "review.json") == result
    else:
        old = save_unit(root / "analysis", {"review.json": result})
    print(aggregate)
    print("passed", passed, "regressions", regressions)
    print(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.source.resolve())
