"""72 recorded-input development replays; no new environment or truth condition."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e0_m1.full_io import run_lock
from .e5d_new_parents.storage import arrays, check_ref, complete, encoder, read, receipt, save_unit, sha, write_json
from .e5e_automatic_protection_model import AutomaticMemory, VARIANTS
from .e5e_boundary_protection import first_difference, freeze
from .e5e_repeated import Pulse, native_window


def native_replay(raw, enc, record):
    state = raw["initial_v"].copy()
    pre, spikes = [], []
    for i, obs in enumerate(record["observations"]):
        q = np.argwhere(record["injection"][i] != 0.)
        assert len(q) <= 1
        pulse = None if not len(q) else Pulse(0, int(q[0, 1]), float(record["injection"][i][tuple(q[0])]), int(q[0, 0]))
        np.testing.assert_array_equal(state, record["start_v"][i])
        action, counts, trace, state = native_window(state, raw["wd"], enc.encode(obs) / 5., pulse)
        np.testing.assert_array_equal(state, record["post_v"][i])
        np.testing.assert_array_equal(trace["dense_spikes"][:, -2:], record["output_spikes"][i])
        np.testing.assert_array_equal(counts[-2:], record["output_counts"][i])
        assert action == record["actions"][i]
        pre.append(trace["dense_v_pre"])
        spikes.append(trace["dense_spikes"])
    return {"native_v_pre": np.asarray(pre), "native_spikes": np.asarray(spikes)}


def replay(raw, enc, record, native, old_report, variant):
    actor = AutomaticMemory(raw["w0"], raw["wd"], raw["initial_v"], variant)
    rows, hidden_errors, hidden_max = {}, 0, 0.
    for i, obs in enumerate(record["observations"]):
        entry = old_report["ledger"][i]["pulse"]
        pulse = Pulse(**entry) if entry else None
        before = actor.state()
        action, counts, trace = actor.forward(enc.encode(obs) / 5., pulse)
        if variant == "original":
            np.testing.assert_array_equal(counts[-2:], old_report["ledger"][i]["predicted_counts"])
            np.testing.assert_array_equal(trace["dense_spikes"][:, -2:], old_report["ledger"][i]["predicted_output_spikes"])
            assert action == old_report["ledger"][i]["predicted_action"]
        hidden_errors += int(np.count_nonzero(trace["dense_spikes"][:, 8:126] != native["native_spikes"][i, :, 8:126]))
        hidden_max = max(hidden_max, float(np.abs(trace["dense_v_pre"][:, 8:126] - native["native_v_pre"][i, :, 8:126]).max()))
        values = {"start_v": before, "post_v": actor.state(), "actions": action,
                  "counts": counts[-2:], "output_spikes": trace["dense_spikes"][:, -2:],
                  "boundary_raw": trace["dense_v_post"][-1], "boundary_reference": trace["reference_post"][-1],
                  "boundary_fired": trace["dense_spikes"][-1], "boundary_core": trace["base_correction_mask"][-1],
                  "boundary_cache": trace["memory_mask"][-1], "boundary_memory_before": trace["memory_before"][-1],
                  "boundary_effective": trace["effective_v_post"][-1],
                  "guard_after": trace["guard_active_mask"][-1], "guard_incoming": trace["guard_incoming_mask"][0],
                  "core_slots_peak": int(trace["base_correction_mask"][:, 8:126].sum(axis=1).max()),
                  "cache_slots_peak": int(trace["memory_mask"].sum(axis=1).max()),
                  "information_slots_peak": int((trace["base_correction_mask"][:, 8:126].sum(axis=1) +
                                                  trace["memory_mask"].sum(axis=1) + trace["guard_active_mask"].sum(axis=1)).max())}
        for k, v in values.items():
            rows.setdefault(k, []).append(np.array(v, copy=True))
    data = {k: np.asarray(v) for k, v in rows.items()}
    ps, ts = data["output_spikes"], record["output_spikes"]
    report = {"variant": variant, "windows": len(data["actions"]),
              "whole_outputs_exact": bool(np.array_equal(ps, ts)),
              "whole_actions_exact": bool(np.array_equal(data["actions"], record["actions"])),
              "first_output_error": first_difference(ps, ts),
              "first_action_error": first_difference(data["actions"], record["actions"]),
              "output_false_spikes": int(np.count_nonzero(ps & ~ts)),
              "output_missed_spikes": int(np.count_nonzero(~ps & ts)),
              "action_errors": int(np.count_nonzero(data["actions"] != record["actions"])),
              "counts_mae": float(np.abs(data["counts"] - record["output_counts"]).mean()),
              "guard_count": len(actor.events), "guard_events": actor.events,
              "information_slots_peak": int(data["information_slots_peak"].max()),
              "hidden_spike_errors": hidden_errors, "hidden_pre_max_error": hidden_max,
              "fixed_original_inputs_and_operations": True, "new_environment_steps": 0,
              "not_a_closed_loop_failure_or_benefit_score": True}
    return report, data


def run(source, output):
    summary = read(source / "summary.json")
    enc = encoder(source)
    source_review = read(complete(source / "analysis") / "review.json")
    study = Path(__file__).resolve().parents[1]
    pinned = {str(study / rel): digest for rel, digest in source_review["post_run_source_archive"].items()}
    boundary_root = source.parent / "E5E_M1_boundary_protection_20261105_v1"
    for path, digest in read(complete(boundary_root / "protocol") / "protocol.json")["source_files"].items():
        assert sha(Path(path)) == digest
        if Path(path).suffix == ".py":
            pinned[path] = digest
    own = [Path(__file__), Path(__file__).with_name("e5e_automatic_protection_model.py"),
           Path(__file__).with_name("test_e5e_automatic_protection.py"),
           study / "docs/plans/2026-11-05-e5e-automatic-protection.md"]
    pinned.update({str(p.resolve()): sha(p) for p in own})
    pinned[str(source / "summary.json")] = sha(source / "summary.json")
    pinned[str(source / "normalization/encoder.json")] = sha(source / "normalization/encoder.json")
    cases = {c["id"]: c for c in summary["cases"]}
    rows = []
    for key, row in sorted(summary["raw_results"].items()):
        iu = check_ref(source, cases[row["case"]]["input"])
        tu = check_ref(source, row["record"])
        for unit in (iu, tu):
            for p in unit.iterdir():
                if p.is_file():
                    pinned[str(p)] = sha(p)
        rows.append({"id": key, "case": row["case"], "policy": row["policy"],
                     "network_seed": cases[row["case"]]["network_seed"],
                     "input": receipt(iu, source), "truth": receipt(tu, source)})
    assert len(rows) == 24
    protocol = {"scope": "24 seen trajectories in8 known parents, fixed observation/operation development",
                "variants": list(VARIANTS), "rows": rows, "replays": 72,
                "new_truth": 0, "new_training": 0, "environment_step_calls": 0,
                "source_files": pinned, "primary": "automatic", "tolerance": 1e-12,
                "gate": "repair v04_legacy, no regressions of original-correct records, reduce output-event errors",
                "single_boundary_guard": "current own value, at most1 extra, next internal step only",
                "future_validation_scope_confirmation_separate": True}
    assert all(sha(Path(path)) == h for path, h in pinned.items())
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        freeze(output / "protocol", "protocol.json", protocol)
        for path, digest in pinned.items():
            p = Path(path)
            if p.suffix == ".py" and p.is_relative_to(study):
                dest = output / "execution_sources" / p.relative_to(study)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(p, dest)
                assert sha(dest) == digest
        results, native_refs = {}, {}
        for row in rows:
            key = row["id"]
            raw, record = arrays(check_ref(source, row["input"])), arrays(check_ref(source, row["truth"]))
            old_report = read(check_ref(source, row["truth"]) / "report.json")
            nu = complete(output / "native_replay" / key)
            if not nu:
                native = native_replay(raw, enc, record)
                nu = save_unit(output / "native_replay" / key, {"report.json": {"source": row["truth"], "bitwise_record_match": True}}, native)
            native = arrays(nu)
            native_refs[key] = receipt(nu, output)
            results[key] = {}
            for variant in VARIANTS:
                unit = complete(output / "replays" / key / variant)
                if not unit:
                    report, curves = replay(raw, enc, record, native, old_report, variant)
                    unit = save_unit(output / "replays" / key / variant, {"report.json": report}, curves)
                report = read(unit / "report.json")
                results[key][variant] = {"record": receipt(unit, output), "report": report}
                n = sum(len(v) for v in results.values())
                write_json(output / "status.json", {"stage": "development", "completed": n, "planned": 72, "row": key, "variant": variant})
                print("replay", n, key, variant, "output/action", report["whole_outputs_exact"], report["whole_actions_exact"], "guards", report["guard_count"], flush=True)
        original_correct = [key for key, row in results.items() if row["original"]["report"]["whole_outputs_exact"] and row["original"]["report"]["whole_actions_exact"]]
        regressions = [key for key in original_correct if not(results[key]["automatic"]["report"]["whole_outputs_exact"] and results[key]["automatic"]["report"]["whole_actions_exact"])]
        error_totals = {v: sum(row[v]["report"]["output_false_spikes"] + row[v]["report"]["output_missed_spikes"] for row in results.values()) for v in VARIANTS}
        target = results["v04_legacy"]["automatic"]["report"]
        repaired = target["whole_outputs_exact"] and target["whole_actions_exact"]
        passed = bool(repaired and not regressions and error_totals["automatic"] < error_totals["original"] and len(original_correct) > 0)
        aggregate = {v: {"whole_outputs_exact": sum(row[v]["report"]["whole_outputs_exact"] for row in results.values()),
                         "whole_actions_exact": sum(row[v]["report"]["whole_actions_exact"] for row in results.values()),
                         "output_event_errors": error_totals[v],
                         "action_errors": sum(row[v]["report"]["action_errors"] for row in results.values()),
                         "guards": sum(row[v]["report"]["guard_count"] for row in results.values())} for v in VARIANTS}
        assert all(sha(Path(path)) == h for path, h in pinned.items())
        write_json(output / "summary.json", {"protocol": protocol, "native_replays": native_refs, "results": results, "aggregate": aggregate})
        gate = {"passed": passed, "target_repaired": bool(repaired), "original_correct": original_correct,
                "automatic_regressions": regressions, "output_event_errors": error_totals,
                "summary_sha256": sha(output / "summary.json"), "new_validation_started": False}
        gu = freeze(output / "development_gate", "gate.json", gate)
        if passed:
            freeze(output / "frozen_rule", "rule.json", {"primary": "automatic", "development_gate": receipt(gu, output),
                "summary_sha256": gate["summary_sha256"], "model_sha256": sha(Path(__file__).with_name("e5e_automatic_protection_model.py")),
                "underlying_model_sha256": sha(Path(__file__).with_name("e5e_boundary_protection_model.py")),
                "tolerance": 1e-12, "maximum_extra_hidden_states": 1,
                "release": "after one incoming update, original20+16 takes over",
                "ranking": "abs(correction)*output_reach, abs(correction), index",
                "selection": "own predicted reset, discarded, meaningful reference difference, output-reachable",
                "no_named_neuron_or_failure_time": True})
        write_json(output / "status.json", {"status": "completed", "development_passed": passed, "rule_frozen": passed,
                                           "replays": 72, "new_truth": 0, "new_training": 0})
        print("AGGREGATE", aggregate, flush=True)
        print("GATE", gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
