"""Run or resume the approved E1 state-metric supplement."""

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import io
from pathlib import Path
import shutil
import sys
import time
import traceback
import unittest
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, gym, read_json, write_json, sha256, complete_unit, verify_unit,
    new_unit, seal, npz, now, run_lock, ensure_disk, scaffold, load_encoder,
)
from .features import PHASES, MODELS, schema, validate_record, extract, describe
from .analysis import compare, legacy_check, summarize, metrics, predict

SOURCE = STUDY / "results/E1_M1_pilot_20261022T033243_0d8923"
PROTOCOL = STUDY / "protocols/E1_M1_state_metrics_v1_20261023.md"


def register(folder, inputs):
    values = verify_unit(folder)
    for path in [folder / "completion.json", *[folder / name for name in values["files"]]]:
        inputs[path.relative_to(PROJECT).as_posix()] = sha256(path)


def create_run(development=False):
    cfg = common.verify_run(SOURCE)
    old = read_json(SOURCE / "progress.json")
    if old["status"] != "completed" or old["accepted"] != list(range(261022100, 261022104)):
        raise ValueError("Expected the completed, registered four-network source")
    seeds = old["accepted"][:1] if development else old["accepted"]
    phases = PHASES[:2] if development else PHASES
    inputs = {p.relative_to(PROJECT).as_posix(): sha256(p) for p in (SOURCE / "config.json", SOURCE / "manifest.json")}
    normalization = complete_unit(SOURCE / "normalization")
    register(normalization, inputs)
    networks, cases = {}, []
    for seed in seeds:
        parent = SOURCE / "attempts" / str(seed)
        selected = complete_unit(parent / "selected")
        previous_analysis = complete_unit(parent / "analysis")
        register(selected, inputs)
        register(previous_analysis, inputs)
        records = []
        for episode in cfg["record_seeds"]:
            record = complete_unit(parent / "records" / str(episode))
            register(record, inputs)
            records.append({"episode_seed": episode, "path": record.relative_to(PROJECT).as_posix()})
        networks[str(seed)] = {"records": records, "original_analysis": previous_analysis.relative_to(PROJECT).as_posix()}
        for phase in phases:
            cases.append({"id": f"n{seed}_p{phase:02d}", "network_seed": seed, "phase": phase})
    plan = {"schema": "E1-state-metrics-v1", "study_date": "2026-10-23", "development": development,
            "formal_confirmation": False, "source_run": SOURCE.relative_to(PROJECT).as_posix(),
            "normalization": normalization.relative_to(PROJECT).as_posix(), "network_seeds": seeds,
            "networks": networks, "cases": cases, "episode_seeds": cfg["record_seeds"],
            "fit_episodes": 6, "evaluation_episodes": 4, "ridge_alphas": cfg["ridge_alphas"],
            "models": MODELS, "feature_names": schema(), "minimum_free_bytes": 5 * 1024 ** 3}
    tag = "acceptance" if development else "full"
    root = STUDY / "results" / ("E1_state_metrics_" + tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    write_json(root / "plan.json", plan)
    sources = {}
    for path in sorted(set(common.source_files() + list(Path(__file__).parent.glob("*.py")) + [PROTOCOL])):
        relative = path.relative_to(PROJECT)
        destination = root / "execution_sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        sources[relative.as_posix()] = sha256(path)
    write_json(root / "manifest.json", {"created_at_utc": now(), "python": sys.version, "numpy": np.__version__,
               "gymnasium": gym.__version__, "plan_sha256": sha256(root / "plan.json"),
               "source_sha256": sources, "input_sha256": inputs})
    for name in ("units", "analysis", "startup_checks", "control_requests"):
        (root / name).mkdir()
    write_json(root / "progress.json", {"status": "created", "completed_cases": 0, "planned_cases": len(cases),
               "current_case": None, "sessions": [], "acknowledged_requests": []})
    return root


def verify_run(root):
    manifest = read_json(root / "manifest.json")
    if (sys.version, np.__version__, gym.__version__) != (manifest["python"], manifest["numpy"], manifest["gymnasium"]):
        raise ValueError("Execution environment changed")
    if sha256(root / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Plan changed")
    for relative, expected in manifest["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Execution source changed: " + relative)
    for relative, expected in manifest["input_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Source input changed: " + relative)
    plan = read_json(root / "plan.json")
    if plan["models"] != MODELS or plan["feature_names"] != schema():
        raise ValueError("State definitions changed")
    for case in plan["cases"]:
        unit = complete_unit(root / "units" / case["id"])
        if unit is not None and read_json(unit / "case.json") != case:
            raise ValueError("Saved case identity changed")
    return plan


@lru_cache(maxsize=1)
def load_episodes(seed, record_paths, normalization):
    encoder, sc = load_encoder(PROJECT / normalization), scaffold(seed)
    episodes, quality = [], []
    for relative in record_paths:
        with np.load(PROJECT / relative / "trajectory.npz", allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in ("features", "counts", "actions", "start_v", "v_post", "spikes", "observations")}
        quality.append(validate_record(arrays, sc, encoder))
        episodes.append(arrays)
    return episodes, quality


def execute_case(root, plan, case):
    parent = root / "units" / case["id"]
    existing = complete_unit(parent)
    if existing is not None:
        if read_json(existing / "case.json") != case:
            raise ValueError("Case identity changed")
        return existing, True
    failures = list(parent.glob("attempt_*/failure.json"))
    if failures:
        raise ValueError("Review prior failed attempt: " + str(failures[0]))
    ensure_disk(root, plan)
    folder = new_unit(parent)
    write_json(folder / "case.json", case)
    started = time.perf_counter()
    try:
        source = plan["networks"][str(case["network_seed"])]
        records, record_quality = load_episodes(case["network_seed"], tuple(r["path"] for r in source["records"]), plan["normalization"])
        episodes = [extract(record, scaffold(case["network_seed"]), case["phase"]) for record in records]
        models, predictions, rows, pairs = compare(episodes, plan["episode_seeds"], case["phase"], plan["ridge_alphas"])
        check = None
        if case["phase"] == 1:
            check = legacy_check(models, read_json(PROJECT / source["original_analysis"] / "models.json"))
        joined = {key: np.concatenate([e[key] for e in episodes]) for key in episodes[0]}
        joined["episode_seed"] = np.concatenate([np.full(len(e["target"]), seed, dtype=np.int64) for e, seed in zip(episodes, plan["episode_seeds"])])
        joined["fit_partition"] = np.concatenate([np.full(len(e["target"]), j < 6, dtype=bool) for j, e in enumerate(episodes)])
        npz(folder / "states.npz", **joined)
        npz(folder / "evaluation_predictions.npz", **predictions)
        write_json(folder / "models.json", models)
        write_json(folder / "episode_metrics.json", rows)
        write_json(folder / "paired_metrics.json", pairs)
        descriptions = []
        for e, seed in zip(episodes, plan["episode_seeds"]):
            descriptions.extend({"episode_seed": seed, "partition": "fit" if seed in plan["episode_seeds"][:6] else "evaluation", **r} for r in describe(e))
        write_json(folder / "state_descriptions.json", descriptions)
        write_json(folder / "quality.json", {"passed": True, "n_windows": len(joined["features"]),
                   "record_quality": record_quality, "legacy_check": check, "future_target_sum_exact": True,
                   "features_precede_target": True, "new_simulation_episodes": 0})
        write_json(folder / "runtime.json", {"elapsed_seconds": time.perf_counter() - started})
        seal(folder)
    except Exception:
        write_json(folder / "failure.json", {"traceback": traceback.format_exc(), "at_utc": now()})
        raise
    return folder, False


def audit(root, plan):
    verify_run(root)
    rows = []
    for case in plan["cases"]:
        folder = complete_unit(root / "units" / case["id"])
        if folder is None:
            raise AssertionError("Incomplete analysis case")
        with np.load(folder / "states.npz", allow_pickle=False) as arrays:
            data = {key: arrays[key] for key in arrays.files}
        np.testing.assert_array_equal(data["target"] + data["prefix"], data["full_counts"])
        np.testing.assert_array_equal(data["features"][:, 34:42], data["voltage"][:, :8])
        np.testing.assert_array_equal(data["features"][:, 42:44], data["prefix"])
        np.testing.assert_array_equal(np.argmax(data["full_counts"], axis=1), data["actions"])
        models = read_json(folder / "models.json")
        saved_rows = read_json(folder / "episode_metrics.json")
        max_error = 0.0
        with np.load(folder / "evaluation_predictions.npz", allow_pickle=False) as predictions:
            for name, spec in models.items():
                model = {key: np.asarray(value) for key, value in spec["model"].items()}
                if spec["fit_episode_seeds"] != plan["episode_seeds"][:6] or spec["evaluation_episode_seeds"] != plan["episode_seeds"][6:]:
                    raise AssertionError("Episode split changed")
                for seed in plan["episode_seeds"][6:]:
                    mask = data["episode_seed"] == seed
                    episode = {key: value[mask] for key, value in data.items()}
                    expected = predict(model, episode["features"][:, spec["columns"]])
                    saved = predictions[f"{name}_e{seed}"]
                    np.testing.assert_array_equal(expected, saved)
                    actual = metrics(saved, episode, 21 - case["phase"])
                    row = next(r for r in saved_rows if r["model"] == name and r["episode_seed"] == seed)
                    max_error = max(max_error, *[abs(actual[key] - row[key]) for key in actual])
        if max_error > 1e-12:
            raise AssertionError("Saved metric mismatch")
        rows.append({"case": case["id"], "passed": True, "metric_max_error": max_error,
                     "n_windows": len(data["features"]), "evaluation_models": len(models)})
    result = {"passed": True, "completed_cases": len(rows), "formal_confirmation": False,
              "source_hashes_unchanged": True, "cases": rows, "audited_at_utc": now()}
    write_json(root / "completion_audit.json", result)
    return result


def gate(root):
    from . import test_state_metrics
    from snn_mechanism_study.experiments.e1_m1 import test_e1
    from snn_mechanism_study.experiments.e1_localization import test_localization
    from snn_mechanism_study.experiments.e0_m1 import test_e0_m1, test_full_e0, test_batch_campaign
    modules = (test_e0_m1, test_full_e0, test_batch_campaign, test_e1, test_localization, test_state_metrics)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in modules)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    folder = new_unit(root / "startup_checks")
    (folder / "tests.txt").write_text(log.getvalue(), encoding="utf-8")
    summary = {"passed": result.wasSuccessful(), "tests": result.testsRun}
    write_json(folder / "summary.json", summary)
    seal(folder)
    if not result.wasSuccessful():
        raise RuntimeError("State-metric startup tests failed")
    return summary


class Paused(Exception):
    pass


def request_pause(root, after_cases=None):
    if after_cases is not None and not read_json(root / "plan.json")["development"]:
        raise ValueError("Numeric pause threshold is for development acceptance")
    token = uuid4().hex
    write_json(root / "control_requests" / (token + ".json"), {"id": token, "after_cases": after_cases})


def check_pause(root, state):
    for file in sorted((root / "control_requests").glob("*.json")):
        request = read_json(file)
        if request["id"] in state["acknowledged_requests"]:
            continue
        if request["after_cases"] is not None and state["completed_cases"] < request["after_cases"]:
            continue
        state["acknowledged_requests"].append(request["id"])
        raise Paused()


def run(root):
    root = root.resolve()
    with run_lock(root):
        plan = verify_run(root)
        state = read_json(root / "progress.json")
        if state["status"] in ("completed", "development_completed"):
            audit(root, plan)
            return state
        state.update(status="running", error=None)
        state["sessions"].append({"started_at_utc": now(), "pid": os.getpid(), "argv": sys.argv})
        started = time.perf_counter()
        try:
            state["startup_tests"] = gate(root)
            state["completed_cases"] = sum(complete_unit(root / "units" / c["id"]) is not None for c in plan["cases"])
            state["reused_at_start"] = state["completed_cases"]
            write_json(root / "progress.json", state)
            for case in plan["cases"]:
                check_pause(root, state)
                state["current_case"] = case["id"]
                write_json(root / "progress.json", state)
                folder, reused = execute_case(root, plan, case)
                if not reused:
                    state["completed_cases"] += 1
                write_json(root / "progress.json", state)
                print(f"{case['id']}: {state['completed_cases']}/{len(plan['cases'])}; reused={reused}", flush=True)
            check_pause(root, state)
            units = [complete_unit(root / "units" / c["id"]) for c in plan["cases"]]
            folder = complete_unit(root / "analysis")
            if folder is None:
                folder = new_unit(root / "analysis")
                summary = summarize(root, folder, plan, units)
                seal(folder)
            else:
                summary = read_json(folder / "summary.json")
            audit(root, plan)
            shutil.copy2(folder / "report_zh.md", root / "report_zh.md")
            state.update(status="development_completed" if plan["development"] else "completed",
                         report=folder.relative_to(root).as_posix(), summary=summary, current_case=None)
        except Paused:
            state["status"] = "paused"
        except KeyboardInterrupt:
            state["status"] = "interrupted"
        except Exception:
            state.update(status="failed", error=traceback.format_exc())
            print(state["error"], flush=True)
        state["sessions"][-1].update(finished_at_utc=now(), status=state["status"], elapsed_seconds=time.perf_counter() - started)
        write_json(root / "progress.json", state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--development", action="store_true")
    start.add_argument("--pause-after", type=int)
    for name in ("resume", "status", "pause", "audit"):
        sub.add_parser(name).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "start":
        if args.pause_after is not None and not args.development:
            parser.error("Numeric pause threshold is for development acceptance")
        root = create_run(args.development)
        print(str(root), flush=True)
        if args.pause_after is not None:
            request_pause(root, args.pause_after)
        state = run(root)
    else:
        root = args.directory.resolve()
        if args.command == "pause":
            request_pause(root)
            return 0
        if args.command == "audit":
            print(audit(root, verify_run(root)), flush=True)
            return 0
        state = run(root) if args.command == "resume" else read_json(root / "progress.json")
    print({"run_directory": str(root), "status": state["status"], "completed_cases": state["completed_cases"]}, flush=True)
    return int(state["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
