"""Resumable, receipt-checked analysis of saved arrays only."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from collections import OrderedDict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time
import unittest
from uuid import uuid4

import numpy as np
from snn_mechanism_study.experiments.e1_m1.common import load_encoder
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .core import TOL, TERMS, STATS, fixed_weights, input_drive, native_audit, pair_audit

PROJECT = Path(__file__).resolve().parents[3]
STUDY = PROJECT / "snn_mechanism_study"
SOURCE = STUDY / "results/E2_M1_lesion_pilot_prepared_20261023T015614_f020ad"
PROTOCOL = STUDY / "protocols/E3C_M1_recorded_formula_audit_v2_20261026.md"
PINS = {
    "plan.json": "9061b68ab5885ac89cbb551f0ba9bb42a808e561f96ad1539fd1c1484da70ac1",
    "manifest.json": "a6c5154e06e1a697316fb1b8844b6c0469198acd2be4491d90ba675aa9c2269f",
    "audit/attempt_a0209cdb39994ce498c9fbf388ca62be/audit.json": "cfbb91a75619179a511da7734b1a85b5f3b14d8429459bf5feda917bd4c29d9e",
    "audit/attempt_a0209cdb39994ce498c9fbf388ca62be/completion.json": "5361545bd9d7846f57ac9d08d84caee7b168e5238f1968460fafdd288078c0cf",
}
ARRAYS = ("observations", "start_v", "counts", "actions", "window_final_v", "dense_v_pre",
          "dense_v_post", "dense_synaptic", "dense_spikes", "dense_counts_after", "phase_v",
          "phase_previous_spikes", "phase_prefix_counts")
ENV_ARRAYS = ("next_observations", "environment_states", "environment_state_after", "elapsed_steps",
              "rewards", "terminated", "truncated")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_unit(folder):
    receipt = read(folder / "completion.json")
    for name, expected in receipt["files"].items():
        if Path(name).name != name or sha(folder / name) != expected:
            raise AssertionError("Changed unit file: " + str(folder / name))
    return receipt


def complete(parent):
    paths = sorted(parent.glob("attempt_*/completion.json"))
    if len(paths) > 1:
        raise AssertionError("Multiple completed analysis attempts: " + str(parent))
    if paths:
        verify_unit(paths[0].parent)
        return paths[0].parent
    return None


def save_unit(parent, values, arrays=None):
    if complete(parent) is not None:
        raise AssertionError("Refusing to overwrite sealed unit")
    folder = parent / ("attempt_" + uuid4().hex)
    folder.mkdir(parents=True)
    for name, value in values.items():
        write_json(folder / name, value)
    if arrays:
        np.savez_compressed(folder / "curves.npz", **arrays)
    write_json(folder / "completion.json", {"finished_at_utc": now(),
        "files": {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
    verify_unit(folder)
    return folder


class Sources:
    def __init__(self):
        self.files = {}
        self.units = {}
        self.cache = OrderedDict()
        self.structures = {}
        self.header()
        self.plan = read(SOURCE / "plan.json")
        self.audit = read(SOURCE / next(k for k in PINS if k.endswith("audit.json")))
        if not (self.audit["complete"] and self.audit["passed"] and self.audit["branches"] == 3360):
            raise AssertionError("Source audit is not complete")
        self.index = {}
        for rel, receipt in self.audit["completed_units_sha256"].items():
            parent = Path(rel).parent.as_posix()
            if parent in self.index:
                raise AssertionError("Conflicting source unit index")
            self.index[parent] = (rel, receipt)
        self.cases = {c["id"]: c for c in self.plan["cases"]}
        self.anchors = {a["id"]: a for a in self.plan["anchors"]}
        self.variants = {v["id"]: v for v in self.plan["variants"]}
        self.shams = {(c["anchor_id"], c["mode"]): c for c in self.cases.values() if c["deletion_count"] == 0}
        for relative, expected in self.plan["source_input_sha256"].items():
            self.check(PROJECT / relative, expected)
        self.encoder = load_encoder(PROJECT / self.plan["normalization"])

    def check(self, path, expected):
        path = path.resolve()
        if sha(path) != expected:
            raise AssertionError("Source digest mismatch: " + str(path))
        old = self.files.setdefault(str(path), expected)
        if old != expected:
            raise AssertionError("Conflicting source digest")

    def header(self):
        for rel, expected in PINS.items():
            self.check(SOURCE / rel, expected)
        manifest = read(SOURCE / "manifest.json")
        if (manifest["python"], manifest["numpy"]) != (sys.version, np.__version__):
            raise AssertionError("Use original Python and NumPy runtime")
        for rel, expected in manifest["source_sha256"].items():
            self.check(PROJECT / rel, expected)
            self.check(SOURCE / "execution_sources" / rel, expected)
        for v in manifest["dependency_sources"].values():
            self.check(Path(v["path"]), v["sha256"])
            self.check(SOURCE / v["archive"], v["sha256"])

    def unit(self, parent):
        if parent not in self.units:
            rel, expected = self.index[parent]
            folder = SOURCE / rel
            self.check(folder / "completion.json", expected)
            receipt = read(folder / "completion.json")
            for name, value in receipt["files"].items():
                if Path(name).name != name:
                    raise AssertionError("Unsafe source receipt")
                self.check(folder / name, value)
            self.units[parent] = {"unit": rel, "completion_sha256": expected}
        return SOURCE / self.units[parent]["unit"]

    def reference(self, ref):
        folder = self.unit(Path(ref["unit"]).parent.as_posix())
        if folder.relative_to(SOURCE).as_posix() != ref["unit"] or sha(folder / "completion.json") != ref["completion_sha256"]:
            raise AssertionError("Source reference mismatch")
        return folder

    def structure(self, variant_id):
        if variant_id not in self.structures:
            unit = self.unit("variants/" + variant_id)
            edit = read(unit / "edit.json")
            if edit["variant"] != self.variants[variant_id]:
                raise AssertionError("Variant identity changed")
            with np.load(unit / "structure.npz", allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            a0, ad = data["original_adjacency"], data["edited_adjacency"]
            w0, wd = data["original_weights"], data["edited_weights"]
            selected = data["selected_target_source"]
            np.testing.assert_array_equal(w0, fixed_weights(a0, data["neuron_types"]))
            expected_a, expected_w = a0.copy(), w0.copy()
            if len(selected):
                if not np.all((selected >= 8) & (selected < 126)):
                    raise AssertionError("Not an HH deletion")
                expected_a[selected[:, 0], selected[:, 1]] = 0
                expected_w[selected[:, 0], selected[:, 1]] = 0
            np.testing.assert_array_equal(ad, expected_a)
            np.testing.assert_array_equal(wd, expected_w)
            if len(selected) != self.variants[variant_id]["deletion_count"] or np.count_nonzero(w0 - wd) != len(selected):
                raise AssertionError("Actual deletion count differs")
            self.structures[variant_id] = (w0, wd)
        return self.structures[variant_id]

    def branch(self, case):
        key = case["id"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        unit = self.unit("branches/" + key)
        if read(unit / "case.json") != case or not read(unit / "quality.json")["passed"]:
            raise AssertionError("Source case or quality mismatch")
        refs = read(unit / "references.json")
        for ref in refs.values():
            self.reference(ref)
        for name, parent in (("snapshot", "snapshots/" + case["anchor_id"]), ("structure", "variants/" + case["variant_id"]), ("inventory", "inventory")):
            if refs[name] != self.units[parent]:
                raise AssertionError("Incorrect source association: " + name)
        if case["deletion_count"]:
            expected = "branches/" + self.shams[(case["anchor_id"], case["mode"])]["id"]
            if refs["baseline"] != self.units[expected]:
                raise AssertionError("Incorrect zero deletion reference")
        snap = self.unit("snapshots/" + case["anchor_id"])
        if read(snap / "snapshot.json")["anchor"] != self.anchors[case["anchor_id"]]:
            raise AssertionError("Incorrect snapshot identity")
        with np.load(snap / "initial_state.npz", allow_pickle=False) as z:
            if np.any(z["previous_spikes"]) or np.any(z["window_counts"]):
                raise AssertionError("Snapshot is not a native window boundary")
            initial_v = z["v"]
        with np.load(unit / "trajectory.npz", allow_pickle=False) as z:
            names = ARRAYS + (ENV_ARRAYS if case["mode"] == "closed_loop" else ())
            data = {k: z[k] for k in names}
        drive = input_drive(data["observations"], self.encoder)
        value = (data, drive, initial_v)
        self.cache[key] = value
        while len(self.cache) > 4:
            self.cache.popitem(last=False)
        return value

    def reverify(self):
        for name, expected in self.files.items():
            if sha(name) != expected:
                raise AssertionError("Source changed during audit: " + name)
        return {"passed": True, "files": len(self.files), "units": len(self.units),
                "branch_units": sum(k.startswith("branches/") for k in self.units),
                "verified_file_sha256": dict(sorted(self.files.items())), "units_read": self.units}


def pairs(plan):
    grouped = {}
    for c in plan["cases"]:
        if c["deletion_count"]:
            key = c["anchor_id"] + "_" + c["variant_id"]
            grouped.setdefault(key, {})[c["mode"]] = c
    if len(grouped) != 1600 or any(set(v) != {"fixed_input", "closed_loop"} for v in grouped.values()):
        raise AssertionError("Unexpected pair inventory")
    return dict(sorted(grouped.items()))


def prepare():
    source = Sources()
    group = pairs(source.plan)
    small = [key for key, c in group.items() if c["fixed_input"]["episode_seed"] == 261026001 and
        source.anchors[c["fixed_input"]["anchor_id"]]["completed_environment_steps"] == 20 and
        c["fixed_input"]["variant_id"].endswith(("_d01_r1", "_d20_r1"))]
    if len(small) != 8:
        raise AssertionError("Wrong small gate")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = STUDY / "results" / ("E3C_M1_formula_audit_" + stamp + "_" + uuid4().hex[:6])
    root.mkdir()
    write_json(root / "plan.json", {"schema": "M1-recorded-formula-audit-v2", "created_utc": now(),
        "source": str(SOURCE), "pins": PINS, "small_pairs": small, "all_pairs": group,
        "tolerance": TOL, "new_simulations": 0, "prediction_fitting": False,
        "term_names": TERMS, "group_names": ["input", "hidden", "output"], "stat_names": STATS,
        "margin": "n1_minus_n0", "continuous_event_reporting_tolerance": TOL,
        "previous_data_seen": "All E2 and these four parent networks are development material"})
    files = list(Path(__file__).parent.glob("*.py")) + [PROTOCOL,
        STUDY / "protocols/E3C_E4_E6_M1_formula_prediction_design_v1_20261026.md",
        STUDY / "protocols/E3C_E4_E6_M1_formula_analysis_plan_v1_20261026.md",
        STUDY / "experiments/e1_m1/common.py", STUDY / "experiments/e0_m1/full_io.py",
        STUDY / "experiments/e3_m1/io.py", PROJECT / "code/experiments_v2/core/encoder.py"]
    hashes = {}
    for file in files:
        rel = file.relative_to(PROJECT)
        target = root / "analysis_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel.as_posix()] = sha(file)
    write_json(root / "manifest.json", {"created_utc": now(), "python": sys.version,
        "numpy": np.__version__, "plan_sha256": sha(root / "plan.json"), "source_sha256": hashes})
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments.e3c_formula_audit_v2.test_core")
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    save_unit(root / "startup_checks", {"tests.json": {"passed": result.wasSuccessful(),
        "tests_run": result.testsRun, "output": stream.getvalue(), "new_task_trajectories": 0}})
    if not result.wasSuccessful():
        raise AssertionError("Synthetic startup tests failed")
    write_json(root / "progress.json", {"status": "prepared", "completed_pairs": 0, "new_simulations": 0})
    return root


def verify_analysis(root):
    m = read(root / "manifest.json")
    if sha(root / "plan.json") != m["plan_sha256"] or (m["python"], m["numpy"]) != (sys.version, np.__version__):
        raise AssertionError("Analysis plan or runtime changed")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "analysis_sources" / rel) != expected:
            raise AssertionError("Frozen analysis code changed: " + rel)


def audit_branch(root, source, case):
    data, drive, initial = source.branch(case)
    done = complete(root / "branch_checks" / case["id"])
    if done is None:
        weights = source.structure(case["variant_id"])[1]
        result = native_audit(data, weights, drive, initial, case["mode"],
            source.anchors[case["anchor_id"]]["completed_environment_steps"])
        result["source"] = source.units["branches/" + case["id"]]
        save_unit(root / "branch_checks" / case["id"], {"checks.json": result})
    return data, drive


def run(root, scope, limit=None):
    verify_analysis(root)
    startup = complete(root / "startup_checks")
    if startup is None or not read(startup / "tests.json")["passed"]:
        raise AssertionError("Missing passed synthetic tests")
    source = Sources()
    plan = read(root / "plan.json")
    group = pairs(source.plan)
    if group != plan["all_pairs"]:
        raise AssertionError("Pair inventory changed")
    if scope == "full":
        gate = complete(root / "small_gate")
        if gate is None or not read(gate / "summary.json")["passed"]:
            raise AssertionError("Small gate must pass before full audit")
    keys = plan["small_pairs"] if scope == "small" else list(group)
    done_count = 0
    started = time.perf_counter()
    for i, key in enumerate(keys):
        done = complete(root / "pairs" / key)
        c = group[key]
        if done is None:
            result, arrays = {}, {}
            for mode in ("fixed_input", "closed_loop"):
                case = c[mode]
                basecase = source.shams[(case["anchor_id"], mode)]
                baseline, bdrive = audit_branch(root, source, basecase)
                deleted, ddrive = audit_branch(root, source, case)
                w0, wd = source.structure(case["variant_id"])
                values, curves = pair_audit(baseline, deleted, w0, wd, bdrive, ddrive, mode)
                result[mode] = values
                arrays.update({mode + "__" + k: v for k, v in curves.items()})
            row = dict(c["fixed_input"])
            row.pop("mode")
            row["pair_id"] = key
            row["variant"] = source.variants[row["variant_id"]]
            save_unit(root / "pairs" / key, {"identity.json": row, "audit.json": result}, arrays)
            done_count += 1
        else:
            # A resumed run still checks every source behind previously completed pairs.
            for mode, case in c.items():
                source.branch(source.shams[(case["anchor_id"], mode)])
                source.branch(case)
                source.structure(case["variant_id"])
        write_json(root / "progress.json", {"status": "auditing_" + scope, "current": key,
            "completed_pairs_in_scope": i + 1, "planned_pairs_in_scope": len(keys),
            "new_pairs_this_session": done_count, "elapsed_seconds": time.perf_counter() - started,
            "new_simulations": 0, "updated_utc": now()})
        if (i + 1) % 50 == 0 or scope == "small":
            print(f"{scope}: {i + 1}/{len(keys)} pairs", flush=True)
        if limit is not None and done_count >= limit and i + 1 < len(keys):
            write_json(root / "progress.json", {"status": "stopped_at_complete_pair", "scope": scope,
                "completed_pairs_in_scope": i + 1, "new_simulations": 0, "updated_utc": now()})
            return
    print("Rechecking source digests after analysis", flush=True)
    verification = source.reverify()
    verify_analysis(root)
    output = summarize(root, keys, scope)
    output.update(passed=True, source_branch_units=verification["branch_units"],
                  source_files_verified_before_and_after=verification["files"],
                  elapsed_seconds=time.perf_counter() - started)
    expected_branches = 24 if scope == "small" else 3360
    if verification["branch_units"] != expected_branches:
        raise AssertionError("Unexpected unique source branch count")
    gate_parent = root / ("small_gate" if scope == "small" else "full_audit")
    if complete(gate_parent) is None:
        save_unit(gate_parent, {"summary.json": output, "source_verification.json": verification})
    write_json(root / "progress.json", {"status": scope + "_completed", "completed_pairs": len(keys),
        "source_branches": verification["branch_units"], "new_simulations": 0, "updated_utc": now()})
    print(json.dumps({k: v for k, v in output.items() if k not in ("by_network", "event_counts")}), flush=True)


def summarize(root, keys, scope):
    rows = []
    modes = {"fixed_input": [], "closed_loop": []}
    residual_max = {}
    regrouped = 0
    for key in keys:
        unit = complete(root / "pairs" / key)
        if unit is None:
            raise AssertionError("Incomplete pair at summary")
        identity, audit = read(unit / "identity.json"), read(unit / "audit.json")
        for mode, a in audit.items():
            modes[mode].append((identity, a))
            regrouped += a["regrouped_threshold_diagnostic"]["count"]
            for name, r in a["residuals"].items():
                residual_max[name] = max(residual_max.get(name, 0), r["max"])
            row = {k: identity[k] for k in ("pair_id", "network_seed", "episode_seed", "anchor_id", "variant_id", "deletion_count")}
            row.update(mode=mode, nominal_fraction=identity["variant"]["nominal_fraction"],
                actual_fraction=identity["variant"]["actual_fraction"],
                **{k: a[k] for k in ("common_windows", "common_dense_windows", "output_count_changed", "action_changed",
                    "output_count_changed_first6", "action_changed_first6", "original_windows", "deleted_windows",
                    "remaining_step_loss", "D100_step_loss", "physical_termination_original", "physical_termination_deleted")})
            for event, value in a["events"].items():
                row[event + "_first_window"] = None if value is None else value["window"]
                row[event + "_first_tick"] = None if value is None else value.get("tick")
            rows.append(row)
    folder = root / ("summary_" + scope)
    folder.mkdir(exist_ok=True)
    with (folder / "conditions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    branches = []
    for marker in (root / "branch_checks").glob("*/attempt_*/checks.json"):
        branches.append(read(marker))
    native_max = {}
    for a in branches:
        for name, r in a["residuals"].items():
            native_max[name] = max(native_max.get(name, 0), r["max"])
    def count_mode(items):
        return {"conditions": len(items), "dense_windows": sum(a["common_dense_windows"] for _, a in items),
            "neuron_ticks": sum(a["compared_neuron_ticks"] for _, a in items),
            "output_count_changes": sum(a["output_count_changed"] for _, a in items),
            "action_changes": sum(a["action_changed"] for _, a in items),
            "loss_conditions": sum((a["remaining_step_loss"] or 0) > 0 for _, a in items),
            "improvement_conditions": sum((a["remaining_step_loss"] or 0) < 0 for _, a in items),
            "D100_loss_conditions": sum((a["D100_step_loss"] or 0) > 0 for _, a in items)}
    output = {"scope": scope, "pairs": len(keys), "formula_residual_max": residual_max,
        "native_residual_max": native_max, "native_branch_checks": len(branches),
        "native_neuron_ticks_checked": sum(a["checked_neuron_ticks"] for a in branches),
        "near_threshold_native_slots": sum(a["near_threshold_count"] for a in branches),
        "regrouped_threshold_mismatches": regrouped,
        "fixed_input": count_mode(modes["fixed_input"]), "closed_loop": count_mode(modes["closed_loop"]),
        "event_counts": {mode: {event: sum(a["events"][event] is not None for _, a in items)
            for event in items[0][1]["events"]} for mode, items in modes.items()},
        "by_network": {str(seed): {mode: count_mode([(i, a) for i, a in items if i["network_seed"] == seed])
            for mode, items in modes.items()} for seed in sorted({i["network_seed"] for i, _ in modes["fixed_input"]})},
        "new_simulations": 0, "prediction_fitting": False}
    write_json(folder / "summary.json", output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "verify"))
    p.add_argument("--root", type=Path)
    p.add_argument("--scope", choices=("small", "full"), default="small")
    p.add_argument("--limit-new-pairs", type=int)
    args = p.parse_args()
    if args.command == "prepare":
        print(prepare(), flush=True)
        return
    if args.root is None:
        p.error("--root is required")
    if args.command == "verify":
        verify_analysis(args.root)
        for marker in args.root.glob("**/completion.json"):
            if "analysis_sources" not in marker.relative_to(args.root).parts:
                verify_unit(marker.parent)
        print("Analysis code and all sealed output units verified", flush=True)
    else:
        try:
            run(args.root, args.scope, args.limit_new_pairs)
        except Exception as exc:
            write_json(args.root / ("failure_" + uuid4().hex + ".json"),
                {"time_utc": now(), "scope": args.scope, "error": repr(exc), "new_simulations": 0})
            raise


if __name__ == "__main__":
    main()
