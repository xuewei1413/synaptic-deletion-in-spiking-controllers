"""Eight approved checkpoints, all64 forecasts first, then native crossed truth."""

import argparse
from pathlib import Path
import shutil
import traceback
from uuid import uuid4

import numpy as np

from .e0_m1.full_io import run_lock
from .e1_m1.common import load_encoder
from .e1_m1.dynamics import window as native_window
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit, write_json
from .e5d_new_parents.storage import arrays, check_ref, receipt
from .structure_state_cross_core import ARMS, MODES, arm_values, snapshot_at, rollout, natural_suffix_check, exact_comparison, factorial


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
RESULTS = STUDY / "results"
SOURCE = RESULTS / "E2_M1_lesion_pilot_prepared_20261023T015614_f020ad"
SYNTHESIS = RESULTS / "M1_robustness_mechanism_synthesis_20261106_v1"
ROOT = RESULTS / "M1_structure_state_cross_20261106_v1"
EXPECTED_WINDOWS = (52, 44, 17, 3, 4, 6, 69, 39)


def pin_unit(unit, pins):
    assert complete(unit.parent) == unit
    for f in unit.iterdir():
        if f.is_file():
            pins[str(f.resolve())] = sha(f)


def freeze(parent, meta, curves=None):
    old = complete(parent)
    if old:
        assert read(old / "record.json") == meta
        if curves is not None:
            saved = arrays(old)
            assert set(saved) == set(curves)
            for key in saved:
                np.testing.assert_array_equal(saved[key], curves[key])
        return old
    return save_unit(parent, {"record.json": meta}, curves)


def candidates():
    rows = read(SYNTHESIS / "rows.json")
    selected = []
    for seed in range(261022100, 261022104):
        for failed in (False, True):
            choices = sorted((r for r in rows if r["network_seed"] == seed and r["nominal_fraction"] == .2
                and not r["original_failed"] and r["deleted_failed"] == failed
                and r["closed_first_action"] is not None and r["closed_first_action"] >= 2), key=lambda r: r["pair_id"])
            for row in choices:
                k = row["closed_first_action"] - 1
                ou = complete(SOURCE / "branches" / f"{row['anchor_id']}_n{seed}_sham_closed_loop")
                du = complete(SOURCE / "branches" / f"{row['anchor_id']}_{row['variant_id']}_closed_loop")
                with np.load(ou / "trajectory.npz", allow_pickle=False) as a, np.load(du / "trajectory.npz", allow_pickle=False) as b:
                    if len(a["actions"]) - k < 6 or np.max(np.abs(a["start_v"][k] - b["start_v"][k])) <= 1e-12:
                        continue
                    np.testing.assert_array_equal(a["actions"][:k], b["actions"][:k])
                    np.testing.assert_array_equal(a["environment_states"][:k + 1], b["environment_states"][:k + 1])
                    np.testing.assert_array_equal(a["observations"][:k + 1], b["observations"][:k + 1])
                selected.append({"id": f"c{len(selected):02d}", "pair_id": row["pair_id"],
                    "network_seed": seed, "anchor_id": row["anchor_id"], "variant_id": row["variant_id"],
                    "prior_category": "failure" if failed else "retained", "source_window_zero": k,
                    "original_source": str(ou), "deleted_source": str(du)})
                break
            else:
                raise AssertionError("No eligible representative; do not substitute after outcomes")
    assert tuple(c["source_window_zero"] for c in selected) == EXPECTED_WINDOWS
    return selected


def verify(root):
    m = read(root / "manifest.json")
    assert all(sha(Path(p)) == h for p, h in m["pinned"].items())
    assert sha(root / "normalization/encoder.json") == m["encoder_sha256"]
    assert sha(root / "plan.json") == m["plan_sha256"]
    return read(root / "plan.json")


def prepare(root):
    if (root / "manifest.json").exists():
        return verify(root)
    prior = RESULTS / "E5E_M1_automatic_new_parents_20261105_v1"
    pins = dict(read(prior / "summary.json")["protocol"]["source_files"])
    own = ("structure_state_cross.py", "structure_state_cross_core.py", "structure_state_cross_review.py", "test_structure_state_cross.py")
    for name in own:
        f = Path(__file__).with_name(name).resolve()
        pins[str(f)] = sha(f)
    for rel in ("protocols/M1_structure_state_cross_v1_20261106.md", "docs/plans/2026-11-06-structure-state-cross.md"):
        f = STUDY / rel
        pins[str(f)] = sha(f)
    for f in (SOURCE / "plan.json", SYNTHESIS / "rows.json", SYNTHESIS / "summary.json", SYNTHESIS / "completion.json"):
        pins[str(f)] = sha(f)
    assert sha(SYNTHESIS / "summary.json") == "a0936d40fe1a0ad9e1cb558474b875c821c7041dffeb0516d4d46f65de274274"
    assert all(sha(Path(p)) == h for p, h in pins.items())
    plan0, cases = read(SOURCE / "plan.json"), candidates()
    norm = PROJECT / plan0["normalization"]
    pin_unit(norm, pins)
    encoder = load_encoder(norm)
    root.mkdir(parents=True, exist_ok=True)
    (root / "normalization").mkdir(exist_ok=True)
    shutil.copy2(norm / "encoder.json", root / "normalization/encoder.json")
    calibration = []
    for c in cases:
        ou, du = Path(c["original_source"]), Path(c["deleted_source"])
        su = complete(SOURCE / "snapshots" / c["anchor_id"])
        wu = complete(SOURCE / "variants" / c["variant_id"])
        for u in (ou, du, su, wu):
            pin_unit(u, pins)
        with np.load(ou / "trajectory.npz", allow_pickle=False) as z:
            original = {key: z[key] for key in z.files}
        with np.load(du / "trajectory.npz", allow_pickle=False) as z:
            deleted = {key: z[key] for key in z.files}
        k = c["source_window_zero"]
        rng0 = read(ou / "ending.json")["environment_rng_before"][k]
        assert rng0 == read(du / "ending.json")["environment_rng_before"][k]
        cp = snapshot_at(read(su / "environment.json"), original, deleted, k, rng0)
        with np.load(wu / "structure.npz", allow_pickle=False) as z:
            raw = {"w0": z["original_weights"], "wd": z["edited_weights"],
                   "v0": original["start_v"][k], "vd": deleted["start_v"][k],
                   "fixed_observations": original["observations"][k:k + 6]}
        assert np.max(np.abs(raw["v0"] - raw["vd"])) > 1e-12
        for arm, source in (("OO", original), ("DD", deleted)):
            weights, initial = arm_values(raw, arm)
            action, counts, final, trace = native_window(weights, encoder, initial, original["observations"][k], True)
            np.testing.assert_array_equal(counts, source["counts"][k])
            np.testing.assert_array_equal(final, source["window_final_v"][k])
            for key in ("v_pre", "v_post", "spikes", "synaptic"):
                np.testing.assert_array_equal(trace[key], source["dense_" + key][k])
            assert action == source["actions"][k]
            calibration.append(c["id"] + "_" + arm)
        meta = {**c, "snapshot": cp, "remaining_cap": 500 - cp["wrappers"][0]["fields"]["_elapsed_steps"],
                "voltage_cells_different": int(np.sum(raw["v0"] != raw["vd"])),
                "max_voltage_difference": float(np.max(np.abs(raw["v0"] - raw["vd"])))}
        unit = freeze(root / "inputs" / c["id"], meta, raw)
        c["input"] = receipt(unit, root)
    plan = {"schema": "M1-structure-state-cross-v1", "cases": cases, "arms": list(ARMS), "modes": list(MODES),
            "prediction_limit": 64, "native_truth_limit": 64, "new_training": 0,
            "predictor": "frozen automatic20+16 plus temporary boundary protection", "physical_operations": 0,
            "fixed_input_windows": 6, "closed_loop_native_limit": 500,
            "authorization": "按8案例、64条分支推进（推荐）", "truth_authorized_after_all_predictions": True,
            "known_case_mechanism_development_not_blind_validation": True,
            "natural_diagonal_calibration_branches_included_in_64": 16}
    write_json(root / "plan.json", plan)
    freeze(root / "engineering_calibration", {"native_source_windows_bitwise": calibration,
        "environment_steps": 0, "new_scientific_trajectories": 0})
    assert all(sha(Path(p)) == h for p, h in pins.items())
    write_json(root / "manifest.json", {"pinned": pins, "plan_sha256": sha(root / "plan.json"),
        "encoder_sha256": sha(root / "normalization/encoder.json")})
    for path, digest in pins.items():
        p = Path(path)
        if p.suffix == ".py" and p.is_relative_to(PROJECT):
            dest = root / "execution_sources" / p.relative_to(PROJECT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            assert sha(dest) == digest
    write_json(root / "status.json", {"stage": "prepared", "forecasts": 0, "native_truth": 0})
    return plan


def context(root, case):
    unit = check_ref(root, case["input"])
    return arrays(unit), read(unit / "record.json")["snapshot"]


def key_of(case, arm, mode):
    return case["id"] + "_" + arm + "_" + mode


def require_prediction_gate(root):
    unit = complete(root / "prediction_gate")
    if unit is None:
        raise ValueError("All64 forecasts must be sealed before any native truth")
    gate = read(unit / "record.json")
    if len(gate["records"]) != 64:
        raise ValueError("Incomplete prediction inventory")
    for record in gate["records"].values():
        check_ref(root, record)
    return gate


def predict(root):
    plan, encoder = verify(root), load_encoder(root / "normalization")
    records = {}
    for case in plan["cases"]:
        raw, cp = context(root, case)
        for arm in ARMS:
            for mode in MODES:
                key = key_of(case, arm, mode)
                u = complete(root / "forecasts" / key)
                if not u:
                    data, metrics = rollout(raw, cp, encoder, arm, mode, True)
                    u = freeze(root / "forecasts" / key, {"case": case["id"], "arm": arm, "mode": mode, "metrics": metrics}, data)
                records[key] = receipt(u, root)
                write_json(root / "status.json", {"stage": "predicting", "forecasts": len(records), "native_truth": 0, "planned": 64})
                print("forecast", len(records), key, read(u / "record.json")["metrics"]["steps"], flush=True)
    assert len(records) == 64
    freeze(root / "prediction_gate", {"records": records, "all_predictions_complete": True})
    return records


def execute_truth(root, case, arm, mode, encoder):
    key = key_of(case, arm, mode)
    unit = complete(root / "truth" / key)
    if unit:
        return unit
    raw, cp = context(root, case)
    data, metrics = rollout(raw, cp, encoder, arm, mode, False)
    if mode == "closed_loop" and arm in ("OO", "DD"):
        path = Path(case["original_source"] if arm == "OO" else case["deleted_source"])
        with np.load(path / "trajectory.npz", allow_pickle=False) as z:
            saved = {k: z[k] for k in z.files}
        natural_suffix_check(data, saved, case["source_window_zero"])
    unit = freeze(root / "truth" / key, {"case": case["id"], "arm": arm, "mode": mode,
        "metrics": metrics, "natural_suffix_bitwise": mode == "closed_loop" and arm in ("OO", "DD")}, data)
    print("truth", key, metrics["steps"], metrics.get("failed"), flush=True)
    return unit


def truth(root):
    plan, encoder = verify(root), load_encoder(root / "normalization")
    require_prediction_gate(root)
    naturals = {}
    for case in plan["cases"]:
        for arm in ("OO", "DD"):
            u = execute_truth(root, case, arm, "closed_loop", encoder)
            naturals[key_of(case, arm, "closed_loop")] = receipt(u, root)
    freeze(root / "natural_replay_gate", {"all16_natural_suffixes_bitwise": True, "records": naturals})
    for case in plan["cases"]:
        for arm in ARMS:
            for mode in MODES:
                execute_truth(root, case, arm, mode, encoder)
                count = len(list((root / "truth").glob("*/attempt_*/completion.json")))
                write_json(root / "status.json", {"stage": "native_truth", "forecasts": 64, "native_truth": count, "planned": 64})
    assert len(list((root / "truth").glob("*/attempt_*/completion.json"))) == 64


def first_difference(mask):
    points = np.argwhere(mask)
    return points[0].astype(int).tolist() if len(points) else None


def analyze(root):
    plan, gate = verify(root), require_prediction_gate(root)
    comparison, cases = {}, []
    for case in plan["cases"]:
        fixed, closed = {}, {}
        for arm in ARMS:
            for mode in MODES:
                key = key_of(case, arm, mode)
                pu = check_ref(root, gate["records"][key])
                tu = complete(root / "truth" / key)
                assert tu
                p, t = arrays(pu), arrays(tu)
                comparison[key] = {"case": case["id"], "arm": arm, "mode": mode,
                    "prediction": read(pu / "record.json")["metrics"], "truth": read(tu / "record.json")["metrics"],
                    "truth_reference": receipt(tu, root), **exact_comparison(p, t, mode)}
                if mode == "fixed_input":
                    fixed[arm] = t
                else:
                    closed[arm] = comparison[key]["truth"]
        effects = {}
        for label, a, b in (("structure_at_original_state", "OO", "DO"), ("structure_at_deleted_state", "OD", "DD"),
                            ("state_at_original_structure", "OO", "OD"), ("state_at_deleted_structure", "DO", "DD")):
            effects[label] = {"output_spike_differences": int(np.sum(fixed[a]["dense_spikes"][:, :, -2:] != fixed[b]["dense_spikes"][:, :, -2:])),
                "action_differences": int(np.sum(fixed[a]["actions"] != fixed[b]["actions"])),
                "first_hidden_spike_difference_zero_based": first_difference(fixed[a]["dense_spikes"][:, :, 8:126] != fixed[b]["dense_spikes"][:, :, 8:126]),
                "first_output_spike_difference_zero_based": first_difference(fixed[a]["dense_spikes"][:, :, -2:] != fixed[b]["dense_spikes"][:, :, -2:])}
        count_contrasts = factorial({arm: fixed[arm]["counts"][:, -2:] for arm in ARMS})
        action_contrasts = factorial({arm: fixed[arm]["actions"] for arm in ARMS})
        time_contrasts = factorial({arm: closed[arm]["steps"] for arm in ARMS})
        cases.append({**case, "fixed_effects": effects, "fixed_output_counts": {arm: fixed[arm]["counts"][:, -2:].astype(int).tolist() for arm in ARMS},
            "fixed_actions": {arm: fixed[arm]["actions"].astype(int).tolist() for arm in ARMS},
            "fixed_count_contrasts": {k: v.tolist() for k, v in count_contrasts.items()},
            "fixed_action_contrasts": {k: v.tolist() for k, v in action_contrasts.items()},
            "closed_outcomes": closed, "closed_duration_interaction": float(time_contrasts["interaction"])})
    summary = {"cases": cases, "comparison": comparison, "new_training": 0, "physical_operations": 0,
        "forecasts": 64, "native_truth": 64, "known_case_mechanism_development": True}
    freeze(root / "analysis", summary)
    write_json(root / "summary.json", summary)
    write_json(root / "status.json", {"stage": "completed_pending_independent_review", "forecasts": 64, "native_truth": 64})
    print("analysed64; whole action matches", sum(v["actions_whole_exact"] for v in comparison.values()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("prepare", "predict", "truth", "analyze", "all"))
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with run_lock(root):
            if args.command in ("prepare", "all"):
                prepare(root)
            if args.command in ("predict", "all"):
                predict(root)
            if args.command in ("truth", "all"):
                truth(root)
            if args.command in ("analyze", "all"):
                analyze(root)
    except BaseException:
        save_unit(root / "failures" / uuid4().hex, {"failure.json": {"command": args.command,
            "traceback": traceback.format_exc(), "records_preserved": True}})
        raise


if __name__ == "__main__":
    main()
