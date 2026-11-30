"""Post-hoc accounting of saved crossed truth, without new native steps."""

from pathlib import Path
import shutil
import numpy as np

from .e3c_formula_audit_v2.run import read, sha, complete, save_unit
from .e5d_new_parents.storage import arrays, check_ref


def run():
    root = Path(__file__).resolve().parents[1] / "results/M1_structure_state_cross_20261106_v1"
    summary = read(root / "summary.json")
    pins = read(root / "manifest.json")["pinned"]
    assert all(sha(Path(p)) == h for p, h in pins.items())
    groups, proximal, initial_step_checks = {}, {}, {}
    maximum_hidden_pre_error = 0.
    for case in summary["cases"]:
        cid = case["id"]
        raw = arrays(check_ref(root, case["input"]))
        groups[cid] = {name: int(np.sum(raw["v0"][sl] != raw["vd"][sl])) for name, sl in
            (("input", slice(0, 8)), ("hidden", slice(8, 126)), ("output", slice(126, 128)))}
        assert groups[cid]["input"] == groups[cid]["output"] == 0
        traces = {arm: arrays(complete(root / "truth" / f"{cid}_{arm}_fixed_input")) for arm in ("OO", "OD", "DO", "DD")}
        np.testing.assert_array_equal(traces["OO"]["dense_v_pre"][0, 0], traces["DO"]["dense_v_pre"][0, 0])
        np.testing.assert_array_equal(traces["OD"]["dense_v_pre"][0, 0], traces["DD"]["dense_v_pre"][0, 0])
        residual = float(np.max(np.abs((traces["OD"]["dense_v_pre"][0, 0] - traces["OO"]["dense_v_pre"][0, 0]) - .8 * (raw["vd"] - raw["v0"]))))
        assert residual < 1e-12
        initial_step_checks[cid] = residual
        for a, b in (("OO", "OD"), ("DO", "DD")):
            base, changed = traces[a], traces[b]
            events = np.argwhere(base["dense_spikes"][:, :, -2:] != changed["dense_spikes"][:, :, -2:])
            if not len(events):
                continue
            wi, tick, output = map(int, events[0])
            output += 126
            weights = raw["w0"] if a[0] == "O" else raw["wd"]
            oldpost = base["start_v"][wi] if tick == 0 else base["dense_v_post"][wi, tick - 1]
            newpost = changed["start_v"][wi] if tick == 0 else changed["dense_v_post"][wi, tick - 1]
            delta_spikes = np.zeros(128) if tick == 0 else changed["dense_spikes"][wi, tick - 1].astype(int) - base["dense_spikes"][wi, tick - 1].astype(int)
            direct = weights[output] * delta_spikes
            history = .8 * (newpost[output] - oldpost[output])
            delta_pre = changed["dense_v_pre"][wi, tick, output] - base["dense_v_pre"][wi, tick, output]
            assert abs(delta_pre - history - direct.sum()) < 1e-12
            parents = []
            for node in np.flatnonzero(direct):
                node = int(node)
                previous_tick = tick - 1
                assert previous_tick >= 0
                op = base["start_v"][wi] if previous_tick == 0 else base["dense_v_post"][wi, previous_tick - 1]
                cp = changed["start_v"][wi] if previous_tick == 0 else changed["dense_v_post"][wi, previous_tick - 1]
                ps = np.zeros(128) if previous_tick == 0 else changed["dense_spikes"][wi, previous_tick - 1].astype(int) - base["dense_spikes"][wi, previous_tick - 1].astype(int)
                h, p = .8 * (cp[node] - op[node]), float(weights[node] @ ps)
                old_u, new_u = float(base["dense_v_pre"][wi, previous_tick, node]), float(changed["dense_v_pre"][wi, previous_tick, node])
                assert abs(new_u - old_u - h - p) < 1e-12
                parents.append({"neuron": node, "tick_zero": previous_tick, "weight_to_output": float(weights[output, node]),
                    "spike_change": int(delta_spikes[node]), "current_change_at_output": float(direct[node]),
                    "original_initial_voltage": float(raw["v0"][node]), "deleted_initial_voltage": float(raw["vd"][node]),
                    "base_pre": old_u, "changed_pre": new_u, "history_component": float(h), "propagation_component": p})
            proximal[cid + "_" + a + "_to_" + b] = {"window_zero": wi, "tick_zero": tick, "output_neuron": output,
                "base_pre": float(base["dense_v_pre"][wi, tick, output]), "changed_pre": float(changed["dense_v_pre"][wi, tick, output]),
                "history_component": float(history), "propagation_component": float(direct.sum()), "parents": parents,
                "base_window_counts": base["counts"][wi, -2:].astype(int).tolist(),
                "changed_window_counts": changed["counts"][wi, -2:].astype(int).tolist()}
        for arm in ("OO", "OD", "DO", "DD"):
            for mode in ("fixed_input", "closed_loop"):
                pred = arrays(complete(root / "forecasts" / f"{cid}_{arm}_{mode}"))
                actual = traces[arm] if mode == "fixed_input" else arrays(complete(root / "truth" / f"{cid}_{arm}_{mode}"))
                common = min(len(pred["actions"]), len(actual["actions"]))
                maximum_hidden_pre_error = max(maximum_hidden_pre_error, float(np.max(np.abs(pred["dense_v_pre"][:common, :, 8:126] - actual["dense_v_pre"][:common, :, 8:126]))))
    result = {"initial_state_changed_groups": groups, "all_cases_differ_only_in_hidden_voltage": True,
        "first_internal_step_structure_invariance_checked": initial_step_checks,
        "first_state_effect_output_event_accounting": proximal, "maximum_hidden_pre_prediction_error": maximum_hidden_pre_error,
        "posthoc_proximal_accounting_not_single_neuron_causal_test": True, "new_native_steps": 0,
        "summary_sha256": sha(root / "summary.json"), "source_sha256": sha(Path(__file__))}
    old = complete(root / "interpretation_audit")
    if old:
        assert read(old / "accounting.json") == result
    else:
        old = save_unit(root / "interpretation_audit", {"accounting.json": result})
    dest = root / "interpretation_sources" / Path(__file__).name
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists(): shutil.copy2(Path(__file__), dest)
    assert sha(dest) == sha(Path(__file__))
    print(old)
    print("proximal accounts", list(proximal), "max hidden pre error", maximum_hidden_pre_error)


if __name__ == "__main__":
    run()
