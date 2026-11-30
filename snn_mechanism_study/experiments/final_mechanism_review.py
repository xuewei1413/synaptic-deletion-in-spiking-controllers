"""Independent review of sealed records; no rollout, environment, or fitting calls.

Invalid provenance or native arithmetic raises ReviewError. Prediction errors and
disagreements with the published summary are retained as evidence in review.json.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from .e1_m1.common import gym, load_encoder
from .e3c_formula_audit_v2.run import complete, read, save_unit, sha
from .e5d_new_parents.storage import arrays, check_ref, receipt
from .e5e_v04_independent_review import physical_update


TOL = 1e-12
MODES = ("fixed_input", "closed_loop")
ROLES = ("B", "R", "M", "L", "RB", "K")
FLAGS = ("actions_whole_exact", "output_counts_whole_exact", "output_spikes_whole_exact")
PROJECT = Path(__file__).resolve().parents[2]


class ReviewError(AssertionError):
    """The sealed evidence cannot support an independent review."""


def require(value, label):
    if not value:
        raise ReviewError(label)


def equal(actual, expected, label, bitwise=False):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, label + ": shape mismatch")
    require(np.array_equal(a, b), label + ": value mismatch")
    if bitwise:
        require(a.dtype == b.dtype and a.tobytes() == b.tobytes(), label + ": not bitwise equal")


def residual(actual, expected, label):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, label + ": shape mismatch")
    require(np.isfinite(a).all() and np.isfinite(b).all(), label + ": nonfinite values")
    error = float(np.max(np.abs(a - b))) if a.size else 0.
    require(error <= TOL, f"{label}: residual {error}")
    return error


def signature(weights):
    return hashlib.sha256(np.asarray(weights, dtype="<f8", order="C").tobytes()).hexdigest()


def case_id(cid, role, mode):
    return f"{cid}_{role}_{mode}"


def gate_changes(w0, wd, spec, role):
    """Reconstruct allowed edge-ticks without the model's schedule helpers."""
    require(role in ("O",) + ROLES, "unknown role")
    if role in ("O", "B"):
        require(spec is None, "baseline cannot receive an intervention specification")
        return []
    require(isinstance(spec, dict), "missing frozen specification")

    def index(name, low, high):
        value = spec[name]
        require(type(value) is int and low <= value <= high, "invalid spec." + name)
        return value

    index("anchor_window", 0, 499)
    tick = index("tick", 1, 18)
    target, output = index("target", 8, 125), index("output", 126, 127)
    require(spec.get("output_tick", tick + 1) == tick + 1, "output tick changed")

    def edge(name):
        pair = spec[name]
        require(isinstance(pair, list) and len(pair) == 2, "invalid spec." + name)
        j, src = pair
        require(all(type(v) is int and 8 <= v < 126 for v in pair) and j != src,
                "restoration must be HH, not a self edge")
        require(w0[j, src] != 0 and wd[j, src] == 0, "restoration is not a deleted edge")
        return j, src

    restore = edge("restore")
    require(restore[0] == target, "restore receiver changed")
    require(wd[output, target] != 0 and wd[output, target] == w0[output, target],
            "block must address a retained target-to-output edge")
    if spec.get("matched") is not None:
        matched = edge("matched")
        require(matched[0] != target and w0[matched] == w0[restore], "invalid matched control")
    if spec.get("late_tick") is not None:
        index("late_tick", tick + 1, min(18, tick + 4))
    changes = []
    if role in ("R", "M", "L", "RB"):
        require(role != "M" or spec.get("matched") is not None, "unavailable matched control")
        require(role != "L" or spec.get("late_tick") is not None, "unavailable late control")
        j, src = spec["matched"] if role == "M" else restore
        at = spec["late_tick"] if role == "L" else tick
        changes.append((at, j, src, float(w0[j, src])))
    if role in ("RB", "K"):
        changes.append((tick + 1, output, target, 0.))
    return changes


def _time(unit):
    value = datetime.fromisoformat(read(unit / "completion.json")["finished_at_utc"].replace("Z", "+00:00"))
    require(value.tzinfo is not None, "completion time has no timezone")
    return value.astimezone(timezone.utc)


def precedes(first, second, label):
    require(_time(first) < _time(second), label + ": recorded completion order")
    require((first / "completion.json").stat().st_mtime_ns <
            (second / "completion.json").stat().st_mtime_ns, label + ": filesystem completion order")


def unit(parent):
    result = complete(parent)
    require(result is not None, "missing completed unit: " + str(parent))
    return result


def inventory(root, name, expected):
    records = {}
    for completion in sorted((root / name).glob("*/attempt_*/completion.json")):
        key = completion.parent.parent.name
        require(key not in records, "duplicate completed case: " + name + "/" + key)
        records[key] = unit(completion.parent.parent)
    require(set(records) == set(expected), name + ": exact case coverage differs from frozen plan")
    return records


def reference(root, ref, expected=None):
    result = check_ref(root, ref)
    if expected is not None:
        require(result.resolve() == expected.resolve(), "receipt addresses the wrong unit")
    return result


def verify_sources(root):
    manifest = read(root / "manifest.json")
    require((sys.version, np.__version__, gym.__version__) ==
            (manifest["python"], manifest["numpy"], manifest["gymnasium"]), "execution runtime changed")
    require(sha(root / "config.json") == manifest["config_sha256"], "configuration hash changed")
    require(sha(root / "normalization/encoder.json") == manifest["encoder_sha256"], "encoder hash changed")
    pinned = manifest["pinned"]
    require(bool(pinned), "empty source manifest")
    for name, digest in pinned.items():
        path = Path(name)
        require(path.is_absolute() and sha(path) == digest, "changed pinned source: " + name)
        if path.suffix == ".py" and path.is_relative_to(PROJECT):
            archive = root / "execution_sources" / path.relative_to(PROJECT)
            require(archive.is_file() and sha(archive) == digest, "source archive differs: " + name)
    for name in ("final_mechanism_run.py", "final_mechanism_model.py", "final_mechanism_selection.py", "final_mechanism_review.py"):
        require(str(Path(__file__).with_name(name).resolve()) in pinned, "unregistered execution source: " + name)
    cfg = read(root / "config.json")
    require(cfg["target_networks"] == 8 and len(cfg["evolution_seeds"]) == 12 and
            len(set(cfg["evolution_seeds"])) == 12 and cfg["training_budget_cap"] == 20000,
            "8/12/20000 authorization changed")
    require(cfg["prediction_limit"] == cfg["validation_truth_limit"] == 208 and cfg["originals_limit"] == 16,
            "forecast/truth limits changed")
    require(cfg["episode_cap"] == 500 and cfg["post_anchor_fixed_windows"] == 20 and
            cfg["conditions"] == ["native", "initial_x2"] and cfg["roles"] == list(ROLES),
            "registered branch protocol changed")
    require(not cfg["normalization_refit"] and not cfg["prediction_refit"] and
            cfg["physical_corrections"] == 0 and cfg["no_sample_replacement"], "fitting or replacement authorized")
    require(cfg["deletion_fraction"] == .2 and cfg["numeric_threads"] == 1, "deletion dose/runtime protocol changed")
    groups = [set(cfg[k]) for k in ("evolution_seeds", "train_seeds", "selection_seeds",
                                   "screen_seeds", "record_seeds", "deletion_seeds")]
    require(all(not group.intersection(other) for i, group in enumerate(groups) for other in groups[:i]),
            "new seed groups overlap")
    return manifest, cfg


def snapshot_check(background, cfg):
    snap = background["snapshot"]
    required = {"schema", "gymnasium", "parameters", "state", "observation", "observation_dtype",
                "environment_rng", "np_random_seed", "action_space_rng", "observation_space_rng",
                "steps_beyond_terminated", "wrappers"}
    require(required <= snap.keys(), "incomplete reset snapshot")
    require(snap["schema"] == "E2-CartPole-snapshot-v1" and snap["observation_dtype"] == "float32",
            "snapshot schema/dtype changed")
    require(snap["steps_beyond_terminated"] is None, "snapshot follows termination")
    require([v["class"] for v in snap["wrappers"]] == ["TimeLimit", "OrderEnforcing", "PassiveEnvChecker"],
            "native wrapper stack changed")
    top = snap["wrappers"][0]["fields"]
    require(top == {"_elapsed_steps": 0, "_max_episode_steps": 500}, "snapshot is not reset-clock 0/500")
    rng = np.random.default_rng(background["episode_seed"])
    expected = rng.uniform(-.05, .05, size=4)
    require(background["condition"] in cfg["conditions"], "unknown initial condition")
    if background["condition"] == "initial_x2":
        expected = expected * 2.
    equal(snap["state"], expected, "seeded reset state")
    equal(snap["observation"], expected.astype(np.float32), "reset float32 observation")
    require(snap["environment_rng"] == {"initialized": True, "state": rng.bit_generator.state},
            "reset RNG state changed")
    require(snap["np_random_seed"] == background["episode_seed"], "reset seed changed")
    params = snap["parameters"]
    require(params["kinematics_integrator"] == "euler" and params["render_mode"] is None and
            not params["_sutton_barto_reward"], "non-native CartPole configuration")
    native = {"gravity": 9.8, "masscart": 1., "masspole": .1, "total_mass": 1.1,
              "length": .5, "polemass_length": .05, "force_mag": 10., "tau": .02,
              "theta_threshold_radians": 12 * 2 * np.pi / 360, "x_threshold": 2.4}
    for name, value in native.items():
        require(params[name] == value, "native physical parameter changed: " + name)


def graph_check(root, background, cfg, old_weights):
    gu = reference(root, background["graph"])
    pu = reference(root, background["parent_reference"])
    raw, parent, meta = arrays(gu), arrays(pu), read(gu / "record.json")
    network = read(pu / "network.json")
    w0, wd, types = raw["w0"], raw["wd"], raw["types"]
    require(w0.shape == wd.shape == (128, 128) and types.shape == (128,), "invalid graph dimensions")
    require(np.isfinite(w0).all() and np.isfinite(wd).all(), "nonfinite graph")
    require(np.isin(raw["a0"], (0, 1)).all(), "mother adjacency is not binary")
    allowed = np.zeros((128, 128), bool)
    allowed[8:126, :126] = True
    allowed[126:, 8:126] = True
    np.fill_diagonal(allowed, False)
    require(not raw["a0"][~allowed].any() and int(raw["a0"].sum()) == cfg["edge_count"],
            "mother violates native topology")
    for name in ("w0", "a0", "types", "modules"):
        equal(raw[name], parent[name], "mother graph identity: " + name, bitwise=True)
    equal(w0, raw["a0"] * (.6 * np.where(types == -1, -1., 1.))[None, :], "signed source weights")
    sig = signature(w0)
    require(sig == network["weights_sha256"] and sig not in old_weights, "mother is not a new signed graph")
    require(network["network_seed"] == background["network_seed"] in cfg["evolution_seeds"], "mother seed changed")
    require(network["encoder_sha256"] == sha(root / "normalization/encoder.json") and
            not network["selected_using_prediction_accuracy"], "mother selected using forecast accuracy")
    require(network["screen_mean"] >= cfg["screen_mean_minimum"], "mother did not pass frozen original-task screen")
    per_generation = cfg["pop_size"] * cfg["episodes_per_candidate"]
    require(network["training_generations"] == cfg["training_budget_cap"] // per_generation and
            network["training_episodes"] == network["training_generations"] * per_generation <= 20000,
            "mother training count changed")
    candidates = np.argwhere(raw["a0"][8:126, 8:126] != 0) + 8
    count = int(cfg["deletion_fraction"] * len(candidates))
    indices = np.sort(np.random.RandomState(meta["deletion_seed"]).choice(len(candidates), count, replace=False))
    edges = candidates[indices]
    equal(raw["edges"], edges, "frozen random HH deletion")
    deleted = w0.copy()
    deleted[tuple(edges.T)] = 0.
    equal(wd, deleted, "no unregistered graph edits", bitwise=True)
    require(meta["network_seed"] == background["network_seed"] and meta["deleted_count"] == count and
            meta["hh_denominator"] == len(candidates) and meta["wd_sha256"] == signature(wd), "graph counters differ")
    return raw, sig


def forecast_state_check(data):
    """Rebuild compressed state in the frozen overwrite/add/guard order."""
    raw, ref = data["dense_v_post"], data["reference_post"]
    core, cache = data["core_mask"], data["memory_mask"]
    saved, incoming = data["guard_saved"], data["guard_incoming"]
    for name in ("core_mask", "memory_mask", "guard_saved", "guard_incoming"):
        require(data[name].dtype == np.bool_, "forecast mask must be boolean: " + name)
    require(np.all(core[:, :, 8:126].sum(axis=2) <= 20), "forecast exceeds 20 hidden core slots")
    require(np.all(cache.sum(axis=2) <= 16), "forecast exceeds 16 cache slots")
    require(not (core & cache).any(), "forecast core and cache overlap")
    interface = np.r_[np.arange(8), [126, 127]]
    require(not cache[:, :, interface].any(), "forecast caches an interface neuron")
    require(not saved[:, :, interface].any() and np.all(saved.sum(axis=2) <= 1), "invalid guard slot")
    require(not saved[:, :19].any() and not (saved & (core | cache)).any(), "guard timing/ownership changed")
    require(not (saved & ~data["dense_spikes"]).any(), "guard must save a raw reset event")
    require(not (saved & (np.abs(raw - ref) <= TOL)).any(), "guard has no nonzero reset correction")
    equal(core[:, :, interface], (raw != ref)[:, :, interface], "exact interface core mask")
    for alias, field in (("base_correction_mask", "core_mask"), ("guard_saved_mask", "guard_saved"),
                          ("guard_active_mask", "guard_saved"), ("guard_incoming_mask", "guard_incoming")):
        require(alias in data, "missing forecast mask alias: " + alias)
        equal(data[alias], data[field], "forecast mask alias: " + alias, bitwise=True)
    expected_incoming = np.zeros_like(saved)
    expected_incoming[:, 1:] = saved[:, :-1]
    expected_incoming[1:, 0] = saved[:-1, -1]
    equal(incoming, expected_incoming, "guard incoming follows previous saved guard", bitwise=True)
    candidate = raw - np.where(core, raw, ref)
    candidate[:, :, interface] = 0.
    reconstructed = ref.copy()
    reconstructed[core] = raw[core]
    # Do not assign raw into cache slots: ref + (raw - ref) can round differently.
    reconstructed[cache] += candidate[cache]
    reconstructed[saved] = raw[saved]
    equal(data["effective_v_post"], reconstructed, "frozen effective-state reconstruction", bitwise=True)
    expected_memory = np.zeros_like(raw)
    expected_memory[cache] = candidate[cache]
    if "memory_after" in data:
        equal(data["memory_after"], expected_memory, "saved cache residual", bitwise=True)
    if "memory_before" in data:
        previous_memory = np.zeros_like(raw)
        previous_memory[:, 1:] = expected_memory[:, :-1]
        previous_memory[1:, 0] = expected_memory[:-1, -1]
        equal(data["memory_before"], previous_memory, "cache residual continuity", bitwise=True)


def record_check(data, w0, wd, encoder, snapshot, spec, role, mode, prediction):
    """Check recorded equations using branch-owned prior states/spikes only."""
    n = len(data["actions"])
    require(1 <= n <= 500 and mode in MODES, "invalid recorded length/mode")
    shapes = {"observations": (n, 4), "start_v": (n, 128), "window_final_v": (n, 128),
              "actions": (n,), "counts": (n, 128)}
    traces = ("dense_v_pre", "dense_v_post", "dense_synaptic", "dense_spikes", "effective_v_post",
              "edit_current", "compression_injection", "guard_saved", "guard_incoming", "core_mask", "memory_mask")
    shapes.update({name: (n, 20, 128) for name in traces})
    if prediction:
        shapes.update({name: (n, 20, 128) for name in ("reference_pre", "reference_post", "reference_spikes")})
    for name, shape in shapes.items():
        require(name in data and data[name].shape == shape and np.isfinite(data[name]).all(),
                "invalid recorded array: " + name)
    require(data["observations"].dtype == np.float32, "observation dtype must remain float32")
    for name in ("dense_v_pre", "dense_v_post", "dense_synaptic", "effective_v_post", "start_v", "window_final_v", "counts", "edit_current"):
        require(data[name].dtype == np.float64, "native numeric dtype changed: " + name)
    equal(data["start_v"][0], np.zeros(128), "zero initial neural state", bitwise=True)
    equal(data["start_v"][1:], data["window_final_v"][:-1], "window state continuity", bitwise=True)
    equal(data["effective_v_post"][:, -1], data["window_final_v"], "window final state", bitwise=True)
    spikes = data["dense_spikes"]
    equal(spikes, data["dense_v_pre"] >= .4, "threshold >= 0.4")
    equal(data["dense_v_post"], np.where(spikes, 0., data["dense_v_pre"]), "raw spike reset", bitwise=True)
    equal(data["counts"], spikes.sum(axis=1), "all-neuron counts")
    equal(data["actions"], np.argmax(data["counts"][:, -2:], axis=1), "argmax readout, tie goes to 0")
    equal(data["compression_injection"], data["effective_v_post"] - data["dense_v_post"], "compression ledger", bitwise=True)
    if not prediction:
        equal(data["effective_v_post"], data["dense_v_post"], "native effective equals raw", bitwise=True)
        for name in ("guard_saved", "guard_incoming", "core_mask", "memory_mask", "compression_injection"):
            require(not data[name].any(), "native correction forbidden: " + name)
    else:
        for name in ("reference_pre", "reference_post"):
            require(data[name].dtype == np.float64, "reference numeric dtype changed: " + name)
        equal(data["reference_spikes"], data["reference_pre"] >= .4, "reference threshold")
        equal(data["reference_post"], np.where(data["reference_spikes"], 0., data["reference_pre"]),
              "reference raw reset", bitwise=True)
        forecast_state_check(data)
    if "voltage_injection" in data:
        require(not data["voltage_injection"].any(), "unregistered voltage injection")
    changes = gate_changes(w0, wd, spec, role)
    matrices = {}
    for tick, j, src, value in changes:
        matrices.setdefault(tick, wd.copy())[j, src] = value
    nr = sr = er = rr = 0.
    reference_state = np.zeros(128)
    for wi, obs in enumerate(data["observations"]):
        prev = np.zeros(128)
        reference_previous_spikes = np.zeros(128)
        state = data["start_v"][wi]
        drive = encoder.encode(obs) / 5.
        for tick in range(20):
            gated = bool(changes and wi == spec["anchor_window"] and tick in matrices)
            weights = matrices[tick] if gated else wd
            current = weights @ prev if prev.any() else np.zeros(128)
            edit = (weights - wd) @ prev if gated else np.zeros(128)
            sr = max(sr, residual(data["dense_synaptic"][wi, tick], current, "own-spike matrix current"))
            er = max(er, residual(data["edit_current"][wi, tick], edit, "actual matrix-delta current"))
            if not gated:
                require(not data["edit_current"][wi, tick].any(), "off-gate edit current")
            expected = .8 * state
            expected += current
            expected[:8] += drive
            nr = max(nr, residual(data["dense_v_pre"][wi, tick], expected, "native LIF equation"))
            if prediction:
                expected_reference = .8 * reference_state
                expected_reference += w0 @ reference_previous_spikes if reference_previous_spikes.any() else np.zeros(128)
                expected_reference[:8] += drive
                rr = max(rr, residual(data["reference_pre"][wi, tick], expected_reference, "reference LIF equation"))
                equal(data["reference_pre"][wi, tick], expected_reference, "exact reference recurrence", bitwise=True)
                reference_state = data["reference_post"][wi, tick]
                reference_previous_spikes = data["reference_spikes"][wi, tick].astype(float)
            state, prev = data["effective_v_post"][wi, tick], spikes[wi, tick].astype(float)
    pr = 0.
    if mode == "closed_loop":
        for name, shape in {"environment_states": (n, 4), "environment_state_after": (n, 4),
                            "next_observations": (n, 4), "elapsed_steps": (n,), "rewards": (n,),
                            "terminated": (n,), "truncated": (n,)}.items():
            require(name in data and data[name].shape == shape and np.isfinite(data[name]).all(), "invalid physical field: " + name)
        equal(data["environment_states"][0], np.asarray(snapshot["state"]), "reset physical state", bitwise=True)
        equal(data["observations"][0], np.asarray(snapshot["observation"], np.float32), "reset observation", bitwise=True)
        equal(data["environment_states"][1:], data["environment_state_after"][:-1], "physical state continuity", bitwise=True)
        equal(data["observations"], data["environment_states"].astype(np.float32), "float32 observations", bitwise=True)
        equal(data["next_observations"], data["environment_state_after"].astype(np.float32), "float32 next observations", bitwise=True)
        equal(data["elapsed_steps"], np.arange(n), "native clock from reset")
        equal(data["rewards"], np.ones(n), "native task rewards")
        params = snapshot["parameters"]
        after = data["environment_state_after"]
        for wi in range(n):
            expected = physical_update(data["environment_states"][wi], int(data["actions"][wi]), params)
            pr = max(pr, residual(after[wi], expected, "recorded CartPole physical update"))
        failed = (np.abs(after[:, 0]) > params["x_threshold"]) | (np.abs(after[:, 2]) > params["theta_threshold_radians"])
        equal(data["terminated"], failed, "physical failure threshold")
        equal(data["truncated"], np.arange(1, n + 1) >= 500, "native time limit")
        require(not failed[:-1].any() and bool(failed[-1] or n == 500), "early stop or step after failure")
        for name, expected in (("cart_margin", 2.4 - np.abs(after[:, 0])),
                               ("angle_margin", 12 * np.pi / 180 - np.abs(after[:, 2])),
                               ("cart_outward_speed", np.sign(after[:, 0]) * after[:, 1]),
                               ("angle_outward_speed", np.sign(after[:, 2]) * after[:, 3])):
            equal(data[name], expected, "physical diagnostic: " + name)
    else:
        require(not {"environment_states", "environment_state_after", "terminated", "rewards", "truncated"}.intersection(data),
                "fixed input must not claim task physics or failure")
    return {"steps": n, "neural_max_residual": nr, "synaptic_max_residual": sr,
            "edit_current_max_residual": er, "reference_max_residual": rr, "physical_max_residual": pr}


def recompute_metrics(data, mode, w0, wd, spec, role):
    changes = gate_changes(w0, wd, spec, role)
    n = len(data["actions"])
    reached = changes if changes and spec["anchor_window"] < n else []
    out = {"steps": n, "guards_saved": int(data["guard_saved"].sum()),
           "guards_used": int(data["guard_incoming"].sum()), "physical_operations": len(reached),
           "physical_operations_nominal": len(changes),
           "physical_operations_with_current": int(np.any(data["edit_current"] != 0., axis=2).sum()),
           "nominal_current_budget": float(sum(abs(value - wd[j, src]) for _, j, src, value in changes)),
           "realized_current_budget": float(np.abs(data["edit_current"]).sum())}
    if mode == "closed_loop":
        failed = bool(data["terminated"].any())
        out.update(failed=failed, truncated=bool(data["truncated"].any()),
                   completed=bool(not failed and data["truncated"][-1]),
                   cart_crossed=bool((np.abs(data["environment_state_after"][:, 0]) > 2.4).any()),
                   angle_crossed=bool((np.abs(data["environment_state_after"][:, 2]) > 12 * np.pi / 180).any()))
    return out


def compare_records(prediction, actual, mode):
    out = {"actions_whole_exact": bool(np.array_equal(prediction["actions"], actual["actions"])),
           "output_counts_whole_exact": bool(np.array_equal(prediction["counts"][:, -2:], actual["counts"][:, -2:])),
           "output_spikes_whole_exact": bool(np.array_equal(prediction["dense_spikes"][:, :, -2:], actual["dense_spikes"][:, :, -2:]))}
    if mode == "closed_loop":
        out["environment_whole_exact"] = bool(np.array_equal(prediction["environment_state_after"], actual["environment_state_after"]))
        out["duration_and_failure_exact"] = ((len(prediction["actions"]), bool(prediction["terminated"].any())) ==
                                             (len(actual["actions"]), bool(actual["terminated"].any())))
    n = min(len(prediction["actions"]), len(actual["actions"]))
    diff = np.flatnonzero(prediction["actions"][:n] != actual["actions"][:n])
    out["first_action_error_one_based"] = int(diff[0]) + 1 if diff.size else n + 1 if len(prediction["actions"]) != len(actual["actions"]) else None
    out["hidden_pre_max_error_shared_length"] = float(np.max(np.abs(prediction["dense_v_pre"][:n, :, 8:126] - actual["dense_v_pre"][:n, :, 8:126])))
    return out


def local_outcome(data, spec):
    w, k, j, o = (spec[name] for name in ("anchor_window", "tick", "target", "output"))
    if w >= len(data["actions"]):
        return {"available": False, "reason": "branch_ended_before_frozen_anchor"}
    return {"available": True, "parent_pre": float(data["dense_v_pre"][w, k, j]),
            "parent_spike": int(data["dense_spikes"][w, k, j]),
            "output_current": float(data["dense_synaptic"][w, k + 1, o]),
            "output_pre": float(data["dense_v_pre"][w, k + 1, o]),
            "output_spike": int(data["dense_spikes"][w, k + 1, o]),
            "target_action": int(data["actions"][w]), "output_counts": data["counts"][w, -2:].astype(int).tolist(),
            "restore_current": float(data["edit_current"][w, k, j])}


def interaction(roles):
    if not all(r in roles and roles[r]["available"] for r in ("B", "R", "RB", "K")):
        return None
    return ((roles["R"]["output_current"] - roles["B"]["output_current"]) -
            (roles["RB"]["output_current"] - roles["K"]["output_current"]))


def differences(expected, reported, path=""):
    """Compare expected fields; do not turn an unfavorable scientific result into an exception."""
    if isinstance(expected, dict):
        if not isinstance(reported, dict):
            return [{"field": path, "expected": expected, "reported": reported}]
        found = []
        for name, value in expected.items():
            location = path + "." + name if path else name
            if name not in reported:
                found.append({"field": location, "expected": value, "missing": True})
            else:
                found.extend(differences(value, reported[name], location))
        return found
    if isinstance(expected, float) and not isinstance(reported, bool) and isinstance(reported, (float, int)):
        same = np.isfinite(reported) and abs(expected - reported) <= TOL
    else:
        same = type(expected) is type(reported) and expected == reported
    return [] if same else [{"field": path, "expected": expected, "reported": reported}]


def _training_counts(root, cfg):
    results = sorted((root / "training").glob("*/result/attempt_*/completion.json"))
    require(len(results) <= 12, "too many mother training attempts")
    seeds = []
    per_generation = cfg["pop_size"] * cfg["episodes_per_candidate"]
    for completion in results:
        folder = unit(completion.parent.parent)
        meta = read(folder / "result.json")
        seed = meta["network_seed"]
        require(seed in cfg["evolution_seeds"] and seed not in seeds, "unregistered or duplicate training attempt")
        require(meta["training_episodes"] <= 20000 and meta["training_episodes"] % per_generation == 0,
                "training counter exceeds authorization")
        seeds.append(seed)
    generation_total = 0
    for mother in (root / "training").glob("*"):
        if not mother.is_dir():
            continue
        generations = sorted((mother / "generations").glob("*/attempt_*/completion.json"))
        require(len(generations) <= cfg["training_budget_cap"] // per_generation, "too many training generations")
        require(mother.name in {"n" + str(s) for s in cfg["evolution_seeds"]}, "unregistered training source")
        initial = unit(mother / "initial")
        start = read(initial / "state.json")
        require(start["generation"] == start["evaluations"] == 0, "training initial counter is not zero")
        previous = sha(initial / "completion.json")
        for i, marker in enumerate(generations, 1):
            gu = unit(marker.parent.parent)
            require(marker.parent.parent.name == f"g{i:04d}", "duplicate or discontinuous generation ledger")
            state = read(gu / "state.json")
            require(state["generation"] == i and state["evaluations"] == i * per_generation <= 20000,
                    "training episode/generation counter identity differs")
            require(read(gu / "parent.json")["previous_completion_sha256"] == previous, "training source chain changed")
            previous = sha(gu / "completion.json")
        finished = complete(mother / "result")
        if finished:
            require(read(finished / "result.json")["training_episodes"] == len(generations) * per_generation,
                    "training result disagrees with generation sources")
        generation_total += len(generations)
    require(8 <= len(results) <= 12, "missing completed mother training attempts")
    return {"completed_attempts": len(results), "attempts_max": 12, "training_each_cap": 20000,
            "completed_generations": generation_total, "recorded_training_episodes": generation_total * per_generation}


def run(root):
    root = Path(root).resolve()
    manifest, cfg = verify_sources(root)
    pg, zg, tg = (unit(root / name) for name in ("prediction_gate", "zero_truth_gate", "truth_gate"))
    gate, zero, truth = (read(u / "record.json") for u in (pg, zg, tg))
    plan_unit, branch_unit = unit(root / "plan"), unit(root / "branch_plan")
    for name, sealed in (("plan", plan_unit), ("branch_plan", branch_unit)):
        require(sha(root / (name + ".json")) == sha(sealed / "record.json"), "root plan differs from sealed " + name)
        reference(root, gate[name + "_reference"], sealed)
        precedes(sealed, pg, name + " before forecast gate")
        if name + "_sha256" in manifest:
            require(sha(root / (name + ".json")) == manifest[name + "_sha256"], "plan manifest hash changed")
    plan, bp = read(root / "plan.json"), read(root / "branch_plan.json")
    backgrounds, cases = plan["backgrounds"], bp["cases"]
    require(len(backgrounds) == 16 and len({b["id"] for b in backgrounds}) == 16, "background coverage must be exactly 16")
    require(48 <= len(cases) <= 208 and len({c["id"] for c in cases}) == len(cases), "invalid/duplicate case inventory")
    keys, cids = {c["id"] for c in cases}, {b["id"] for b in backgrounds}
    require(gate["available_cases"] == bp["available_cases"] == len(cases) and bp["maximum_cases"] == 208,
            "available-case counters differ")
    require(gate["truth_count_at_seal"] == 0 and bp["missing_not_replaced"], "truth contamination or replacement")
    require(set(gate["records"]) == keys and set(truth["records"]) == keys and truth["available_cases"] == len(cases),
            "forecast/truth gate case coverage differs")
    require(set(gate["selections"]) == cids and bp["selections"] == gate["selections"], "selection receipt coverage differs")
    forecasts, actuals = inventory(root, "forecasts", keys), inventory(root, "truth", keys)
    selection_units = inventory(root, "selections", cids)
    stimulus_units = inventory(root, "stimuli", cids)
    originals = {c["id"] for c in cases if c["role"] == "O"}
    require(len(originals) == 16 and set(zero["records"]) == originals, "original gate must cover 16 O cases")
    for key in keys:
        reference(root, gate["records"][key], forecasts[key])
        reference(root, truth["records"][key], actuals[key])
        precedes(forecasts[key], pg, "forecast before prediction seal: " + key)
        precedes(pg, actuals[key], "prediction seal before truth: " + key)
        precedes(actuals[key], tg, "truth before truth gate: " + key)
        if key in originals:
            reference(root, zero["records"][key], actuals[key])
            precedes(actuals[key], zg, "original before zero truth gate")
        else:
            precedes(zg, actuals[key], "zero truth gate before edited truth")
    encoder = load_encoder(root / "normalization")
    from .final_mechanism_selection import select_route

    old_weights = {v["weights_sha256"] for v in manifest["old_parent_weights"]}
    require(bool(old_weights), "missing historical mother fingerprints")
    graphs, snapshots, selections, stimuli, signatures, mothers = {}, {}, {}, {}, {}, {}
    expected_cases = set()
    selection_checks = {}
    for i, background in enumerate(backgrounds):
        cid = background["id"]
        network_index = i // 2
        condition = cfg["conditions"][i % 2]
        require(cid == f"n{network_index:02d}_{condition}" and background["condition"] == condition,
                "background order/identity differs from frozen design")
        require(background["episode_seed"] == cfg["record_seeds"][network_index], "record seed changed")
        snapshot_check(background, cfg)
        raw, sig = graph_check(root, background, cfg, old_weights)
        graph_meta = read(reference(root, background["graph"]) / "record.json")
        require(graph_meta["deletion_seed"] == cfg["deletion_seeds"][network_index], "deletion seed changed")
        seed = background["network_seed"]
        if seed in signatures:
            require(signatures[seed] == sig, "same mother seed has different signed graphs")
        else:
            require(sig not in signatures.values(), "duplicate new mother")
            signatures[seed] = sig
        mothers.setdefault(network_index, seed)
        require(mothers[network_index] == seed, "conditions do not share the same mother")
        iu = reference(root, background["initial_reference"])
        initial = read(iu / "record.json")
        require(initial["preparation_environment_steps"] == 0 and initial[condition] == background["snapshot"],
                "reset snapshot source differs")
        require({k: v for k, v in initial["native"].items() if k not in ("state", "observation")} ==
                {k: v for k, v in initial["initial_x2"].items() if k not in ("state", "observation")},
                "scaled condition changed non-state snapshot fields")
        su = reference(root, gate["selections"][cid], selection_units[cid])
        precedes(su, pg, "selection before prediction seal")
        baseline_units = [forecasts[case_id(cid, role, "closed_loop")] for role in ("O", "B")]
        for baseline_unit in baseline_units:
            precedes(baseline_unit, su, "baseline forecasts before route selection")
        a, b = (arrays(u) for u in baseline_units)
        selection = read(su / "record.json")
        recomputed = json.loads(json.dumps(select_route(a, b, raw["w0"], raw["wd"], raw["types"])))
        require(selection == recomputed, "frozen baseline-only selection does not recompute: " + cid)
        selections[cid], graphs[cid], snapshots[cid] = selection, raw, background["snapshot"]
        spec = selection["spec"] if selection["eligible"] else None
        roles = ["B"]
        if spec is not None:
            roles += ["R", "RB", "K"]
            if spec.get("matched") is not None:
                roles += ["M"]
            if spec.get("late_tick") is not None:
                roles += ["L"]
        expected_cases.add(case_id(cid, "O", "closed_loop"))
        expected_cases.update(case_id(cid, role, mode) for role in roles for mode in MODES)
        stim_unit = stimulus_units[cid]
        precedes(stim_unit, pg, "fixed stimulus before prediction seal")
        stim_meta, stim = read(stim_unit / "record.json"), arrays(stim_unit)["observations"]
        reference(root, stim_meta["forecast_reference"], baseline_units[1])
        anchor = spec["anchor_window"] if spec is not None else 0
        length = min(len(b["observations"]), anchor + 20, 500)
        require(stim_meta["length"] == length and stim_meta["anchor_window"] == anchor and
                stim_meta["target_window_available"] == selection["eligible"] and stim_meta["no_true_future_inputs"] and
                stim_meta["actual_post_anchor_windows"] == max(0, length - anchor), "fixed stimulus counters changed")
        equal(stim, b["observations"][:length], "fixed stimulus must equal sealed B forecast prefix", bitwise=True)
        stimuli[cid] = stim
        selection_checks[cid] = {"eligible": selection["eligible"], "spec": spec, "fixed_length": length,
                                 "candidate_count": selection.get("candidate_count"),
                                 "matched_available": spec is not None and spec.get("matched") is not None,
                                 "late_available": spec is not None and spec.get("late_tick") is not None}
    require(len(signatures) == 8 and len(set(mothers.values())) == 8, "exactly eight distinct new mothers required")
    require(keys == expected_cases, "case plan replaces missing controls or omits required branches")
    training_counts = _training_counts(root, cfg)
    reviewed, comparisons, outcomes, counter_mismatches = {}, {}, {}, []
    background_lookup = {b["id"]: b for b in backgrounds}
    for c in cases:
        key, cid, role, mode = (c[name] for name in ("id", "background", "role", "mode"))
        require(cid in cids and role in ("O",) + ROLES and mode in MODES and key == case_id(cid, role, mode),
                "case identity differs from branch plan")
        raw = graphs[cid]
        w0, wd = raw["w0"], raw["w0"] if role == "O" else raw["wd"]
        spec = selections[cid]["spec"] if role not in ("O", "B") else None
        data_pair, metrics_pair, checks = {}, {}, {}
        for label, units, prediction in (("forecasts", forecasts, True), ("truth", actuals, False)):
            u = units[key]
            meta, data = read(u / "record.json"), arrays(u)
            require(all(meta[name] == value for name, value in c.items()) and meta["prediction"] is prediction and
                    meta["network_seed"] == background_lookup[cid]["network_seed"], "record identity changed: " + key)
            if role not in ("O", "B"):
                precedes(selection_units[cid], u, "frozen selection before intervention")
            if mode == "fixed_input":
                precedes(stimulus_units[cid], u, "frozen stimulus before replay")
                equal(data["observations"], stimuli[cid], "branch uses exact frozen stimulus", bitwise=True)
            checks[label] = record_check(data, w0, wd, encoder, snapshots[cid], spec, role, mode, prediction)
            metrics = recompute_metrics(data, mode, w0, wd, spec, role)
            counter_mismatches.extend(differences(metrics, meta["metrics"], label + "." + key + ".metrics"))
            if "spec" in meta:
                require(meta["spec"] == spec, "truth/forecast changed the preselected specification")
            data_pair[label], metrics_pair[label] = data, metrics
            if selections[cid]["eligible"] and role != "O":
                outcomes.setdefault(cid + "_" + mode, {}).setdefault(label, {})[role] = local_outcome(data, selections[cid]["spec"])
        predicted, actual = data_pair["forecasts"], data_pair["truth"]
        if role == "O":
            for name in actual:
                require(name in predicted, "O forecast lacks native field: " + name)
                equal(actual[name], predicted[name], "O original native field: " + name, bitwise=True)
        comp = compare_records(predicted, actual, mode)
        comp.update(case=c, predicted_metrics=metrics_pair["forecasts"], actual_metrics=metrics_pair["truth"])
        comparisons[key], reviewed[key] = comp, checks
        print("REVIEW", len(reviewed), "/", len(cases), key, flush=True)
    mechanisms = {}
    for background in backgrounds:
        cid = background["id"]
        selection = selections[cid]
        if not selection["eligible"]:
            mechanisms[cid] = {"eligible": False, "selection": selection}
            continue
        for mode in MODES:
            key = cid + "_" + mode
            row = {"eligible": True, "spec": selection["spec"]}
            for label in ("forecasts", "truth"):
                roles = outcomes[key][label]
                row[label] = {"roles": roles, "output_current_interaction": interaction(roles)}
            pred, actual = row["forecasts"], row["truth"]
            pi, ai = pred["output_current_interaction"], actual["output_current_interaction"]
            row["interaction_correct"] = None if pi is None or ai is None else abs(pi - ai) < TOL
            row["parent_directions_correct"] = {
                r: pred["roles"][r]["parent_spike"] == value["parent_spike"]
                for r, value in actual["roles"].items() if value["available"] and pred["roles"][r]["available"]}
            mechanisms[key] = row
    closed = [v for v in comparisons.values() if v["case"]["mode"] == "closed_loop"]
    recomputed = {"comparisons": comparisons, "mechanisms": mechanisms, "available_cases": len(cases), "limit": 208,
                  "exact_counts": {flag: sum(v[flag] for v in comparisons.values()) for flag in FLAGS},
                  "closed_cases": len(closed), "closed_environment_exact": sum(v["environment_whole_exact"] for v in closed),
                  "closed_end_exact": sum(v["duration_and_failure_exact"] for v in closed),
                  "eligible_backgrounds": sum(v["eligible"] for v in selections.values()), "network_count": 8,
                  "new_fitting": 0, "selected_on_control_improvement": False, "all_native_started_from_reset": True,
                  "no_route_or_control_replacement": True}
    summary_path = root / "summary.json"
    summary_mismatches = differences(recomputed, read(summary_path)) if summary_path.exists() else []
    analysis = complete(root / "analysis")
    if analysis:
        summary_mismatches.extend(differences(recomputed, read(analysis / "record.json"), "sealed_analysis"))
    scientific_errors = {flag: [k for k, value in comparisons.items() if not value[flag]] for flag in FLAGS}
    scientific_errors.update({flag: [k for k, value in comparisons.items() if value["case"]["mode"] == "closed_loop" and not value[flag]]
                              for flag in ("environment_whole_exact", "duration_and_failure_exact")})
    scientific_errors["interaction_correct"] = [k for k, v in mechanisms.items() if v.get("interaction_correct") is False]
    scientific_errors["parent_directions_correct"] = [k for k, v in mechanisms.items()
                                                      if any(not flag for flag in v.get("parent_directions_correct", {}).values())]
    local_comparisons = {}
    for key, row in mechanisms.items():
        if not row["eligible"]:
            continue
        local_comparisons[key] = {}
        for role, actual in row["truth"]["roles"].items():
            predicted = row["forecasts"]["roles"][role]
            local_comparisons[key][role] = {"both_available": actual["available"] and predicted["available"],
                                             "differences": differences(actual, predicted)}
    scientific_errors["local_outcomes_exact"] = [key for key, row in local_comparisons.items()
                                                  if any(value["differences"] for value in row.values())]
    interactions_tested = sum(v.get("interaction_correct") is not None for v in mechanisms.values() if v["eligible"])
    actual_comparison_success = not any(scientific_errors.values())
    all_mechanisms_evaluated = interactions_tested == 2 * recomputed["eligible_backgrounds"] and interactions_tested > 0
    own = Path(__file__).resolve()
    archive = root / "execution_sources" / own.relative_to(PROJECT)
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(own, archive)
    require(sha(own) == sha(archive), "independent reviewer archive changed")
    verify_sources(root)
    result = {"engineering_and_provenance_passed": not counter_mismatches and not summary_mismatches,
              "complete_unique_case_coverage": True,
              "available_cases": len(cases), "forecast_limit": 208, "truth_limit": 208,
              "native_branches_reviewed": len(actuals), "forecast_branches_reviewed": len(forecasts),
              "zero_bitwise_branches": len(originals), "selection_checks": selection_checks,
              "all_forecasts_and_selections_precede_truth": True, "zero_truth_precedes_other_truth": True,
              "all_native_started_from_zero_neural_state_and_reset_clock": True,
              "fixed_input_source": "sealed B closed-loop forecast observations only",
              "training_counts": training_counts, "reviewed": reviewed, "recomputed_summary": recomputed,
              "scientific_mismatches": scientific_errors, "scientific_comparisons_all_exact": actual_comparison_success,
              "interaction_comparisons_available": interactions_tested,
              "mechanism_comparisons": local_comparisons, "all_mechanisms_evaluated": all_mechanisms_evaluated,
              "mechanism_predictions_all_exact": all_mechanisms_evaluated and actual_comparison_success,
              "mechanism_success_requires_available_interaction": True,
              "source_counter_mismatches": counter_mismatches, "summary_mismatches": summary_mismatches,
              "source_counters_conform": not counter_mismatches, "summary_conforms": not summary_mismatches,
              "summary_present": summary_path.exists(), "summary_sha256": sha(summary_path) if summary_path.exists() else None,
              "manifest_sha256": sha(root / "manifest.json"), "config_sha256": sha(root / "config.json"),
              "encoder_sha256": sha(root / "normalization/encoder.json"), "plan_sha256": sha(root / "plan.json"),
              "branch_plan_sha256": sha(root / "branch_plan.json"), "source_sha256": sha(own),
              "prediction_gate": receipt(pg, root), "zero_truth_gate": receipt(zg, root), "truth_gate": receipt(tg, root),
              "environment_step_calls": 0, "new_truth_branches": 0, "new_training": 0,
              "global_trajectory_cancellation_assumed": False, "restoration_improvement_assumed": False}
    existing = complete(root / "independent_review")
    if existing:
        require(read(existing / "review.json") == result, "independent review already sealed with different evidence")
    else:
        existing = save_unit(root / "independent_review", {"review.json": result})
    print("REVIEWED", existing, "scientific_comparisons_all_exact", actual_comparison_success, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
