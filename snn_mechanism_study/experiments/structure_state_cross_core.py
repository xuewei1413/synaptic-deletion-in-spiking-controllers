"""Frozen predictor and original native windows under crossed initial conditions."""

from copy import deepcopy
import numpy as np

from .e1_m1.dynamics import window as native_window
from .e2_m1.environment import clone
from .e5e_automatic_protection_model import AutomaticMemory


ARMS = ("OO", "OD", "DO", "DD")
MODES = ("fixed_input", "closed_loop")


def arm_values(raw, arm):
    if arm not in ARMS:
        raise ValueError("Unknown crossed condition")
    weights = raw["w0"] if arm[0] == "O" else raw["wd"]
    initial = raw["v0"] if arm[1] == "O" else raw["vd"]
    return weights.copy(), initial.copy()


def snapshot_at(source, original, deleted, k, rng):
    if not 0 <= k < min(len(original["actions"]), len(deleted["actions"])):
        raise ValueError("Checkpoint outside saved common range")
    for field in ("observations", "environment_states", "elapsed_steps"):
        np.testing.assert_array_equal(original[field][:k + 1], deleted[field][:k + 1])
    np.testing.assert_array_equal(original["actions"][:k], deleted["actions"][:k])
    np.testing.assert_array_equal(original["observations"][k], original["environment_states"][k].astype(np.float32))
    cp = deepcopy(source)
    cp["state"] = original["environment_states"][k].tolist()
    cp["observation"] = original["observations"][k].tolist()
    cp["environment_rng"]["state"] = deepcopy(rng)
    cp["wrappers"][0]["fields"]["_elapsed_steps"] = int(original["elapsed_steps"][k])
    assert cp["wrappers"][0]["fields"]["_max_episode_steps"] == 500
    assert 0 <= cp["wrappers"][0]["fields"]["_elapsed_steps"] < 500
    return cp


def trajectory_metrics(data, mode):
    n = len(data["actions"])
    result = {"steps": n, "guards_saved": int(data["guard_saved"].sum()),
              "guards_used": int(data["guard_incoming"].sum()), "physical_operations": 0}
    if mode == "closed_loop":
        failed = bool(data["terminated"].any())
        result.update(failed=failed, truncated=bool(data["truncated"].any()),
                      completed=bool(not failed and data["truncated"][-1]),
                      cart_crossed=bool((np.abs(data["environment_state_after"][:, 0]) > 2.4).any()),
                      angle_crossed=bool((np.abs(data["environment_state_after"][:, 2]) > 12 * np.pi / 180).any()))
    return result


def rollout(raw, snapshot, encoder, arm, mode, prediction):
    if mode not in MODES:
        raise ValueError("Unknown input condition")
    weights, initial = arm_values(raw, arm)
    actor = AutomaticMemory(raw["w0"], weights, initial, "automatic") if prediction else None
    state, rows = initial.copy(), {}
    env, observation = clone(snapshot) if mode == "closed_loop" else (None, None)
    steps = 6 if mode == "fixed_input" else 500 - snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if mode == "fixed_input" and raw["fixed_observations"].shape != (6, 4):
        raise ValueError("Six registered observations required")
    try:
        for j in range(steps):
            obs = raw["fixed_observations"][j].copy() if env is None else observation.copy()
            start = actor.state() if actor else state.copy()
            if actor:
                action, counts, trace = actor.forward(encoder.encode(obs) / 5.)
                final = actor.state()
                pre, post, spikes, current = (trace[k] for k in ("dense_v_pre", "dense_v_post", "dense_spikes", "dense_synaptic"))
                saved, incoming = trace["guard_saved_mask"], trace["guard_incoming_mask"]
            else:
                action, counts, state, trace = native_window(weights, encoder, state, obs, record=True)
                final = state.copy()
                pre, post, spikes, current = (trace[k] for k in ("v_pre", "v_post", "spikes", "synaptic"))
                saved = incoming = np.zeros((20, 128), dtype=bool)
            values = {"observations": obs, "start_v": start, "window_final_v": final,
                      "actions": action, "counts": counts, "dense_v_pre": pre,
                      "dense_v_post": post, "dense_spikes": spikes, "dense_synaptic": current,
                      "guard_saved": saved, "guard_incoming": incoming}
            if env is not None:
                before = np.asarray(env.unwrapped.state).copy()
                clock = env._elapsed_steps
                observation, reward, terminated, truncated, _ = env.step(int(action))
                values.update(environment_states=before, elapsed_steps=clock,
                              environment_state_after=np.asarray(env.unwrapped.state).copy(),
                              next_observations=observation.copy(), rewards=reward,
                              terminated=terminated, truncated=truncated)
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env is not None and (terminated or truncated):
                break
    finally:
        if env is not None:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    return data, trajectory_metrics(data, mode)


def natural_suffix_check(actual, source, k):
    for field in ("observations", "start_v", "window_final_v", "counts", "actions", "environment_states",
                  "environment_state_after", "next_observations", "elapsed_steps", "terminated", "truncated", "rewards"):
        np.testing.assert_array_equal(actual[field], source[field][k:])
    return True


def exact_comparison(prediction, actual, mode):
    result = {}
    for label, field in (("actions", "actions"), ("output_counts", "counts"), ("output_spikes", "dense_spikes")):
        a, b = prediction[field], actual[field]
        if field == "counts":
            a, b = a[:, -2:], b[:, -2:]
        elif field == "dense_spikes":
            a, b = a[:, :, -2:], b[:, :, -2:]
        result[label + "_whole_exact"] = bool(np.array_equal(a, b))
    if mode == "closed_loop":
        result["environment_whole_exact"] = bool(np.array_equal(prediction["environment_state_after"], actual["environment_state_after"]))
        result["duration_and_failure_exact"] = ((len(prediction["actions"]), bool(prediction["terminated"].any())) ==
                                                 (len(actual["actions"]), bool(actual["terminated"].any())))
    common = min(len(prediction["actions"]), len(actual["actions"]))
    differences = np.flatnonzero(prediction["actions"][:common] != actual["actions"][:common])
    result["first_action_error_one_based"] = int(differences[0]) + 1 if differences.size else None
    if len(prediction["actions"]) != len(actual["actions"]) and not differences.size:
        result["first_action_error_one_based"] = common + 1
    return result


def factorial(values):
    if set(values) != set(ARMS):
        raise ValueError("Four conditions required")
    arrays = {k: np.asarray(v, dtype=float) for k, v in values.items()}
    if len({a.shape for a in arrays.values()}) != 1:
        raise ValueError("Factorial contrasts require matching observations")
    oo, od, do, dd = (arrays[k] for k in ARMS)
    return {"structure_at_original_state": do - oo, "structure_at_deleted_state": dd - od,
            "state_at_original_structure": od - oo, "state_at_deleted_structure": dd - do,
            "interaction": dd - do - od + oo}
