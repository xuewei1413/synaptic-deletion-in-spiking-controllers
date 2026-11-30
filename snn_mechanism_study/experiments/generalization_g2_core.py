"""G2 history-state crosses with an unchanged environment and window clock."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from copy import deepcopy
import time
import numpy as np
from .e1_m1.dynamics import window
from .e2_m1.environment import clone
from .e5e_automatic_protection_model import AutomaticMemory


ROLES = ("E0_H0", "E0_HD", "ED_H0", "ED_HD")
LOCAL = ("input_only_donor", "hidden_only_donor", "output_only_donor", "negative_hidden_difference")
GROUPS = {"input_only_donor": slice(0, 8), "hidden_only_donor": slice(8, 126),
          "output_only_donor": slice(126, 128)}
NEURAL_FIELDS = ("observations", "encoded_drive", "preclip_z", "clipped_coordinate_mask",
                 "start_v", "window_final_v", "threshold_pre", "spikes_packed", "counts", "actions")


def checkpoint(base, source, t):
    if type(t) is not int or not 0 < t < len(source["actions"]):
        raise ValueError("Missing live G1 donor; no replacement is permitted")
    np.testing.assert_array_equal(source["elapsed_steps"], np.arange(len(source["actions"])))
    if source["terminated"][:t].any() or source["truncated"][:t].any():
        raise ValueError("Donor already ended")
    cp = deepcopy(base)
    cp["state"] = source["environment_states"][t].tolist()
    cp["observation"] = source["observations"][t].tolist()
    np.testing.assert_array_equal(np.array(cp["observation"], dtype=np.float32),
                                  np.array(cp["state"]).astype(np.float32))
    for wrapper in cp["wrappers"]:
        if wrapper["class"] == "TimeLimit":
            assert wrapper["fields"]["_max_episode_steps"] == 500
            wrapper["fields"]["_elapsed_steps"] = t
        elif wrapper["class"] == "PassiveEnvChecker":
            wrapper["fields"]["checked_step"] = True
    # CartPole.step does not sample any RNG; the captured reset RNG remains valid.
    return cp


def initial_state(v0, vd, role):
    v0, vd = np.asarray(v0, dtype=np.float64), np.asarray(vd, dtype=np.float64)
    if v0.shape != (128,) or vd.shape != (128,) or not np.isfinite([v0, vd]).all():
        raise ValueError("Invalid neural donor state")
    if role in ROLES:
        return (v0 if role.endswith("H0") else vd).copy()
    result = vd.copy()
    if role in GROUPS:
        result[GROUPS[role]] = v0[GROUPS[role]]
    elif role == "negative_hidden_difference":
        result[8:126] = vd[8:126] - (v0[8:126] - vd[8:126])
    else:
        raise ValueError("Unregistered history operation")
    return result


def recipient(role):
    if role not in ROLES + LOCAL:
        raise ValueError("Unknown role")
    return "E0" if role.startswith("E0_") else "ED"


def natural_arrays(source, t, mode):
    stop = min(t + 20, len(source["actions"])) if mode == "fixed_input" else len(source["actions"])
    keys = NEURAL_FIELDS if mode == "fixed_input" else tuple(source)
    return {key: source[key][t:stop].copy() for key in keys}


def metrics(data, mode, t):
    n = len(data["actions"])
    value = dict(steps=n, start_elapsed_steps=t, physical_operations=0,
                 end_elapsed_steps=t+n, fixed_input=mode == "fixed_input")
    if mode == "closed_loop":
        failed = bool(data["terminated"][-1])
        value.update(failed=failed, completed=bool(data["truncated"][-1] and not failed),
                     cart_crossed=bool(abs(data["environment_state_after"][-1, 0]) > 2.4),
                     angle_crossed=bool(abs(data["environment_state_after"][-1, 2]) > 12*np.pi/180),
                     min_cart_margin=float(data["cart_margin"].min()),
                     min_pole_margin=float(data["pole_margin"].min()))
    return value


def rollout(weights, snapshot, initial, fixed_observations, encoder, mode, prediction, heartbeat=None):
    if mode not in ("fixed_input", "closed_loop"):
        raise ValueError("Unknown input mode")
    started = time.perf_counter()
    state = np.asarray(initial, dtype=np.float64).copy()
    actor = AutomaticMemory(weights, weights, state, "automatic") if prediction else None
    env, observation = clone(snapshot) if mode == "closed_loop" else (None, None)
    t = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if mode == "fixed_input":
        fixed_observations = np.asarray(fixed_observations)
        if fixed_observations.dtype != np.float32 or not 0 < len(fixed_observations) <= 20 or fixed_observations.shape[1:] != (4,):
            raise ValueError("Expected 1..20 prescribed float32 observations")
    steps = len(fixed_observations) if env is None else 500-t
    rows = {}
    try:
        for wi in range(steps):
            obs = fixed_observations[wi].copy() if env is None else observation.copy()
            drive = encoder.encode(obs)
            z = (obs.astype(np.float64)-encoder.mu)/encoder.sigma
            start_v = actor.state() if actor else state.copy()
            if actor:
                action, counts, trace = actor.forward(drive/5.)
                pre, fired, final_v = trace["dense_v_pre"], trace["dense_spikes"], actor.state()
                for a, b in ((pre, trace["reference_pre"]), (fired, trace["reference_spikes"]),
                             (trace["dense_v_post"], trace["reference_post"]),
                             (trace["effective_v_post"], trace["dense_v_post"])):
                    np.testing.assert_array_equal(a, b)
                if any(trace[k].any() for k in ("base_correction_mask", "memory_mask", "guard_saved_mask")):
                    raise AssertionError("Same-structure own-state G2 must use unchanged full reference")
            else:
                action, counts, state, trace = window(weights, encoder, state, obs, record=True)
                pre, fired, final_v = trace["v_pre"], trace["spikes"], state.copy()
            values = dict(observations=obs, encoded_drive=drive, preclip_z=z,
                clipped_coordinate_mask=np.abs(z)>encoder.clip, start_v=start_v, window_final_v=final_v,
                threshold_pre=np.asarray(pre, dtype=np.float64),
                spikes_packed=np.packbits(fired.astype(np.uint8), axis=-1, bitorder="little"),
                counts=np.asarray(counts, dtype=np.uint8), actions=np.uint8(action))
            if env is not None:
                before = np.asarray(env.unwrapped.state, dtype=np.float64).copy()
                clock = env._elapsed_steps
                observation, reward, terminated, truncated, _ = env.step(int(action))
                after = np.asarray(env.unwrapped.state, dtype=np.float64).copy()
                values.update(environment_states=before, environment_state_after=after,
                    next_observations=observation.copy(), elapsed_steps=np.int64(clock),
                    rewards=np.float64(reward), terminated=np.bool_(terminated), truncated=np.bool_(truncated),
                    cart_margin=np.float64(1-abs(after[0])/2.4),
                    pole_margin=np.float64(1-abs(after[2])/(12*np.pi/180)),
                    cart_outward_speed=np.float64(np.sign(after[0])*after[1]),
                    pole_outward_speed=np.float64(np.sign(after[2])*after[3]))
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if heartbeat and wi % 25 == 0:
                heartbeat(wi+1)
            if env is not None and (terminated or truncated):
                break
    finally:
        if env is not None:
            env.close()
    data = {key: np.asarray(value) for key, value in rows.items()}
    result = metrics(data, mode, t)
    result["seconds"] = time.perf_counter()-started
    return data, result
