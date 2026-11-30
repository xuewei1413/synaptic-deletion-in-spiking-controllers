"""G1 sampling and complete native/unchanged-reference recording."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from copy import deepcopy
import time
import numpy as np
from .e1_m1.dynamics import window
from .e2_m1.environment import clone
from .e5e_automatic_protection_model import AutomaticMemory


DISTRIBUTIONS = ("D0", "Dtheta", "Domega", "Dv")
SHIFT = {"D0": (), "Dtheta": (2,), "Domega": (3,), "Dv": (1,)}
SIGNS = np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                  [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]], dtype=int)


def transformed_state(raw, base_index, distribution):
    if distribution not in SHIFT or type(base_index) is not int or not 0 <= base_index < 16:
        raise ValueError("Unregistered development condition")
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (4,) or not np.isfinite(raw).all() or np.max(np.abs(raw)) > .05:
        raise ValueError("Native reset state outside the frozen bounds")
    result = raw.copy()
    signs = SIGNS[base_index % 8]
    result[1:] = np.abs(raw[1:]) * signs
    for d in SHIFT[distribution]:
        result[d] = signs[d - 1] * (.06 + .8 * abs(raw[d]))
    return result


def transformed_snapshot(base, base_index, distribution):
    result = deepcopy(base)
    value = transformed_state(base["state"], base_index, distribution)
    result["state"] = value.tolist()
    result["observation"] = value.astype(np.float32).tolist()
    return result


def spikes(data):
    return np.unpackbits(data["spikes_packed"], axis=-1, count=128, bitorder="little").astype(bool)


def run_branch(weights, snapshot, encoder, prediction, heartbeat=None):
    started = time.perf_counter()
    actor = AutomaticMemory(weights, weights, np.zeros(128), "automatic") if prediction else None
    voltage = np.zeros(128)
    rows = {}
    env, observation = clone(snapshot)
    try:
        for wi in range(500):
            before = np.asarray(env.unwrapped.state, dtype=np.float64).copy()
            obs = observation.copy()
            start_v = actor.state() if prediction else voltage.copy()
            drive = encoder.encode(obs)
            z = (obs.astype(np.float64) - encoder.mu) / encoder.sigma
            if prediction:
                action, counts, trace = actor.forward(drive / 5.)
                pre, fired = trace["dense_v_pre"], trace["dense_spikes"]
                final_v = actor.state()
                for a, b in ((pre, trace["reference_pre"]),
                             (fired, trace["reference_spikes"]),
                             (trace["dense_v_post"], trace["reference_post"]),
                             (trace["effective_v_post"], trace["dense_v_post"])):
                    np.testing.assert_array_equal(a, b)
                if trace["base_correction_mask"].any() or trace["memory_mask"].any() or trace["guard_saved_mask"].any():
                    raise AssertionError("Unchanged G1 unexpectedly used perturbation state slots")
            else:
                action, counts, voltage, trace = window(weights, encoder, voltage, obs, record=True)
                pre, fired, final_v = trace["v_pre"], trace["spikes"], voltage.copy()
            clock = env._elapsed_steps
            observation, reward, terminated, truncated, _ = env.step(int(action))
            after = np.asarray(env.unwrapped.state, dtype=np.float64).copy()
            values = dict(environment_states=before, environment_state_after=after,
                observations=obs, next_observations=observation.copy(), encoded_drive=drive,
                preclip_z=z, clipped_coordinate_mask=np.abs(z) > encoder.clip,
                start_v=start_v, window_final_v=final_v,
                threshold_pre=np.asarray(pre, dtype=np.float64),
                spikes_packed=np.packbits(fired.astype(np.uint8), axis=-1, bitorder="little"),
                counts=np.asarray(counts, dtype=np.uint8), actions=np.uint8(action),
                elapsed_steps=np.int64(clock), rewards=np.float64(reward),
                terminated=np.bool_(terminated), truncated=np.bool_(truncated),
                cart_margin=np.float64(1. - abs(after[0]) / 2.4),
                pole_margin=np.float64(1. - abs(after[2]) / (12 * np.pi / 180)),
                cart_outward_speed=np.float64(np.sign(after[0]) * after[1]),
                pole_outward_speed=np.float64(np.sign(after[2]) * after[3]))
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if heartbeat and wi % 25 == 0:
                heartbeat(wi + 1)
            if terminated or truncated:
                break
    finally:
        env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    failed = bool(data["terminated"][-1])
    metrics = dict(steps=len(data["actions"]), failed=failed,
        completed=bool(data["truncated"][-1] and not failed),
        cart_crossed=bool(np.abs(data["environment_state_after"][-1, 0]) > 2.4),
        angle_crossed=bool(np.abs(data["environment_state_after"][-1, 2]) > 12*np.pi/180),
        min_cart_margin=float(data["cart_margin"].min()),
        min_pole_margin=float(data["pole_margin"].min()),
        clipped_coordinate_fraction=float(data["clipped_coordinate_mask"].mean()),
        input_saturated_neuron_windows=int((data["counts"][:, :8] == 20).sum()),
        guards_used=0, corrections=0,
        seconds=time.perf_counter() - started)
    return data, metrics


def equal_arrays(a, b, bitwise=True):
    if set(a) != set(b):
        raise AssertionError("Repeated branch fields differ")
    for key in a:
        equal = a[key].tobytes() == b[key].tobytes() if bitwise else np.array_equal(a[key], b[key])
        if a[key].dtype != b[key].dtype or a[key].shape != b[key].shape or not equal:
            raise AssertionError("Branch arrays not bitwise equal: " + key)
