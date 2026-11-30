"""Controlled sampling of reachable return states before pole-angle failure."""

import numpy as np

from .e2_m1.environment import capture, clone
from .e5e_repeated import native_window
from .e5e_reversal_trigger import features, opens


PROTOCOL = {
    "approach_margin": .35,
    "outward_speed_min": .05,
    "probe_offsets": [0, 3, 6],
    "inward_steps": [4, 6, 8, 10, 12],
    "outward_steps": [0, 2, 4, 6],
    "final_inward_steps": [0, 2, 4, 6],
    "angle_linear_steps": [5, 15],
    "target": [.11, .62, -.074, 1.75],
    "scales": [.10, .50, .20, 1.50],
}


def rank(state, params):
    f = features(state, params["x_threshold"])
    side = np.sign(state[0])
    angle = side * state[2]
    if not opens(f) or angle >= 0:
        return None
    omega = f["pole_speed_toward_boundary_side"]
    t = (params["theta_threshold_radians"] - angle) / (params["tau"] * omega)
    lo, hi = PROTOCOL["angle_linear_steps"]
    if not lo <= t <= hi:
        return None
    values = [f["position_margin"], f["inward_speed"], angle, omega]
    return sum(((x - y) / s) ** 2 for x, y, s in zip(values, PROTOCOL["target"], PROTOCOL["scales"]))


def prefix(snap, inward, initial_outward=(0,)):
    best = None
    params = snap["parameters"]
    sequences = sorted({(1 - inward,) * lead + (inward,) * i + (1 - inward,) * j + (inward,) * k
                        for lead in initial_outward for i in PROTOCOL["inward_steps"]
                        for j in PROTOCOL["outward_steps"] for k in PROTOCOL["final_inward_steps"]})
    for actions in sequences:
        env, _ = clone(snap)
        try:
            for n, a in enumerate(actions, 1):
                _, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    break
                distance = rank(env.unwrapped.state, params)
                if distance is not None:
                    option = distance, n, actions[:n]
                    if best is None or option < best:
                        best = option
        finally:
            env.close()
    return best


def collect(wd, initial, enc, snap, initial_outward=(0,)):
    env, obs = clone(snap)
    state, actions = initial.copy(), []
    first_approach, probes = None, 0
    params = snap["parameters"]
    try:
        while True:
            f = features(env.unwrapped.state, params["x_threshold"])
            choice = None
            if rank(env.unwrapped.state, params) is not None:
                choice = (0., 0, ())
            else:
                if (first_approach is None and 0 < f["position_margin"] <= PROTOCOL["approach_margin"]
                        and f["inward_speed"] <= -PROTOCOL["outward_speed_min"]):
                    first_approach = len(actions)
                if first_approach is not None and len(actions) - first_approach in PROTOCOL["probe_offsets"]:
                    probes += 1
                    choice = prefix(capture(env, obs), int(env.unwrapped.state[0] < 0), initial_outward)
            if choice is not None:
                _, _, sequence = choice
                forced = list(range(len(actions), len(actions) + len(sequence)))
                # Apply only the selected physical prefix, with the SNN updating at every real observation.
                for a in sequence:
                    _, _, _, state = native_window(state, wd, enc.encode(obs) / 5., None)
                    obs, _, term, trunc, _ = env.step(a)
                    assert not (term or trunc)
                    actions.append(a)
                assert rank(env.unwrapped.state, params) is not None
                return {"matched": True, "forced_count": len(forced), "forced": forced, "probes": probes,
                        "features": features(env.unwrapped.state, params["x_threshold"]),
                        "environment_state": list(env.unwrapped.state), "checkpoint": capture(env, obs),
                        "state": state, "actions": actions}
            a, _, _, state = native_window(state, wd, enc.encode(obs) / 5., None)
            obs, _, term, trunc, _ = env.step(a)
            actions.append(int(a))
            if term or trunc:
                return {"matched": False, "forced_count": 0, "terminated": bool(term), "probes": probes}
    finally:
        env.close()
