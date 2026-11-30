"""Three-tick temporary edge schedules around frozen ScheduledMemory/native LIF."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import time
import numpy as np
from .e2_m1.environment import clone
from .final_mechanism_model import ScheduledMemory, _native
from .generalization_g1_core import spikes as unpack


ROLES = ("N", "P", "M", "L", "R", "B", "RB")
EXTRA_FLOAT = ("reference_pre", "reference_post", "effective_v_post", "memory_before", "memory_after", "compression_injection")
EXTRA_MASK = ("reference_spikes", "base_correction_mask", "memory_mask", "guard_saved_mask", "guard_incoming_mask")
BASE_FIELDS = ("observations", "encoded_drive", "preclip_z", "clipped_coordinate_mask", "start_v", "window_final_v",
               "threshold_pre", "spikes_packed", "counts", "actions")


def edits(w, spec, role):
    if role not in ROLES:
        raise ValueError("Unknown G3 role")
    if role == "N": return []
    if spec is None:
        raise ValueError("Nonzero operation requires an eligible route")
    for name, lo, hi in (("anchor_window", 0, 79), ("tick", 1, 13), ("source", 8, 125),
                         ("target", 8, 125), ("output", 126, 127)):
        if type(spec[name]) is not int or not lo <= spec[name] <= hi:
            raise ValueError("Invalid G3 spec " + name)
    t, j, i, o = spec["tick"], spec["target"], spec["source"], spec["output"]
    if i == j or w[j, i] == 0 or w[o, j] == 0:
        raise ValueError("Selected route must have original HH and downstream edges")
    if role == "M":
        j = spec["matched_target"]
        if type(j) is not int or not 8 <= j < 126 or j == spec["target"] or w[j, i]*w[spec["target"], i] <= 0 or w[o, j] != w[o, spec["target"]]:
            raise ValueError("No valid hard-matched edge")
    if role == "L":
        t = spec["late_tick"]
        if type(t) is not int or not spec["tick"]+3 <= t <= min(spec["tick"]+6, 16):
            raise ValueError("No valid late control")
    ticks = range(t, t+3)
    if role in ("R", "RB"):
        ticks = range(t+1, t+3)
    result = [(at, j, i, 0.) for at in ticks]
    if role in ("B", "RB"):
        result.append((spec["tick"]+1, o, spec["target"], 0.))
    return result


def schedule(w, spec, role):
    changes = edits(w, spec, role)
    if not changes: return None
    matrices = np.repeat(w[None, :, :], 20, axis=0)
    for tick, target, source, value in changes:
        matrices[tick, target, source] = value
    return matrices


def metrics(data, mode):
    result = dict(steps=len(data["actions"]), fixed_input=mode == "fixed_input")
    if mode == "closed_loop":
        failed = bool(data["terminated"][-1])
        result.update(failed=failed, completed=bool(data["truncated"][-1] and not failed),
            cart_crossed=bool(abs(data["environment_state_after"][-1, 0])>2.4),
            angle_crossed=bool(abs(data["environment_state_after"][-1, 2])>12*np.pi/180),
            min_cart_margin=float(data["cart_margin"].min()), min_pole_margin=float(data["pole_margin"].min()))
    return result


def common(data, mode):
    keys = BASE_FIELDS if mode == "fixed_input" else BASE_FIELDS + (
        "environment_states", "environment_state_after", "next_observations", "elapsed_steps", "rewards",
        "terminated", "truncated", "cart_margin", "pole_margin", "cart_outward_speed", "pole_outward_speed")
    return {k: data[k] for k in keys}


def natural(raw, mode):
    n = min(80, len(raw["actions"])) if mode == "fixed_input" else len(raw["actions"])
    return {key: value[:n].copy() for key, value in common(raw, mode).items()}


def rollout(w, snapshot, encoder, spec, role, mode, prediction, replay, heartbeat=None):
    if mode not in ("fixed_input", "closed_loop"):
        raise ValueError("Unregistered input mode")
    if snapshot["wrappers"][0]["fields"] != dict(_elapsed_steps=0, _max_episode_steps=500):
        raise ValueError("G3 begins at the original reset, never a new 500-step suffix")
    if mode == "fixed_input" and (replay.dtype != np.float32 or replay.shape[1:] != (4,) or not 0 < len(replay) <= 80):
        raise ValueError("At most 80 prescribed native float32 observations required")
    started = time.perf_counter()
    changes, matrices = edits(w, spec, role), schedule(w, spec, role)
    actor = ScheduledMemory(w, w, np.zeros(128)) if prediction else None
    state, rows = np.zeros(128), {}
    env, observation = clone(snapshot) if mode == "closed_loop" else (None, None)
    event, restored = None, None
    try:
        for wi in range(500 if env is not None else len(replay)):
            obs = observation.copy() if env is not None else replay[wi].copy()
            drive = encoder.encode(obs)
            z = (obs.astype(float)-encoder.mu)/encoder.sigma
            start_v = actor.state() if actor else state.copy()
            current_schedule = matrices if matrices is not None and wi == spec["anchor_window"] else None
            if actor:
                action, counts, trace = actor.forward(drive/5., current_schedule)
                final_v = actor.state()
            else:
                action, counts, state, trace = _native(w, encoder, state, obs, current_schedule)
                final_v = state.copy()
            fired = trace["dense_spikes"]
            values = dict(observations=obs, encoded_drive=drive, preclip_z=z,
                clipped_coordinate_mask=abs(z)>encoder.clip, start_v=start_v, window_final_v=final_v,
                threshold_pre=trace["dense_v_pre"], spikes_packed=np.packbits(fired, axis=-1, bitorder="little"),
                counts=np.asarray(counts, dtype=np.uint8), actions=np.uint8(action), edit_current=trace["edit_current"])
            if prediction:
                for key in EXTRA_FLOAT: values[key] = trace[key]
                for key in EXTRA_MASK: values[key+"_packed"] = np.packbits(trace[key], axis=-1, bitorder="little")
            if spec is not None:
                previous = np.concatenate((np.zeros((1, 128)), fired[:-1].astype(float)), axis=0)
                edge_weight = np.full(20, w[spec["output"], spec["target"]]) if current_schedule is None else current_schedule[:, spec["output"], spec["target"]]
                values.update(selected_output_current=trace["dense_synaptic"][:, spec["output"]],
                    selected_direct_current=edge_weight*previous[:, spec["target"]])
                if wi == spec["anchor_window"]:
                    event = [dict(tick=t, target=j, source=i, delta_weight=float(value-w[j, i]),
                                  previous_spike=bool(previous[t, i]), signed_current=float((value-w[j, i])*previous[t, i]))
                             for t, j, i, value in changes]
                    if role in ("R", "RB"):
                        t, j, i = spec["tick"], spec["target"], spec["source"]
                        restored = dict(tick=t, target=j, source=i, previous_spike=bool(previous[t, i]),
                                        signed_current=float(w[j, i]*previous[t, i]))
            if env is not None:
                before, clock = np.array(env.unwrapped.state, copy=True), env._elapsed_steps
                observation, reward, terminated, truncated, _ = env.step(int(action))
                after = np.array(env.unwrapped.state, copy=True)
                values.update(environment_states=before, environment_state_after=after,
                    next_observations=observation.copy(), elapsed_steps=np.int64(clock), rewards=np.float64(reward),
                    terminated=np.bool_(terminated), truncated=np.bool_(truncated),
                    cart_margin=np.float64(1-abs(after[0])/2.4), pole_margin=np.float64(1-abs(after[2])/(12*np.pi/180)),
                    cart_outward_speed=np.float64(np.sign(after[0])*after[1]),
                    pole_outward_speed=np.float64(np.sign(after[2])*after[3]))
            for key, value in values.items(): rows.setdefault(key, []).append(np.array(value, copy=True))
            if heartbeat and wi % 25 == 0: heartbeat(wi+1)
            if env is not None and (terminated or truncated): break
    finally:
        if env is not None: env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    result = metrics(data, mode)
    result.update(seconds=time.perf_counter()-started, nominal_edge_ticks=len(changes),
        nominal_abs_current_budget=float(sum(abs(value-w[j, i]) for t, j, i, value in changes)),
        reached_edge_ticks=len(event) if event is not None else 0,
        nonzero_edge_ticks=sum(e["previous_spike"] for e in event) if event is not None else 0,
        realized_abs_current_budget=float(abs(data["edit_current"]).sum()), actual_edit_events=event or [],
        first_restored_event=restored, realized_restored_abs_current=abs(restored["signed_current"]) if restored else 0.)
    return data, result
