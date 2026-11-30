"""Warm-state adapter for frozen G3 schedules and one prescribed applied action."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import time
import numpy as np
from .e2_m1.environment import clone
from .final_mechanism_model import ScheduledMemory, _native
from .generalization_g3_core import edits, schedule, common, EXTRA_FLOAT, EXTRA_MASK


def applied_action(role, window, readout, forced):
    if role == "A":
        if forced not in (0, 1):
            raise ValueError("A requires a frozen absolute action")
        return int(forced) if window == 0 else int(readout)
    if forced is not None:
        raise ValueError("Only A may force an action")
    return int(readout)


def baseline(source, offset, mode):
    data = common(source, mode)
    stop = min(offset+20, len(source["actions"])) if mode == "fixed_input" else len(source["actions"])
    out = {k: v[offset:stop].copy() for k, v in data.items()}
    out["executed_actions"] = out["actions"].copy()
    out["action_override"] = np.zeros(len(out["actions"]), bool)
    return out


def rollout(w, snapshot, initial, encoder, spec, role, mode, prediction, replay, forced=None, heartbeat=None):
    if mode not in ("fixed_input", "closed_loop") or (role == "A" and mode != "closed_loop"):
        raise ValueError("Unregistered branch mode")
    t = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if not 80 <= t < 500 or snapshot["wrappers"][0]["fields"]["_max_episode_steps"] != 500:
        raise ValueError("Original late clock required")
    if initial.shape != (128,) or initial.dtype != np.float64 or not np.isfinite(initial).all():
        raise ValueError("Full native float64 warm state required")
    if spec["anchor_window"] != 0 or spec["absolute_window"] != t:
        raise ValueError("Schedule must be relative to the sealed warm checkpoint")
    if mode == "fixed_input" and (replay.dtype != np.float32 or replay.shape != (20, 4)):
        raise ValueError("Exactly twenty sealed native observations required")
    applied_action(role, 0, 0, forced)
    scheduled_role = "N" if role == "A" else role
    changes, matrices = edits(w, spec, scheduled_role), schedule(w, spec, scheduled_role)
    state = initial.copy()
    actor = ScheduledMemory(w, w, state) if prediction else None
    env, obs = clone(snapshot) if mode == "closed_loop" else (None, None)
    rows, actual_events, restored = {}, [], None
    started = time.perf_counter()
    try:
        for wi in range(500-t if env is not None else 20):
            observation = obs.copy() if env is not None else replay[wi].copy()
            drive = encoder.encode(observation)
            z = (observation.astype(float)-encoder.mu)/encoder.sigma
            start_v = actor.state() if actor else state.copy()
            wt = matrices if wi == 0 else None
            if actor:
                action, counts, trace = actor.forward(drive/5., wt)
                final = actor.state()
            else:
                action, counts, state, trace = _native(w, encoder, state, observation, wt)
                final = state.copy()
            executed = applied_action(role, wi, action, forced)
            fired = trace["dense_spikes"]
            previous = np.concatenate((np.zeros((1, 128)), fired[:-1].astype(float)), axis=0)
            edge_weight = np.full(20, w[spec["output"], spec["target"]]) if wt is None else wt[:, spec["output"], spec["target"]]
            values = dict(observations=observation, encoded_drive=drive, preclip_z=z,
                clipped_coordinate_mask=abs(z)>encoder.clip, start_v=start_v, window_final_v=final,
                threshold_pre=trace["dense_v_pre"], spikes_packed=np.packbits(fired, axis=-1, bitorder="little"),
                counts=np.asarray(counts, np.uint8), actions=np.uint8(action), executed_actions=np.uint8(executed),
                action_override=np.bool_(role == "A" and wi == 0), edit_current=trace["edit_current"],
                output_current=trace["dense_synaptic"][:, -2:],
                selected_output_current=trace["dense_synaptic"][:, spec["output"]],
                selected_direct_current=edge_weight*previous[:, spec["target"]])
            if prediction:
                for key in EXTRA_FLOAT:
                    values[key] = trace[key]
                for key in EXTRA_MASK:
                    values[key+"_packed"] = np.packbits(trace[key], axis=-1, bitorder="little")
            if wi == 0:
                actual_events = [dict(tick=at, target=j, source=i, delta_weight=float(value-w[j, i]),
                    previous_spike=bool(previous[at, i]), signed_current=float((value-w[j, i])*previous[at, i]))
                    for at, j, i, value in changes]
                if role in ("R", "RB"):
                    at, j, i = spec["tick"], spec["target"], spec["source"]
                    restored = dict(tick=at, target=j, source=i, previous_spike=bool(previous[at, i]),
                                    signed_current=float(w[j, i]*previous[at, i]))
            if env is not None:
                physical, clock = np.array(env.unwrapped.state, copy=True), env._elapsed_steps
                obs, reward, terminated, truncated, _ = env.step(executed)
                after = np.array(env.unwrapped.state, copy=True)
                values.update(environment_states=physical, environment_state_after=after,
                    next_observations=obs.copy(), elapsed_steps=np.int64(clock), rewards=np.float64(reward),
                    terminated=np.bool_(terminated), truncated=np.bool_(truncated),
                    cart_margin=np.float64(1-abs(after[0])/2.4), pole_margin=np.float64(1-abs(after[2])/(12*np.pi/180)),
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
    data = {k: np.asarray(v) for k, v in rows.items()}
    metrics = dict(steps=len(data["actions"]), start_elapsed_steps=t,
        end_elapsed_steps=t+len(data["actions"]), seconds=time.perf_counter()-started,
        nominal_edge_ticks=len(changes), nominal_abs_current_budget=float(sum(abs(value-w[j, i]) for at, j, i, value in changes)),
        realized_abs_current_budget=float(abs(data["edit_current"]).sum()), actual_edit_events=actual_events,
        first_restored_event=restored, reached_edge_ticks=len(actual_events),
        nonzero_edge_ticks=sum(e["previous_spike"] for e in actual_events),
        physical_action_overrides=int(data["action_override"].sum()))
    return data, metrics
