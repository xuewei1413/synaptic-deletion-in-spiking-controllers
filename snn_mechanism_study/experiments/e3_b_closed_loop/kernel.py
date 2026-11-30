"""Advance an independent CartPole solely with this branch's own actions."""

from copy import deepcopy
from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e2_m1.environment import clone
from snn_mechanism_study.experiments.e3_b_pilot.kernel import directed_window
from snn_mechanism_study.experiments.e3_b_pilot.design import validate_operation


def simulate(weights, encoder, snapshot, initial, op):
    validate_operation(op)
    if weights.shape != (128,128) or np.any(np.diag(weights)) or np.any(weights[:,-2:]):
        raise ValueError("Native M1 topology required")
    if np.any(initial["previous_spikes"]) or np.any(initial["window_counts"]):
        raise ValueError("Native window boundary required")
    v, rates = initial["v"].copy(), initial["filters"].copy()
    env, obs = clone(snapshot)
    clock = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    rows = {k: [] for k in ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters",
            "next_observations", "environment_states", "environment_state_after", "elapsed_steps", "rewards", "terminated", "truncated")}
    dense = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes", "counts_after")}
    rng_before, events = [], None
    try:
        for wi in range(500-clock):
            rows["observations"].append(obs.copy())
            rows["environment_states"].append(np.asarray(env.unwrapped.state).copy())
            rows["elapsed_steps"].append(env._elapsed_steps)
            rows["start_v"].append(v.copy())
            rng_before.append(deepcopy(env.unwrapped.np_random.bit_generator.state))
            if wi == 0:
                action, count, v, trace, events = directed_window(weights, encoder, v, obs, op, rates)
            else:
                action, count, v, trace = window(weights, encoder, v, obs, True, rates)
            for key,value in (("counts",count),("actions",action),("window_final_v",v),("window_final_filters",rates)):
                rows[key].append(np.array(value,copy=True))
            for key,value in trace.items():
                dense[key].append(value)
            dense["counts_after"].append(np.cumsum(trace["spikes"],axis=0).astype(np.uint8))
            obs, reward, terminated, truncated, _ = env.step(action)
            for key,value in (("next_observations",obs.copy()),("environment_state_after",np.asarray(env.unwrapped.state).copy()),
                              ("rewards",reward),("terminated",terminated),("truncated",truncated)):
                rows[key].append(value)
            if terminated or truncated:
                break
        ending = {"environment_advanced": True, "windows":len(rows["actions"]), "initial_elapsed_steps":clock,
                  "elapsed_steps_end":env._elapsed_steps, "steps_beyond_terminated":env.unwrapped.steps_beyond_terminated,
                  "environment_rng_before":rng_before, "environment_rng_end":deepcopy(env.unwrapped.np_random.bit_generator.state)}
    finally:
        env.close()
    result = {k:np.asarray(v) for k,v in rows.items()}
    result.update({"dense_"+k:np.asarray(v) for k,v in dense.items()})
    result.update({"injection_"+k:v for k,v in events.items()})
    return result, ending
