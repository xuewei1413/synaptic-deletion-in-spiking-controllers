"""Pre-leak output increments; all other native update arithmetic is unchanged."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e2_m1.dynamics import phase_states, trace_hashes, TRACE_FIELDS
from snn_mechanism_study.experiments.e2_m1.environment import clone
from .design import operation


def directed_window(weights, encoder, voltage, observation, op, record=True, filters=None):
    if op != operation(op["phase"], op["length"], op["direction"], op["sign"], op["amplitude"]):
        raise ValueError("Operation differs from registered arithmetic")
    v = np.array(voltage, dtype=np.float64, copy=True)
    spikes, counts = np.zeros(len(v)), np.zeros(len(v))
    drive = encoder.encode(observation)
    history = {key: [] for key in TRACE_FIELDS} if record else None
    events = {key: [] for key in ("tick", "before", "nominal_delta", "actual_delta", "after", "after_leak")}
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))
    for tick in range(1, 21):
        injected = tick in op["injection_ticks_1based"]
        if injected:
            before = v.copy()
            nominal = np.zeros(len(v))
            nominal[-2:] = op["delta_output"]
            if not op["is_sham"]:
                v[-2:] += nominal[-2:]
            for key, value in (("tick", tick), ("before", before), ("nominal_delta", nominal),
                               ("actual_delta", v - before), ("after", v.copy())):
                events[key].append(value)
        v *= 0.8
        if injected:
            events["after_leak"].append(v.copy())
        synaptic = weights @ spikes if spikes.any() else np.zeros(len(v))
        v += synaptic
        v[:8] += drive * 1.0 / 5.0
        fired = v >= 0.4
        if record:
            history["v_pre"].append(v.copy())
            history["synaptic"].append(synaptic)
        spikes = fired.astype(np.float64)
        v[fired] = 0.0
        counts += spikes
        if filters is not None:
            filters[:] = decay[:, None] * filters + (1 - decay[:, None]) * spikes
        if record:
            history["v_post"].append(v.copy())
            history["spikes"].append(fired)
    trace = None if history is None else {k: np.asarray(x) for k, x in history.items()}
    return int(np.argmax(counts[-2:])), counts, v, trace, {k: np.asarray(x) for k, x in events.items()}


def simulate(weights, encoder, sc, snapshot, initial, mode, op, replay_inputs=None, record=True):
    if mode not in ("fixed_input", "closed_loop") or weights.shape != (128, 128) or not np.isfinite(weights).all():
        raise ValueError("Invalid branch mode or weights")
    if np.any(weights[:, -2:] != 0):
        raise ValueError("E3-A requires no output feedback")
    if np.any(initial["previous_spikes"]) or np.any(initial["window_counts"]):
        raise ValueError("Native boundary state required")
    if mode == "fixed_input":
        if replay_inputs is None or np.asarray(replay_inputs).shape != (6, 4):
            raise ValueError("Exactly six fixed observations required")
    elif replay_inputs is not None:
        raise ValueError("Closed loop cannot consume future reference observations")
    v, previous_count, rates = (initial[key].copy() for key in ("v", "previous_counts", "filters"))
    env, observation = (None, None) if mode == "fixed_input" else clone(snapshot)
    clock = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    n = 6 if mode == "fixed_input" else 500 - clock
    rows = {key: [] for key in ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters")}
    env_rows = {key: [] for key in ("next_observations", "environment_states", "environment_state_after", "elapsed_steps", "rewards", "terminated", "truncated")}
    dense = {key: [] for key in (*TRACE_FIELDS, "counts_after")}
    phases = {key: [] for key in ("v", "previous_spikes", "prefix_counts", "filters", "features")}
    fingerprints, rng_before, injections = [], [], None
    ending = {"environment_advanced": mode == "closed_loop", "steps_beyond_terminated": None,
              "environment_rng_end": None, "elapsed_steps_end": clock}
    try:
        for j in range(n):
            obs = np.asarray(replay_inputs[j]).copy() if env is None else observation.copy()
            rows["observations"].append(obs)
            rows["start_v"].append(v.copy())
            if env is not None:
                env_rows["environment_states"].append(np.asarray(env.unwrapped.state).copy())
                env_rows["elapsed_steps"].append(env._elapsed_steps)
                rng_before.append(env.unwrapped.np_random.bit_generator.state)
            start_v, start_rates = v.copy(), rates.copy()
            if j == 0:
                action, count, v, trace, injections = directed_window(weights, encoder, v, obs, op, record, rates)
            else:
                action, count, v, trace = window(weights, encoder, v, obs, record=record, filters=rates)
            for key, value in (("actions", action), ("counts", count), ("window_final_v", v), ("window_final_filters", rates)):
                rows[key].append(np.array(value, copy=True))
            if record:
                state, checked_rates = phase_states(obs, encoder, start_v, previous_count, start_rates, trace, sc)
                np.testing.assert_array_equal(checked_rates, rates)
                for key in phases:
                    phases[key].append(state[key])
                fingerprints.append(trace_hashes(trace))
                if env is None or j < 100:
                    for key in TRACE_FIELDS:
                        dense[key].append(trace[key])
                    dense["counts_after"].append(np.cumsum(trace["spikes"], axis=0).astype(np.uint8))
            previous_count = count
            if env is not None:
                observation, reward, terminated, truncated, _ = env.step(action)
                for key, value in (("next_observations", observation.copy()), ("environment_state_after", np.asarray(env.unwrapped.state).copy()),
                                   ("rewards", reward), ("terminated", terminated), ("truncated", truncated)):
                    env_rows[key].append(value)
                if terminated or truncated:
                    break
        if env is not None:
            ending.update(steps_beyond_terminated=env.unwrapped.steps_beyond_terminated,
                          environment_rng_end=env.unwrapped.np_random.bit_generator.state, elapsed_steps_end=env._elapsed_steps)
    finally:
        if env is not None:
            env.close()
    data = {key: np.asarray(value) for key, value in rows.items()}
    if mode == "closed_loop":
        data.update({key: np.asarray(value) for key, value in env_rows.items()})
    if record:
        data.update({"dense_" + key: np.asarray(value) for key, value in dense.items()})
        data.update({"phase_" + key: np.asarray(value) for key, value in phases.items()})
        data["trace_sha256"] = np.asarray(fingerprints)
    data.update({"injection_" + key: value for key, value in injections.items()})
    ending.update(windows=len(data["actions"]), dense_windows=len(dense["spikes"]), recorded=record,
                  environment_rng_before=rng_before, y100=float(data["rewards"][:100].sum() / 100) if env_rows["rewards"] else None,
                  remaining_reward=float(data["rewards"].sum()) if env_rows["rewards"] else None)
    return data, ending
