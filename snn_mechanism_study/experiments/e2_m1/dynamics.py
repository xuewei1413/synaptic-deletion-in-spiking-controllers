"""Native neural windows and autonomous branches, with no future-reference input."""

from snn_mechanism_study.experiments.e1_m1.common import np, digest
from snn_mechanism_study.experiments.e1_m1.dynamics import window, features, group_means
from .environment import clone

PHASES = (1, 5, 15)
TRACE_FIELDS = ("v_pre", "v_post", "synaptic", "spikes")


def phase_states(obs, encoder, initial_v, previous_counts, initial_filters, trace, sc):
    v, previous, count = initial_v.copy(), np.zeros(128), np.zeros(128)
    rates = initial_filters.copy()
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))[:, None]
    result = {key: [] for key in ("v", "previous_spikes", "prefix_counts", "filters", "features")}
    for tick in range(20):
        if tick + 1 in PHASES:
            x = np.concatenate((features(obs, encoder, v, previous_counts, rates, sc),
                                v[:8], count[-2:], previous[:8], group_means(previous, sc), previous[-2:]))
            for key, value in (("v", v), ("previous_spikes", previous.astype(bool)),
                               ("prefix_counts", count.astype(np.uint8)), ("filters", rates), ("features", x)):
                result[key].append(value.copy())
        previous = trace["spikes"][tick].astype(float)
        v = trace["v_post"][tick]
        count += previous
        rates = decay * rates + (1 - decay) * previous
    return {key: np.asarray(value) for key, value in result.items()}, rates


def trace_hashes(trace):
    return np.asarray([digest(np.ascontiguousarray(trace[key]).tobytes()) for key in TRACE_FIELDS], dtype="S64")


def simulate(weights, encoder, sc, snapshot, initial, mode, replay_inputs=None, record=True):
    if mode not in ("fixed_input", "closed_loop"):
        raise ValueError("Unregistered branch mode")
    if not np.isfinite(weights).all() or weights.shape != (128, 128):
        raise ValueError("Invalid weight matrix")
    if np.any(initial["previous_spikes"]) or np.any(initial["window_counts"]):
        raise ValueError("Native window boundary was not applied")
    if mode == "fixed_input":
        if replay_inputs is None or np.asarray(replay_inputs).shape != (6, 4):
            raise ValueError("Fixed-input acceptance requires exactly six stimuli")
    elif replay_inputs is not None:
        raise ValueError("Autonomous branches cannot consume a replay sequence")
    v, previous_count, rates = (initial[key].copy() for key in ("v", "previous_counts", "filters"))
    env, observation = (None, None) if mode == "fixed_input" else clone(snapshot)
    before_clock = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    steps = 6 if mode == "fixed_input" else 500 - before_clock
    rows = {key: [] for key in ("observations", "start_v", "counts", "actions", "window_final_v", "window_final_filters")}
    environment_rows = {key: [] for key in ("next_observations", "environment_states", "environment_state_after", "elapsed_steps", "rewards", "terminated", "truncated")}
    dense = {key: [] for key in (*TRACE_FIELDS, "counts_after")}
    phases = {key: [] for key in ("v", "previous_spikes", "prefix_counts", "filters", "features")}
    fingerprints, rng_before = [], []
    ending = {"environment_advanced": mode == "closed_loop", "steps_beyond_terminated": None,
              "environment_rng_end": None, "elapsed_steps_end": before_clock}
    try:
        for j in range(steps):
            obs = np.asarray(replay_inputs[j]).copy() if env is None else observation.copy()
            for key, value in (("observations", obs), ("start_v", v)):
                rows[key].append(value.copy())
            if env is not None:
                environment_rows["environment_states"].append(np.asarray(env.unwrapped.state).copy())
                environment_rows["elapsed_steps"].append(env._elapsed_steps)
                rng_before.append(env.unwrapped.np_random.bit_generator.state)
            start_v, start_rates = v.copy(), rates.copy()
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
                for key, value in (("next_observations", observation.copy()),
                                   ("environment_state_after", np.asarray(env.unwrapped.state).copy()),
                                   ("rewards", reward), ("terminated", terminated), ("truncated", truncated)):
                    environment_rows[key].append(value)
                if terminated or truncated:
                    break
        if env is not None:
            ending.update(steps_beyond_terminated=env.unwrapped.steps_beyond_terminated,
                          environment_rng_end=env.unwrapped.np_random.bit_generator.state,
                          elapsed_steps_end=env._elapsed_steps)
    finally:
        if env is not None:
            env.close()
    data = {key: np.asarray(value) for key, value in rows.items()}
    if mode == "closed_loop":
        data.update({key: np.asarray(value) for key, value in environment_rows.items()})
    if record:
        data.update({"dense_" + key: np.asarray(value) for key, value in dense.items()})
        data.update({"phase_" + key: np.asarray(value) for key, value in phases.items()})
        data["trace_sha256"] = np.asarray(fingerprints)
    ending.update(windows=len(data["actions"]), dense_windows=len(dense["spikes"]),
                  recorded=record, environment_rng_before=rng_before,
                  y100=float(data["rewards"][:100].sum() / 100) if mode == "closed_loop" else None,
                  remaining_reward=float(data["rewards"].sum()) if mode == "closed_loop" else None)
    return data, ending
