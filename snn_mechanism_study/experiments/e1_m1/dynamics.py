"""Task recording with the original arithmetic and pre-output features."""

from .common import np, gym, UnifiedSNNController, ControllerProtocol, digest


def group_means(values, sc):
    groups = [sc.excitatory_mask, sc.inhibitory_mask]
    groups += [sc.module_labels == i for i in range(4)]
    return np.array([values[g].mean() for g in groups])


def features(obs, encoder, v, previous_counts, filters, sc):
    return np.concatenate((encoder.encode(obs), previous_counts[-2:], v[-2:], group_means(v, sc),
                           filters[0, -2:], group_means(filters[0], sc),
                           filters[1, -2:], group_means(filters[1], sc)))


FEATURE_SETS = {
    "input": list(range(8)),
    "previous_readout": list(range(10)),
    "output_state": list(range(12)) + [18, 19, 26, 27],
    "hidden_state": list(range(8)) + list(range(12, 18)) + list(range(20, 26)) + list(range(28, 34)),
    "joint_state": list(range(34)),
}


def window(w, encoder, v, obs, record=False, filters=None):
    v = np.array(v, dtype=np.float64, copy=True)
    spikes = np.zeros(128)
    counts = np.zeros(128)
    drive = encoder.encode(obs)
    history = {key: [] for key in ("v_pre", "v_post", "synaptic", "spikes")} if record else None
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))
    for _ in range(20):
        v *= 0.8
        synaptic = w @ spikes if spikes.any() else np.zeros(128)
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
    return int(np.argmax(counts[-2:])), counts, v, trace


def record_episode(adjacency, sc, encoder, seed):
    ctrl = UnifiedSNNController(sc, adjacency, encoder, ControllerProtocol())
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    v, previous, filters = np.zeros(128), np.zeros(128), np.zeros((2, 128))
    rows = {key: [] for key in ("observations", "next_observations", "start_v", "features", "counts", "actions", "rewards", "terminated", "truncated", "environment_states", "environment_state_after", "elapsed_steps", "v_pre", "v_post", "synaptic", "spikes")}
    rng_states = []
    try:
        for _ in range(500):
            rows["observations"].append(obs.copy())
            rows["start_v"].append(v.copy())
            rows["features"].append(features(obs, encoder, v, previous, filters, sc))
            rows["environment_states"].append(np.asarray(env.unwrapped.state).copy())
            rows["elapsed_steps"].append(env._elapsed_steps)
            rng_states.append(env.unwrapped.np_random.bit_generator.state)
            action, count, v, trace = window(ctrl.W, encoder, v, obs, True, filters)
            ref_action, ref_count, ref_spikes = ctrl.forward(obs, return_trace=True)
            if action != ref_action or not np.array_equal(count, ref_count) or not np.array_equal(trace["spikes"], ref_spikes) or not np.array_equal(v, ctrl.v):
                raise AssertionError("Recorded arithmetic differs from original controller")
            obs, reward, terminated, truncated, _ = env.step(action)
            for key, value in (("actions", action), ("counts", count), ("rewards", reward), ("terminated", terminated), ("truncated", truncated), ("next_observations", obs.copy()), ("environment_state_after", np.asarray(env.unwrapped.state).copy())):
                rows[key].append(value)
            for key, value in trace.items():
                rows[key].append(value)
            previous = count
            if terminated or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(x) for k, x in rows.items()}, {
        "episode_seed": seed, "return": float(sum(rows["rewards"])), "steps": len(rows["actions"]),
        "original_controller_bit_identical": True, "environment_rng_before": rng_states,
        "steps_beyond_terminated_before": None, "feature_information_time": "window start, before current output",
        "adjacency_sha256": digest(adjacency.astype(np.uint8).tobytes()),
        "encoder_stats_hash": encoder.stats_hash(), "scaffold_type_hash": sc.type_hash(),
    }


def history_probes(adjacency, sc, encoder, arrays, index=20, windows=6):
    if len(arrays["actions"]) <= index:
        return {}, {"available": False, "reason": "Episode shorter than fixed anchor", "decision_index": index}
    ctrl = UnifiedSNNController(sc, adjacency, encoder, ControllerProtocol())
    initial = arrays["start_v"][index]
    obs = arrays["observations"][index]
    outputs = {}
    for name in ("intact", "reset_all", "reset_hidden", "reset_output"):
        v = initial.copy()
        if name == "reset_all": v[:] = 0
        if name == "reset_hidden": v[8:-2] = 0
        if name == "reset_output": v[-2:] = 0
        outputs[name + "_initial_v"] = v.copy()
        counts, actions, states = [], [], []
        for _ in range(windows):
            action, count, v, _ = window(ctrl.W, encoder, v, obs)
            counts.append(count)
            actions.append(action)
            states.append(v)
        outputs[name + "_counts"] = np.asarray(counts)
        outputs[name + "_actions"] = np.asarray(actions)
        outputs[name + "_final_v"] = np.asarray(states)
    outputs["fixed_observation"] = obs
    if "counts" in arrays and not np.array_equal(outputs["intact_counts"][0], arrays["counts"][index]):
        raise AssertionError("Unmodified probe does not reproduce the recorded first window")
    return outputs, {"available": True, "decision_index": index, "windows": windows,
                     "input_policy": "Current observation held constant; no environment feedback"}
