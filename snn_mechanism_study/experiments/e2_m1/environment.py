"""Explicit, version-locked CartPole snapshots with independent RNG objects."""

from copy import deepcopy

from snn_mechanism_study.experiments.e1_m1.common import np, gym

WRAPPERS = {
    "TimeLimit": ("_max_episode_steps", "_elapsed_steps"),
    "OrderEnforcing": ("_has_reset", "_disable_render_order_enforcing"),
    "PassiveEnvChecker": ("checked_reset", "checked_step", "checked_render", "close_called"),
}
PARAMETERS = (
    "gravity", "masscart", "masspole", "total_mass", "length", "polemass_length",
    "force_mag", "tau", "kinematics_integrator", "theta_threshold_radians", "x_threshold",
    "_sutton_barto_reward", "render_mode",
)


def wrappers(env):
    result = []
    while isinstance(env, gym.Wrapper):
        name = type(env).__name__
        if name not in WRAPPERS or type(env).__module__ != "gymnasium.wrappers.common":
            raise ValueError("Unsupported environment wrapper: " + name)
        result.append(env)
        env = env.env
    if type(env).__name__ != "CartPoleEnv" or type(env).__module__ != "gymnasium.envs.classic_control.cartpole":
        raise ValueError("Only the registered CartPole implementation is supported")
    return result


def rng_snapshot(owner):
    rng = owner.__dict__.get("_np_random")
    return {"initialized": rng is not None, "state": deepcopy(rng.bit_generator.state) if rng is not None else None}


def restore_rng(owner, value):
    if not value["initialized"]:
        owner._np_random = None
        return
    state = value["state"]
    if state["bit_generator"] != "PCG64":
        raise ValueError("Unregistered bit generator")
    rng = np.random.Generator(np.random.PCG64(0))
    rng.bit_generator.state = deepcopy(state)
    owner._np_random = rng


def capture(env, observation):
    stack, base = wrappers(env), env.unwrapped
    if base.render_mode is not None or base.state is None:
        raise ValueError("Snapshot requires an initialized, non-rendering environment")
    if not stack or type(stack[0]).__name__ != "TimeLimit":
        raise ValueError("Expected the native TimeLimit stack")
    if base.steps_beyond_terminated is not None or stack[0]._elapsed_steps >= stack[0]._max_episode_steps:
        raise ValueError("Cannot branch from an ended episode")
    state = np.asarray(base.state, dtype=np.float64)
    observation = np.asarray(observation)
    if observation.dtype != np.float32 or observation.shape != (4,):
        raise ValueError("Preserve the original float32 observation separately")
    np.testing.assert_array_equal(observation, state.astype(np.float32))
    return {"schema": "E2-CartPole-snapshot-v1", "gymnasium": gym.__version__,
            "parameters": {key: getattr(base, key) for key in PARAMETERS},
            "state": state.tolist(), "observation": observation.tolist(), "observation_dtype": "float32",
            "environment_rng": rng_snapshot(base), "np_random_seed": base._np_random_seed,
            "action_space_rng": rng_snapshot(base.action_space),
            "observation_space_rng": rng_snapshot(base.observation_space),
            "steps_beyond_terminated": base.steps_beyond_terminated,
            "wrappers": [{"class": type(w).__name__, "fields": {key: getattr(w, key) for key in WRAPPERS[type(w).__name__]}} for w in stack]}


def clone(snapshot):
    if snapshot["schema"] != "E2-CartPole-snapshot-v1" or snapshot["gymnasium"] != gym.__version__:
        raise ValueError("Snapshot version mismatch")
    env = gym.make("CartPole-v1")
    try:
        env.reset(seed=0)
        stack, base = wrappers(env), env.unwrapped
        if [type(w).__name__ for w in stack] != [w["class"] for w in snapshot["wrappers"]]:
            raise ValueError("Wrapper stack changed")
        if snapshot["steps_beyond_terminated"] is not None:
            raise ValueError("Ended snapshot is not branchable")
        for key, expected in snapshot["parameters"].items():
            if key not in PARAMETERS or getattr(base, key) != expected:
                raise ValueError("Environment parameter changed: " + key)
        for wrapper, saved in zip(stack, snapshot["wrappers"]):
            if set(saved["fields"]) != set(WRAPPERS[saved["class"]]):
                raise ValueError("Incomplete wrapper snapshot")
            for key, value in saved["fields"].items():
                setattr(wrapper, key, deepcopy(value))
        if not 0 <= stack[0]._elapsed_steps < stack[0]._max_episode_steps or stack[0]._max_episode_steps != 500:
            raise ValueError("Invalid snapshot clock")
        if set(snapshot["parameters"]) != set(PARAMETERS):
            raise ValueError("Incomplete environment parameters")
        base.state = np.asarray(snapshot["state"], dtype=np.float64).copy()
        base.steps_beyond_terminated = None
        restore_rng(base, snapshot["environment_rng"])
        base._np_random_seed = snapshot["np_random_seed"]
        restore_rng(base.action_space, snapshot["action_space_rng"])
        restore_rng(base.observation_space, snapshot["observation_space_rng"])
        obs = np.asarray(snapshot["observation"], dtype=np.float32).copy()
        if capture(env, obs) != snapshot:
            raise AssertionError("Restored snapshot differs")
        return env, obs
    except Exception:
        env.close()
        raise


def reconstruct(arrays, metadata, anchor):
    """Replay only past recorded actions to recover real wrapper state."""
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=metadata["episode_seed"])
    try:
        for j in range(anchor):
            np.testing.assert_array_equal(obs, arrays["observations"][j])
            np.testing.assert_array_equal(env.unwrapped.state, arrays["environment_states"][j])
            obs, reward, terminated, truncated, _ = env.step(int(arrays["actions"][j]))
            np.testing.assert_array_equal(obs, arrays["next_observations"][j])
            if (reward, terminated, truncated) != (arrays["rewards"][j], arrays["terminated"][j], arrays["truncated"][j]):
                raise AssertionError("Original environment prefix differs")
            if terminated or truncated:
                raise ValueError("Anchor follows an ended prefix")
        np.testing.assert_array_equal(obs, arrays["observations"][anchor])
        np.testing.assert_array_equal(env.unwrapped.state, arrays["environment_states"][anchor])
        if env._elapsed_steps != arrays["elapsed_steps"][anchor]:
            raise AssertionError("Source clock differs")
        if env.unwrapped.np_random.bit_generator.state != metadata["environment_rng_before"][anchor]:
            raise AssertionError("Source environment RNG differs")
        return capture(env, obs)
    finally:
        env.close()
