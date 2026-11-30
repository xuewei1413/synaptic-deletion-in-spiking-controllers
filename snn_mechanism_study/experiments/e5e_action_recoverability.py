"""Bounded binary-action feasibility search using the registered Gym dynamics."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from .e0_m1.full_io import run_lock
from .e2_m1.environment import capture, clone
from .e5d_new_parents.storage import arrays, complete, read, receipt, save_unit, sha, write_json
from .e5e_drift_tradeoff import endpoint


HORIZON = 64
WIDTHS = (256, 4096)


def restore(snapshot):
    # The registered clone checks the native 500-step clock before extension.
    native = deepcopy(snapshot)
    native["wrappers"][0]["fields"]["_max_episode_steps"] = 500
    env, obs = clone(native)
    env._max_episode_steps = snapshot["wrappers"][0]["fields"]["_max_episode_steps"]
    assert capture(env, obs) == snapshot
    return env, obs


def transition(env, state, action, elapsed):
    env.unwrapped.state = np.asarray(state, dtype=float).copy()
    env.unwrapped.steps_beyond_terminated = None
    env._elapsed_steps = elapsed
    _, _, failed, truncated, _ = env.step(int(action))
    return np.asarray(env.unwrapped.state).copy(), bool(failed or truncated)


def value_matrix(env, elapsed):
    zero = np.zeros(4)
    eps = 1e-6
    def mean_step(x):
        return (transition(env, x, 0, elapsed)[0] + transition(env, x, 1, elapsed)[0]) / 2
    a = np.column_stack([(mean_step(np.eye(4)[i] * eps) - mean_step(-np.eye(4)[i] * eps)) / (2 * eps)
                         for i in range(4)])
    b = ((transition(env, zero, 1, elapsed)[0] - transition(env, zero, 0, elapsed)[0]) / 2)[:, None]
    return solve_discrete_are(a, b, np.diag([4., 1., 40., 1.]), np.ones((1, 1)))


def search(snapshot, forced, width):
    env, _ = restore(snapshot)
    elapsed = env._elapsed_steps
    params = snapshot["parameters"]
    xlim, tlim = params["x_threshold"], params["theta_threshold_radians"]
    states = np.asarray([snapshot["state"]])
    paths, margins = [0], np.asarray([min(1 - abs(states[0, 0]) / xlim, 1 - abs(states[0, 2]) / tlim)])
    pruned = expansions = 0
    counts = []
    try:
        matrix = value_matrix(env, elapsed)
        for step in range(HORIZON):
            newstates, newpaths, newmargins = [], [], []
            options = (forced[step],) if step in forced else (0, 1)
            for state, path, margin in zip(states, paths, margins):
                for action in options:
                    nxt, ended = transition(env, state, action, elapsed + step)
                    expansions += 1
                    if ended:
                        continue
                    m = min(margin, 1 - abs(nxt[0]) / xlim, 1 - abs(nxt[2]) / tlim)
                    newstates.append(nxt)
                    newpaths.append((path << 1) | action)
                    newmargins.append(m)
            counts.append(len(newstates))
            if not newstates:
                return {"found": False, "width": width, "expanded_transitions": expansions,
                        "pruned": pruned, "survivors_before_pruning": counts, "maximum_safe_steps": step,
                        "exhaustive": pruned == 0}, None
            states = np.asarray(newstates)
            margins = np.asarray(newmargins)
            paths = newpaths
            if len(states) > width:
                # Three fixed ranking views preserve alternatives for both physical boundaries.
                lqr = np.einsum("bi,ij,bj->b", states, matrix, states)
                pole = np.abs(states[:, 2] + .10 * states[:, 3]) / tlim + .05 * lqr
                cart = np.abs(states[:, 0] + .20 * states[:, 1]) / xlim + .02 * lqr
                ranks = [np.argsort(v, kind="stable") for v in (lqr, pole, cart)]
                kept, seen = [], set()
                for i in range(len(states)):
                    for rank in ranks:
                        j = int(rank[i])
                        if j not in seen:
                            seen.add(j)
                            kept.append(j)
                            if len(kept) == width:
                                break
                    if len(kept) == width:
                        break
                pruned += len(states) - width
                states, margins = states[kept], margins[kept]
                paths = [paths[j] for j in kept]
        values = np.einsum("bi,ij,bj->b", states, matrix, states)
        index = min(range(len(paths)), key=lambda i: (-margins[i], values[i], paths[i]))
        actions = [(paths[index] >> (HORIZON - 1 - i)) & 1 for i in range(HORIZON)]
        return {"found": True, "width": width, "expanded_transitions": expansions, "pruned": pruned,
                "survivors_before_pruning": counts, "maximum_safe_steps": HORIZON, "exhaustive": False,
                "minimum_normalized_margin": float(margins[index]), "final_state": states[index].tolist(),
                "actions": actions}, actions
    finally:
        env.close()


def replay(snapshot, actions):
    env, _ = restore(snapshot)
    states, failed = [], False
    try:
        for action in actions:
            _, _, term, trunc, _ = env.step(action)
            states.append(np.asarray(env.unwrapped.state).copy())
            failed = bool(term or trunc)
            if failed:
                break
        return np.asarray(states), failed
    finally:
        env.close()


def run(source, output):
    gate = complete(source / "prediction_gate") / "gate.json"
    prior = read(gate)
    for n, h in prior["plan"]["code"].items():
        assert sha(Path(__file__).with_name(n)) == h
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output):
        plan = {"scope": "known-state binary-action feasibility; not neural intervention or stable recovery",
                "source_gate_sha256": sha(gate), "horizon": HORIZON, "beam_widths": list(WIDTHS),
                "primary": "retain fixed preparation actions",
                "secondary": "release preparation only if neither primary width finds a path",
                "ranking": "union of LQR value and pole/cart projected-state costs, fixed before search",
                "failed_search": "no infeasibility claim when any beam pruning occurred",
                "code_sha256": sha(Path(__file__)),
                "environment_sha256": sha(Path(__file__).parent / "e2_m1/environment.py")}
        old = complete(output / "plan")
        if old:
            assert read(old / "plan.json") == plan
        else:
            assert not (output / "search").exists()
            save_unit(output / "plan", {"plan.json": plan})
        results = []
        for case in prior["results"]:
            name = case["trial"]
            snapshot = case["checkpoint"]
            initial = np.asarray(snapshot["state"])
            assert abs(initial[0]) < snapshot["parameters"]["x_threshold"]
            assert abs(initial[2]) < snapshot["parameters"]["theta_threshold_radians"]
            for arm in ("fixed_preparation", "released_preparation"):
                forced = {int(i): int(a) for i, a in case["forced_actions"].items()} if arm == "fixed_preparation" else {}
                chosen, attempts = None, []
                for width in WIDTHS:
                    dest = output / "search" / name / arm / str(width)
                    unit = complete(dest)
                    if unit:
                        result = read(unit / "result.json")
                    else:
                        result, _ = search(snapshot, forced, width)
                        unit = save_unit(dest, {"result.json": result})
                    result = {**result, "record": receipt(unit, output)}
                    attempts.append(result)
                    print(name, arm, width, result["found"], result["maximum_safe_steps"], flush=True)
                    if result["found"]:
                        chosen = result
                        break
                row = {"trial": name, "arm": arm, "forced_actions": forced, "attempts": attempts, "found": chosen is not None}
                if chosen:
                    assert all(chosen["actions"][i] == a for i, a in forced.items())
                    # Seal the complete sequence before independently replaying it in a fresh environment.
                    dest = output / "action_gate" / name / arm
                    frozen = complete(dest)
                    seal = {"actions": chosen["actions"], "search_record": chosen["record"],
                            "snapshot": snapshot, "forced_actions": forced}
                    if frozen:
                        assert read(frozen / "gate.json") == seal
                    else:
                        save_unit(dest, {"gate.json": seal})
                    predstates, ended = replay(snapshot, chosen["actions"])
                    assert not ended and len(predstates) == HORIZON
                    np.testing.assert_array_equal(predstates[-1], chosen["final_state"])
                    dest = output / "replay" / name / arm
                    unit = complete(dest)
                    if not unit:
                        states, ended = replay(snapshot, chosen["actions"])
                        assert not ended
                        unit = save_unit(dest, {}, {"actions": np.asarray(chosen["actions"]), "states": states})
                    states = arrays(unit)["states"]
                    np.testing.assert_array_equal(states, predstates)
                    row.update(replayed=True, replay_record=receipt(unit, output),
                               endpoint=endpoint(states, False, snapshot["parameters"]),
                               actions=chosen["actions"], final_state=states[-1].tolist())
                results.append(row)
                if chosen:
                    break
        write_json(output / "summary.json", {"plan": plan, "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.output.resolve())
