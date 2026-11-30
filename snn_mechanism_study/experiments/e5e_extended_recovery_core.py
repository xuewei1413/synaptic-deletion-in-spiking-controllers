"""Parameterized extension of the frozen planner and inverse controller."""

from copy import copy, deepcopy

import numpy as np

from .e5e_action_recoverability import restore, transition, value_matrix
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import native_window
from .e5e_safe_action_closed_loop import choose


ASSIST = 256
HORIZON = 512


def plan_actions(snapshot, forced, width, horizon=ASSIST):
    env, _ = restore(snapshot)
    elapsed = env._elapsed_steps
    params = snapshot["parameters"]
    xlim, tlim = params["x_threshold"], params["theta_threshold_radians"]
    states = np.asarray([snapshot["state"]])
    paths = [0]
    margins = np.asarray([min(1 - abs(states[0, 0]) / xlim, 1 - abs(states[0, 2]) / tlim)])
    counts, pruned, expanded = [], 0, 0
    try:
        matrix = value_matrix(env, elapsed)
        for step in range(horizon):
            ns, npth, nm = [], [], []
            options = (forced[step],) if step in forced else (0, 1)
            for state, path, margin in zip(states, paths, margins):
                for a in options:
                    nxt, ended = transition(env, state, a, elapsed + step)
                    expanded += 1
                    if ended:
                        continue
                    ns.append(nxt)
                    npth.append((path << 1) | a)
                    nm.append(min(margin, 1 - abs(nxt[0]) / xlim, 1 - abs(nxt[2]) / tlim))
            counts.append(len(ns))
            if not ns:
                return {"found": False, "width": width, "expanded_transitions": expanded,
                        "pruned": pruned, "survivors_before_pruning": counts,
                        "maximum_safe_steps": step, "exhaustive": pruned == 0}
            states, paths, margins = np.asarray(ns), npth, np.asarray(nm)
            if len(states) > width:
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
                paths = [paths[i] for i in kept]
        value = np.einsum("bi,ij,bj->b", states, matrix, states)
        index = min(range(len(paths)), key=lambda i: (-margins[i], value[i], paths[i]))
        actions = [(paths[index] >> (horizon - 1 - i)) & 1 for i in range(horizon)]
        return {"found": True, "width": width, "expanded_transitions": expanded,
                "pruned": pruned, "survivors_before_pruning": counts, "maximum_safe_steps": horizon,
                "minimum_normalized_margin": float(margins[index]), "final_state": states[index].tolist(),
                "actions": actions}
    finally:
        env.close()


def branch(ctx, reference, inverse, native):
    env, obs = deepcopy(ctx["env"]), ctx["obs"]
    actor, prior, state = copy(ctx["actor"]), ctx["prior"], ctx["native_v"].copy()
    curves, ledger = {}, []
    count, amplitude = 0, 0.
    try:
        for i in range(HORIZON):
            desired = reference[i] if reference is not None and i < ASSIST else None
            enabled = inverse and desired is not None and i not in ctx["forced"] and i < ASSIST
            before, observation = state.copy(), obs.copy()
            pulse, actor, prior, decision = choose(actor, prior, ctx["args"], obs, desired, enabled)
            if pulse:
                count += 1
                amplitude += abs(pulse.delta)
            if native:
                a, counts, trace, state = native_window(
                    state, ctx["args"][1], ctx["args"][3].encode(obs) / 5., pulse)
                spikes = trace["dense_spikes"][:, -2:]
            else:
                a = decision["predicted_action"]
                counts, trace = np.r_[np.zeros(126), decision["predicted_counts"]], prior
                state, spikes = actor.state(), prior["dense_spikes"][:, -2:]
            delivered = ctx["forced"].get(i, a)
            obs, _, failed, truncated, _ = env.step(delivered)
            decision.update(window=i, forced_preparation=i in ctx["forced"],
                            actual_controller_action=int(a), delivered_action=int(delivered),
                            reference_match=int(delivered) == desired if desired is not None else None,
                            actual_counts=counts[-2:].astype(int).tolist(),
                            action_exact=int(a) == decision["predicted_action"],
                            output_counts_exact=counts[-2:].astype(int).tolist() == decision["predicted_counts"],
                            output_spikes_exact=bool(np.array_equal(spikes, decision["predicted_output_spikes"])))
            ledger.append(decision)
            values = {"observations": observation, "start_v": before, "post_v": state.copy(),
                      "actions": delivered, "controller_actions": a, "output_counts": counts[-2:],
                      "output_spikes": spikes, "injection": trace["voltage_injection"],
                      "environment_states": np.asarray(env.unwrapped.state).copy(),
                      "terminated": failed, "truncated": truncated}
            for k, v in values.items():
                curves.setdefault(k, []).append(v)
            if failed or truncated:
                break
        curves = {k: np.asarray(v) for k, v in curves.items()}
        end = len(ledger)
        assist_end = min(end, ASSIST)
        assist_failed = bool(curves["terminated"][:assist_end].any())
        assist_metrics = endpoint(curves["environment_states"][:assist_end], assist_failed,
                                  ctx["args"][-1]["parameters"])
        metrics = endpoint(curves["environment_states"], bool(curves["terminated"][-1]),
                           ctx["args"][-1]["parameters"])
        metrics.update(reference_available=reference is not None, assistance=assist_metrics,
                       assistance_survived=end >= ASSIST and not assist_failed,
                       withdrawal_steps=max(0, end - ASSIST),
                       withdrawal_outcome=("not_reached" if end <= ASSIST else
                                           "failed" if metrics["failed"] else "observation_limit"),
                       pulse_count=count, total_amplitude=amplitude,
                       candidates_evaluated=sum(len(r["candidates"]) for r in ledger),
                       first_reference_mismatch=next((r["window"] for r in ledger if r["reference_match"] is False), None),
                       first_prediction_action_error=next((r["window"] for r in ledger if not r["action_exact"]), None),
                       all_output_counts_exact=all(r["output_counts_exact"] for r in ledger),
                       all_output_spikes_exact=all(r["output_spikes_exact"] for r in ledger),
                       state_continuity_exact=bool(np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])))
        return {"metrics": metrics, "ledger": ledger}, curves
    finally:
        env.close()
