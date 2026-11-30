"""Two-path joint-state planning with frozen one-window inverse operations."""

from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

from .e5e_action_recoverability import value_matrix
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import native_window
from .e5e_safe_action_closed_loop import choose


ASSIST, HORIZON, WIDTH = 256, 512, 2


def survival_score(metrics):
    return (not metrics["failed"] and metrics["steps"] >= HORIZON, metrics["steps"])


def beneficial(proposal, baseline):
    return survival_score(proposal) > survival_score(baseline)


def normalized_margin(state, params):
    return min(1 - abs(state[0]) / params["x_threshold"],
               1 - abs(state[2]) / params["theta_threshold_radians"])


@dataclass
class Node:
    env: object
    obs: np.ndarray
    actor: object
    prior: object
    records: list
    ledger: list
    margin: float
    amplitude: float
    failed: bool = False
    truncated: bool = False


def advance(node, ctx, window, pulse, actor, prior, decision):
    env = deepcopy(node.env)
    action = decision["predicted_action"]
    delivered = ctx["forced"].get(window, action)
    obs, _, failed, truncated, _ = env.step(delivered)
    d = {**decision, "window": window, "forced_preparation": window in ctx["forced"],
         "actual_controller_action": action, "delivered_action": delivered,
         "action_exact": True, "output_counts_exact": True, "output_spikes_exact": True}
    record = {"observations": node.obs.copy(), "start_v": node.actor.state(), "post_v": actor.state(),
              "actions": delivered, "controller_actions": action, "output_counts": np.asarray(d["predicted_counts"]),
              "output_spikes": prior["dense_spikes"][:, -2:], "injection": prior["voltage_injection"],
              "environment_states": np.asarray(env.unwrapped.state).copy(),
              "terminated": failed, "truncated": truncated}
    margin = min(node.margin, normalized_margin(record["environment_states"], ctx["args"][-1]["parameters"]))
    return Node(env, obs, actor, prior, node.records + [record], node.ledger + [d], margin,
                node.amplitude + (abs(pulse.delta) if pulse else 0.), bool(failed), bool(truncated))


def pack(records, ledger, ctx):
    curves = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    params = ctx["args"][-1]["parameters"]
    end = len(records)
    assist_end = min(end, ASSIST)
    assist_failed = bool(curves["terminated"][:assist_end].any())
    assist = endpoint(curves["environment_states"][:assist_end], assist_failed, params)
    metrics = endpoint(curves["environment_states"], bool(curves["terminated"][-1]), params)
    metrics.update(assistance=assist, assistance_survived=end >= ASSIST and not assist_failed,
                   withdrawal_steps=max(0, end - ASSIST),
                   withdrawal_outcome=("not_reached" if end <= ASSIST else
                                       "failed" if metrics["failed"] else "observation_limit"),
                   pulse_count=sum(d["pulse"] is not None for d in ledger),
                   total_amplitude=sum(abs(d["pulse"]["delta"]) for d in ledger if d["pulse"]),
                   candidates_evaluated=sum(len(d["candidates"]) for d in ledger),
                   first_prediction_action_error=next((d["window"] for d in ledger if not d["action_exact"]), None),
                   all_output_counts_exact=all(d["output_counts_exact"] for d in ledger),
                   all_output_spikes_exact=all(d["output_spikes_exact"] for d in ledger),
                   state_continuity_exact=bool(np.array_equal(curves["post_v"][:-1], curves["start_v"][1:])))
    return {"metrics": metrics, "ledger": ledger}, curves


def terminal_key(report, curves, ctx):
    m = report["metrics"]
    margin = min(normalized_margin(x, ctx["args"][-1]["parameters"]) for x in curves["environment_states"])
    return (*survival_score(m), -m["total_amplitude"], margin)


def plan(ctx, progress=None, assist=ASSIST, horizon=HORIZON):
    assert 0 < assist <= ASSIST and assist <= horizon <= HORIZON
    score_env = deepcopy(ctx["env"])
    try:
        matrix = value_matrix(score_env, score_env._elapsed_steps)
    finally:
        score_env.close()
    node = Node(deepcopy(ctx["env"]), ctx["obs"], copy(ctx["actor"]), ctx["prior"], [], [],
                normalized_margin(ctx["env"].unwrapped.state, ctx["args"][-1]["parameters"]), 0.)
    beam, failures, statistics = [node], [], []
    try:
        for window in range(assist):
            children, queried, unavailable = [], 0, 0
            for parent in beam:
                pulse, actor, prior, decision = choose(parent.actor, parent.prior, ctx["args"], parent.obs, None, False)
                outcomes = [(pulse, actor, prior, decision)]
                if window not in ctx["forced"]:
                    desired = 1 - decision["predicted_action"]
                    op = choose(parent.actor, parent.prior, ctx["args"], parent.obs, desired, True)
                    queried += len(op[3]["candidates"])
                    if op[0] is not None and op[3]["predicted_action"] == desired:
                        outcomes.append(op)
                    else:
                        unavailable += 1
                for pulse, actor, prior, d in outcomes:
                    child = advance(parent, ctx, window, pulse, actor, prior, d)
                    if child.failed or child.truncated:
                        report, curves = pack(child.records, child.ledger, ctx)
                        failures.append((report, curves))
                        failures = sorted(failures, key=lambda x: terminal_key(*x, ctx), reverse=True)[:2]
                        child.env.close()
                    else:
                        children.append(child)
                parent.env.close()
            beam = []
            statistics.append({"window": window, "live_extensions": len(children),
                               "candidate_queries": queried, "unavailable_opposite_actions": unavailable})
            children.sort(key=lambda n: (float(np.asarray(n.env.unwrapped.state) @ matrix @ np.asarray(n.env.unwrapped.state)),
                                         -n.margin, n.amplitude))
            beam = children[:WIDTH]
            for discarded in children[WIDTH:]:
                discarded.env.close()
            if progress and (window % 16 == 0 or not beam):
                progress(window + 1, len(beam), sum(s["candidate_queries"] for s in statistics))
            if not beam:
                break
        terminals = []
        if beam:
            for leaf in beam:
                while len(leaf.records) < horizon:
                    i = len(leaf.records)
                    op = choose(leaf.actor, leaf.prior, ctx["args"], leaf.obs, None, False)
                    nxt = advance(leaf, ctx, i, *op)
                    leaf.env.close()
                    leaf = nxt
                    if leaf.failed or leaf.truncated:
                        break
                terminals.append(pack(leaf.records, leaf.ledger, ctx))
                leaf.env.close()
            beam = []
        else:
            terminals = failures
        assert terminals
        best_report, best_curves = max(terminals, key=lambda x: terminal_key(*x, ctx))
        best_report["search"] = {"width": WIDTH, "assistance_planned": assist, "horizon": horizon,
                                 "statistics": statistics, "terminal_count": len(terminals),
                                 "candidate_queries": sum(s["candidate_queries"] for s in statistics),
                                 "note": "bounded feasible action representatives, not exhaustive neural controllability"}
        return best_report, best_curves
    finally:
        for n in beam:
            n.env.close()


def native_branch(ctx, target_actions):
    env, obs = deepcopy(ctx["env"]), ctx["obs"]
    actor, prior, native = copy(ctx["actor"]), ctx["prior"], ctx["native_v"].copy()
    records, ledger = [], []
    try:
        for i in range(HORIZON):
            desired = int(target_actions[i]) if i < min(ASSIST, len(target_actions)) else None
            enabled = desired is not None and i < ASSIST and i not in ctx["forced"]
            pulse, actor, prior, d = choose(actor, prior, ctx["args"], obs, desired, enabled)
            before, observation = native.copy(), obs.copy()
            action, counts, trace, native = native_window(
                native, ctx["args"][1], ctx["args"][3].encode(obs) / 5., pulse)
            delivered = ctx["forced"].get(i, action)
            obs, _, failed, truncated, _ = env.step(delivered)
            d.update(window=i, forced_preparation=i in ctx["forced"], actual_controller_action=action,
                     delivered_action=delivered, action_exact=action == d["predicted_action"],
                     output_counts_exact=counts[-2:].astype(int).tolist() == d["predicted_counts"],
                     output_spikes_exact=bool(np.array_equal(trace["dense_spikes"][:, -2:], d["predicted_output_spikes"])))
            ledger.append(d)
            records.append({"observations": observation, "start_v": before, "post_v": native.copy(),
                            "actions": delivered, "controller_actions": action, "output_counts": counts[-2:],
                            "output_spikes": trace["dense_spikes"][:, -2:], "injection": trace["voltage_injection"],
                            "environment_states": np.asarray(env.unwrapped.state).copy(),
                            "terminated": failed, "truncated": truncated})
            if failed or truncated:
                break
        return pack(records, ledger, ctx)
    finally:
        env.close()
