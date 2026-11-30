"""Frozen automatic models with the unchanged reference inverse policy."""

from copy import deepcopy

import numpy as np

from .e5e_automatic_protection_model import AutomaticMemory
from .e5e_boundary_protection_model import choose
from .e5e_drift_tradeoff import endpoint
from .e5e_repeated import native_window


def rollout(ctx, raw, enc, reference, variant, native):
    env, obs = deepcopy(ctx["env"]), ctx["obs"]
    actor = AutomaticMemory(raw["w0"], raw["wd"], raw["initial_v"], variant)
    state, rows, ledger = raw["initial_v"].copy(), {}, []
    try:
        for i in range(512):
            desired = reference[i] if reference is not None and i < 256 else None
            before, model_before, observation = state.copy(), actor.state(), obs.copy()
            pulse, actor, predicted, d = choose(actor, enc.encode(obs) / 5., desired, desired is not None)
            if native:
                action, counts, trace, state = native_window(state, raw["wd"], enc.encode(obs) / 5., pulse)
            else:
                action, counts, trace, state = d["predicted_action"], predicted["dense_spikes"].sum(axis=0), predicted, actor.state()
            obs, _, failed, truncated, _ = env.step(action)
            d.update(window=i, actual_controller_action=int(action), delivered_action=int(action),
                     actual_counts=counts[-2:].astype(int).tolist(),
                     action_exact=int(action) == d["predicted_action"],
                     output_counts_exact=counts[-2:].astype(int).tolist() == d["predicted_counts"],
                     output_spikes_exact=bool(np.array_equal(trace["dense_spikes"][:, -2:], d["predicted_output_spikes"])),
                     reference_match=(int(action) == desired) if desired is not None else None)
            ledger.append(d)
            values = {"observations": observation, "start_v": before, "post_v": state.copy(),
                "model_start_v": model_before, "model_post_v": actor.state(), "actions": action,
                "controller_actions": action, "output_counts": counts[-2:], "output_spikes": trace["dense_spikes"][:, -2:],
                "injection": trace["voltage_injection"], "model_output_spikes": predicted["dense_spikes"][:, -2:],
                "model_counts": np.asarray(d["predicted_counts"]), "model_v_pre": predicted["dense_v_pre"],
                "model_spikes": predicted["dense_spikes"], "native_v_pre": trace["dense_v_pre"],
                "native_spikes": trace["dense_spikes"], "guard_active_mask": predicted["guard_active_mask"],
                "guard_incoming_mask": predicted["guard_incoming_mask"],
                "environment_states": np.asarray(env.unwrapped.state).copy(), "terminated": failed, "truncated": truncated}
            for k, v in values.items():
                rows.setdefault(k, []).append(np.array(v, copy=True))
            if failed or truncated:
                break
        data = {k: np.asarray(v) for k, v in rows.items()}
        end, params = len(ledger), ctx["checkpoint"]["parameters"]
        assist_end = min(end, 256)
        assist_failed = bool(data["terminated"][:assist_end].any())
        metrics = endpoint(data["environment_states"], bool(data["terminated"][-1]), params)
        metrics.update(assistance=endpoint(data["environment_states"][:assist_end], assist_failed, params),
            assistance_survived=end >= 256 and not assist_failed, withdrawal_steps=max(0, end - 256),
            withdrawal_outcome="not_reached" if end <= 256 else "failed" if metrics["failed"] else "observation_limit",
            pulse_count=sum(d["pulse"] is not None for d in ledger),
            total_amplitude=sum(abs(d["pulse"]["delta"]) for d in ledger if d["pulse"]),
            candidates_evaluated=sum(len(d["candidates"]) for d in ledger),
            first_prediction_action_error=next((d["window"] for d in ledger if not d["action_exact"]), None),
            first_reference_mismatch=next((d["window"] for d in ledger if d["reference_match"] is False), None),
            all_output_counts_exact=all(d["output_counts_exact"] for d in ledger),
            all_output_spikes_exact=all(d["output_spikes_exact"] for d in ledger),
            state_continuity_exact=bool(np.array_equal(data["post_v"][:-1], data["start_v"][1:])),
            guards_saved=len(actor.events), guards_used=int(data["guard_incoming_mask"].sum()))
        return {"metrics": metrics, "ledger": ledger, "guard_events": actor.events,
                "predictor_only_protection": True, "true_state_not_fed_back": True}, data
    finally:
        env.close()


def evaluate_gate(results, variants=("original", "automatic", "extra")):
    groups = sorted({r["case"] for r in results.values()})
    exact_rows, duration_rows, regressions, harms = [], [], [], []
    active = []
    for case in groups:
        base, auto = results[case + "_original"], results[case + "_automatic"]
        exact = auto["whole_actions_exact"] and auto["whole_outputs_exact"]
        if exact:
            exact_rows.append(case)
        if (auto["prediction"]["failed"], auto["prediction"]["steps"]) == (auto["truth"]["failed"], auto["truth"]["steps"]):
            duration_rows.append(case)
        if base["whole_actions_exact"] and base["whole_outputs_exact"] and not exact:
            regressions.append(case)
        score = lambda m: (not m["failed"] and m["steps"] >= 512, m["steps"])
        if score(auto["truth"]) < score(base["truth"]):
            harms.append(case)
        if auto["truth"]["guards_used"] > 0:
            active.append(case)
    passed = len(groups) == 8 and len(exact_rows) == len(duration_rows) == 8 and not regressions and not harms and bool(active)
    return {"passed": bool(passed), "whole_output_and_action_exact_cases": exact_rows,
            "duration_and_failure_exact_cases": duration_rows, "new_regressions": regressions,
            "actual_survival_harmed_cases": harms, "guard_actually_used_cases": active,
            "training_released_by_numbers": bool(passed), "independent_review_still_required": True}
