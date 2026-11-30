"""Native M1 arithmetic and frozen risk16 ordering, with explicit post-projection hooks."""

import time
import numpy as np
from snn_mechanism_study.experiments.e6_risk_retention.model import RiskRetention, choose
from snn_mechanism_study.experiments.e2_m1.environment import clone

ROLES = ("baseline", "oracle_once", "wrong_sign", "wrong_site", "protect_once", "protect_interval", "full_reference", "clear_boundary")


def targets_at(spec, role, q):
    if role not in ("protect_once", "protect_interval", "clear_boundary"):
        return []
    return [x["neuron"] for x in spec["early"] if
        (q == x["q"] if role == "protect_once" else x["q"] <= q <= spec["end_q"])]


class Restored(RiskRetention):
    def __init__(self, w0, wd, initial, spec, role):
        if role not in ROLES:
            raise ValueError(role)
        super().__init__(w0, wd, initial, "risk16", full_control=role == "full_reference")
        self.spec, self.role, self.window, self.operations = spec, role, 0, []

    def entry(self):
        state = self.rv.copy()
        state[self.indices] = self.values
        before, clear = state.copy(), np.zeros(128, bool)
        q = self.window * 20
        if self.role == "clear_boundary":
            for item in self.spec["early"]:
                j = item["neuron"]
                if item["q"] < q <= self.spec["end_q"]:
                    clear[j] = True
                    self.operations.append({"phase": "window_entry", "q": q, "neuron": j,
                        "before": float(state[j]), "after": float(self.rv[j]), "oracle": False})
                    state[j] = self.rv[j]
            self.indices = np.flatnonzero((state - self.rv) != 0)
            self.values = state[self.indices].copy()
        return before, state, clear

    def forward(self, drive):
        drive = np.asarray(drive, float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError("Invalid current drive")
        rs, ds, count, trace = np.zeros(128), np.zeros(128), np.zeros(128, np.int64), {}
        for tick in range(20):
            q = self.window * 20 + tick
            rvprev = self.rv.copy()
            vv = rvprev.copy()
            vv[self.indices] = self.values
            dv = np.zeros(128)
            dv[self.indices] = self.values - rvprev[self.indices]
            prev = rs + ds
            ur = .8 * rvprev
            ur += self.w0 @ rs if rs.any() else np.zeros(128)
            ur[:8] += drive
            affected = dv != 0
            if rs.any():
                affected |= np.any(self.removed[:, rs != 0] != 0, axis=1)
            if ds.any():
                affected |= np.any(self.wd[:, ds != 0] != 0, axis=1)
            ud = ur.copy()
            if affected.any():
                native = .8 * vv
                native += self.wd @ prev if prev.any() else np.zeros(128)
                native[:8] += drive
                ud[affected] = native[affected]
            sr, sd = ur >= .4, ud >= .4
            self.rv, post = np.where(sr, 0., ur), np.where(sd, 0., ud)
            delta = post - self.rv
            available = tick < 19
            pk, pd, flip = np.zeros(128), np.zeros(128), np.zeros(128, bool)
            if available:
                current = self.wd @ sd.astype(float) if sd.any() else np.zeros(128)
                pk, pd = .8 * post, .8 * self.rv
                pk += current
                pd += current
                pk[:8] += drive
                pd[:8] += drive
                flip = (pk >= .4) != (pd >= .4)
            margin = np.abs(pk - .4) if available else np.zeros(128)
            score = .8 * np.abs(delta) * self.reach / (.4 + margin)
            base = choose(delta, flip, score, self.k)
            mask, effective = base.copy(), np.where(base, post, self.rv)
            forced = np.zeros(128, bool)
            for j in targets_at(self.spec, self.role, q):
                self.operations.append({"phase": "post_projection", "kind": "protection", "q": q, "neuron": j,
                    "before": float(effective[j]), "after": float(post[j]), "oracle": False})
                effective[j], mask[j], forced[j] = post[j], True, True
            late = self.spec["late"]
            if self.role in ("oracle_once", "wrong_sign", "wrong_site") and q == late["q"]:
                j = late["control_neuron"] if self.role == "wrong_site" else late["neuron"]
                before = float(effective[j])
                after = (late["true_value"] if self.role == "oracle_once" else
                    before - late["delta"] if self.role == "wrong_sign" else before + late["delta"])
                effective[j], mask[j], forced[j] = after, True, True
                self.operations.append({"phase": "post_projection", "kind": self.role, "q": q,
                    "neuron": j, "before": before, "after": float(after), "oracle": True})
            self.indices = np.flatnonzero(mask)
            self.values = effective[self.indices].copy()
            rs, ds = sr.astype(float), sd.astype(float) - sr.astype(float)
            count += sd
            values = {"dense_v_pre": ud, "dense_v_post": post, "dense_spikes": sd,
                "reference_pre": ur, "reference_post": self.rv, "reference_spikes": sr,
                "correction_mask": mask, "base_correction_mask": base, "forced_mask": forced,
                "effective_v_post": effective, "propagated_events": ds.astype(np.int8),
                "affected_targets": affected, "probe_available": available, "probe_keep": pk,
                "probe_drop": pd, "flip_risk": flip, "priority_score": score}
            for key, value in values.items():
                trace.setdefault(key, []).append(np.array(value, copy=True))
        self.window += 1
        return int(np.argmax(count[-2:])), count, {k: np.asarray(v) for k, v in trace.items()}


def rollout(w0, wd, initial, encoder, environment, spec, role, mode, replay=None):
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Invalid mode/replay isolation")
    if role not in ("oracle_once", "wrong_sign", "wrong_site") and any(k in spec["late"] for k in ("true_value", "delta")):
        raise ValueError("Non-oracle interface received true neural state")
    model = Restored(w0, wd, initial, spec, role)
    env, obs = clone(environment) if mode == "closed_loop" else (None, None)
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    rows, started = {}, time.perf_counter()
    try:
        for _ in range(n):
            current = obs.copy() if env else np.asarray(replay[model.window]).copy()
            before, state, cleared = model.entry()
            action, counts, trace = model.forward(encoder.encode(current) * 1. / 5.)
            values = {"observations": current, "start_v": state, "entry_v_before": before,
                "entry_clear_mask": cleared, "actions": action, "counts": counts, **trace}
            if env:
                obs, _, terminated, truncated, _ = env.step(action)
                values.update(terminated=terminated, truncated=truncated,
                    environment_state_after=np.asarray(env.unwrapped.state).copy())
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    return data, {"seconds_without_compression": time.perf_counter() - started,
        "operations": model.operations, "true_neural_values_available": role in ("oracle_once", "wrong_sign", "wrong_site"),
        "future_true_inputs": mode == "fixed_input", "max_hidden_retained": int(data["correction_mask"][:, :, 8:126].sum(axis=2).max()),
        "max_extra_hidden": int((data["forced_mask"] & ~data["base_correction_mask"])[:, :, 8:126].sum(axis=2).max())}
