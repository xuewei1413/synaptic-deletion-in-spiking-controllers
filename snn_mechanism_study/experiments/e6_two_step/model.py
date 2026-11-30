"""M1 with candidate single-state two-tick probes and bounded online protection."""

import time
import numpy as np
from ..e6_risk_retention.model import RiskRetention, choose
from ..e2_m1.environment import clone

VARIANTS = ("capacity20", "two_step16", "two_step_protect", "target120")


def probes(raw, reference, fired, wd, drive, tick):
    horizon = min(2, 19 - tick)
    k1, d1, k2, d2 = (np.zeros(128) for _ in range(4))
    f1, f2 = np.zeros(128, bool), np.zeros(128, bool)
    if horizon:
        current = wd @ fired.astype(float) if fired.any() else np.zeros(128)
        k1, d1 = .8 * raw, .8 * reference
        k1 += current
        d1 += current
        k1[:8] += drive
        d1[:8] += drive
        sk, sd = k1 >= .4, d1 >= .4
        f1 = sk != sd
        if horizon == 2:
            current2 = wd @ sk.astype(float) if sk.any() else np.zeros(128)
            k2 = .8 * np.where(sk, 0., k1)
            k2 += current2
            k2[:8] += drive
            # Only candidate j changed at step one; this is its own step-two pre-voltage.
            d2 = .8 * np.where(sd, 0., d1)
            d2 += current2
            d2 += np.diag(wd) * (sd.astype(float) - sk.astype(float))
            d2[:8] += drive
            f2 = (k2 >= .4) != (d2 >= .4)
    priority = np.where(f1, 2, np.where(f2, 1, 0)).astype(np.int8)
    return horizon, k1, d1, k2, d2, f1, priority


def protect(base, delta, priority, score, active, clear_count, horizon):
    active, clear_count = active.copy(), clear_count.copy()
    risk = (priority != 0) & (delta != 0)
    risk[:8], risk[126:] = False, False
    started = risk & ~active
    if horizon == 2:
        clear_count[active & ~risk] += 1
    clear_count[risk] = 0
    released = active & ~risk & (clear_count >= 2)
    active[released] = False
    active |= risk
    pool = np.flatnonzero(active & ~base)
    order = sorted(pool, key=lambda j: (-int(priority[j]), -float(score[j]), -abs(float(delta[j])), int(j)))
    evicted = np.zeros(128, bool)
    evicted[order[4:]] = True
    active[evicted] = False
    clear_count[~active] = 0
    extra = active & ~base
    return base | extra, active, clear_count, started, released, evicted


class TwoStep(RiskRetention):
    def __init__(self, w0, wd, initial, variant):
        if variant not in VARIANTS + ("baseline", "full_reference"):
            raise ValueError("Unknown variant")
        super().__init__(w0, wd, initial, "risk16")
        self.variant, self.window = variant, 0
        self.active, self.clear_count = np.zeros(128, bool), np.zeros(128, np.uint8)

    def state(self):
        value = self.rv.copy()
        value[self.indices] = self.values
        return value

    def forward(self, drive):
        drive = np.asarray(drive, float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError("Only the current eight-channel input is accepted")
        rs, ds, counts, trace = np.zeros(128), np.zeros(128), np.zeros(128, np.int64), {}
        for tick in range(20):
            vv, rvprev = self.state(), self.rv.copy()
            delta_prev, prev = vv - rvprev, rs + ds
            ur = .8 * rvprev
            ur += self.w0 @ rs if rs.any() else np.zeros(128)
            ur[:8] += drive
            affected = delta_prev != 0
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
            self.rv, raw = np.where(sr, 0., ur), np.where(sd, 0., ud)
            delta = raw - self.rv
            horizon, k1, d1, k2, d2, flip, priority = probes(raw, self.rv, sd, self.wd, drive, tick)
            margin = np.abs(k1 - .4) if horizon else np.zeros(128)
            score = .8 * np.abs(delta) * self.reach / (.4 + margin)
            base = choose(delta, flip, score, 20 if self.variant == "capacity20" else 118 if self.variant == "full_reference" else 16)
            mask = choose(delta, priority, score, 16) if self.variant == "two_step16" else base.copy()
            started, released, evicted = (np.zeros(128, bool) for _ in range(3))
            if self.variant == "two_step_protect":
                mask, self.active, self.clear_count, started, released, evicted = protect(
                    base, delta, priority, score, self.active, self.clear_count, horizon)
            elif self.variant == "target120":
                mask[120] = True
            effective = np.where(mask, raw, self.rv)
            self.indices, self.values = np.flatnonzero(mask), effective[mask].copy()
            rs, ds = sr.astype(float), sd.astype(float) - sr.astype(float)
            counts += sd
            values = {"dense_v_pre": ud, "dense_v_post": raw, "dense_spikes": sd,
                "reference_pre": ur, "reference_post": self.rv, "reference_spikes": sr,
                "correction_mask": mask, "base_correction_mask": base, "effective_v_post": effective,
                "affected_targets": affected, "propagated_events": ds.astype(np.int8),
                "probe_horizon": horizon, "probe_keep": k1, "probe_drop": d1,
                "probe_keep2": k2, "probe_drop2": d2, "flip_risk": flip,
                "two_step_priority": priority, "priority_score": score,
                "active_protection": self.active, "clear_count": self.clear_count,
                "triggered": started, "released": released, "capacity_evicted": evicted}
            for key, value in values.items():
                trace.setdefault(key, []).append(np.array(value, copy=True))
        self.window += 1
        return int(np.argmax(counts[-2:])), counts, {k: np.asarray(v) for k, v in trace.items()}


def rollout(w0, wd, initial, encoder, environment, variant, mode, replay=None):
    if mode not in ("fixed_input", "closed_loop") or (mode == "fixed_input") != (replay is not None):
        raise ValueError("Invalid replay isolation")
    model = TwoStep(w0, wd, initial, variant)
    env, obs = clone(environment) if mode == "closed_loop" else (None, None)
    n = 500 - environment["wrappers"][0]["fields"]["_elapsed_steps"] if env else len(replay)
    rows, started = {}, time.perf_counter()
    try:
        for window in range(n):
            current = obs.copy() if env else np.asarray(replay[window]).copy()
            state = model.state()
            action, counts, trace = model.forward(encoder.encode(current) / 5.)
            values = {"observations": current, "start_v": state, "actions": action, "counts": counts, **trace}
            if env:
                obs, _, terminated, truncated, _ = env.step(action)
                values.update(environment_state_after=np.asarray(env.unwrapped.state).copy(), terminated=terminated, truncated=truncated)
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env and (terminated or truncated):
                break
    finally:
        if env:
            env.close()
    data = {k: np.asarray(v) for k, v in rows.items()}
    return data, {"seconds_without_compression": time.perf_counter() - started,
        "oracle_neural_state": False, "future_true_inputs": mode == "fixed_input",
        "post_hoc_target": 120 if variant == "target120" else None,
        "max_hidden_retained": int(data["correction_mask"][:, :, 8:126].sum(axis=2).max()),
        "max_extra_hidden": int((data["correction_mask"] & ~data["base_correction_mask"])[:, :, 8:126].sum(axis=2).max()),
        "metadata_array_bytes": model.active.nbytes + model.clear_count.nbytes,
        "two_probe_matvec_upper_bound": len(data["actions"]) * 37,
        "full_reference_and_event_state_still_present": True}
