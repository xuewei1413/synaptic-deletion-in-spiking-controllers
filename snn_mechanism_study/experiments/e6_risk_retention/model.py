"""Native M1 updates; only retention changes. Risk is not a voltage or error bound."""

import numpy as np

MODELS = {"risk16": (16, 0, True), "risk16_memory16": (16, 16, True),
          "magnitude32": (32, 0, False)}


def output_distance(w):
    distance = np.full(128, 129, dtype=int)
    distance[126:] = 0
    queue = [126, 127]
    for target in queue:
        for source in np.flatnonzero(w[target]):
            if distance[source] == 129:
                distance[source] = distance[target] + 1
                queue.append(int(source))
    return distance


def choose(delta, flip, score, k):
    pool = np.flatnonzero(delta[8:126] != 0) + 8
    order = np.lexsort((pool, -np.abs(delta[pool]), -score[pool], -flip[pool].astype(int)))
    interface = np.r_[np.arange(8), [126, 127]]
    keep = np.sort(np.r_[pool[order[:k]], interface[delta[interface] != 0]])
    mask = np.zeros(128, dtype=bool)
    mask[keep] = True
    return mask


def ledger_step(previous, discarded, capacity):
    values = .8 * previous + np.abs(discarded)
    values[:8], values[126:] = 0., 0.
    pool = np.flatnonzero(values)
    order = np.lexsort((pool, -values[pool]))
    keep = np.sort(pool[order[:capacity]])
    rejected = values.copy()
    rejected[keep] = 0.
    return keep, values[keep].copy(), float(rejected.max()), int(np.count_nonzero(rejected))


class RiskRetention:
    def __init__(self, w0, wd, initial_v, variant="risk16", full_control=False):
        if variant not in MODELS:
            raise ValueError("Unknown registered variant")
        self.k, self.memory, self.risk_policy = MODELS[variant]
        if full_control:
            self.k = 118
        self.w0, self.wd = np.asarray(w0), np.asarray(wd)
        if self.w0.shape != (128, 128) or self.wd.shape != (128, 128):
            raise ValueError("M1 requires 128 neurons")
        self.rv = np.asarray(initial_v, dtype=float).copy()
        if self.rv.shape != (128,) or not np.isfinite(self.rv).all():
            raise ValueError("Invalid initial state")
        self.removed = self.w0 - self.wd
        self.distance = output_distance(self.wd)
        self.reach = np.where(self.distance < 129, 1. / (1. + self.distance), 0.)
        self.indices, self.values = np.empty(0, int), np.empty(0)
        self.risk_indices, self.risk_values = np.empty(0, int), np.empty(0)
        self.stats = {key: 0 for key in ("ticks", "reference_matvecs", "edited_current_matvecs",
            "probe_matvecs", "max_hidden_voltage_corrections", "max_voltage_corrections",
            "max_signed_events", "max_affected_targets", "max_risk_entries", "discarded_values",
            "risk_ledger_rejected_entries", "flip_candidates", "unretained_flip_candidates")}
        self.stats.update(formula_max_residual=0., discarded_max_voltage=0.,
                          discarded_absolute_voltage=0., max_risk_value=0.)

    def forward(self, drive):
        drive = np.asarray(drive, dtype=float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError("Only the current eight-channel drive is accepted")
        rs, ds = np.zeros(128), np.zeros(128)
        count = np.zeros(128, dtype=np.int64)
        trace = {key: [] for key in ("dense_v_pre", "dense_v_post", "dense_spikes", "reference_pre",
            "reference_post", "reference_spikes", "correction_mask", "propagated_events",
            "affected_targets", "discarded_max", "probe_available", "probe_keep", "probe_drop",
            "flip_risk", "priority_score", "risk_before", "risk_after", "risk_rejected_max",
            "risk_rejected_entries")}
        for tick in range(20):
            had_reference_spikes = bool(rs.any())
            rvprev = self.rv.copy()
            vv = rvprev.copy()
            vv[self.indices] = self.values
            dvprev = np.zeros(128)
            dvprev[self.indices] = self.values - rvprev[self.indices]
            sdprev = rs + ds
            synr = self.w0 @ rs if rs.any() else np.zeros(128)
            ur = .8 * rvprev
            ur += synr
            ur[:8] += drive
            affected = dvprev != 0
            if rs.any():
                affected |= np.any(self.removed[:, rs != 0] != 0, axis=1)
            if ds.any():
                affected |= np.any(self.wd[:, ds != 0] != 0, axis=1)
            ud = ur.copy()
            if affected.any():
                native = .8 * vv
                native += self.wd @ sdprev if sdprev.any() else np.zeros(128)
                native[:8] += drive
                ud[affected] = native[affected]
            formula = .8 * dvprev - self.removed @ rs + self.wd @ ds
            residual = float(np.max(np.abs((ud - ur) - formula)))
            sr, sd = ur >= .4, ud >= .4
            self.rv = np.where(sr, 0., ur)
            post = np.where(sd, 0., ud)
            delta = post - self.rv
            risk = np.zeros(128)
            risk[self.risk_indices] = self.risk_values
            probe_available = self.risk_policy and tick < 19
            pk, pd, flip, score = np.zeros(128), np.zeros(128), np.zeros(128, bool), np.zeros(128)
            if probe_available:
                synnext = self.wd @ sd.astype(float) if sd.any() else np.zeros(128)
                pk, pd = .8 * post, .8 * self.rv
                pk += synnext
                pd += synnext
                pk[:8] += drive
                pd[:8] += drive
                flip = (pk >= .4) != (pd >= .4)
            if self.risk_policy:
                margin = np.abs(pk - .4) if probe_available else np.zeros(128)
                score = .8 * (np.abs(delta) + risk) * self.reach / (.4 + margin)
            mask = choose(delta, flip, score, self.k)
            discarded = np.where(mask, 0., delta)
            self.indices = np.flatnonzero(mask)
            self.values = post[self.indices].copy()
            if self.memory:
                ri, rv, rejected, reject_count = ledger_step(risk, discarded, self.memory)
                self.risk_indices, self.risk_values = ri, rv
            else:
                rejected, reject_count = 0., 0
            risk_after = np.zeros(128)
            risk_after[self.risk_indices] = self.risk_values
            rs, ds = sr.astype(float), sd.astype(float) - sr.astype(float)
            count += sd
            discarded_max = float(np.max(np.abs(discarded)))
            values = {"dense_v_pre": ud, "dense_v_post": post, "dense_spikes": sd,
                "reference_pre": ur, "reference_post": self.rv, "reference_spikes": sr,
                "correction_mask": mask, "propagated_events": ds.astype(np.int8),
                "affected_targets": affected, "discarded_max": discarded_max,
                "probe_available": probe_available, "probe_keep": pk, "probe_drop": pd,
                "flip_risk": flip, "priority_score": score, "risk_before": risk,
                "risk_after": risk_after, "risk_rejected_max": rejected,
                "risk_rejected_entries": reject_count}
            for key, value in values.items():
                trace[key].append(np.array(value, copy=True))
            st = self.stats
            st["ticks"] += 1
            st["reference_matvecs"] += int(had_reference_spikes)
            st["edited_current_matvecs"] += int(affected.any() and sdprev.any())
            st["probe_matvecs"] += int(probe_available and sd.any())
            st["formula_max_residual"] = max(st["formula_max_residual"], residual)
            st["max_hidden_voltage_corrections"] = max(st["max_hidden_voltage_corrections"], int(mask[8:126].sum()))
            st["max_voltage_corrections"] = max(st["max_voltage_corrections"], int(mask.sum()))
            st["max_signed_events"] = max(st["max_signed_events"], int(np.count_nonzero(ds)))
            st["max_affected_targets"] = max(st["max_affected_targets"], int(affected.sum()))
            st["max_risk_entries"] = max(st["max_risk_entries"], len(self.risk_indices))
            st["max_risk_value"] = max(st["max_risk_value"], float(risk_after.max()))
            st["discarded_values"] += int(np.count_nonzero(discarded))
            st["discarded_absolute_voltage"] += float(np.abs(discarded).sum())
            st["discarded_max_voltage"] = max(st["discarded_max_voltage"], discarded_max)
            st["risk_ledger_rejected_entries"] += reject_count
            active_flip = flip & (delta != 0)
            st["flip_candidates"] += int(active_flip[8:126].sum())
            st["unretained_flip_candidates"] += int((active_flip & ~mask)[8:126].sum())
        return int(np.argmax(count[-2:])), count, {key: np.asarray(value) for key, value in trace.items()}
