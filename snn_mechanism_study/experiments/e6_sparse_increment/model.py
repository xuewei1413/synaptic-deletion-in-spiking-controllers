"""Native-order local updates around a computed, same-input reference."""

import numpy as np


class SparseIncrement:
    def __init__(self, w0, wd, initial_v, hidden=16, remember_events=True):
        if hidden not in (8, 16, 32, 118):
            raise ValueError("Unregistered hidden correction budget")
        self.w0, self.wd = np.asarray(w0), np.asarray(wd)
        if self.w0.shape != (128, 128) or self.wd.shape != (128, 128):
            raise ValueError("M1 requires 128 neurons")
        self.removed = self.w0 - self.wd
        self.rv = np.asarray(initial_v, dtype=float).copy()
        if self.rv.shape != (128,) or not np.isfinite(self.rv).all():
            raise ValueError("Invalid initial voltage")
        self.indices, self.values = np.empty(0, int), np.empty(0)
        self.hidden, self.remember_events = hidden, remember_events
        self.stats = {"ticks": 0, "edited_current_matvecs": 0, "reference_matvecs": 0,
            "max_hidden_voltage_corrections": 0, "max_voltage_corrections": 0,
            "max_signed_events": 0, "max_affected_targets": 0, "discarded_values": 0,
            "discarded_absolute_voltage": 0., "discarded_max_voltage": 0.,
            "formula_max_residual": 0., "zero_voltage_spike_changes": 0}

    def forward(self, drive):
        drive = np.asarray(drive, dtype=float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError("Only the current eight-channel drive is accepted")
        rs, ds = np.zeros(128), np.zeros(128)
        count = np.zeros(128, dtype=np.int64)
        trace = {key: [] for key in ("dense_v_pre", "dense_v_post", "dense_spikes",
            "reference_pre", "reference_post", "reference_spikes", "correction_mask",
            "propagated_events", "affected_targets", "discarded_max")}
        for _ in range(20):
            rvprev = self.rv.copy()
            dvprev = np.zeros(128)
            vv = rvprev.copy()
            vv[self.indices] = self.values
            dvprev[self.indices] = self.values - rvprev[self.indices]
            sdprev = rs + ds
            if not np.all((sdprev == 0) | (sdprev == 1)):
                raise AssertionError("Invalid signed-event reconstruction")
            synr = self.w0 @ rs if rs.any() else np.zeros(128)
            self.stats["reference_matvecs"] += int(rs.any())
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
                # Keep native summation order at the discontinuous threshold.
                synd = self.wd @ sdprev if sdprev.any() else np.zeros(128)
                self.stats["edited_current_matvecs"] += int(sdprev.any())
                native = .8 * vv
                native += synd
                native[:8] += drive
                ud[affected] = native[affected]
            else:
                synd = synr
            formula = .8 * dvprev - self.removed @ rs + self.wd @ ds
            residual = float(np.max(np.abs((ud - ur) - formula)))
            self.stats["formula_max_residual"] = max(self.stats["formula_max_residual"], residual)
            sr, sd = ur >= .4, ud >= .4
            self.rv = np.where(sr, 0., ur)
            post = np.where(sd, 0., ud)
            event = sd.astype(np.int8) - sr.astype(np.int8)
            zero_voltage = (post == self.rv) & (event != 0)
            self.stats["zero_voltage_spike_changes"] += int(zero_voltage.sum())
            delta = post - self.rv
            hidden = np.flatnonzero(delta[8:126] != 0) + 8
            order = np.lexsort((hidden, -np.abs(delta[hidden])))
            keep_hidden = hidden[order[:self.hidden]]
            interface = np.r_[np.arange(8), [126, 127]]
            keep = np.sort(np.r_[keep_hidden, interface[delta[interface] != 0]])
            mask = np.zeros(128, bool)
            mask[keep] = True
            discarded = np.where(mask, 0., delta)
            discarded_max = float(np.max(np.abs(discarded)))
            self.indices, self.values = keep, post[keep].copy()
            ds = event.astype(float)
            if not self.remember_events:
                ds[~mask] = 0
            rs = sr.astype(float)
            count += sd
            values = {"dense_v_pre": ud, "dense_v_post": post, "dense_spikes": sd,
                "reference_pre": ur, "reference_post": self.rv, "reference_spikes": sr,
                "correction_mask": mask, "propagated_events": ds.astype(np.int8),
                "affected_targets": affected, "discarded_max": discarded_max}
            for name, value in values.items():
                trace[name].append(np.array(value, copy=True))
            st = self.stats
            st["ticks"] += 1
            st["max_hidden_voltage_corrections"] = max(st["max_hidden_voltage_corrections"], len(keep_hidden))
            st["max_voltage_corrections"] = max(st["max_voltage_corrections"], len(keep))
            st["max_signed_events"] = max(st["max_signed_events"], int(np.count_nonzero(ds)))
            st["max_affected_targets"] = max(st["max_affected_targets"], int(affected.sum()))
            st["discarded_values"] += int(np.count_nonzero(discarded))
            st["discarded_absolute_voltage"] += float(np.abs(discarded).sum())
            st["discarded_max_voltage"] = max(st["discarded_max_voltage"], discarded_max)
        return int(np.argmax(count[-2:])), count, {k: np.asarray(v) for k, v in trace.items()}
