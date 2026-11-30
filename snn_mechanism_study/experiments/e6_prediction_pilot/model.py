"""Autonomous reduced-state LIF with a learned omitted-population closure."""

import numpy as np
from snn_mechanism_study.experiments.e1_m1.analysis import fit as ridge_fit


def retained_nodes(w0, modules, types, k):
    if k == 118:
        return np.arange(128)
    if k not in (8, 16, 32):
        raise ValueError("Unregistered retained size")
    a = np.abs(w0) / .6
    score = a[-2:].sum(axis=0) + (a[-2:] @ a).sum(axis=0) / 118.
    keep = []
    for module in range(4):
        for sign in (1, -1):
            pool = np.flatnonzero((modules == module) & (types == sign))
            pool = sorted(pool.tolist(), key=lambda j: (-score[j], j))
            if len(pool) < k // 8:
                raise ValueError("Insufficient source-type/module coverage")
            keep.extend(pool[:k // 8])
    return np.array([*range(8), *sorted(keep), 126, 127], dtype=int)


def operators(w0, wd, modules, types, k):
    s = retained_nodes(w0, modules, types, k)
    retained = np.zeros(128, bool)
    retained[s] = True
    g = np.zeros((128, 8))
    for module in range(4):
        for q, sign in enumerate((1, -1)):
            g[:, module * 2 + q] = (~retained) & (modules == module) & (types == sign)
    sizes = g.sum(axis=0)
    p = g.T / np.where(sizes > 0, sizes, 1)[:, None]
    negative = np.minimum(wd[np.ix_(s, np.arange(128))], 0) @ g
    positive = np.maximum(wd[np.ix_(s, np.arange(128))], 0) @ g
    return {"nodes": s, "group": g, "project": p, "group_size": sizes,
        "wss": wd[np.ix_(s, s)], "wsg": wd[s] @ g,
        "wgs": p @ wd[:, s], "wgg": p @ wd @ g,
        "current_low": negative.sum(axis=1), "current_high": positive.sum(axis=1),
        "group_v_low": p @ (np.minimum(w0, 0).sum(axis=1) / .2),
        "hidden": k}


def features(v, s, mean_v, fraction, drive, phase, op):
    coarse = fraction @ op["wsg"].T
    group_current = s @ op["wgs"].T + fraction @ op["wgg"].T
    return np.concatenate((v, s, mean_v, fraction, drive, phase, coarse, group_current), axis=-1)


def training_rows(data, drive, op, windows):
    windows = np.array([i for i in windows if i < len(data["dense_spikes"])], dtype=int)
    n = len(windows)
    post = data["dense_v_post"][windows]
    spikes = data["dense_spikes"][windows].astype(float)
    vprev = np.concatenate((data["start_v"][windows, None], post[:, :-1]), axis=1)
    sprev = np.concatenate((np.zeros((n, 1, 128)), spikes[:, :-1]), axis=1)
    nodes, project = op["nodes"], op["project"]
    vs, ss = vprev[:, :, nodes], sprev[:, :, nodes]
    mean_v, fraction = vprev @ project.T, sprev @ project.T
    b = np.broadcast_to(drive[windows, :], (n, 20, 8))
    phase = np.broadcast_to(np.eye(20)[None], (n, 20, 20))
    x = features(vs, ss, mean_v, fraction, b, phase, op)
    omitted = data["dense_synaptic"][windows][:, :, nodes] - ss @ op["wss"].T
    correction = omitted - fraction @ op["wsg"].T
    y = np.concatenate((correction[:, :, 8:], post @ project.T, spikes @ project.T), axis=-1)
    return x[:, 1:].reshape((-1, x.shape[-1])), y[:, 1:].reshape((-1, y.shape[-1]))


def fit_models(x, y, alphas):
    result = {}
    for alpha in alphas:
        value = ridge_fit(x, y, alpha)
        coefficient = value["coefficient"] / value["scale"][:, None]
        bias = value["target_mean"] - value["mean"] @ coefficient
        result[float(alpha)] = {**value, "affine": coefficient, "bias": bias}
    return result


class Reduced:
    def __init__(self, op, regression, initial_v):
        self.op = op
        self.regression = regression
        self.v = initial_v[op["nodes"]].copy()
        self.mean_v = initial_v @ op["project"].T
        self.fraction = np.zeros(8)
        self.lower = np.minimum(op["group_v_low"], self.mean_v)
        self.clips = {"current": 0, "mean_voltage": 0, "fraction": 0}
        self.phase = np.eye(20)

    def forward(self, drive, record=True):
        if np.asarray(drive).shape != (8,):
            raise ValueError("Only current encoded stimulus is accepted")
        op = self.op
        previous = np.zeros(len(self.v))
        self.fraction[:] = 0
        count = np.zeros(len(self.v), dtype=int)
        trace = {k: [] for k in ("pre", "post", "spikes", "omitted_mean_v", "omitted_fraction")}
        for tick in range(20):
            if op["hidden"] == 118:
                current = np.zeros(len(self.v))
                new_mean, new_fraction = np.zeros(8), np.zeros(8)
            elif tick == 0:
                current = np.zeros(len(self.v))
                new_mean, new_fraction = .8 * self.mean_v, np.zeros(8)
            else:
                x = features(self.v, previous, self.mean_v, self.fraction, drive, self.phase[tick], op)
                y = x @ self.regression["affine"] + self.regression["bias"]
                current = op["wsg"] @ self.fraction
                current[8:] += y[:len(self.v) - 8]
                if not self.fraction.any():
                    current[:] = 0
                current[:8] = 0
                raw = current.copy()
                current = np.clip(current, op["current_low"], op["current_high"])
                self.clips["current"] += int(np.count_nonzero(raw != current))
                raw_mean, raw_fraction = y[-16:-8], y[-8:]
                new_mean = np.clip(raw_mean, self.lower, np.nextafter(.4, -np.inf))
                new_fraction = np.clip(raw_fraction, 0, 1)
                self.clips["mean_voltage"] += int(np.count_nonzero(raw_mean != new_mean))
                self.clips["fraction"] += int(np.count_nonzero(raw_fraction != new_fraction))
                new_mean[op["group_size"] == 0] = 0
                new_fraction[op["group_size"] == 0] = 0
            self.v *= .8
            self.v += op["wss"] @ previous if previous.any() else np.zeros(len(self.v))
            self.v += current
            self.v[:8] += drive
            fired = self.v >= .4
            if record:
                trace["pre"].append(self.v.copy())
            self.v[fired] = 0
            previous = fired.astype(float)
            count += fired
            self.mean_v, self.fraction = new_mean, new_fraction
            if record:
                for key, value in (("post", self.v), ("spikes", fired),
                    ("omitted_mean_v", self.mean_v), ("omitted_fraction", self.fraction)):
                    trace[key].append(value.copy())
        if not np.isfinite(self.v).all() or not np.isfinite(self.mean_v).all():
            raise FloatingPointError("Autonomous state is nonfinite")
        return int(np.argmax(count[-2:])), count[-2:].copy(), {k: np.asarray(v) for k, v in trace.items()}
