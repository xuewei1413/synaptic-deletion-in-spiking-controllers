"""Independent per-target/per-source reference on small synthetic circuits."""

import numpy as np


def scalar(weights, voltage, drive, phase, delta):
    n = len(voltage)
    v, previous, counts = list(map(float, voltage)), [0.0] * n, [0.0] * n
    rows = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes")}
    for tick in range(1, 21):
        if tick == phase:
            v[-2] += float(delta[0])
            v[-1] += float(delta[1])
        v = [x * 0.8 for x in v]
        currents = [sum(float(weights[target, source]) * previous[source] for source in range(n)) for target in range(n)]
        v = [x + current for x, current in zip(v, currents)]
        for i in range(8):
            v[i] += float(drive[i]) * 1.0 / 5.0
        rows["v_pre"].append(v.copy())
        rows["synaptic"].append(currents)
        previous = [float(x >= 0.4) for x in v]
        for i in range(n):
            if previous[i]:
                v[i] = 0.0
            counts[i] += previous[i]
        rows["spikes"].append(previous.copy())
        rows["v_post"].append(v.copy())
    return {k: np.asarray(v) for k, v in rows.items()}, np.asarray(counts)
