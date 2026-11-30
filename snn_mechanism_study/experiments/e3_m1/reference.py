"""Independent scalar arithmetic on small directed-injection circuits."""

import math
from snn_mechanism_study.experiments.e1_m1.common import np


def scalar(weights, voltage, drive, phase, length, direction, sign, amplitude):
    n = len(voltage)
    v, previous, counts = list(map(float, voltage)), [0.0] * n, [0.0] * n
    result = {key: [] for key in ("v_pre", "v_post", "synaptic", "spikes")}
    vector = (1.0, 1.0) if direction == "common" else (1.0, -1.0)
    for tick in range(1, 21):
        if phase <= tick < phase + length:
            for i in range(2):
                v[n - 2 + i] += sign * amplitude * 0.4 / math.sqrt(length) * vector[i]
        v = [x * 0.8 for x in v]
        synaptic = []
        for target in range(n):
            current = 0.0
            for source in range(n):
                current += float(weights[target, source]) * previous[source]
            synaptic.append(current)
            v[target] += current
        for i in range(8):
            v[i] += float(drive[i]) / 5.0
        result["v_pre"].append(v.copy())
        previous = [float(x >= 0.4) for x in v]
        for i, fired in enumerate(previous):
            if fired:
                v[i] = 0.0
            counts[i] += fired
        result["synaptic"].append(synaptic)
        result["spikes"].append(previous.copy())
        result["v_post"].append(v.copy())
    return {key: np.asarray(value) for key, value in result.items()}, np.asarray(counts)
