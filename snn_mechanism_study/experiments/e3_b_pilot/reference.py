"""Independent scalar first-window reference for synthetic circuit tests."""

from snn_mechanism_study.experiments.e1_m1.common import np


def scalar(weights, voltage, drive, phase, target, delta):
    n = len(voltage)
    v, spikes, count = [float(x) for x in voltage], [0.0] * n, [0.0] * n
    rows = {k: [] for k in ("v_pre", "v_post", "synaptic", "spikes")}
    for tick in range(1, 21):
        if tick == phase and target is not None:
            v[target] += delta
        current = [sum(float(weights[j, i]) * spikes[i] for i in range(n)) for j in range(n)]
        pre = [v[j] * 0.8 + current[j] for j in range(n)]
        for j in range(8):
            pre[j] += float(drive[j]) * 1.0 / 5.0
        fire = [x >= 0.4 for x in pre]
        v = [0.0 if fire[j] else pre[j] for j in range(n)]
        spikes = [float(x) for x in fire]
        count = [count[j] + spikes[j] for j in range(n)]
        for key, value in (("v_pre", pre), ("v_post", v), ("synaptic", current), ("spikes", fire)):
            rows[key].append(value.copy())
    return {k: np.asarray(v) for k, v in rows.items()}, np.asarray(count)
