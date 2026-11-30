"""Small signed circuits checked with an independent scalar LIF calculation."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from .edits import apply


class ConstantDrive:
    def encode(self, observation):
        return np.array([2.0] + [0.0] * 7)


def scalar_window(weights, initial, drive):
    v = [float(x) for x in initial]
    previous, counts = [0.0] * 128, [0.0] * 128
    incoming = [[(i, float(weights[j, i])) for i in range(128) if weights[j, i] != 0] for j in range(128)]
    traces = {key: [] for key in ("v_pre", "v_post", "synaptic", "spikes")}
    for _ in range(20):
        syn = [sum(weight * previous[i] for i, weight in incoming[j]) for j in range(128)]
        pre = [v[j] * 0.8 + syn[j] for j in range(128)]
        for j in range(8):
            pre[j] += float(drive[j]) / 5.0
        fired = [x >= 0.4 for x in pre]
        v = [0.0 if fired[j] else pre[j] for j in range(128)]
        previous = [float(x) for x in fired]
        counts = [counts[j] + previous[j] for j in range(128)]
        for key, value in (("v_pre", pre), ("v_post", v), ("synaptic", syn), ("spikes", fired)):
            traces[key].append(value.copy())
    return int(counts[127] > counts[126]), np.array(counts), np.array(v), {k: np.asarray(x) for k, x in traces.items()}


def circuits():
    definitions = {
        "excitatory_chain": ([(8, 0), (9, 8), (127, 9)], [(9, 8)], []),
        "inhibitory_convergence": ([(8, 0), (9, 0), (10, 8), (10, 9), (127, 10)], [(10, 9)], [9]),
        "recurrent_pair": ([(8, 0), (9, 8), (8, 9), (127, 9)], [(9, 8)], []),
    }
    for name, (connections, deleted, inhibitory) in definitions.items():
        a = np.zeros((128, 128), dtype=np.uint8)
        for target, source in connections:
            a[target, source] = 1
        types = np.zeros(128, dtype=np.int8)
        types[8:126] = 1
        types[inhibitory] = -1
        w = a * np.where(types == -1, -0.6, 0.6)[None, :]
        yield name, a, w, types, np.array(deleted, dtype=np.int64)


def check():
    rows = []
    encoder = ConstantDrive()
    for name, a, w, types, deleted in circuits():
        _, edited, quality = apply(a, w, types, deleted)
        traces, states = {}, {}
        for condition, weights in (("intact", w), ("deleted", edited)):
            native = window(weights, encoder, np.zeros(128), np.zeros(4), record=True)
            reference = scalar_window(weights, np.zeros(128), encoder.encode(None))
            for actual, expected in zip(native[:3], reference[:3]):
                np.testing.assert_array_equal(actual, expected)
            for key in native[3]:
                np.testing.assert_array_equal(native[3][key], reference[3][key])
            traces[condition] = native[3]
            states[condition] = native[2]
        before, after = traces["intact"], traces["deleted"]
        first = int(np.flatnonzero(np.any(before["synaptic"] != after["synaptic"], axis=1))[0]) + 1
        if first != 3:
            raise AssertionError("An HH deletion must first affect the third internal update in this fixture")
        if name == "excitatory_chain":
            assert before["spikes"][3, 127] and not after["spikes"][:, 127].any()
        if name == "inhibitory_convergence":
            assert not before["spikes"][:, 127].any() and after["spikes"][3, 127]
        # Previous-window spikes must not leak across a decision boundary.
        no_drive = type("ZeroDrive", (), {"encode": lambda self, obs: np.zeros(8)})()
        assert before["spikes"][-1].any()
        tail = window(w, no_drive, states["intact"], np.zeros(4), record=True)
        assert not tail[3]["spikes"].any()
        rows.append({"circuit": name, "passed": True, "first_synaptic_difference_internal_step": first,
                     "scalar_max_abs_error": 0.0, "edit": quality})
    return {"passed": True, "circuits": rows, "independent_scalar_reference": True,
            "native_boundary_clear_checked": True, "study_treatment_outcomes": False}
