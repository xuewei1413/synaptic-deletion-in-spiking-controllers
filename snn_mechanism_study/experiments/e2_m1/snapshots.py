"""Recover neural history and a cloneable environment at each registered anchor."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e1_m1.dynamics import features
from .environment import reconstruct


def build(arrays, metadata, anchor, sc, encoder):
    a = anchor["completed_environment_steps"]
    if a not in (20, 200) or a != anchor["decision_index_zero_based"] or len(arrays["actions"]) < a + 6:
        raise ValueError("Anchor differs from the registered design")
    env = reconstruct(arrays, metadata, a)
    rates = np.zeros((2, 128))
    decay = np.exp(-1.0 / np.array([5.0, 20.0]))[:, None]
    for sp in arrays["spikes"][:a].reshape(-1, 128):
        rates = decay * rates + (1 - decay) * sp
    initial = {
        "v": arrays["start_v"][a].copy(),
        "source_v_before_boundary": arrays["start_v"][a].copy(),
        "source_previous_terminal_spikes": arrays["spikes"][a - 1, -1].copy(),
        "previous_counts": arrays["counts"][a - 1].copy(),
        "previous_spikes": np.zeros(128), "window_counts": np.zeros(128),
        "filters": rates, "observation": arrays["observations"][a].copy(),
        "environment_state": arrays["environment_states"][a].copy(),
    }
    np.testing.assert_array_equal(initial["v"], arrays["v_post"][a - 1, -1])
    x = features(initial["observation"], encoder, initial["v"], initial["previous_counts"], rates, sc)
    np.testing.assert_array_equal(x, arrays["features"][a])
    np.testing.assert_array_equal(initial["environment_state"], env["state"])
    return initial, env
