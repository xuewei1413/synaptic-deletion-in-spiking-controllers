"""Prespecified Q0-Q6 fixtures and their analytic/original-code checks."""

from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np

from .simulator import M1Config, Probe, weights


PROJECT = Path(__file__).resolve().parents[3]
CODE = PROJECT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from experiments_v2.core.controller import UnifiedSNNController
from experiments_v2.core.encoder import ObservationEncoder
from experiments_v2.core.protocol import ControllerProtocol
from experiments_v2.core.scaffold import NeuronScaffold


ROLES = {"A": 0, "B": 1, "P": 2, "E1": 8, "E2": 9,
         "X": 10, "I": 11, "O0": 126, "O1": 127}
OBSERVATIONS = np.array([
    [0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0],
    [-0.1, 0.0, 0.0, 0.0], [0.0, 0.2, -0.1, 0.0],
    [4.0, -0.2, 0.0, 0.0],
])


@dataclass
class Expectation:
    label: str
    field: str
    expected: object
    index: tuple[int, ...] | None = None
    atol: float = 0.0


@dataclass
class Case:
    group: str
    probe: Probe
    description: str
    expectations: list[Expectation] = field(default_factory=list)
    original_oracle: bool = False


def fixture(name, edges=(), initial=None, events=None, mode="events", boundary="legacy"):
    c = M1Config()
    adjacency = np.zeros((c.n_total, c.n_total), dtype=np.int8)
    for source, target in edges:
        adjacency[ROLES[target], ROLES[source]] = 1
    types = np.zeros(c.n_total, dtype=np.int8)
    types[c.n_input:-c.n_output] = 1
    types[[ROLES["I"], *range(84, 118)]] = -1
    v = np.zeros(c.n_total)
    for role, value in (initial or {}).items():
        v[ROLES[role]] = value
    encoded = None
    if mode == "native":
        encoded = np.array([encoder().encode(obs) for obs in OBSERVATIONS])
    return Probe(name, adjacency, types, v, mode=mode, boundary=boundary,
                 input_events=events or {}, window_drives=encoded)


def encoder():
    return ObservationEncoder(np.zeros(4), np.ones(4), clip=3.0, input_gain=8.0)


def spike_steps(role, steps):
    return Expectation(f"{role} firing steps", f"spike_steps/{ROLES[role]}", steps)


def build_cases():
    e = Expectation
    cases = [
        Case("Q0", fixture("Q0_silence"), "Zero input, resting voltage, zero ties", [
            e("zero spikes", "total_spikes", 0), e("zero voltage", "max_abs_v", 0.0),
            e("zero-tie action", "window_actions", [0] * 5),
        ]),
        Case("Q1", fixture("Q1_passive_leak", initial={"X": 0.2}), "Passive leak", [
            e("first decay", "trace/v_after_reset", 0.16, (0, ROLES["X"]), 1e-12),
            e("second decay", "trace/v_after_reset", 0.128, (1, ROLES["X"]), 1e-12),
            e("no firing", "total_spikes", 0),
        ]),
        Case("Q2", fixture("Q2_excitation", [("A", "E1")], events={1: (0,)}),
             "One positive edge, source-to-target timing", [
                 spike_steps("A", [1]), spike_steps("E1", [2]),
                 e("positive increment", "trace/synaptic_positive", 0.6, (1, 8)),
                 e("pre-reset voltage", "trace/v_pre_threshold", 0.6, (1, 8)),
                 e("hard reset", "trace/v_after_reset", 0.0, (1, 8)),
                 e("no reverse activation", "total_spikes", 2),
             ]),
        Case("Q3", fixture("Q3_inhibition", [("A", "I"), ("I", "X")], events={1: (0,)}),
             "Input evokes one inhibitory hidden event", [
                 spike_steps("I", [2]), spike_steps("X", []),
                 e("negative increment", "trace/synaptic_negative", -0.6, (2, 10)),
                 e("negative voltage", "trace/v_after_reset", -0.6, (2, 10)),
                 e("negative decay", "trace/v_after_reset", -0.48, (3, 10), 1e-12),
             ]),
    ]
    thresholds = [("below", np.nextafter(0.5, -np.inf), []),
                  ("equal", 0.5, [1]), ("above", np.nextafter(0.5, np.inf), [1])]
    for label, voltage, times in thresholds:
        cases.append(Case("Q4", fixture(f"Q4_threshold_{label}", initial={"X": voltage}),
                          "Synthetic threshold-edge state, not task history", [spike_steps("X", times)]))
    cases.extend([
        Case("Q4", fixture("Q4_repeated_arrivals", [("A", "X"), ("X", "O1")],
                           events={1: (0,), 2: (0,)}), "Repeated input and reset", [
            spike_steps("X", [2, 3]), spike_steps("O1", [3, 4]),
            e("two output events", "window_counts", 2.0, (0, 127)),
            e("nonzero output choice", "window_actions", [1, 0, 0, 0, 0]),
        ]),
        Case("Q4", fixture("Q4_nonzero_tie", initial={"O0": 0.5, "O1": 0.5}),
             "Synthetic equal nonzero output counts", [
                 spike_steps("O0", [1]), spike_steps("O1", [1]),
                 e("nonzero-tie action", "window_actions", [0] * 5),
             ]),
    ])
    motifs = {
        "chain": [("A", "E1"), ("E1", "E2"), ("E2", "O1")],
        "mixed": [("A", "E1"), ("B", "I"), ("P", "E2"), ("E1", "X"),
                  ("I", "X"), ("X", "O1"), ("E2", "O0")],
        "loop": [("A", "E1"), ("E1", "E2"), ("E2", "E1"), ("E1", "O1")],
    }
    for label, edges in motifs.items():
        probe = fixture(f"Q5_native_{label}", edges, mode="native",
                        initial={"X": -0.2, "O0": 0.2, "E2": -0.1})
        cases.append(Case("Q5", probe, "Five native windows vs unmodified original", original_oracle=True))
    chain = [("A", "E1"), ("E1", "O1")]
    for event_step, hidden, output in [(18, [19], [20]), (19, [20], []),
                                       (20, [], []), (21, [22], [23])]:
        cases.append(Case("Q6", fixture(f"Q6_legacy_event_{event_step}", chain,
                                         events={event_step: (0,)}), "Declared legacy boundary", [
            spike_steps("E1", hidden), spike_steps("O1", output),
        ]))
    for event_step, hidden, output in [(19, [20], [21]), (20, [21], [22])]:
        cases.append(Case("Q6", fixture(f"Q6_continuous_control_{event_step}", chain,
                                         events={event_step: (0,)}, boundary="continuous"),
                          "Explicit M1-C boundary control, not original M1-L", [
                              spike_steps("E1", hidden), spike_steps("O1", output),
                          ]))
    cases.append(Case("Q6", fixture("Q6_voltage_carry", initial={"X": 0.2}),
                      "Voltage persists across a count/event reset", [
                          e("end of first window", "trace/v_after_reset", 0.2 * 0.8**20,
                            (19, 10), 1e-12),
                          e("next window voltage", "trace/v_after_reset", 0.2 * 0.8**21,
                            (20, 10), 1e-12),
                          e("count reset", "trace/spike_accum", 0.0, (20, 10)),
                      ]))
    return cases


def observed(result, expectation):
    name = expectation.field
    if name.startswith("spike_steps/"):
        node = int(name.split("/")[1])
        value = np.flatnonzero(result.trace["spikes"][:, node]) + 1
    elif name == "total_spikes":
        value = result.trace["spikes"].sum()
    elif name == "max_abs_v":
        value = np.abs(result.trace["v_after_reset"]).max()
    elif name.startswith("trace/"):
        value = result.trace[name.split("/")[1]]
    else:
        value = getattr(result, name)
    if expectation.index is not None:
        value = value[expectation.index]
    return np.asarray(value)


def evaluate_expectations(result, expectations):
    checks = []
    for rule in expectations:
        actual, expected = observed(result, rule), np.asarray(rule.expected)
        passed = actual.shape == expected.shape and bool(
            np.allclose(actual, expected, rtol=0.0, atol=rule.atol))
        checks.append({"label": rule.label, "passed": passed,
                       "expected": expected.tolist(), "actual": actual.tolist(),
                       "atol": rule.atol})
    return checks


def compare_results(left, right, atol=1e-12):
    fields = ["final_v", "final_spikes", "window_counts", "window_actions", "window_final_v"]
    arrays = [(key, getattr(left, key), getattr(right, key)) for key in fields]
    if (left.trace is None) != (right.trace is None):
        raise ValueError("Compare trace-on results, or compare trace-off state separately")
    if left.trace is not None:
        if set(left.trace) != set(right.trace):
            raise ValueError("Trace fields differ")
        arrays.extend((f"trace/{key}", left.trace[key], right.trace[key]) for key in left.trace)
    mismatches, max_error = [], 0.0
    exact = {"final_spikes", "window_counts", "window_actions"}
    for key, a, b in arrays:
        if a.shape != b.shape:
            mismatches.append({"field": key, "reason": "shape mismatch"})
            continue
        error = np.abs(a.astype(float) - b.astype(float))
        max_error = max(max_error, float(error.max(initial=0.0)))
        discrete = key in exact or a.dtype.kind in "biu" or key.endswith("spike_accum")
        bad = a != b if discrete else (error > atol) | ~np.isfinite(a) | ~np.isfinite(b)
        if np.any(bad):
            index = tuple(int(i) for i in np.argwhere(bad)[0])
            mismatches.append({"field": key, "first_index": list(index),
                               "left": np.asarray(a[index]).tolist(),
                               "right": np.asarray(b[index]).tolist()})
    return {"passed": not mismatches, "max_absolute_error": max_error,
            "mismatches": mismatches}


def run_original(probe, return_trace=True):
    c = probe.config
    protocol = ControllerProtocol()
    expected = {"n_total": c.n_total, "dt": c.dt, "tau": c.tau,
                "threshold": c.threshold, "w0": c.w0, "T_steps": c.window_steps,
                "allow_self_connection": False}
    if any(getattr(protocol, key) != value for key, value in expected.items()):
        raise ValueError("Original protocol changed; review M1 instead of silently adapting")
    labels = np.full(c.n_total, -1, dtype=np.int8)
    labels[c.n_input:-c.n_output] = np.arange(118) % 4
    scaffold = NeuronScaffold(c.n_total, c.n_input, c.n_output,
                              probe.neuron_types.copy(), labels)
    ctrl = UnifiedSNNController(scaffold, probe.adjacency.copy(), encoder(), protocol)
    ctrl.v[:] = probe.initial_v
    if not np.array_equal(ctrl.W, weights(probe)):
        raise ValueError("Fixture effective weights differ from original construction")
    counts, spikes, actions, final_v = [], [], [], []
    for obs in OBSERVATIONS:
        if return_trace:
            action, count, trace = ctrl.forward(obs, return_trace=True)
            counts.append(count.copy())
            spikes.extend(trace.copy())
        else:
            action = ctrl.forward(obs, return_trace=False)
        actions.append(action)
        final_v.append(ctrl.v.copy())
    return {"window_actions": np.array(actions), "window_final_v": np.array(final_v),
            "window_counts": np.asarray(counts), "spikes": np.asarray(spikes)}
