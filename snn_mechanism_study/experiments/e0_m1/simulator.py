"""Instrument the declared M1 rules without modifying the original controller."""

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class M1Config:
    n_total: int = 128
    n_input: int = 8
    n_output: int = 2
    dt: float = 1.0
    tau: float = 5.0
    threshold: float = 0.4
    w0: float = 0.6
    window_steps: int = 20

    def __post_init__(self):
        if (self.n_total, self.n_input, self.n_output) != (128, 8, 2):
            raise ValueError("E0 M1 v1 uses the declared 128/8/2 layout")
        if (self.dt, self.tau, self.threshold, self.w0, self.window_steps) != (
            1.0, 5.0, 0.4, 0.6, 20
        ):
            raise ValueError("E0 M1 v1 parameters cannot change silently")

    @property
    def leak(self):
        return 1.0 - self.dt / self.tau


@dataclass
class Probe:
    name: str
    adjacency: np.ndarray
    neuron_types: np.ndarray
    initial_v: np.ndarray
    n_steps: int = 100
    mode: Literal["native", "events"] = "events"
    boundary: Literal["legacy", "continuous"] = "legacy"
    input_events: dict[int, tuple[int, ...]] = field(default_factory=dict)
    window_drives: np.ndarray | None = None
    config: M1Config = field(default_factory=M1Config)


@dataclass
class Result:
    final_v: np.ndarray
    final_spikes: np.ndarray
    window_counts: np.ndarray
    window_actions: np.ndarray
    window_final_v: np.ndarray
    trace: dict[str, np.ndarray] | None


def validate(probe):
    """Validate data only; neither implementation shares a state update."""
    c = probe.config
    if isinstance(probe.n_steps, bool) or not isinstance(probe.n_steps, int):
        raise ValueError("n_steps must be an integer")
    if probe.n_steps <= 0 or probe.n_steps % c.window_steps:
        raise ValueError("Only positive, complete decision windows are supported")
    a = np.asarray(probe.adjacency)
    types = np.asarray(probe.neuron_types)
    v = np.asarray(probe.initial_v, dtype=np.float64)
    if a.shape != (c.n_total, c.n_total) or not np.isin(a, [0, 1]).all():
        raise ValueError("Adjacency must be a binary 128 by 128 matrix")
    if np.diag(a).any() or a[:c.n_input].any() or a[:, -c.n_output:].any():
        raise ValueError("Self, incoming-input, and outgoing-output edges are forbidden")
    if a[-c.n_output:, :c.n_input].any():
        raise ValueError("Direct input-to-output edges are forbidden")
    if types.shape != (c.n_total,):
        raise ValueError("Invalid neuron type shape")
    if types[:c.n_input].any() or types[-c.n_output:].any():
        raise ValueError("Input and output type codes must be zero")
    if not np.isin(types[c.n_input:-c.n_output], [-1, 1]).all():
        raise ValueError("Hidden type codes must be -1 or +1")
    if int((types == -1).sum()) != 35:
        raise ValueError("The declared fixture has 35 inhibitory hidden neurons")
    if v.shape != (c.n_total,) or not np.isfinite(v).all():
        raise ValueError("Initial voltage must be finite and have 128 entries")
    if probe.boundary not in ("legacy", "continuous"):
        raise ValueError("Unknown boundary policy")
    if probe.mode == "native":
        if probe.input_events:
            raise ValueError("Native drive and event forcing cannot be mixed")
        drives = np.asarray(probe.window_drives, dtype=np.float64)
        if drives.shape != (probe.n_steps // c.window_steps, c.n_input):
            raise ValueError("One constant native drive vector is required per window")
        if not np.isfinite(drives).all():
            raise ValueError("Native drives must be finite")
    elif probe.mode == "events":
        if probe.window_drives is not None or v[:c.n_input].any():
            raise ValueError("Event mode requires no drive and resting input voltages")
        for step, sources in probe.input_events.items():
            if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= probe.n_steps:
                raise ValueError("Event steps use 1-based integer indices within the probe")
            if len(sources) != len(set(sources)):
                raise ValueError("A source cannot emit two events in one internal step")
            if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < c.n_input
                   for i in sources):
                raise ValueError("Only input neurons may be forced")
    else:
        raise ValueError("Unknown input mode")


def weights(probe):
    signs = np.asarray(probe.neuron_types, dtype=np.float64).copy()
    signs[:probe.config.n_input] = 1.0
    return np.asarray(probe.adjacency, dtype=np.float64) * signs[None, :] * probe.config.w0


def describe(probe):
    return {
        "name": probe.name, "config": asdict(probe.config), "mode": probe.mode,
        "boundary": probe.boundary, "n_steps": probe.n_steps,
        "input_events": {str(k): list(v) for k, v in sorted(probe.input_events.items())},
        "adjacency_target_source": np.asarray(probe.adjacency).tolist(),
        "neuron_types": np.asarray(probe.neuron_types).tolist(),
        "initial_v": np.asarray(probe.initial_v).tolist(),
        "window_drives": None if probe.window_drives is None else probe.window_drives.tolist(),
        "initial_previous_spikes": "all zero; full windows only",
        "event_override": "input firing only; effective firing propagates on the next step",
    }


def run(probe, record=True):
    validate(probe)
    c = probe.config
    w = weights(probe)
    positive, negative = np.maximum(w, 0), np.minimum(w, 0)
    v = np.asarray(probe.initial_v, dtype=np.float64).copy()
    previous = np.zeros(c.n_total, dtype=np.float64)
    count = np.zeros(c.n_total, dtype=np.float64)
    n_windows = probe.n_steps // c.window_steps
    counts = np.zeros((n_windows, c.n_total))
    final_voltages = np.zeros_like(counts)
    actions = np.zeros(n_windows, dtype=np.int64)
    history = {} if record else None

    for step in range(1, probe.n_steps + 1):
        phase = (step - 1) % c.window_steps
        window = (step - 1) // c.window_steps
        incoming_before_boundary = previous.copy() if record else None
        is_boundary = phase == 0
        if is_boundary:
            count.fill(0)
            if probe.boundary == "legacy":
                previous.fill(0)
        if record:
            v_before = v.copy()
            incoming = previous.copy()

        v *= c.leak
        v_after_leak = v.copy() if record else None
        synaptic = w @ previous if previous.any() else np.zeros(c.n_total)
        v += synaptic
        external = np.zeros(c.n_total)
        if probe.mode == "native":
            external[:c.n_input] = probe.window_drives[window] * c.dt / c.tau
        v += external
        natural = v >= c.threshold
        fired = natural.copy()
        requested = np.zeros(c.n_input, dtype=bool)
        if probe.mode == "events":
            requested[list(probe.input_events.get(step, ()))] = True
            fired[:c.n_input] = requested
        pre_threshold = v.copy() if record else None
        previous = fired.astype(np.float64)
        v[fired] = 0.0
        count += previous

        if record:
            row = {
                "step": step, "window": window + 1, "phase": phase + 1,
                "boundary": is_boundary,
                "previous_before_boundary": incoming_before_boundary,
                "previous_spikes_used": incoming,
                "v_before": v_before, "v_after_leak": v_after_leak,
                "synaptic_positive": positive @ incoming,
                "synaptic_negative": negative @ incoming,
                "synaptic_total": synaptic, "external_increment": external,
                "v_pre_threshold": pre_threshold, "natural_spikes": natural,
                "requested_input_events": requested, "spikes": fired.copy(),
                "v_after_reset": v.copy(), "spike_accum": count.copy(),
            }
            for key, value in row.items():
                history.setdefault(key, []).append(value)
        if phase == c.window_steps - 1:
            counts[window] = count
            final_voltages[window] = v
            actions[window] = int(np.argmax(count[-c.n_output:]))

    trace = None if history is None else {k: np.asarray(x) for k, x in history.items()}
    return Result(v.copy(), previous.copy(), counts, actions, final_voltages, trace)
