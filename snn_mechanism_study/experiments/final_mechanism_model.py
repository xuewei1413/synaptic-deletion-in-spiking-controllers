"""One-tick connection gates around frozen AutomaticMemory and native arithmetic.

Indices are zero based: windows 0..499, ticks 0..19, restoration ticks 1..18.
The known within-window matrix schedule enters both current and causal probes;
neither future observations nor true neural states enter the predictor.
"""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .e1_m1.dynamics import window as native_window
from .e2_m1.environment import clone
from .e5e_automatic_protection_model import AutomaticMemory
from .e6_long_memory.model import mask_select
from .e7_unseen_intervention.model import validate_weights
from .structure_state_cross_core import trajectory_metrics


ROLES = ('B', 'R', 'M', 'L', 'RB', 'K')


def _index(value, low, high, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in {low}..{high}')
    return int(value)


def _weights(w0, wd):
    w0, wd = np.asarray(w0, dtype=float), np.asarray(wd, dtype=float)
    validate_weights(w0, wd)
    return w0, wd


def _deleted_edge(w0, wd, edge, name):
    if not isinstance(edge, (list, tuple, np.ndarray)) or np.shape(edge) != (2,):
        raise ValueError(f'{name} must be [target, source]')
    target = _index(edge[0], 8, 125, name + ' target')
    source = _index(edge[1], 8, 125, name + ' source')
    if target == source or w0[target, source] == 0. or wd[target, source] != 0.:
        raise ValueError(f'{name} must be one deleted HH edge')
    return target, source


def _validate_spec(w0, wd, spec, role):
    if role not in ROLES:
        raise ValueError('Unknown connection-gate role')
    if spec is None:
        if role != 'B':
            raise ValueError('No eligible route: only B accepts spec=None')
        return
    required = {'anchor_window', 'tick', 'output', 'target', 'restore', 'matched', 'late_tick'}
    if not isinstance(spec, Mapping) or not required <= spec.keys():
        raise ValueError('Incomplete connection-gate specification')
    _index(spec['anchor_window'], 0, 499, 'anchor_window')
    tick = _index(spec['tick'], 1, 18, 'tick')
    output = _index(spec['output'], 126, 127, 'output')
    target = _index(spec['target'], 8, 125, 'target')
    restore = _deleted_edge(w0, wd, spec['restore'], 'restore')
    if restore[0] != target:
        raise ValueError('Restoration must enter the specified hidden target')
    if wd[output, target] == 0. or wd[output, target] != w0[output, target]:
        raise ValueError('The downstream output edge must be retained')
    if spec['matched'] is not None:
        matched = _deleted_edge(w0, wd, spec['matched'], 'matched')
        if matched[0] == target or w0[matched] != w0[restore]:
            raise ValueError('Matched restoration needs a distinct target and equal signed weight')
    elif role == 'M':
        raise ValueError('No matched edge: M is unavailable')
    if spec['late_tick'] is not None:
        _index(spec['late_tick'], tick + 1, min(18, tick + 4), 'late_tick')
    elif role == 'L':
        raise ValueError('No late tick: L is unavailable')


def _edits(w0, wd, spec, role):
    """Return (tick, target, source, new_weight) without examining neural activity."""
    if role == 'B':
        return []
    changes = []
    if role in ('R', 'RB', 'M', 'L'):
        edge = spec['matched'] if role == 'M' else spec['restore']
        tick = spec['late_tick'] if role == 'L' else spec['tick']
        target, source = edge
        changes.append((tick, target, source, w0[target, source]))
    if role in ('RB', 'K'):
        changes.append((spec['tick'] + 1, spec['output'], spec['target'], 0.))
    return changes


def _matrix(wd, changes, tick):
    result = wd.copy()
    for at, target, source, value in changes:
        if at == tick:
            result[target, source] = value
    return result


def matrix_at(w0, wd, spec, role, window, tick):
    """Return an independent matrix, with edits confined to the anchor and tick."""
    w0, wd = _weights(w0, wd)
    _validate_spec(w0, wd, spec, role)
    _index(window, 0, 499, 'window')
    _index(tick, 0, 19, 'tick')
    changes = _edits(w0, wd, spec, role)
    return _matrix(wd, changes if spec is not None and window == spec['anchor_window'] else [], tick)


def _probe(post, reference, fired, matrices, drive, tick):
    # Frozen probe order, including the shared keep-branch presynaptic gates.
    h = min(16, 19 - tick)
    first = np.full(128, 17, np.int8)
    margin = np.full(128, np.inf) if h else np.zeros(128)
    keep, drop, previous = post.copy(), reference.copy(), fired.astype(float)
    zero = np.zeros(128)
    for delay in range(1, h + 1):
        current = matrices[tick + delay] @ previous if previous.any() else np.zeros(128)
        a, b = .8 * keep, .8 * drop
        a += current
        b += current
        a[:8] += drive
        b[:8] += drive
        a += zero
        b += zero
        sa, sb = a >= .4, b >= .4
        first[(first == 17) & (sa != sb)] = delay
        margin = np.minimum(margin, np.abs(a - .4))
        keep, drop, previous = np.where(sa, 0., a), np.where(sb, 0., b), sa.astype(float)
    return h, first, margin


def _trace_fields(trace, edit_current):
    trace.update(edit_current=edit_current,
                 compression_injection=trace['effective_v_post'] - trace['dense_v_post'],
                 guard_saved=trace['guard_saved_mask'], guard_incoming=trace['guard_incoming_mask'],
                 core_mask=trace['base_correction_mask'])
    return trace


class ScheduledMemory(AutomaticMemory):
    def __init__(self, w0, wd, initial, variant='automatic'):
        if variant != 'automatic':
            raise ValueError('Only the frozen automatic variant is supported')
        w0, wd = _weights(w0, wd)
        super().__init__(w0, wd, initial, variant)

    def forward(self, drive, matrices=None):
        if matrices is not None:
            matrices = np.asarray(matrices, dtype=float)
            if matrices.shape != (20, 128, 128) or not np.isfinite(matrices).all():
                raise ValueError('A finite, known 20-matrix schedule is required')
            for weights in matrices:
                validate_weights(self.w0, weights)
        if matrices is None or np.all(matrices == self.wd):
            action, counts, trace = super().forward(drive)
            return action, counts, _trace_fields(trace, np.zeros((20, 128)))
        drive = np.asarray(drive, float)
        if drive.shape != (8,) or not np.isfinite(drive).all():
            raise ValueError('Only the current finite observation drive is accepted')
        previous, rp, rows = np.zeros(128), np.zeros(128), {}
        for tick in range(20):
            memory = self.memory_vector()
            oldmask = memory != 0
            incoming = np.zeros(128, bool)
            if self.guard is not None:
                incoming[self.guard[0]] = True
            weights = matrices[tick]
            current = weights @ previous if previous.any() else np.zeros(128)
            edit_current = (weights - self.wd) @ previous
            u, ur = .8 * self.state(), .8 * self.rv
            self.guard = None
            u += current
            ur += self.w0 @ rp if rp.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            q = np.zeros(128)
            u += q
            fired, rfired = u >= .4, ur >= .4
            raw, self.rv = np.where(fired, 0., u), np.where(rfired, 0., ur)
            h, first, margin = _probe(raw, self.rv, fired, matrices, drive, tick)
            delta = raw - self.rv
            score = .8 * np.abs(delta) * self.reach / (.4 + margin)
            core = mask_select(delta, first, score, self.capacity)
            interface = np.r_[np.arange(8), [126, 127]]
            core[interface] = delta[interface] != 0
            candidate = raw - np.where(core, raw, self.rv)
            candidate[:8], candidate[126:] = 0., 0.
            mscore = .8 * np.abs(candidate) * self.reach / (.4 + margin)
            mscore[oldmask] *= 2.
            cache = mask_select(candidate, first, mscore, self.memory_capacity, excluded=core)
            self.mi, self.mv = np.flatnonzero(cache), candidate[cache].copy()
            self.indices, self.values = np.flatnonzero(core), raw[core].copy()
            if tick == 19:
                self.protect(raw, fired, core, cache)
            saved = np.zeros(128, bool)
            if self.guard is not None:
                saved[self.guard[0]] = True
            values = {'dense_v_pre': u, 'dense_v_post': raw, 'dense_spikes': fired,
                      'dense_synaptic': current, 'voltage_injection': q, 'reference_pre': ur,
                      'reference_post': self.rv, 'reference_spikes': rfired,
                      'effective_v_post': self.state(), 'base_correction_mask': core, 'memory_mask': cache,
                      'memory_before': memory, 'memory_after': self.memory_vector(), 'probe_horizon': h,
                      'long_first_difference': first, 'long_min_margin': margin, 'priority_score': score,
                      'guard_saved_mask': saved, 'guard_active_mask': saved.copy(),
                      'guard_incoming_mask': incoming, 'edit_current': edit_current}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            previous, rp = fired.astype(float), rfired.astype(float)
        self.window += 1
        trace = {key: np.asarray(value) for key, value in rows.items()}
        counts = trace['dense_spikes'].sum(axis=0)
        return int(np.argmax(counts[-2:])), counts, _trace_fields(trace, trace['edit_current'])


def _native(wd, encoder, state, obs, matrices):
    if matrices is None:
        action, counts, state, raw = native_window(wd, encoder, state, obs, True)
        trace = {'dense_' + key: value for key, value in raw.items()}
        trace['edit_current'] = np.zeros((20, 128))
    else:
        state, previous, rows = state.copy(), np.zeros(128), {}
        drive = encoder.encode(obs)
        for weights in matrices:
            state *= .8
            current = weights @ previous if previous.any() else np.zeros(128)
            state += current
            state[:8] += drive * 1.0 / 5.0
            pre, fired = state.copy(), state >= .4
            state[fired] = 0.
            values = {'dense_v_pre': pre, 'dense_v_post': state, 'dense_spikes': fired,
                      'dense_synaptic': current, 'edit_current': (weights - wd) @ previous}
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            previous = fired.astype(np.float64)
        trace = {key: np.asarray(value) for key, value in rows.items()}
        counts = trace['dense_spikes'].sum(axis=0).astype(np.float64)
        action = int(np.argmax(counts[-2:]))
    trace.update(effective_v_post=trace['dense_v_post'].copy(), compression_injection=np.zeros((20, 128)),
                 guard_saved=np.zeros((20, 128), bool), guard_incoming=np.zeros((20, 128), bool),
                 core_mask=np.zeros((20, 128), bool), memory_mask=np.zeros((20, 128), bool))
    return action, counts, state, trace


def _reset_snapshot(snapshot):
    try:
        top = snapshot['wrappers'][0]['fields']
        clock, limit = top['_elapsed_steps'], top['_max_episode_steps']
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError('A native reset snapshot with clock zero is required') from exc
    _index(clock, 0, 0, 'reset clock')
    _index(limit, 500, 500, 'native time limit')
    if snapshot.get('steps_beyond_terminated') is not None:
        raise ValueError('Cannot start from an ended environment')


def rollout(w0, wd, snapshot, encoder, spec, role, mode, prediction=True, replay=None):
    """Recur independently from zero neural state and the reset clock.

    Fixed input consumes every prescribed observation, without an environment or
    task-return claims. Nominal budget is the sum of absolute planned edge-weight
    changes; realized budget is sum(abs(edit_current)) on the branch's own spikes.
    Physical operations count reached edge-ticks, including zero-current gates.
    """
    w0, wd = _weights(w0, wd)
    _validate_spec(w0, wd, spec, role)
    _reset_snapshot(snapshot)
    if mode not in ('fixed_input', 'closed_loop') or (mode == 'fixed_input') != (replay is not None):
        raise ValueError('Prescribed replay is required only for fixed_input')
    if mode == 'fixed_input':
        replay = np.asarray(replay)
        if replay.ndim != 2 or replay.shape[1] != 4 or not 1 <= len(replay) <= 500 or not np.isfinite(replay).all():
            raise ValueError('Replay requires 1..500 finite four-dimensional observations')
    actor = ScheduledMemory(w0, wd, np.zeros(128)) if prediction else None
    changes = _edits(w0, wd, spec, role)
    schedule = np.asarray([_matrix(wd, changes, tick) for tick in range(20)]) if changes else None
    env, obs = clone(snapshot) if mode == 'closed_loop' else (None, None)
    rows, state = {}, np.zeros(128)
    try:
        for wi in range(500 if env is not None else len(replay)):
            observation = obs.copy() if env is not None else replay[wi].copy()
            initial = actor.state() if actor is not None else state.copy()
            matrices = schedule if changes and wi == spec['anchor_window'] else None
            if actor is not None:
                action, counts, trace = actor.forward(encoder.encode(observation) / 5., matrices)
                final = actor.state()
            else:
                action, counts, state, trace = _native(wd, encoder, state, observation, matrices)
                final = state.copy()
            values = {**trace, 'observations': observation, 'start_v': initial, 'window_final_v': final,
                      'actions': action, 'counts': np.asarray(counts, dtype=np.float64)}
            if env is not None:
                before, clock = np.asarray(env.unwrapped.state).copy(), env._elapsed_steps
                obs, reward, terminated, truncated, _ = env.step(int(action))
                after = np.asarray(env.unwrapped.state).copy()
                values.update(environment_states=before, elapsed_steps=clock, environment_state_after=after,
                              next_observations=obs.copy(), rewards=reward, terminated=terminated, truncated=truncated,
                              cart_margin=2.4 - abs(after[0]), angle_margin=12 * np.pi / 180 - abs(after[2]),
                              cart_outward_speed=np.sign(after[0]) * after[1],
                              angle_outward_speed=np.sign(after[2]) * after[3])
            for key, value in values.items():
                rows.setdefault(key, []).append(np.array(value, copy=True))
            if env is not None and (terminated or truncated):
                break
    finally:
        if env is not None:
            env.close()
    data = {key: np.asarray(value) for key, value in rows.items()}
    metrics = trajectory_metrics(data, mode)
    reached = changes if changes and spec['anchor_window'] < len(data['actions']) else []
    metrics.update(physical_operations=len(reached), physical_operations_nominal=len(changes),
                   physical_operations_with_current=int(np.any(data['edit_current'] != 0., axis=2).sum()),
                   nominal_current_budget=float(sum(abs(value - wd[target, source]) for _, target, source, value in changes)),
                   realized_current_budget=float(np.abs(data['edit_current']).sum()))
    return data, metrics
