"""Synthetic fixtures and frozen arithmetic only; no training or real episodes."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from . import final_mechanism_model as model
from .e1_m1.dynamics import window
from .e5_predictive_correction.model import probe
from .e5e_automatic_protection_model import AutomaticMemory, select_reset


def fixture():
    w0 = np.zeros((128, 128))
    w0[8, 0] = w0[9, 8] = w0[10, 8] = .6
    w0[126, 9] = w0[127, 10] = .6
    wd = w0.copy()
    wd[9, 8] = wd[10, 8] = 0.
    spec = dict(anchor_window=0, tick=4, output=126, target=9,
                restore=[9, 8], matched=[10, 8], late_tick=7)
    return w0, wd, spec


def snapshot():
    return {'state': [.01, -.02, .03, -.04], 'observation': [.01, -.02, .03, -.04],
            'steps_beyond_terminated': None,
            'wrappers': [{'fields': {'_elapsed_steps': 0, '_max_episode_steps': 500}}]}


def schedule(w0, wd, spec, role):
    return np.asarray([model.matrix_at(w0, wd, spec, role, spec['anchor_window'], k) for k in range(20)])


class Encoder:
    def encode(self, observation):
        return np.array([1., .8, .6, .4, .2, -.1, -.3, -.5]) + .01 * observation[0]


class FakeEnv:
    def __init__(self, stop=3, truncated=False):
        self.unwrapped = self
        self.state = np.asarray(snapshot()['state'])
        self._elapsed_steps = 0
        self.stop, self.truncated, self.closed = stop, truncated, False

    def step(self, action):
        self._elapsed_steps += 1
        self.state = self.state + np.array([.001, .002 * (2 * action - 1), -.001, .003])
        end = self._elapsed_steps == self.stop
        return self.state.astype(np.float32), 1., end and not self.truncated, end and self.truncated, {}

    def close(self):
        self.closed = True


class MatrixTests(unittest.TestCase):
    def test_all_roles_one_tick_and_one_window_only(self):
        w0, wd, spec = fixture()
        old = w0.copy(), wd.copy(), deepcopy(spec)
        expected = {'B': {}, 'R': {4: (9, 8, .6)}, 'M': {4: (10, 8, .6)},
                    'L': {7: (9, 8, .6)}, 'RB': {4: (9, 8, .6), 5: (126, 9, 0.)},
                    'K': {5: (126, 9, 0.)}}
        self.assertEqual(model.ROLES, ('B', 'R', 'M', 'L', 'RB', 'K'))
        for role in model.ROLES:
            for wi in (0, 1):
                for tick in range(20):
                    want = wd.copy()
                    if wi == 0 and tick in expected[role]:
                        target, source, value = expected[role][tick]
                        want[target, source] = value
                    actual = model.matrix_at(w0, wd, spec, role, wi, tick)
                    np.testing.assert_array_equal(actual, want)
                    actual[8, 0] = 123.
        np.testing.assert_array_equal(w0, old[0])
        np.testing.assert_array_equal(wd, old[1])
        self.assertEqual(spec, old[2])

    def test_absent_route_and_optional_controls(self):
        w0, wd, spec = fixture()
        np.testing.assert_array_equal(model.matrix_at(w0, wd, None, 'B', 0, 0), wd)
        for role in model.ROLES[1:]:
            with self.assertRaises(ValueError):
                model.matrix_at(w0, wd, None, role, 0, 0)
        spec.update(matched=None, late_tick=None)
        for role in ('B', 'R', 'RB', 'K'):
            model.matrix_at(w0, wd, spec, role, 0, 4)
        for role in ('M', 'L'):
            with self.assertRaises(ValueError):
                model.matrix_at(w0, wd, spec, role, 0, 4)

    def test_strict_spec_and_indices(self):
        w0, wd, spec = fixture()
        bad = [('anchor_window', -1), ('anchor_window', 500), ('anchor_window', True),
               ('tick', 0), ('tick', 19), ('tick', 4.), ('tick', True), ('output', 125),
               ('target', 7), ('target', 126), ('restore', [10, 8]), ('restore', [9, 9]),
               ('restore', [9, 0]), ('restore', [9, 11]), ('matched', [9, 8]),
               ('matched', [10, 11]), ('late_tick', 4), ('late_tick', 9), ('late_tick', 19)]
        for field, value in bad:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                model.matrix_at(w0, wd, {**spec, field: value}, 'R', 0, 4)
        for wi, tick, role in ((-1, 0, 'B'), (500, 0, 'B'), (0, 20, 'B'), (0, -1, 'B'),
                               (True, 0, 'B'), (0, True, 'B'), (0, 0, 'unknown')):
            with self.assertRaises(ValueError):
                model.matrix_at(w0, wd, spec, role, wi, tick)
        missing = spec.copy()
        del missing['matched']
        with self.assertRaises(ValueError):
            model.matrix_at(w0, wd, missing, 'B', 0, 0)

    def test_deleted_retained_sign_and_m1_guards(self):
        w0, wd, spec = fixture()
        for weights in (w0, wd):
            for edge, value in (((0, 126), .6), ((8, 8), .6), ((11, 8), np.nan)):
                bad = weights.copy()
                bad[edge] = value
                args = (bad, wd) if weights is w0 else (w0, bad)
                with self.assertRaises(ValueError):
                    model.matrix_at(*args, spec, 'B', 0, 0)
        for edge, value in (((9, 8), .6), ((126, 9), 0.), ((126, 9), -.6)):
            bad = wd.copy()
            bad[edge] = value
            with self.assertRaises(ValueError):
                model.matrix_at(w0, bad, spec, 'R', 0, 4)
        w0[10, 8] = -.6
        with self.assertRaises(ValueError):
            model.matrix_at(w0, wd, spec, 'M', 0, 4)
        w0[9, 8] = -.6
        self.assertEqual(model.matrix_at(w0, wd, spec, 'R', 0, 4)[9, 8], -.6)

    def test_last_legal_tick_block_and_numpy_indices(self):
        w0, wd, spec = fixture()
        spec.update(tick=np.int64(18), late_tick=None, anchor_window=np.int64(499))
        self.assertEqual(model.matrix_at(w0, wd, spec, 'RB', 499, 18)[9, 8], .6)
        self.assertEqual(model.matrix_at(w0, wd, spec, 'RB', 499, 19)[126, 9], 0.)
        self.assertEqual(model.matrix_at(w0, wd, spec, 'RB', 498, 19)[126, 9], .6)


class MemoryTests(unittest.TestCase):
    def test_no_edits_all_frozen_fields_exact(self):
        # Crowded deterministic synthetic graph exercises retention, not a trained mother.
        rng = np.random.default_rng(192)
        w0 = rng.choice([-.6, 0., .6], size=(128, 128), p=[.08, .8, .12])
        w0[:, 126:] = 0.
        np.fill_diagonal(w0, 0.)
        wd = w0.copy()
        wd[8:126, 8:126] *= rng.random((118, 118)) > .3
        initial = rng.uniform(-.7, .3, 128)
        actors = [AutomaticMemory(w0, wd, initial, 'automatic'),
                  model.ScheduledMemory(w0, wd, initial), model.ScheduledMemory(w0, wd, initial)]
        for _ in range(3):
            drive = rng.uniform(-.2, .2, 8)
            want_a, want_c, want_t = actors[0].forward(drive)
            for actor, matrices in ((actors[1], None), (actors[2], np.repeat(wd[None], 20, axis=0))):
                action, counts, trace = actor.forward(drive, matrices)
                self.assertEqual(action, want_a)
                self.assertEqual(counts.dtype, want_c.dtype)
                np.testing.assert_array_equal(counts, want_c)
                for field in want_t:
                    self.assertEqual(trace[field].dtype, want_t[field].dtype, field)
                    np.testing.assert_array_equal(trace[field], want_t[field], err_msg=field)
                np.testing.assert_array_equal(actor.state(), actors[0].state())
                np.testing.assert_array_equal(actor.selection_memory_mask, actors[0].selection_memory_mask)
                self.assertEqual(actor.events, actors[0].events)
                self.assertEqual(actor.window, actors[0].window)
                self.assertEqual(actor.guard, actors[0].guard)
                self.assertFalse(trace['edit_current'].any())

    def test_constant_probe_exactly_frozen_and_future_gate_observed(self):
        w0, wd, _ = fixture()
        rng = np.random.default_rng(8)
        post, reference = rng.uniform(-.4, .3, (2, 128))
        fired, drive = rng.random(128) > .7, np.linspace(-.1, .2, 8)
        for tick in (0, 4, 18, 19):
            expected = probe(post, reference, fired, wd, drive, np.zeros((20, 128)), tick)
            actual = model._probe(post, reference, fired, np.repeat(wd[None], 20, axis=0), drive, tick)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
        post, reference, fired = np.zeros(128), np.zeros(128), np.zeros(128, bool)
        post[9], reference[9], fired[8] = -.2, -.9, True
        matrices = np.zeros((20, 128, 128))
        matrices[1, 9, 8] = .6
        h, first, _ = model._probe(post, reference, fired, matrices, np.zeros(8), 0)
        self.assertEqual(h, 16)
        # Keep crosses .4 with -.16 + .6; drop remains below it with -.72 + .6.
        self.assertEqual(first[9], 1)
        matrices[1] = 0.
        _, absent, _ = model._probe(post, reference, fired, matrices, np.zeros(8), 0)
        self.assertEqual(absent[9], 17)

    def test_edit_window_preserves_automatic_boundary_save_and_consumption(self):
        w0 = np.zeros((128, 128))
        w0[8:11, 0] = .6
        w0[20:60, 8] = .6
        w0[20:60, 9:11] = -.6
        w0[126, 20:60] = .6
        wd = w0.copy()
        wd[20:60, 9:11] = 0.
        initial, drive = np.zeros(128), np.zeros(8)
        # The first input spike is at 17, sources at 18, forty target spikes at 19.
        initial[0], drive[0] = -4.5, .1
        frozen = AutomaticMemory(w0, wd, initial, 'automatic')
        actor = model.ScheduledMemory(w0, wd, initial)
        matrices = np.repeat(wd[None], 20, axis=0)
        matrices[1, 20, 9] = -.6  # Known gate with no source activity at this tick.
        _, _, expected = frozen.forward(drive)
        _, _, actual = actor.forward(drive, matrices)
        for field in expected:
            np.testing.assert_array_equal(actual[field], expected[field], err_msg=field)
        self.assertEqual(actor.guard, (56, 0.))
        self.assertEqual(actor.events, frozen.events)
        self.assertTrue(actual['guard_saved'][19, 56])
        self.assertEqual(actual['guard_saved'].sum(), 1)
        self.assertEqual(actual['core_mask'][19, 8:126].sum(), 20)
        self.assertEqual(actual['memory_mask'][19].sum(), 16)
        self.assertEqual(actual['effective_v_post'][19, 56], 0.)
        self.assertEqual(actual['reference_post'][19, 56], -.6)
        _, _, expected_next = frozen.forward(np.zeros(8))
        _, _, actual_next = actor.forward(np.zeros(8))
        for field in expected_next:
            np.testing.assert_array_equal(actual_next[field], expected_next[field], err_msg=field)
        self.assertTrue(actual_next['guard_incoming'][0, 56])
        self.assertEqual(actual_next['guard_incoming'].sum(), 1)
        self.assertEqual(actual_next['dense_v_pre'][0, 56], 0.)

    def test_edited_arithmetic_own_spikes_reference_and_fixed_reach(self):
        w0, wd, spec = fixture()
        actor = model.ScheduledMemory(w0, wd, np.zeros(128))
        actor.guard = (63, -.25)
        initial, reference = actor.state(), actor.rv.copy()
        reach, distance = actor.reach.copy(), actor.distance.copy()
        matrices, drive = schedule(w0, wd, spec, 'RB'), Encoder().encode(np.zeros(4)) / 5.
        _, _, trace = actor.forward(drive, matrices)
        for tick in range(20):
            v = initial if tick == 0 else trace['effective_v_post'][tick - 1]
            prev = np.zeros(128) if tick == 0 else trace['dense_spikes'][tick - 1].astype(float)
            rv = reference if tick == 0 else trace['reference_post'][tick - 1]
            rp = np.zeros(128) if tick == 0 else trace['reference_spikes'][tick - 1].astype(float)
            u, ur = .8 * v, .8 * rv
            current = matrices[tick] @ prev if prev.any() else np.zeros(128)
            u += current
            ur += w0 @ rp if rp.any() else np.zeros(128)
            u[:8] += drive
            ur[:8] += drive
            np.testing.assert_array_equal(trace['dense_v_pre'][tick], u)
            np.testing.assert_array_equal(trace['dense_synaptic'][tick], current)
            np.testing.assert_array_equal(trace['edit_current'][tick], (matrices[tick] - wd) @ prev)
            np.testing.assert_array_equal(trace['dense_spikes'][tick], u >= .4)
            np.testing.assert_array_equal(trace['dense_v_post'][tick], np.where(u >= .4, 0., u))
            np.testing.assert_array_equal(trace['reference_pre'][tick], ur)
            np.testing.assert_array_equal(trace['reference_post'][tick], np.where(ur >= .4, 0., ur))
            np.testing.assert_array_equal(trace['reference_spikes'][tick], ur >= .4)
            h, first, margin = model._probe(trace['dense_v_post'][tick], trace['reference_post'][tick],
                                            trace['dense_spikes'][tick], matrices, drive, tick)
            self.assertEqual(trace['probe_horizon'][tick], h)
            np.testing.assert_array_equal(trace['long_first_difference'][tick], first)
            np.testing.assert_array_equal(trace['long_min_margin'][tick], margin)
            expected_score = .8 * np.abs(trace['dense_v_post'][tick] - trace['reference_post'][tick]) * reach / (.4 + margin)
            np.testing.assert_array_equal(trace['priority_score'][tick], expected_score)
        np.testing.assert_array_equal(actor.reach, reach)
        np.testing.assert_array_equal(actor.distance, distance)
        self.assertEqual(actor.variant, 'memory_rebuild')
        self.assertEqual((actor.capacity, actor.memory_capacity), (20, 16))
        self.assertEqual(actor.window, 1)
        self.assertTrue(trace['guard_incoming'][0, 63])
        self.assertFalse(trace['guard_incoming'][1:].any())
        self.assertFalse(trace['guard_saved'][:19].any())
        self.assertLessEqual(trace['core_mask'][:, 8:126].sum(axis=1).max(), 20)
        self.assertLessEqual(trace['memory_mask'].sum(axis=1).max(), 16)
        self.assertFalse((trace['core_mask'] & trace['memory_mask']).any())
        node = select_reset(trace['dense_v_post'][-1], trace['reference_post'][-1], trace['dense_spikes'][-1],
                            trace['core_mask'][-1], trace['memory_mask'][-1], reach)
        self.assertEqual(actor.guard, None if node is None else (node, float(trace['dense_v_post'][-1, node])))
        np.testing.assert_array_equal(trace['compression_injection'], trace['effective_v_post'] - trace['dense_v_post'])

    def test_invalid_schedule_and_drive_are_rejected_before_state_change(self):
        w0, wd, spec = fixture()
        actor = model.ScheduledMemory(w0, wd, np.zeros(128))
        bad = schedule(w0, wd, spec, 'R')
        bad[7, 8, 8] = .6
        for matrices in (np.zeros((19, 128, 128)), np.full((20, 128, 128), np.nan), bad):
            with self.assertRaises(ValueError):
                actor.forward(np.zeros(8), matrices)
        for drive in (np.zeros(9), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                actor.forward(drive, schedule(w0, wd, spec, 'R'))
        self.assertEqual(actor.window, 0)
        np.testing.assert_array_equal(actor.state(), np.zeros(128))
        with self.assertRaises(ValueError):
            model.ScheduledMemory(w0, wd, np.zeros(128), variant='original')


class RolloutTests(unittest.TestCase):
    def run_fixed(self, role='B', prediction=False, spec=None, replay=None):
        w0, wd, default = fixture()
        replay = np.zeros((3, 4), np.float32) if replay is None else replay
        return model.rollout(w0, wd, snapshot(), Encoder(), default if spec is None else spec,
                             role, 'fixed_input', prediction, replay)

    def test_fixed_replays_all_observations_never_clones_or_steps(self):
        replay = np.arange(28, dtype=np.float32).reshape(7, 4)
        w0, wd, _ = fixture()
        with patch.object(model, 'clone', side_effect=AssertionError('No environment for replay')):
            for prediction in (False, True):
                data, metrics = model.rollout(w0, wd, snapshot(), Encoder(), None, 'B', 'fixed_input', prediction, replay)
                np.testing.assert_array_equal(data['observations'], replay)
                np.testing.assert_array_equal(data['start_v'][0], np.zeros(128))
                np.testing.assert_array_equal(data['start_v'][1:], data['window_final_v'][:-1])
                self.assertEqual(data['counts'].dtype, np.float64)
                self.assertEqual(metrics['steps'], 7)
                for key in ('rewards', 'terminated', 'truncated', 'environment_states', 'environment_state_after'):
                    self.assertNotIn(key, data)
                for key in ('return', 'failed', 'completed', 'truncated'):
                    self.assertNotIn(key, metrics)
                self.assertEqual('reference_pre' in data, prediction)

    def test_zero_edit_native_matches_old_window_all_fields(self):
        w0, wd, _ = fixture()
        replay = np.arange(12, dtype=np.float32).reshape(3, 4)
        data, _ = self.run_fixed(replay=replay)
        state = np.zeros(128)
        for wi, obs in enumerate(replay):
            start = state.copy()
            action, counts, state, trace = window(wd, Encoder(), state, obs, True)
            np.testing.assert_array_equal(data['start_v'][wi], start)
            np.testing.assert_array_equal(data['window_final_v'][wi], state)
            np.testing.assert_array_equal(data['counts'][wi], counts)
            self.assertEqual(data['actions'][wi], action)
            for field, value in trace.items():
                np.testing.assert_array_equal(data['dense_' + field][wi], value)
        self.assertFalse(any(key.startswith('reference_') for key in data))

    def test_all_roles_native_forecast_and_budget_on_own_spikes(self):
        expected = {'B': (0, 0.), 'R': (1, .6), 'M': (1, .6), 'L': (1, .6), 'RB': (2, 1.2), 'K': (1, 0.)}
        for role, (operations, realized) in expected.items():
            native, metrics = self.run_fixed(role)
            predicted, _ = self.run_fixed(role, True)
            for key in native:
                self.assertEqual(native[key].dtype, predicted[key].dtype, (role, key))
                np.testing.assert_array_equal(native[key], predicted[key], err_msg=role + ':' + key)
            self.assertEqual(metrics['physical_operations'], operations)
            self.assertEqual(metrics['physical_operations_nominal'], operations)
            self.assertAlmostEqual(metrics['nominal_current_budget'], .6 * operations)
            self.assertAlmostEqual(metrics['realized_current_budget'], realized)
            self.assertFalse(native['edit_current'][1:].any())
        restored, _ = self.run_fixed('R')
        blocked, _ = self.run_fixed('RB')
        self.assertEqual(restored['edit_current'][0, 4, 9], .6)
        self.assertTrue(restored['dense_spikes'][0, 4, 9])
        self.assertEqual(restored['dense_synaptic'][0, 5, 126], .6)
        self.assertEqual(blocked['dense_synaptic'][0, 5, 126], 0.)
        self.assertEqual(blocked['edit_current'][0, 5, 126], -.6)
        # The reference has its own source spikes; it cannot supply realized edit current.
        killed, _ = self.run_fixed('K', True)
        self.assertTrue(killed['reference_spikes'][0, 4, 9])
        self.assertFalse(killed['dense_spikes'][0, 4, 9])
        self.assertEqual(killed['edit_current'][0, 5, 126], 0.)

    def test_unreached_edits_not_counted_as_realized(self):
        _, _, spec = fixture()
        spec['anchor_window'] = 20
        data, metrics = self.run_fixed('RB', spec=spec)
        self.assertEqual(metrics['physical_operations_nominal'], 2)
        self.assertEqual(metrics['physical_operations'], 0)
        self.assertEqual(metrics['realized_current_budget'], 0.)
        self.assertAlmostEqual(metrics['nominal_current_budget'], 1.2)
        self.assertFalse(data['edit_current'].any())

    def test_native_edited_window_independent_equations(self):
        w0, wd, spec = fixture()
        data, _ = self.run_fixed('RB')
        state, previous = np.zeros(128), np.zeros(128)
        for tick, weights in enumerate(schedule(w0, wd, spec, 'RB')):
            state *= .8
            current = weights @ previous if previous.any() else np.zeros(128)
            state += current
            state[:8] += Encoder().encode(np.zeros(4)) * 1.0 / 5.0
            np.testing.assert_array_equal(data['dense_v_pre'][0, tick], state)
            np.testing.assert_array_equal(data['dense_synaptic'][0, tick], current)
            np.testing.assert_array_equal(data['edit_current'][0, tick], (weights - wd) @ previous)
            fired = state >= .4
            state[fired] = 0.
            np.testing.assert_array_equal(data['dense_spikes'][0, tick], fired)
            np.testing.assert_array_equal(data['dense_v_post'][0, tick], state)
            previous = fired.astype(float)

    def test_closed_loop_logging_with_fake_environment(self):
        w0, wd, spec = fixture()
        results = []
        for prediction in (False, True):
            env = FakeEnv()
            with patch.object(model, 'clone', return_value=(env, env.state.astype(np.float32))) as clone:
                data, metrics = model.rollout(w0, wd, snapshot(), Encoder(), spec, 'RB', 'closed_loop', prediction)
            clone.assert_called_once()
            self.assertTrue(env.closed)
            self.assertEqual(metrics['steps'], 3)
            self.assertTrue(metrics['failed'])
            self.assertFalse(metrics['completed'])
            np.testing.assert_array_equal(data['elapsed_steps'], np.arange(3))
            np.testing.assert_array_equal(data['observations'][1:], data['next_observations'][:-1])
            np.testing.assert_array_equal(data['environment_states'][1:], data['environment_state_after'][:-1])
            np.testing.assert_array_equal(data['cart_margin'], 2.4 - np.abs(data['environment_state_after'][:, 0]))
            np.testing.assert_array_equal(data['angle_margin'], 12 * np.pi / 180 - np.abs(data['environment_state_after'][:, 2]))
            after = data['environment_state_after']
            np.testing.assert_array_equal(data['cart_outward_speed'], np.sign(after[:, 0]) * after[:, 1])
            np.testing.assert_array_equal(data['angle_outward_speed'], np.sign(after[:, 2]) * after[:, 3])
            self.assertEqual(data['counts'].dtype, np.float64)
            results.append(data)
        for key in results[0]:
            np.testing.assert_array_equal(results[0][key], results[1][key], err_msg=key)

    def test_fake_native_clock_cap_and_truncation(self):
        w0, wd, _ = fixture()
        for stop, truncated in ((500, True), (600, False)):
            env = FakeEnv(stop=stop, truncated=truncated)
            with patch.object(model, 'clone', return_value=(env, env.state.astype(np.float32))):
                data, metrics = model.rollout(w0, wd, snapshot(), Encoder(), None, 'B', 'closed_loop', False)
            self.assertEqual(env._elapsed_steps, 500)
            self.assertEqual(len(data['actions']), 500)
            self.assertEqual(metrics['completed'], truncated)
            self.assertTrue(env.closed)

    def test_modes_reset_and_replay_guards(self):
        w0, wd, _ = fixture()
        def call(**kw):
            args = dict(w0=w0, wd=wd, snapshot=snapshot(), encoder=Encoder(), spec=None,
                        role='B', mode='fixed_input', replay=np.zeros((2, 4)), prediction=False)
            args.update(kw)
            return model.rollout(**args)
        bad_snapshots = []
        for clock, limit in ((1, 500), (0, 499), (True, 500)):
            bad = snapshot()
            bad['wrappers'][0]['fields'].update(_elapsed_steps=clock, _max_episode_steps=limit)
            bad_snapshots.append(bad)
        ended = snapshot()
        ended['steps_beyond_terminated'] = 0
        for bad in bad_snapshots + [ended, {}]:
            with self.assertRaises(ValueError):
                call(snapshot=bad)
        for replay in (np.zeros((501, 4)), np.zeros((0, 4)), np.zeros((3, 8)), np.full((2, 4), np.nan), None):
            with self.assertRaises(ValueError):
                call(replay=replay)
        for mode in ('closed_loop', 'unknown'):
            with self.assertRaises(ValueError):
                call(mode=mode)

    def test_environment_closed_on_encoder_failure(self):
        w0, wd, _ = fixture()
        env, encoder = FakeEnv(), Encoder()
        with patch.object(model, 'clone', return_value=(env, env.state.astype(np.float32))), \
                patch.object(encoder, 'encode', side_effect=RuntimeError('synthetic failure')):
            with self.assertRaises(RuntimeError):
                model.rollout(w0, wd, snapshot(), encoder, None, 'B', 'closed_loop')
        self.assertTrue(env.closed)


if __name__ == '__main__':
    unittest.main()
