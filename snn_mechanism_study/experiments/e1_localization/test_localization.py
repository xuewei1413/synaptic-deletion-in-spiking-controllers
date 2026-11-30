"""Finite engineering fixtures for source continuity and voltage-only operations."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snn_mechanism_study.experiments.e1_m1.common import (
    STUDY, PROJECT, np, gym, sys, config, scaffold, ObservationEncoder, UnifiedSNNController,
    read_json, write_json, new_unit, seal, sha256, npz,
)
from snn_mechanism_study.experiments.e1_m1.search import initialize
from snn_mechanism_study.experiments.e1_m1.dynamics import window, history_probes
from .kernel import (GROUPS, CONDITIONS, snapshot, intervene, continue_windows,
                     simulate_case, effects, interactions, conditional_effects)
from .run import request_pause, check_pause, Paused, execute_case
from .storage import verify_run


def temporary():
    parent = STUDY / "results/_test_e1_localization"
    parent.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=parent)


def fixture():
    sc = scaffold(261027000)
    adjacency = initialize(261027000, config(True))["population"][0]
    encoder = ObservationEncoder.identity(4)
    ctrl = UnifiedSNNController(sc, adjacency, encoder)
    rng = np.random.RandomState(261027008)
    observations = rng.normal(scale=0.2, size=(6,4))
    voltage = rng.uniform(-0.2, 0.2, size=128)
    values = {k: [] for k in ("start_v", "counts", "actions", "v_pre", "v_post", "synaptic", "spikes")}
    for obs in observations:
        values["start_v"].append(voltage.copy())
        action, counts, voltage, trace = window(ctrl.W, encoder, voltage, obs, True)
        values["actions"].append(action)
        values["counts"].append(counts)
        for key, value in trace.items(): values[key].append(value)
    anchor = {**{k: np.asarray(v) for k, v in values.items()}, "observations": observations}
    old_probe, _ = history_probes(adjacency, sc, encoder, anchor, index=0)
    return sc, adjacency, encoder, anchor, old_probe


class ConditionTests(unittest.TestCase):
    def test_complete_factorial_and_controls(self):
        self.assertEqual(len(GROUPS), 7)
        self.assertEqual(len(CONDITIONS), 15)
        self.assertEqual({frozenset(v['group']) for v in CONDITIONS if v['kind']=='reset'},
                         {frozenset(v) for v in ('I','H','O','IH','IO','HO','IHO')})

    def test_operation_support_and_budget(self):
        v = np.linspace(-0.8,0.3,128)
        for group in GROUPS:
            a, da = intervene(v,group,'reset')
            b, db = intervene(v,group,'mirror')
            np.testing.assert_array_equal(np.abs(da),np.abs(db))
            np.testing.assert_array_equal(a+b,2*v)
        np.testing.assert_array_equal(v,np.linspace(-0.8,0.3,128))

    def test_invalid_operations_rejected(self):
        for group, kind in (('X','reset'),('II','reset'),('I','sham'),('','reset')):
            with self.assertRaises(ValueError): intervene(np.zeros(128),group,kind)

    def test_zero_amplitude_not_effective_voltage_change(self):
        sc, adj, encoder, anchor, old = fixture()
        anchor = {k: v.copy() for k,v in anchor.items()}
        anchor['start_v'][0]=0
        # No archived response is claimed for this deliberately altered fixture.
        _, result = simulate_case(anchor,sc,adj,encoder,1,'constant')
        self.assertTrue(all(not row['voltage_changed'] for row in effects(result)))


class TimingTests(unittest.TestCase):
    def test_snapshot_reconstruction(self):
        _,_,_,anchor,_ = fixture()
        for phase in (1,5,15):
            v, prev, count = snapshot(anchor,phase)
            if phase==1:
                np.testing.assert_array_equal(v,anchor['start_v'][0])
                np.testing.assert_array_equal(prev,0)
                np.testing.assert_array_equal(count,0)
            else:
                np.testing.assert_array_equal(v,anchor['v_post'][0,phase-2])
                np.testing.assert_array_equal(prev,anchor['spikes'][0,phase-2])
                np.testing.assert_array_equal(count,anchor['spikes'][0,:phase-1].sum(0))

    def test_phase_validation(self):
        _,_,_,anchor,_ = fixture()
        with self.assertRaises(ValueError): snapshot(anchor,2)

    def test_spike_and_prefix_counts_survive_internal_operation(self):
        w, v, prev, count = np.zeros((128,128)), np.zeros(128), np.zeros(128), np.zeros(128)
        w[126,8]=0.6
        prev[8]=1
        count[126]=2
        result=continue_windows(w,ObservationEncoder.identity(4),v,prev,count,np.zeros((6,4)),5)
        self.assertTrue(result['spikes'][0,126])
        self.assertEqual(result['native_counts'][0,126],3)
        np.testing.assert_array_equal(prev[8],1)
        np.testing.assert_array_equal(count[126],2)

    def test_native_boundary_clears_previous_spikes(self):
        w, v, prev = np.zeros((128,128)), np.zeros(128), np.zeros(128)
        w[9,8]=w[8,9]=0.6
        prev[8]=1
        result=continue_windows(w,ObservationEncoder.identity(4),v,prev,np.zeros(128),np.zeros((6,4)),5)
        self.assertGreater(result['native_counts'][0,8:10].sum(),0)
        self.assertEqual(result['native_counts'][1:,8:10].sum(),0)

    def test_partial_continuations_match_original_trace(self):
        sc, adj, encoder, anchor, old=fixture()
        for phase in (1,5,15):
            inputs,result=simulate_case(anchor,sc,adj,encoder,phase,'replay',old)
            self.assertEqual(result['v_post'].shape,(15,121-phase,128))
            np.testing.assert_array_equal(result['native_counts'][0],anchor['counts'])
            np.testing.assert_array_equal(inputs['prefix_counts'],anchor['spikes'][0,:phase-1].sum(0))

    def test_constant_continuity_with_original_pilot(self):
        sc,adj,encoder,anchor,old=fixture()
        for phase in (1,5,15): simulate_case(anchor,sc,adj,encoder,phase,'constant',old)

    def test_source_anchor_unchanged(self):
        sc,adj,encoder,anchor,old=fixture()
        before={k:v.copy() for k,v in anchor.items()}
        simulate_case(anchor,sc,adj,encoder,15,'replay',old)
        for key in anchor: np.testing.assert_array_equal(anchor[key],before[key])

    def test_scalar_reference_for_internal_state(self):
        w=np.zeros((128,128))
        w[9,8]=0.6
        w[126,9]=0.6
        v=np.zeros(128)
        previous=np.zeros(128)
        previous[8]=1
        count=np.zeros(128)
        count[126]=2
        encoder=ObservationEncoder.identity(4)
        result=continue_windows(w,encoder,v,previous,count,np.zeros((6,4)),15)
        measured=[]
        for window_index in range(6):
            if window_index:
                previous=np.zeros(128)
                count=np.zeros(128)
            for _ in range(15 if window_index==0 else 1,21):
                new=np.array([v[j]*0.8+sum(float(w[j,i])*float(previous[i]) for i in range(128)) for j in range(128)])
                previous=(new>=0.4).astype(float)
                new[previous.astype(bool)]=0
                v=new
                count+=previous
                measured.append(v.copy())
        np.testing.assert_array_equal(result['v_post'],np.asarray(measured))


class ContrastTests(unittest.TestCase):
    def test_factorial_and_conditional_contrasts(self):
        responses=np.zeros((15,6,128))
        for i,d in enumerate(CONDITIONS):
            I,H,O=(int(c in d['group']) for c in 'IHO')
            responses[i,:,-2]=2*I+3*H+5*O+7*I*H+11*I*O+13*H*O+17*I*H*O
        result={'native_counts':responses}
        records=interactions(result)
        self.assertEqual(len(records),7)
        lookup={(r['factors'],r['fixed_reset']):r for r in records}
        self.assertEqual(lookup[('IH','')]['count_contrast'][0][0],7)
        self.assertEqual(lookup[('IH','O')]['count_contrast'][0][0],24)
        self.assertEqual(lookup[('IHO','')]['count_contrast'][0][0],17)
        conditioned=conditional_effects(result)
        self.assertEqual(len(conditioned),12)
        self.assertEqual(next(r for r in conditioned if r['factor']=='I' and r['fixed_reset']=='HO')['count_contrast'][0][0],37)

    def test_additive_fixture_has_no_interaction(self):
        responses=np.zeros((15,6,128))
        for i,d in enumerate(CONDITIONS): responses[i,:,-2]=sum('IHO'.index(c)+1 for c in d['group'])
        self.assertTrue(all(not r['sequence_nonzero'] for r in interactions({'native_counts':responses})))


class SaveAndResumeTests(unittest.TestCase):
    def test_complete_orphan_reused_without_simulation(self):
        with temporary() as tmp:
            root=Path(tmp)
            case={'id':'fixture'}
            folder=new_unit(root/'units/fixture')
            write_json(folder/'case.json',case)
            write_json(folder/'quality.json',{'available':True,'passed':True})
            seal(folder)
            with patch('snn_mechanism_study.experiments.e1_localization.run.load_anchor',side_effect=AssertionError('must not run')):
                actual,reused=execute_case(root,{},case,None)
            self.assertEqual(actual,folder)
            self.assertTrue(reused)

    def test_existing_identity_mismatch_rejected(self):
        with temporary() as tmp:
            root=Path(tmp)
            folder=new_unit(root/'units/fixture')
            write_json(folder/'case.json',{'id':'different'})
            seal(folder)
            with self.assertRaisesRegex(ValueError,'identity'):
                execute_case(root,{}, {'id':'fixture'},None)

    def test_failure_not_silently_retried(self):
        with temporary() as tmp:
            root=Path(tmp)
            folder=new_unit(root/'units/fixture')
            write_json(folder/'failure.json',{'quality_failed':True})
            with self.assertRaisesRegex(ValueError,'Review prior'):
                execute_case(root,{}, {'id':'fixture'},None)

    def test_incomplete_attempt_retained_and_rebuilt(self):
        with temporary() as tmp:
            root=Path(tmp)
            folder=new_unit(root/'units/fixture')
            write_json(folder/'partial.json',{'incomplete':True})
            with patch('snn_mechanism_study.experiments.e1_localization.run.load_anchor',return_value=None):
                actual,reused=execute_case(root,{'minimum_free_bytes':0},{'id':'fixture','record':'unused'},None)
            self.assertFalse(reused)
            self.assertNotEqual(actual,folder)
            self.assertTrue((folder/'partial.json').exists())
            self.assertFalse(read_json(actual/'quality.json')['available'])

    def test_saved_arrays_and_quality_roundtrip(self):
        sc,adj,encoder,anchor,old=fixture()
        _,results=simulate_case(anchor,sc,adj,encoder,5,'replay',old)
        with temporary() as tmp:
            folder=Path(tmp)
            npz(folder/'responses.npz',**results)
            with np.load(folder/'responses.npz',allow_pickle=False) as values:
                for key in results: np.testing.assert_array_equal(values[key],results[key])

    def test_pause_acknowledged_once(self):
        with temporary() as tmp:
            root=Path(tmp)
            (root/'control_requests').mkdir()
            write_json(root/'plan.json',{'development':True})
            request_pause(root,1)
            state={'completed_cases':0,'acknowledged_requests':[]}
            check_pause(root,state)
            state['completed_cases']=1
            with self.assertRaises(Paused): check_pause(root,state)
            check_pause(root,state)

    def test_input_hash_corruption_rejected(self):
        with temporary() as tmp:
            root=Path(tmp)
            source=root/'input.json'
            write_json(source,{'original':True})
            write_json(root/'plan.json',{'conditions':CONDITIONS,'cases':[]})
            write_json(root/'manifest.json',{'python':sys.version,'numpy':np.__version__,'gymnasium':gym.__version__,
                'plan_sha256':sha256(root/'plan.json'),'source_sha256':{},
                'input_sha256':{source.relative_to(PROJECT).as_posix():sha256(source)}})
            verify_run(root)
            write_json(source,{'changed':True})
            with self.assertRaisesRegex(ValueError,'Source input changed'): verify_run(root)


if __name__ == '__main__':
    unittest.main()
