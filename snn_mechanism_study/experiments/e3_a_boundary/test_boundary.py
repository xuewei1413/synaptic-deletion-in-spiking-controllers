"""Focused reference, schedule, readout, snapshot and integrity checks."""

import unittest
from copy import deepcopy
from snn_mechanism_study.experiments.e1_m1.common import np, gym
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e2_m1.environment import capture
from .design import operation, output_delta, cases_for, select_anchors, SEEDS
from .kernel import directed_window, simulate
from .checks import quality


class Encoder:
    def encode(self, obs):
        return np.array([0.0, 2.0, 0.0, 1.0, 0, 0, 0, 0])


def toy():
    w = np.zeros((128, 128))
    w[8, 1], w[9, 8], w[126, 8], w[127, 9] = 0.6, -0.6, 0.6, -0.6
    return w


class OperationTests(unittest.TestCase):
    def test_sham_matches_native(self):
        w, obs = toy(), np.zeros(4)
        v = np.linspace(-0.5, 0.5, 128)
        f1, f2 = np.zeros((2,128)), np.zeros((2,128))
        a, counts, final, trace = window(w, Encoder(), v, obs, True, f1)
        b, neural, other, end, actual = directed_window(w, Encoder(), v, obs, operation(), 0, f2)
        self.assertEqual((a,a),(b,neural))
        for x,y in ((counts,other),(final,end),(f1,f2)):
            np.testing.assert_array_equal(x,y)
        for key in trace:
            np.testing.assert_array_equal(trace[key],actual[key])

    def test_promote_and_suppress(self):
        requested, actual = output_delta(np.array([0.0, 2.0]), operation("aligned",0),0,1)
        np.testing.assert_allclose(actual,[0.45,-1.65],rtol=0,atol=1e-14)
        np.testing.assert_array_equal(requested,actual)

    def test_suitable_event_preserved(self):
        _,delta = output_delta(np.array([2.0,-1.0]),operation("aligned",0),0,1)
        np.testing.assert_array_equal(delta,0)

    def test_cap_retains_unachieved_target(self):
        request,delta = output_delta(np.array([-100.0,100.0]),operation("aligned",0),0,1)
        self.assertTrue(np.all(np.abs(request)>12.8))
        np.testing.assert_array_equal(delta,[12.8,-12.8])

    def test_late_coverage_schedule(self):
        op=operation("aligned",0,15,6,3)
        for wi in range(4):
            for tick in range(1,21):
                _,delta=output_delta(np.array([0.0,2.0]),op,wi,tick)
                self.assertEqual(bool(np.any(delta)),wi<3 and tick>=15)

    def test_common_sign_and_magnitude(self):
        for sign in (-1,1):
            _,delta=output_delta(np.zeros(2),operation("common",sign),0,1)
            np.testing.assert_array_equal(delta,[sign*0.8,sign*0.8])

    def test_no_voltage_change_for_interface(self):
        _,delta=output_delta(np.zeros(2),operation("interface",1,duration=30),0,1)
        np.testing.assert_array_equal(delta,0)

    def test_native_tie_and_override(self):
        w=np.zeros((128,128))
        f=np.zeros((2,128))
        result=directed_window(w,Encoder(),np.zeros(128),np.zeros(4),operation("interface",1,duration=30),0,f)
        self.assertEqual(result[:2],(1,0))
        result=directed_window(w,Encoder(),np.zeros(128),np.zeros(4),operation("interface",1,duration=30),30,f)
        self.assertEqual(result[:2],(0,0))

    def test_native_boundary_clears_last_spike(self):
        w=np.zeros((128,128));w[126,8]=0.6
        v=np.zeros(128);v[8]=0.5
        _,_,_,_,trace=directed_window(w,Encoder(),v,np.zeros(4),operation(),0,np.zeros((2,128)))
        np.testing.assert_array_equal(trace["synaptic"][0],0)
        self.assertEqual(trace["synaptic"][1,126],0.6)

    def test_output_operation_cannot_change_hidden_fixed_response(self):
        w=toy();v=np.zeros(128);obs=np.zeros(4)
        ref=directed_window(w,Encoder(),v,obs,operation(),0,np.zeros((2,128)))[-1]
        actual=directed_window(w,Encoder(),v,obs,operation("aligned",1,1,6,10),0,np.zeros((2,128)))[-1]
        for key in ("v_pre","v_post","synaptic","spikes"):
            np.testing.assert_array_equal(ref[key][:,:126],actual[key][:,:126])

    def test_scalar_reference(self):
        w=toy();v=np.linspace(-0.5,0.5,128);obs=np.zeros(4)
        op=operation("aligned",0,15,3,3)
        result=directed_window(w,Encoder(),v,obs,op,0,np.zeros((2,128)))[-1]
        spikes=np.zeros(128);drive=Encoder().encode(obs)
        for tick in range(1,21):
            before=[]
            for j in range(128):
                value=v[j]*0.8
                value+=sum(w[j,i]*spikes[i] for i in range(128))
                if j<8:value+=drive[j]*1.0/5.0
                before.append(value)
            v=np.array(before)
            if 15<=tick<18:
                if v[126]<0.4:v[126]+=min(12.8,0.45-v[126])
                if v[127]>=0.4:v[127]+=max(-12.8,0.35-v[127])
            np.testing.assert_allclose(v,result["v_pre"][tick-1],rtol=0,atol=1e-12)
            spikes=(v>=0.4).astype(float);v[spikes.astype(bool)]=0
            np.testing.assert_array_equal(spikes,result["spikes"][tick-1])

    def test_invalid_grid(self):
        for kwargs in (dict(phase=20),dict(coverage=7),dict(duration=30),dict(arm="aligned",direction=2)):
            with self.assertRaises(ValueError):operation(**kwargs)

    def test_grid_counts(self):
        a=dict(id="test",network_seed=SEEDS[0])
        cal,full=cases_for(a,True),cases_for(a,False)
        self.assertEqual((len(cal),len(full)),(46,84))
        self.assertEqual(sum(c["mode"]=="closed_loop" for c in cal),5)
        self.assertEqual(sum(c["mode"]=="closed_loop" for c in full),43)
        self.assertEqual(len({c["id"] for c in full}),84)

    def test_tampered_operation_rejected(self):
        op=operation();op["cap"]=100
        with self.assertRaises(ValueError):output_delta(np.zeros(2),op,0,1)


class FeedbackTests(unittest.TestCase):
    def test_real_environment_and_time_limit(self):
        env=gym.make("CartPole-v1");obs,_=env.reset(seed=31)
        try:
            env._elapsed_steps=499
            snap=capture(env,obs)
        finally:env.close()
        initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.zeros(128),window_counts=np.zeros(128))
        data,ending=simulate(toy(),Encoder(),initial,operation(),snapshot=snap)
        self.assertEqual(len(data["actions"]),1)
        self.assertTrue(data["truncated"][-1])
        self.assertTrue(ending["environment_advanced"])

    def test_environment_responds_to_override(self):
        env=gym.make("CartPole-v1");obs,_=env.reset(seed=31)
        try:snap=capture(env,obs)
        finally:env.close()
        initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.zeros(128),window_counts=np.zeros(128))
        d0,_=simulate(toy(),Encoder(),initial,operation("interface",0,duration=30),snapshot=snap)
        d1,_=simulate(toy(),Encoder(),initial,operation("interface",1,duration=30),snapshot=snap)
        self.assertFalse(np.array_equal(d0["next_observations"][0],d1["next_observations"][0]))
        np.testing.assert_array_equal(d1["observations"][1],d1["next_observations"][0])

    def test_fixed_length_and_input_contract(self):
        initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.zeros(128),window_counts=np.zeros(128))
        d,e=simulate(toy(),Encoder(),initial,operation(),inputs=np.zeros((20,4)))
        self.assertEqual(len(d["actions"]),20)
        self.assertFalse(e["environment_advanced"])
        with self.assertRaises(ValueError):simulate(toy(),Encoder(),initial,operation(),inputs=np.zeros((6,4)))
        with self.assertRaises(ValueError):simulate(toy(),Encoder(),initial,operation())

    def test_reject_output_feedback(self):
        initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.zeros(128),window_counts=np.zeros(128))
        w=toy();w[8,126]=0.6
        with self.assertRaises(ValueError):simulate(w,Encoder(),initial,operation(),inputs=np.zeros((20,4)))

    def test_reject_uncleared_boundary(self):
        initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.ones(128),window_counts=np.zeros(128))
        with self.assertRaises(ValueError):simulate(toy(),Encoder(),initial,operation(),inputs=np.zeros((20,4)))

    def test_inputs_preserved(self):
        w=toy();initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.zeros(128),window_counts=np.zeros(128))
        inputs=np.zeros((20,4));before=deepcopy(initial)
        simulate(w,Encoder(),initial,operation("aligned",1,1,6,10),inputs=inputs)
        for key in initial:np.testing.assert_array_equal(initial[key],before[key])
        np.testing.assert_array_equal(inputs,0);np.testing.assert_array_equal(w,toy())


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.initial=dict(v=np.zeros(128),filters=np.zeros((2,128)),previous_spikes=np.zeros(128),window_counts=np.zeros(128))
        self.data,self.ending=simulate(toy(),Encoder(),self.initial,operation(),inputs=np.zeros((20,4)))
        self.ref=deepcopy(self.data)

    def test_saved_quality(self):
        self.assertTrue(quality(self.data,self.ending,toy(),Encoder(),self.initial,None,operation(),self.ref)["passed"])

    def test_reject_changed_voltage(self):
        self.data["dense_v_pre"][0,0,10]+=0.01
        with self.assertRaises((ValueError,AssertionError)):
            quality(self.data,self.ending,toy(),Encoder(),self.initial,None,operation(),self.ref)

    def test_reject_wrong_readout(self):
        self.data["actions"][0]=1-self.data["actions"][0]
        with self.assertRaises((ValueError,AssertionError)):
            quality(self.data,self.ending,toy(),Encoder(),self.initial,None,operation(),self.ref)

    def test_reject_changed_current(self):
        self.data["dense_synaptic"][0,0,126]=0.6
        with self.assertRaises((ValueError,AssertionError)):
            quality(self.data,self.ending,toy(),Encoder(),self.initial,None,operation(),self.ref)


class SelectionTests(unittest.TestCase):
    def pool(self):
        result=[]
        for seed in SEEDS:
            for episode in range(261026000,261026010):
                states=np.zeros((400,4));states[:,2]=0.01+(episode%10)*0.001
                states[::2,3]=0.1;states[1::2,3]=-0.1
                result.append(dict(network_seed=seed,episode_seed=episode,states=states,steps=400,
                                   record_unit="n{}_e{}".format(seed,episode)))
        return result

    def test_selection_untreated_and_deterministic(self):
        pool=self.pool();a,c=select_anchors(pool);b,d=select_anchors(list(reversed(pool)))
        self.assertEqual(a,b);self.assertEqual(c,d);self.assertEqual(len(a),32)
        self.assertTrue(all(x["episode_seed"]!=261026000 for x in a))
        for seed in SEEDS:
            selected=[x for x in a if x["network_seed"]==seed]
            self.assertGreaterEqual(len({x["episode_seed"] for x in selected}),4)
            self.assertEqual(len({(x["band"],x["motion"]) for x in selected}),4)

    def test_missing_cell_not_silently_replaced(self):
        pool=self.pool()
        for record in pool:record["states"][:,3]=0.1
        with self.assertRaises(ValueError):select_anchors(pool)


if __name__=="__main__":unittest.main()
