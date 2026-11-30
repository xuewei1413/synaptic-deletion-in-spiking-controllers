"""Autonomous environment, termination, prefix and outcome regression checks."""

from copy import deepcopy
import inspect
import unittest

from snn_mechanism_study.experiments.e1_m1.common import np, gym
from snn_mechanism_study.experiments.e2_m1.environment import capture,clone
from snn_mechanism_study.experiments.e3_b_pilot.test_pilot import initial,ZeroEncoder,sham,operation
from .kernel import simulate
from .metrics import quality,paired_measures


def snapshot(clock=497,state=None):
    env=gym.make("CartPole-v1")
    try:
        env.reset(seed=261026999)
        env.unwrapped.state=np.zeros(4) if state is None else np.array(state,dtype=float)
        env._elapsed_steps=clock
        return capture(env,np.asarray(env.unwrapped.state,dtype=np.float32))
    finally:
        env.close()


def model():
    w=np.zeros((128,128));w[127,8]=0.6
    return w


class ClosedLoopTests(unittest.TestCase):
    def test_clone_exact_and_independent(self):
        s=snapshot()
        a,oa=clone(s);b,ob=clone(s)
        try:
            self.assertEqual(capture(a,oa),s)
            self.assertEqual(capture(b,ob),s)
            self.assertIsNot(a.unwrapped.np_random,b.unwrapped.np_random)
            a.step(1)
            self.assertEqual(capture(b,ob),s)
        finally:
            a.close();b.close()

    def test_zero_branch_and_full_record(self):
        s=snapshot();start=initial();w=model();enc=ZeroEncoder()
        data,end=simulate(w,enc,s,start,sham())
        self.assertEqual(len(data["actions"]),3)
        self.assertEqual(data["dense_spikes"].shape,(3,20,128))
        m=quality(data,end,s,start,w,enc,sham(),data,data)
        self.assertTrue(m["maintained_to_cap"])
        self.assertEqual(m["lost_steps"],0)

    def test_own_actions_change_future_observations(self):
        s=snapshot();w=model();enc=ZeroEncoder()
        base,_=simulate(w,enc,s,initial(),sham())
        data,end=simulate(w,enc,s,initial(),operation())
        self.assertEqual(int(base["actions"][0]),0)
        self.assertEqual(int(data["actions"][0]),1)
        self.assertFalse(np.array_equal(base["observations"][1],data["observations"][1]))
        self.assertEqual(quality(data,end,s,initial(),w,enc,operation(),base)["first_action_difference_window"],1)

    def test_no_future_reference_argument(self):
        self.assertEqual(tuple(inspect.signature(simulate).parameters),("weights","encoder","snapshot","initial","op"))
        with self.assertRaises(TypeError):
            simulate(model(),ZeroEncoder(),snapshot(),initial(),sham(),future_observations=np.zeros((6,4)))

    def test_real_termination_stops_immediately(self):
        s=snapshot(10,[2.399,1.,0.,0.])
        data,end=simulate(model(),ZeroEncoder(),s,initial(),sham())
        self.assertEqual(len(data["actions"]),1)
        self.assertTrue(data["terminated"][-1])
        self.assertFalse(data["truncated"][-1])
        self.assertEqual(end["elapsed_steps_end"],11)

    def test_simultaneous_terminal_and_cap(self):
        s=snapshot(499,[2.399,1.,0.,0.])
        data,_=simulate(model(),ZeroEncoder(),s,initial(),sham())
        measures=paired_measures(data,data)
        self.assertTrue(data["terminated"][-1] and data["truncated"][-1])
        self.assertEqual(measures["termination_kind"],"boundary_termination")
        self.assertFalse(measures["maintained_to_cap"])

    def test_window_spikes_clear(self):
        data,_=simulate(model(),ZeroEncoder(),snapshot(),initial(),operation())
        np.testing.assert_array_equal(data["dense_synaptic"][:,0],0)
        np.testing.assert_array_equal(data["start_v"][1:],data["window_final_v"][:-1])

    def test_reject_invalid_initial_spikes(self):
        start=initial();start["previous_spikes"][8]=1
        with self.assertRaises(ValueError):
            simulate(model(),ZeroEncoder(),snapshot(),start,sham())

    def test_reject_output_feedback(self):
        w=model();w[8,127]=0.6
        with self.assertRaises(ValueError):
            simulate(w,ZeroEncoder(),snapshot(),initial(),sham())

    def test_inputs_not_mutated(self):
        s,start,w=snapshot(),initial(),model();saved=deepcopy(s)
        simulate(w,ZeroEncoder(),s,start,operation())
        self.assertEqual(s,saved)
        np.testing.assert_array_equal(start["v"],0)
        np.testing.assert_array_equal(start["filters"],0)
        np.testing.assert_array_equal(w,model())

    def test_quality_rejects_forged_environment(self):
        s=snapshot();w=model();enc=ZeroEncoder()
        base,_=simulate(w,enc,s,initial(),sham())
        data,end=simulate(w,enc,s,initial(),operation())
        data["environment_state_after"][0,0]+=0.001
        with self.assertRaises(AssertionError):
            quality(data,end,s,initial(),w,enc,operation(),base)

    def test_quality_rejects_changed_readout(self):
        s=snapshot();w=model();enc=ZeroEncoder()
        data,end=simulate(w,enc,s,initial(),sham())
        base=deepcopy(data);data["actions"][0]=1
        with self.assertRaises(AssertionError):
            quality(data,end,s,initial(),w,enc,sham(),base)

    def test_quality_rejects_unregistered_voltage(self):
        s=snapshot();w=model();enc=ZeroEncoder()
        data,end=simulate(w,enc,s,initial(),sham());base=deepcopy(data)
        data["dense_v_pre"][1,0,9]=-0.1
        data["dense_v_post"][1,0,9]=-0.1
        with self.assertRaises(ValueError):
            quality(data,end,s,initial(),w,enc,sham(),base)

    def test_prefix_must_match_before_first_action(self):
        s=snapshot();w=model();enc=ZeroEncoder()
        data,end=simulate(w,enc,s,initial(),operation())
        reference=deepcopy(data);reference["observations"][0,0]+=0.001
        with self.assertRaises(AssertionError):
            quality(data,end,s,initial(),w,enc,operation(),reference)

    def test_fixed_prefix_not_required_after_divergence(self):
        s=snapshot();w=model();enc=ZeroEncoder()
        base,_=simulate(w,enc,s,initial(),sham())
        data,end=simulate(w,enc,s,initial(),operation())
        fixed=deepcopy(data);fixed["observations"][1:]=123
        self.assertEqual(quality(data,end,s,initial(),w,enc,operation(),base,fixed)["fixed_input_prefix_windows_checked"],1)


if __name__=="__main__":
    unittest.main()
