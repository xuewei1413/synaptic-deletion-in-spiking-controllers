import unittest
from unittest.mock import patch
import numpy as np
from .shared_mechanism_cross_core import scaled_snapshot,compare_features,ledger,run_branch,extract
from .e2_m1.environment import capture,clone
from .e1_m1.common import gym
from .e1_m1.dynamics import window
from .e5e_automatic_protection_model import AutomaticMemory


class CrossChecks(unittest.TestCase):
    def test_scale_and_copy_without_steps(self):
        with patch('gymnasium.envs.classic_control.cartpole.CartPoleEnv.step',side_effect=AssertionError('No step')) as step:
            env=gym.make('CartPole-v1'); obs,_=env.reset(seed=0)
            base=capture(env,obs); env.close(); cp=scaled_snapshot(base,2.)
            np.testing.assert_array_equal(cp['state'],np.asarray(base['state'])*2)
            copy,ob=clone(cp)
            try: self.assertEqual(capture(copy,ob),cp); self.assertEqual(copy._elapsed_steps,0)
            finally: copy.close()
            self.assertEqual(step.call_count,0)
    def test_unregistered_scale(self):
        with self.assertRaises(ValueError): scaled_snapshot({},3.)
    def test_native_scale_no_mutation(self):
        x={'state':[.01,.02,.03,.04],'observation':[.01,.02,.03,.04],'wrappers':[{'fields':{'_elapsed_steps':0}}]}
        y=scaled_snapshot(x,2.); self.assertEqual(x['state'][0],.01); self.assertEqual(y['state'][0],.02)
    def test_synthetic_zero_predictor_native_order(self):
        class Encoder:
            def encode(self,obs): return np.array([.1,.2,.3,.4,.5,.6,.7,.8])
        w=np.zeros((128,128)); initial=np.zeros(128); enc=Encoder()
        a,c,v,t=window(w,enc,initial,np.zeros(4),True)
        model=AutomaticMemory(w,w,initial,'automatic'); b,d,s=model.forward(enc.encode(np.zeros(4))/5.)
        self.assertEqual(a,b); np.testing.assert_array_equal(c,d);np.testing.assert_array_equal(v,model.state())
        np.testing.assert_array_equal(t['v_pre'],s['dense_v_pre']); np.testing.assert_array_equal(t['spikes'],s['dense_spikes'])
    def test_mechanism_missing_events_are_not_ignored(self):
        a={'event_accounts':[]}; b={'event_accounts':[{'window_zero':0,'tick_zero':2,'neuron':126,'incoming':[],'dominant_terms':['history'],'term_signs':{}}]}
        self.assertFalse(compare_features(a,b)['output_event_set_exact'])
    def test_effective_state_used_for_history(self):
        def data(): return {'start_v':np.zeros((1,128)),'effective_v_post':np.zeros((1,20,128)),'dense_v_post':np.zeros((1,20,128)),'dense_v_pre':np.zeros((1,20,128)),'dense_spikes':np.zeros((1,20,128),bool)}
        a,b=data(),data(); b['effective_v_post'][0,0,8]=-.6;b['dense_v_pre'][0,1,8]=-.48
        x=ledger(a,b,np.zeros((128,128)),np.zeros((128,128)),0,1,8)
        self.assertEqual(x['terms']['history'],-.48); self.assertEqual(x['dominant_terms'],['history'])
    def test_truth_gate_refuses_missing_predictions(self):
        from pathlib import Path
        from .shared_mechanism_cross import prediction_gate
        with patch('snn_mechanism_study.experiments.shared_mechanism_cross.complete',return_value=None):
            with self.assertRaises(ValueError): prediction_gate(Path('uncreated_test_root'))
    def test_full_logger_zero_dtype_and_values(self):
        class Encoder:
            def encode(self,obs): return np.ones(8)
        class Env:
            def __init__(self): self.unwrapped=self; self.state=np.zeros(4); self._elapsed_steps=0
            def step(self,action):
                self._elapsed_steps+=1
                return np.zeros(4,np.float32),1.,self._elapsed_steps==2,False,{}
            def close(self): pass
        w=np.zeros((128,128)); w[8,0]=.6;w[126,8]=.6
        with patch('snn_mechanism_study.experiments.shared_mechanism_cross_core.clone',side_effect=lambda x:(Env(),np.zeros(4,np.float32))):
            p,_=run_branch(w,w,{},Encoder(),True); a,_=run_branch(w,w,{},Encoder(),False)
        for field in a:
            self.assertEqual(a[field].dtype,p[field].dtype,field)
            np.testing.assert_array_equal(a[field],p[field])
        f=extract(a,a,w,w)
        self.assertIsNone(f['first_action_window_one']); self.assertIsNone(f['first_output_event'])
    def test_history_components_and_parent_ledger(self):
        class Encoder:
            def encode(self,obs): return np.ones(8)
        def series(w):
            v=np.zeros(128); rows={}
            for _ in range(2):
                old=v.copy();a,c,v,tr=window(w,Encoder(),v,np.zeros(4),True)
                values={**{'dense_'+k:z for k,z in tr.items()},'effective_v_post':tr['v_post'],'start_v':old,'actions':a,'counts':c,
                    'observations':np.zeros(4),'environment_states':np.zeros(4),'elapsed_steps':0}
                for k,z in values.items(): rows.setdefault(k,[]).append(z)
            return {k:np.asarray(z) for k,z in rows.items()}
        w=np.zeros((128,128));w[8,0]=.6;w[9,8]=.6;w[126,9]=.6;wd=w.copy();wd[9,8]=0
        f=extract(series(w),series(wd),w,wd)
        self.assertIsNotNone(f['first_output_event']);self.assertGreater(len(f['event_accounts']),0)
        for x in f['event_accounts']:
            self.assertAlmostEqual(sum(x['history_components'].values()),x['terms']['history'])
            for item in x['incoming']:
                if 'parent' in item: self.assertIn('history_components',item['parent'])


if __name__=='__main__':unittest.main()
