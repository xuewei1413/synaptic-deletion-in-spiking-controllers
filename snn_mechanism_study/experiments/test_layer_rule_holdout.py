"""Synthetic rule checks only; no new task episodes."""

import inspect
import unittest
import numpy as np

from .layer_rule_holdout_rules import PHASES, early_risk, phase_description, features, evaluate_risk, baselines


class LayerRuleTests(unittest.TestCase):
    def trace(self):
        return {"actions": np.zeros(6, int), "counts": np.zeros((6,128)),
                "dense_spikes": np.zeros((6,20,128), bool), "dense_synaptic": np.zeros((6,20,128))}

    def test_no_change(self):
        self.assertEqual(phase_description(self.trace(), self.trace())["phase"], PHASES[0])

    def test_current_not_firing(self):
        a,b=self.trace(),self.trace(); b["dense_synaptic"][0,0,126]=.6
        self.assertEqual(phase_description(a,b)["phase"], PHASES[1])

    def test_timing_only_is_not_no_change(self):
        a,b=self.trace(),self.trace()
        a["dense_spikes"][0,1,126]=True; b["dense_spikes"][0,2,126]=True
        a["counts"][0,126]=b["counts"][0,126]=1
        x=phase_description(a,b)
        self.assertEqual(x["phase"],PHASES[2]); self.assertTrue(x["timing_only"])

    def test_count_change_without_action(self):
        a,b=self.trace(),self.trace(); b["counts"][0,126]=1; b["dense_spikes"][0,1,126]=True
        self.assertEqual(phase_description(a,b)["phase"],PHASES[2])

    def test_action_has_priority(self):
        a,b=self.trace(),self.trace(); b["actions"][0]=1; b["counts"][0,127]=1; b["dense_spikes"][0,0,127]=True
        self.assertEqual(phase_description(a,b)["phase"],PHASES[3])

    def test_short_probe_is_not_six_window_evidence(self):
        a=self.trace(); a["actions"]=a["actions"][:3]
        with self.assertRaises(ValueError): phase_description(a,self.trace())

    def test_early_score_has_no_future_arguments(self):
        self.assertEqual(list(inspect.signature(early_risk).parameters),["phase","rule"])
        self.assertEqual(early_risk(PHASES[2],{"phase":{PHASES[2]:{"risk":.3}}}),.3)

    def test_feature_orientation(self):
        w=np.zeros((128,128)); w[9,8]=-.6; w[126,9]=.6
        d=w.copy(); d[9,8]=0
        x=features(w,d)
        self.assertEqual(x[:3],[1.,1.,1/118])

    def test_zero_deletion_has_no_static_knn(self):
        with self.assertRaises(ValueError): features(np.zeros((128,128)),np.zeros((128,128)))

    def test_macro_brier_is_parent_equal(self):
        records=[]
        for n,y in [(1,0),(2,1),(2,1),(2,1)]:
            records.append({"network_seed":n,"baseline_complete":True,"new_failure":bool(y),"risk":dict.fromkeys(("dose","static","early","full"),0.)})
        r=evaluate_risk(records)["early"]
        self.assertEqual(r["macro_brier"],.5); self.assertEqual(r["pooled_brier"],.75)

    def test_background_failures_not_new_damage(self):
        r=evaluate_risk([{"network_seed":1,"baseline_complete":False,"new_failure":False,"risk":dict.fromkeys(("dose","static","early","full"),.8)}])
        self.assertEqual(r["early"]["n"],0)

    def test_static_ties_are_deterministic(self):
        rule={"scale":[1]*6,"nearest_k":1,"dose":{"0.05":{"risk":.2,"phase_probabilities":[0,1,0,0]}},
              "prototypes":[{"id":"b","x":[0]*6,"risk":.9,"phase_probabilities":[0,0,0,1]},
                            {"id":"a","x":[0]*6,"risk":.1,"phase_probabilities":[1,0,0,0]}]}
        out=baselines([0]*6,.05,rule)
        self.assertEqual(out["nearest_prototypes"],["a"]); self.assertEqual(out["static_risk"],.1)


if __name__=="__main__": unittest.main()
