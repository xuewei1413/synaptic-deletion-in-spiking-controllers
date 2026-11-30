"""Focused tests for paired endpoints and finite, nonmonotone boundaries."""

import unittest
from copy import deepcopy
from snn_mechanism_study.experiments.e1_m1.common import np
from .core import loss,boundary,longest_run,groups,make_curves,paired_factor,contrasting_pairs,aggregate


def row(duration=1,phase=1,direction=0,coverage=1,L=0.0,baseline=True):
    return dict(case_id="d{}_p{}_r{}_k{}".format(duration,phase,direction,coverage),anchor_id="a",network_seed=1,
        direction=direction,phase=phase,coverage=coverage,duration=duration,baseline_cap=baseline,
        strict_preserved=baseline and L<=0,extra_failure=baseline and L>0,lost_steps=round(L*100),loss=L,D100=L,
        terminated=L>0,fixed_action_changed=True,closed_action_changed=True,fixed_first_counts=[16,17],
        fixed_first_delta=[0,1],fixed_first_favored_margin_delta=1,fixed_budget_l2=0.5)


class BoundaryTests(unittest.TestCase):
    def test_negative_loss_preserved(self):
        self.assertEqual(loss(50,75,100),-0.25)
        self.assertEqual(loss(100,80,200),0.1)

    def test_invalid_horizon(self):
        for args in ((0,1,100),(10,11,10),(10,10,0)):
            with self.assertRaises(ValueError):loss(*args)

    def test_nonmonotonic_boundary(self):
        r=boundary([1,3,10],[True,False,True])
        self.assertEqual(r["pattern"],"SFS");self.assertTrue(r["nonmonotone"])
        self.assertEqual(r["contiguous_safe_prefix"],1);self.assertEqual(r["first_failed_level"],3)

    def test_right_endpoint_not_failure(self):
        r=boundary([1,3,10],[True,True,True])
        self.assertIsNone(r["first_failed_level"]);self.assertEqual(r["contiguous_safe_prefix"],10)

    def test_first_level_failure(self):
        r=boundary([1,3,10],[False,False,False])
        self.assertEqual((r["contiguous_safe_prefix"],r["first_failed_level"]),(0,1))

    def test_longest_run(self):
        self.assertEqual(longest_run([False,True,True,False,True]),2)
        self.assertEqual(longest_run([]),0)

    def test_missing_grid_rejected(self):
        with self.assertRaises(ValueError):make_curves([row(1),row(3)],"duration",[1,3,10])

    def test_full_curve_and_background(self):
        r=make_curves([row(10,L=0),row(1,L=0),row(3,L=0.2)],"duration",[1,3,10])[0]
        self.assertEqual(r["pattern"],"SFS")
        r=make_curves([row(1,L=0,baseline=False),row(3,L=.2,baseline=False),row(10,L=-.1,baseline=False)],"duration",[1,3,10])[0]
        self.assertFalse(r["baseline_cap"]);self.assertEqual(r["nonworsening_pattern"],"SFS")

    def test_phase_pairs(self):
        p=paired_factor([row(phase=1),row(phase=15,L=.4)],"phase",1,15)[0]
        self.assertEqual(p["loss_b_minus_a"],.4);self.assertTrue(p["only_b_failed"])
        self.assertTrue(p["same_first_counts"])

    def test_nested_group_values(self):
        result=groups([row(),row(3)], ["fixed_first_counts"])
        self.assertEqual(len(result),1)

    def test_exact_count_counterexample(self):
        result=contrasting_pairs([row(),row(3,L=.5)],["anchor_id","fixed_first_counts"])
        self.assertEqual(len(result),1);self.assertEqual(result[0]["loss_gap"],.5)

    def test_aggregate_does_not_exclude_background_improvement(self):
        r=aggregate([row(L=0),row(3,L=.2),row(10,L=-.1,baseline=False)],["network_seed"])[0]
        self.assertEqual((r["n"],r["baseline_cap_n"],r["earlier"],r["improved"]),(3,2,1,1))
        self.assertAlmostEqual(r["mean_loss"],1/30)


class RawMeasuresTests(unittest.TestCase):
    def test_recovery_requires_remaining_core(self):
        from .run import recovery
        data={k:np.zeros((20,2)) for k in ("counts","actions","window_final_v","dense_spikes")}
        ref=deepcopy(data);data["counts"][3,0]=1
        self.assertEqual(recovery(data,ref,3),5)
        data["counts"][19,0]=1
        self.assertIsNone(recovery(data,ref,3))

    def test_constant_correlation_not_zero(self):
        from .run import correlation
        self.assertIsNone(correlation([dict(x=1,y=2),dict(x=1,y=3)],"x","y"))

    def test_earlier_after_operation_from_raw(self):
        from .run import measures
        def data(n,term):
            counts=np.zeros((n,128));counts[:,126]=1
            return dict(counts=counts,actions=np.zeros(n,dtype=int),neural_actions=np.zeros(n,dtype=int),
                window_final_v=np.zeros((n,128)),dense_output_delta=np.zeros((n,20,2)),
                rewards=np.ones(n),terminated=np.array([False]*(n-1)+[term]),
                truncated=np.array([False]*(n-1)+[not term]),environment_state_after=np.zeros((n,4)))
        case=dict(mode="closed_loop",operation=dict(arm="aligned",duration=1))
        m=dict(operation_l2_time_sum=0,action_changed=False,output_count_changed=False,
               full_remaining_loss_fraction=.4,D100=.4,lost_steps=40)
        result=measures(case,data(10,True),data(50,False),m,dict(completed_environment_steps=400))
        self.assertTrue(result["earlier_after_op"]);self.assertFalse(result["earlier_during_op"])
        self.assertTrue(result["extra_failure"])


if __name__=="__main__":unittest.main()
