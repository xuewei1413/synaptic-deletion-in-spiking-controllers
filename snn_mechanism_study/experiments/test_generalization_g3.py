"""Pure logic and saved-array tests; dynamic windows are separately budgeted."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .generalization_g3_selection import choose, BASES
from .generalization_g3_core import edits, schedule, metrics
from .generalization_g3_budget import BranchBudget


def fixture(n=1):
    w = np.zeros((128,128))
    w[9,8] = w[10,8] = w[126,9] = w[126,10] = .6
    types = np.ones(128)
    pre = np.full((n,20,128), -.2)
    pre[:,:,9] = pre[:,:,10] = .5
    s = np.zeros((n,20,128),bool)
    s[:,:,8] = True
    raw = dict(threshold_pre=pre, spikes_packed=np.packbits(s,axis=-1,bitorder="little"),
               encoded_drive=np.zeros((n,8)))
    return w, types, raw


class SelectionTests(unittest.TestCase):
    def test_registered_bases(self):
        self.assertEqual(BASES,dict(Dtheta=0,Domega=3,Dv=6))

    def test_first_lexical_route(self):
        w,t,a=fixture();r=choose(w,t,a,a)
        self.assertTrue(r["eligible"])
        self.assertEqual(r["spec"],dict(anchor_window=0,tick=1,output=126,target=9,source=8,matched_target=10,late_tick=4))

    def test_no_task_outcome_access(self):
        w,t,a=fixture();b=deepcopy(a)
        b.update(actions="not readable outcomes",rewards="poison",terminated="poison")
        self.assertEqual(choose(w,t,a,a),choose(w,t,b,b))

    def test_sustained_source_required_on_both(self):
        w,t,a=fixture();b=deepcopy(a)
        s=np.zeros((1,20,128),bool);s[0,0,8]=True
        b["spikes_packed"]=np.packbits(s,axis=-1,bitorder="little")
        self.assertFalse(choose(w,t,a,b)["eligible"])

    def test_no_source_or_route_replacement(self):
        w,t,a=fixture();w[9,8]=w[10,8]=0
        self.assertFalse(choose(w,t,a,a)["eligible"])

    def test_numerical_guard(self):
        w,t,a=fixture();w[126,10]=0;a["threshold_pre"][:,:,9]=.4+1e-13
        self.assertFalse(choose(w,t,a,a)["eligible"])

    def test_only_first80_windows(self):
        w,t,a=fixture(81);s=np.zeros((81,20,128),bool);s[80,:,8]=True
        a["spikes_packed"]=np.packbits(s,axis=-1,bitorder="little")
        self.assertFalse(choose(w,t,a,a)["eligible"])

    def test_missing_match_does_not_change_target(self):
        w,t,a=fixture();t[10]=-1
        r=choose(w,t,a,a)
        self.assertEqual(r["spec"]["target"],9)
        self.assertIsNone(r["spec"]["matched_target"])

    def test_same_signed_output_weight_required(self):
        w,t,a=fixture();w[126,10]=-.6
        self.assertIsNone(choose(w,t,a,a)["spec"]["matched_target"])

    def test_same_source_edge_sign_required(self):
        w,t,a=fixture();w[10,8]=-.6
        self.assertIsNone(choose(w,t,a,a)["spec"]["matched_target"])

    def test_match_priority_and_lexical_tie(self):
        w,t,a=fixture();w[11,8]=w[126,11]=.6;a["threshold_pre"][:,:,11]=.5
        r=choose(w,t,a,a)
        self.assertEqual(r["spec"]["matched_target"],10)

    def test_late_control_can_be_missing(self):
        w,t,a=fixture();s=np.zeros((1,20,128),bool);s[0,:2,8]=True
        a["spikes_packed"]=np.packbits(s,axis=-1,bitorder="little")
        r=choose(w,t,a,a)
        self.assertEqual(r["spec"]["tick"],1)
        self.assertIsNone(r["spec"]["late_tick"])

    def test_inhibitory_removal_can_increase_firing(self):
        w,t,a=fixture();w[9,8]=w[10,8]=-.6;a["threshold_pre"][:,:,9:11]=.1
        r=choose(w,t,a,a)
        self.assertFalse(r["local_algebra"]["OOD"]["original_fired"])
        self.assertTrue(r["local_algebra"]["OOD"]["blocked_fired"])


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.w,_,a=fixture();self.spec=choose(self.w,np.ones(128),a,a)["spec"]

    def test_three_tick_primary(self):
        self.assertEqual(edits(self.w,self.spec,"P"),[(1,9,8,0.),(2,9,8,0.),(3,9,8,0.)])

    def test_first_event_restoration(self):
        self.assertEqual(edits(self.w,self.spec,"R"),[(2,9,8,0.),(3,9,8,0.)])

    def test_downstream_factorial(self):
        self.assertEqual(edits(self.w,self.spec,"B"),edits(self.w,self.spec,"P")+[(2,126,9,0.)])
        self.assertEqual(edits(self.w,self.spec,"RB"),edits(self.w,self.spec,"R")+[(2,126,9,0.)])

    def test_matched_and_late(self):
        self.assertEqual(edits(self.w,self.spec,"M"),[(1,10,8,0.),(2,10,8,0.),(3,10,8,0.)])
        self.assertEqual(edits(self.w,self.spec,"L"),[(4,9,8,0.),(5,9,8,0.),(6,9,8,0.)])

    def test_matrix_returns_to_original(self):
        old=self.w.copy();m=schedule(self.w,self.spec,"P")
        np.testing.assert_array_equal(m[0],self.w)
        np.testing.assert_array_equal(m[4:],np.repeat(self.w[None],16,axis=0))
        m[1,9,8]=123
        np.testing.assert_array_equal(self.w,old)

    def test_missing_controls_rejected(self):
        bad={**self.spec,"matched_target":None,"late_tick":None}
        for role in ("M","L"):
            with self.assertRaises(ValueError):edits(self.w,bad,role)
        self.assertIsNone(schedule(self.w,None,"N"))

    def test_indices_and_tick_limits(self):
        for k,v in (("tick",0),("tick",14),("tick",True),("anchor_window",80),("source",126),("target",7)):
            with self.assertRaises(ValueError):edits(self.w,{**self.spec,k:v},"P")


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.parent=Path(__file__).resolve().parents[1]/"_test_scratch/generalization_g3"
        self.parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=self.parent)
        self.root=Path(self.temp.name).resolve()
        assert self.root.is_relative_to(self.parent.resolve())

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve())
        self.temp.cleanup()

    def test_caps_and_retry(self):
        f=BranchBudget(self.root,"forecasts");t=BranchBudget(self.root,"truth")
        self.assertEqual(f.counts()["cap"],600);self.assertEqual(t.counts()["cap"],616)
        f.reserve("x",{},"primary");f.reserve("x",{},"primary")
        self.assertEqual(f.counts()["retry"],1)
        self.assertEqual(BranchBudget(self.root,"forecasts").counts(),f.counts())

    def test_identity_and_phase(self):
        b=BranchBudget(self.root,"truth");b.reserve("x",{"a":1},"primary")
        with self.assertRaises(ValueError):b.reserve("x",{"a":2},"primary")
        with self.assertRaises(ValueError):BranchBudget(self.root,"other")

    def test_forecast_engineering_not_allowed(self):
        with self.assertRaises(ValueError):BranchBudget(self.root,"forecasts").reserve("x",{},"engineering")

    def test_repeat_cap(self):
        b=BranchBudget(self.root,"truth")
        for i in range(8):b.reserve(str(i),{},"repeat")
        with self.assertRaises(ValueError):b.reserve("ninth",{},"repeat")

    def test_truth_gate_before_forward(self):
        from .generalization_g3_run import run_phase
        with patch("snn_mechanism_study.experiments.generalization_g3_run.verify",return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_g3_run.rollout") as forward:
            with self.assertRaises(ValueError):run_phase(self.root,"truth")
            forward.assert_not_called()


class SavedReviewTests(unittest.TestCase):
    def test_task_failure_at500_is_not_success(self):
        data=dict(actions=np.zeros(500),terminated=np.r_[np.zeros(499,bool),True],truncated=np.r_[np.zeros(499,bool),True],
            environment_state_after=np.tile([2.5,0,0,0],(500,1)),cart_margin=np.zeros(500),pole_margin=np.ones(500))
        result=metrics(data,"closed_loop")
        self.assertFalse(result["completed"]);self.assertTrue(result["failed"])

    def test_counterpart_schedule_is_independently_equal(self):
        from .generalization_g3_review import changes
        w,t,a=fixture();spec=choose(w,t,a,a)["spec"]
        for role in ("N","P","M","L","R","B","RB"):
            self.assertEqual([(x,y,z) for x,y,z,_ in edits(w,spec,role)],changes(spec,role))

    def test_saved_zero_native_equations(self):
        from .generalization_g3_review import audit
        data=dict(observations=np.zeros((1,4),np.float32),encoded_drive=np.zeros((1,8)),preclip_z=np.zeros((1,4)),
            clipped_coordinate_mask=np.zeros((1,4),bool),start_v=np.zeros((1,128)),window_final_v=np.zeros((1,128)),
            threshold_pre=np.zeros((1,20,128)),spikes_packed=np.zeros((1,20,16),np.uint8),counts=np.zeros((1,128),np.uint8),
            actions=np.zeros(1,np.uint8),edit_current=np.zeros((1,20,128)))
        enc=dict(mu=[0.]*4,sigma=[1.]*4,clip=3.,input_gain=8.)
        self.assertEqual(audit(data,np.zeros((128,128)),enc,{},None,dict(mode="fixed_input",role="N"),False),(0.,0.))


if __name__=="__main__":unittest.main()
