"""Logic/record tests only; all dynamic kernel calls live in the 32-call ledger."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .generalization_g3b_selection import select
from .generalization_g3b_core import schedules,metrics
from .generalization_g3b_model import validate_commands
from .generalization_g3b_budget import BranchBudget


def fixture(two=False):
    w=np.zeros((128,128));types=np.ones(128)
    for j in (9,10,11,12):w[126,j]=.6
    a=dict(observations=np.zeros((1,4),np.float32),threshold_pre=np.zeros((1,20,128)))
    b=deepcopy(a);sa=np.zeros((1,20,128),bool);sb=sa.copy()
    for tick in ((2,4) if two else (2,)):
        sb[0,tick-1,9:11]=True;b["threshold_pre"][0,tick-1,9:11]=.6
        a["threshold_pre"][0,tick-1,9:11]=.1
        sb[0,tick,126]=True;b["threshold_pre"][0,tick,126]=1.2
    sa[0,10:12 if two else 11,127]=True;sb[0,10:12 if two else 11,127]=True
    if two:sa[0,6,126]=sb[0,6,126]=True
    for raw,s in ((a,sa),(b,sb)):
        raw["spikes_packed"]=np.packbits(s,axis=-1,bitorder="little")
        raw["counts"]=s.sum(axis=1).astype(np.uint8)
        raw["actions"]=np.argmax(raw["counts"][:,-2:],axis=1).astype(np.uint8)
    return a,b,w,types


class SelectionTests(unittest.TestCase):
    def test_two_hidden_nodes_needed(self):
        a,b,w,t=fixture();r=select(a,b,w,t)
        self.assertTrue(r["eligible"]);self.assertEqual(len(r["spec"]["commands"]),2)
        self.assertEqual(r["spec"]["blocks"],[[2,126,9],[2,126,10]])

    def test_two_output_events_needed(self):
        a,b,w,t=fixture(True);r=select(a,b,w,t)
        self.assertEqual(len(r["spec"]["output_events"]),2)
        self.assertEqual(len(r["spec"]["commands"]),4)

    def test_static_readout_uses_tie_zero(self):
        a,b,w,t=fixture();r=select(a,b,w,t)
        self.assertEqual(r["hybrid_action"],0);self.assertEqual(r["natural_action"],1)
        self.assertEqual(r["spec"]["static_corrected_counts"],[0,1])

    def test_no_task_reward_filter(self):
        a,b,w,t=fixture();r=select(a,b,w,t)
        a.update(rewards="poison",terminated="poison");b.update(rewards="poison",terminated="poison")
        self.assertEqual(r,select(a,b,w,t))

    def test_no_action_difference(self):
        a,b,w,t=fixture();self.assertFalse(select(a,a,w,t)["eligible"])

    def test_common_observation_required(self):
        a,b,w,t=fixture();b["observations"][0,0]=1
        with self.assertRaises(AssertionError):select(a,b,w,t)

    def test_q_comes_from_recorded_pre(self):
        a,b,w,t=fixture();r=select(a,b,w,t)
        for tick,j,q in r["spec"]["commands"]:
            self.assertEqual(q,float(a["threshold_pre"][0,tick,j]-b["threshold_pre"][0,tick,j]))

    def test_missing_match_keeps_same_plan(self):
        a,b,w,t=fixture();x=select(a,b,w,t);t[11:13]=-1;y=select(a,b,w,t)
        self.assertIsNone(y["spec"]["matched_commands"])
        self.assertEqual(x["spec"]["commands"],y["spec"]["commands"])

    def test_no_eligible_parent_group(self):
        a,b,w,t=fixture();w[126,:]=0
        self.assertFalse(select(a,b,w,t)["eligible"])

    def test_selection_does_not_mutate(self):
        a,b,w,t=fixture();old=[a["threshold_pre"].copy(),b["threshold_pre"].copy(),w.copy()]
        select(a,b,w,t)
        for x,y in zip(old,(a["threshold_pre"],b["threshold_pre"],w)):np.testing.assert_array_equal(x,y)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        a,b,self.w,t=fixture();self.spec=select(a,b,self.w,t)["spec"]

    def test_nothing_for_N(self):
        matrices,q=schedules(self.w,self.spec,"N");self.assertIsNone(matrices);self.assertFalse(q.any())

    def test_S_and_SB_same_voltage(self):
        s,qs=schedules(self.w,self.spec,"S");sb,qsb=schedules(self.w,self.spec,"SB")
        self.assertIsNone(s);np.testing.assert_array_equal(qs,qsb)
        self.assertEqual(sb[2,126,9],0);self.assertEqual(sb[1,126,9],.6)

    def test_B_no_voltage(self):
        matrices,q=schedules(self.w,self.spec,"B");self.assertFalse(q.any());self.assertEqual(matrices[2,126,9],0)

    def test_M_L_equal_voltage_cost(self):
        qs=schedules(self.w,self.spec,"S")[1]
        for role in ("M","L"):
            q=schedules(self.w,self.spec,role)[1];self.assertEqual(abs(q).sum(),abs(qs).sum())

    def test_shift_is_whole_plan(self):
        shift=self.spec["late_shift"];self.assertEqual(shift,3)
        self.assertEqual(self.spec["late_commands"],[[t+3,j,q] for t,j,q in self.spec["commands"]])

    def test_schedule_no_source_mutation(self):
        old=self.w.copy();schedules(self.w,self.spec,"SB");np.testing.assert_array_equal(old,self.w)

    def test_missing_controls_rejected(self):
        bad={**self.spec,"matched_commands":None,"late_commands":None}
        for role in ("M","L"):
            with self.assertRaises(ValueError):schedules(self.w,bad,role)

    def test_voltage_only_hidden_and_at_most_six(self):
        for node in (0,126):
            q=np.zeros((20,128));q[1,node]=.6
            with self.assertRaises(ValueError):validate_commands(q)
        q=np.zeros((20,128));q[:7,9]=.6
        with self.assertRaises(ValueError):validate_commands(q)

    def test_nonfinite_and_shape_rejected(self):
        for q in (np.zeros((19,128)),np.full((20,128),np.nan)):
            with self.assertRaises(ValueError):validate_commands(q)

    def test_duplicate_commands_rejected(self):
        bad={**self.spec,"commands":self.spec["commands"]+[self.spec["commands"][0]]}
        with self.assertRaises(ValueError):schedules(self.w,bad,"S")


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.parent=Path(__file__).resolve().parents[1]/"_test_scratch/generalization_g3b";self.parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=self.parent);self.root=Path(self.temp.name).resolve()
        assert self.root.is_relative_to(self.parent.resolve())

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve());self.temp.cleanup()

    def test_approved_caps(self):
        self.assertEqual(BranchBudget(self.root,"forecasts").counts()["cap"],185)
        self.assertEqual(BranchBudget(self.root,"truth").counts()["cap"],199)

    def test_retry_not_refunded(self):
        b=BranchBudget(self.root,"truth");b.reserve("x",{},"primary");b.reserve("x",{},"primary")
        self.assertEqual(b.counts()["primary"],1);self.assertEqual(b.counts()["retry"],1)

    def test_identity_immutable(self):
        b=BranchBudget(self.root,"truth");b.reserve("x",{"a":1},"primary")
        with self.assertRaises(ValueError):b.reserve("x",{"a":2},"primary")

    def test_repeat_limit(self):
        b=BranchBudget(self.root,"forecasts")
        for i in range(7):b.reserve(str(i),{},"repeat")
        with self.assertRaises(ValueError):b.reserve("8",{},"repeat")

    def test_no_forecast_engineering(self):
        with self.assertRaises(ValueError):BranchBudget(self.root,"forecasts").reserve("x",{},"engineering")

    def test_truth_gate_before_rollout(self):
        from .generalization_g3b_run import run_phase
        with patch("snn_mechanism_study.experiments.generalization_g3b_run.verify",return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_g3b_run.rollout") as forward:
            with self.assertRaises(ValueError):run_phase(self.root,"truth")
            forward.assert_not_called()


class RecordTests(unittest.TestCase):
    def test_failure_exactly_at_original500(self):
        data=dict(actions=np.zeros(420),terminated=np.r_[np.zeros(419,bool),True],truncated=np.r_[np.zeros(419,bool),True],
            environment_state_after=np.tile([2.5,0,0,0],(420,1)),cart_margin=np.zeros(420),pole_margin=np.ones(420))
        r=metrics(data,"closed_loop",80);self.assertEqual(r["end_elapsed_steps"],500)
        self.assertTrue(r["failed"]);self.assertFalse(r["completed"])

    def test_independent_schedule_agrees(self):
        from .generalization_g3b_review import intervention
        a,b,w,t=fixture();spec=select(a,b,w,t)["spec"]
        for role in ("N","S","M","L","B","SB"):
            matrices,q=schedules(w,spec,role);q2,blocks=intervention(spec,role)
            np.testing.assert_array_equal(q,q2)
            if matrices is not None:
                want=np.repeat(w[None],20,axis=0)
                for tick,o,j in blocks:want[tick,o,j]=0.
                np.testing.assert_array_equal(want,matrices)

    def test_saved_zero_equations(self):
        from .generalization_g3b_review import audit
        data=dict(observations=np.zeros((1,4),np.float32),encoded_drive=np.zeros((1,8)),preclip_z=np.zeros((1,4)),
            clipped_coordinate_mask=np.zeros((1,4),bool),start_v=np.zeros((1,128)),window_final_v=np.zeros((1,128)),
            threshold_pre=np.zeros((1,20,128)),spikes_packed=np.zeros((1,20,16),np.uint8),counts=np.zeros((1,128),np.uint8),
            actions=np.zeros(1,np.uint8),edit_current=np.zeros((1,20,128)),voltage_injection=np.zeros((1,20,128)),output_current=np.zeros((1,20,2)))
        enc=dict(mu=[0.]*4,sigma=[1.]*4,clip=3.,input_gain=8.)
        self.assertEqual(audit(data,np.zeros((128,128)),enc,{"wrappers":[{"fields":{"_elapsed_steps":80}}]},
            np.zeros(128),dict(anchor_window=0),"N","fixed_input",False),(0.,0.))


if __name__=="__main__":unittest.main()
