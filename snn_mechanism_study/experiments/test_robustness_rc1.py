"""Pure arrays, metrics, metadata and gate checks; no forward/reset/step fixtures."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .robustness_rc1_scores import (NETWORKS,FRACTIONS,tensor,summary,arrays_profile,evaluation,
    sampled_bases,conservative,clean,validate)
from .robustness_rc1_budget import BranchBudget


def sample():
    y=np.ones((8,64,5),np.int8)
    t=np.full(y.shape,480,np.int16); t[:,:,0]=500
    return y,t,np.ones(y.shape,bool)


def rows():
    return [dict(block="A",network_seed=s,base_index=b,dose_index=d,steps=500 if d==0 else 480,
        failed=False,completed=True,delivered=True) for s in NETWORKS for b in range(64) for d in range(5)]


class ScoreTests(unittest.TestCase):
    def test_tensor_complete(self):
        y,t,d=tensor(rows(),"A")
        self.assertEqual(y.shape,(8,64,5)); self.assertEqual(int(y.sum()),2560)

    def test_missing_or_duplicate_rejected(self):
        for rr in (rows()[:-1],rows()+[rows()[0]]):
            with self.assertRaises(ValueError): tensor(rr,"A")

    def test_wrong_block_rejected(self):
        with self.assertRaises(ValueError): tensor(rows(),"B")

    def test_failure_at_cap_not_success(self):
        rr=rows(); rr[4].update(failed=True,completed=False)
        y,_,_=tensor(rr,"A"); self.assertEqual(y[0,0,4],0)

    def test_bad_completion_flag(self):
        rr=rows(); rr[4]["completed"]=False
        with self.assertRaises(ValueError): tensor(rr,"A")

    def test_conditional_denominator_not_all_conditions(self):
        y,t,d=sample(); y[0,:16,0]=0; t[0,:16,0]=400
        y[0,16:24,4]=0; t[0,16:24,4]=100
        r=summary(y,t,d)
        self.assertEqual(r["denominator"][0],48)
        self.assertAlmostEqual(r["rho"][0][3],40/48)

    def test_absolute_success_ratio_not_robustness(self):
        y,t,d=sample(); y[0,:32,0]=0; t[0,:32,0]=100
        y[0,32:48,4]=0; t[0,32:48,4]=100
        r=summary(y,t,d)
        self.assertEqual(r["rho"][0][3],.5)
        self.assertEqual(r["pU"][0][3]/r["p0"][0],1.5)

    def test_four_classes_sum_to_n(self):
        y,t,d=sample(); y[0,:16,0]=0; t[0,:16,0]=100; y[0,8:24,4]=0; t[0,8:24,4]=80
        r=summary(y,t,d)
        self.assertEqual(r["events"][0][3],[40,8,8,8])
        self.assertEqual(sum(r["events"][0][3]),64)

    def test_end_step_failure_can_have_zero_time_loss(self):
        y,t,d=sample(); y[0,0,4]=0
        r=summary(y,t,d)
        self.assertEqual(r["conditional_loss"][0][3],0)
        self.assertEqual(r["rho"][0][3],63/64)

    def test_background_improvement_signed_loss_preserved(self):
        y,t,d=sample(); y[0,0,0]=0; t[0,0,0]=100
        r=summary(y,t,d)
        self.assertLess(r["signed_loss"][0][3],0)
        self.assertEqual(r["conditional_loss"][0][3],0)

    def test_undelivered_alias_valid_only_before_clock(self):
        y,t,d=sample(); y[0,0]=0; t[0,0]=0; t[0,0,0]=20; d[0,0,1:]=False
        r=summary(y,t,d)
        self.assertEqual(r["denominator"][0],63)
        self.assertEqual(r["not_delivered_counts"][0],[0,1,1,1,1])
        t[0,0,0]=21
        with self.assertRaises(ValueError): summary(y,t,d)

    def test_zero_denominator_not_zero_or_one(self):
        y,t,d=sample(); y[:,:,0]=0; t[:,:,0]=100
        r=summary(y,t,d)
        self.assertEqual(r["rho"],[[None]*4]*8)

    def test_positive_success_requires_full_duration(self):
        y,t,d=sample(); t[0,0,1]=479
        with self.assertRaises(ValueError): summary(y,t,d)

    def test_prefix_and_equal_weight_macro(self):
        y,t,d=sample(); y[0,:32,4]=0; t[0,:32,4]=100
        r=summary(y,t,d)
        self.assertEqual(r["combined_rho"][0],.875)
        self.assertEqual(r["macro_rho"][3],.9375)
        self.assertEqual(summary(y[:,:16],t[:,:16],d[:,:16])["count_each"],16)

    def test_bootstrap_strata_preserved(self):
        for n in (16,64):
            idx=sampled_bases(np.random.default_rng(1),n)
            np.testing.assert_array_equal(np.bincount(idx%8),np.full(8,n//8))
            self.assertTrue((idx<n).all())

    def test_all_success_conservative_not_zero_width(self):
        y,_,_=sample(); r=conservative(y)
        self.assertLess(r["lower"][0][3],1)
        self.assertEqual(r["upper"][0][3],1)

    def test_independent_score_diff_despite_same_sample_model_exact(self):
        y,t,d=sample(); b=y.copy(); b[:,:,4]=0; bt=t.copy(); bt[:,:,4]=100
        r=evaluation(y,t,d,b,bt,d,np.tile(FRACTIONS,(8,1)),replicates=3)
        self.assertEqual(r["metrics"]["A64"]["primary_20_mae"],1)
        self.assertEqual(r["metrics"]["dose_only"]["primary_20_mae"],.8)

    def test_zero_denominator_resamples_accounted(self):
        y,t,d=sample(); y[:,:,0]=0; t[:,:,0]=100
        r=evaluation(y,t,d,y,t,d,np.tile(FRACTIONS,(8,1)),replicates=3)
        self.assertIsNone(r["metrics"]["A64"]["primary_20_mae"])
        self.assertEqual(r["sampling"]["A_rho"]["defined_resamples"],[[0]*4]*8)

    def test_sampling_reproducible_no_input_mutation(self):
        y,t,d=sample(); before=[x.copy() for x in (y,t,d)]
        a=evaluation(y,t,d,y,t,d,np.tile(FRACTIONS,(8,1)),replicates=3,seed=1)
        self.assertEqual(a,evaluation(y,t,d,y,t,d,np.tile(FRACTIONS,(8,1)),replicates=3,seed=1))
        for x,z in zip(before,(y,t,d)): np.testing.assert_array_equal(x,z)
        self.assertFalse(a["sampling"]["mother_identities_resampled"])
        self.assertTrue(a["paired_baseline_comparisons"]["A16_prefix"]["resampled_validation_B_only"])


class CoreArrayTests(unittest.TestCase):
    def fixture(self,prediction):
        from .generalization_g1_review import env_after
        state=np.zeros(4); after=env_after(state[None,:],np.array([0]))
        zero=np.zeros((1,20,128)); data=dict(observations=state[None,:].astype(np.float32),
            encoded_drive=np.zeros((1,8)),preclip_z=np.zeros((1,4)),clipped_coordinate_mask=np.zeros((1,4),bool),
            start_v=np.zeros((1,128)),window_final_v=np.zeros((1,128)),threshold_pre=zero.copy(),
            spikes_packed=np.zeros((1,20,16),np.uint8),counts=np.zeros((1,128),np.uint8),actions=np.zeros(1,np.uint8),
            environment_states=state[None,:],environment_state_after=after,next_observations=after.astype(np.float32),
            elapsed_steps=np.array([499]),rewards=np.ones(1),terminated=np.zeros(1,bool),truncated=np.ones(1,bool),
            cart_margin=1-abs(after[:,0])/2.4,pole_margin=1-abs(after[:,2])/(12*np.pi/180),
            cart_outward_speed=np.sign(after[:,0])*after[:,1],pole_outward_speed=np.sign(after[:,2])*after[:,3])
        if prediction:
            margin=np.full(zero.shape,.4); margin[:,-1]=0
            data.update(rc_reference_pre=zero.copy(),rc_first=np.full(zero.shape,17,np.int8),rc_margin=margin)
            for k in ("core","memory","guard"):data["rc_"+k+"_packed"]=np.zeros((1,20,16),np.uint8)
        snap=dict(state=state.tolist(),wrappers=[dict(fields=dict(_elapsed_steps=499))])
        enc=dict(mu=[0.]*4,sigma=[1.]*4,clip=5.,input_gain=1.)
        return data,snap,enc

    def test_native_array_equations(self):
        from .robustness_rc1_core import audit
        d,s,e=self.fixture(False)
        r=audit(d,np.zeros((128,128)),np.zeros((128,128)),np.zeros(128),e,s,False)
        self.assertEqual(r["neural_residual"],0)

    def test_prediction_masks_and_guard_array_equations(self):
        from .robustness_rc1_core import audit
        d,s,e=self.fixture(True)
        self.assertTrue(audit(d,np.zeros((128,128)),np.zeros((128,128)),np.zeros(128),e,s,True)["completed"])

    def test_corrupt_state_equation_rejected(self):
        from .robustness_rc1_core import audit
        d,s,e=self.fixture(False); d["threshold_pre"][0,0,9]=.1
        with self.assertRaises(AssertionError): audit(d,np.zeros((128,128)),np.zeros((128,128)),np.zeros(128),e,s,False)

    def test_terminal_exactly_at20_not_branchable(self):
        from .robustness_rc1_core import branchpoint
        self.assertIsNone(branchpoint({},dict(actions=np.zeros(20),terminated=np.r_[np.zeros(19,bool),True])))

    def test_checkpoint_metadata_not_environment_replay(self):
        from .robustness_rc1_core import branchpoint
        base=dict(state=[0.]*4,observation=[0.]*4,wrappers=[dict(**{"class":"TimeLimit"},fields=dict(_max_episode_steps=500,_elapsed_steps=0))])
        data=dict(actions=np.zeros(21),terminated=np.zeros(21,bool),truncated=np.zeros(21,bool),
            elapsed_steps=np.arange(21),environment_states=np.zeros((21,4)),observations=np.zeros((21,4),np.float32),start_v=np.ones((21,128)))
        old=deepcopy(base); cp,v=branchpoint(base,data)
        self.assertEqual(cp["wrappers"][0]["fields"]["_elapsed_steps"],20)
        self.assertEqual(base,old); self.assertTrue((v==1).all())


class GateTests(unittest.TestCase):
    def setUp(self):
        self.parent=Path(__file__).resolve().parents[1]/"_test_scratch/robustness_rc1"
        self.parent.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=self.parent); self.root=Path(self.tmp.name).resolve()

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve()); self.tmp.cleanup()

    def test_caps(self):
        self.assertEqual(BranchBudget(self.root,"forecasts").counts()["cap"],2656)
        self.assertEqual(BranchBudget(self.root,"truth").counts()["cap"],5216)

    def test_lost_attempt_and_no_engineering(self):
        b=BranchBudget(self.root,"forecasts"); b.reserve("x",{},"repeat"); b.reserve("x",{},"repeat")
        self.assertEqual(b.counts()["retry"],1)
        with self.assertRaises(ValueError): b.reserve("e",{},"engineering")

    def test_changed_identity_rejected(self):
        b=BranchBudget(self.root,"truth"); b.reserve("x",{"s":1},"primary")
        with self.assertRaises(ValueError):b.reserve("x",{"s":2},"primary")

    def test_job_counts_and_early_copy_gate_schedule(self):
        from .robustness_rc1_run import build_plan,jobs
        p=build_plan(dict(networks={},network_root="x"))
        f,t=jobs(p,"forecasts"),jobs(p,"truth")
        self.assertEqual(len(f),2592); self.assertEqual(len(t),5152)
        self.assertTrue(all(b["dose_index"]==0 and cat=="primary" for b,cat,_ in f[:16]))
        self.assertTrue(all(kind=="zero_suffix" and cat=="repeat" for _,cat,kind in f[16:32]))
        self.assertGreater(f[32][0]["dose_index"],0)

    def test_truth_blocked_without_prediction_gate(self):
        from .robustness_rc1_run import run_phase
        def fake_gate(root,name):
            if name in ("initial_gate_A","structure_gate_A"): return {}
            raise ValueError("not sealed")
        with patch("snn_mechanism_study.experiments.robustness_rc1_run.verify",return_value={}), \
             patch("snn_mechanism_study.experiments.robustness_rc1_run.gate",side_effect=fake_gate), \
             patch("snn_mechanism_study.experiments.robustness_rc1_run.rollout") as run:
            with self.assertRaises(ValueError):run_phase(self.root,"truth")
            run.assert_not_called()

    def test_B_draw_blocked_without_prediction_gate(self):
        from .robustness_rc1_run import draw_block
        with patch("snn_mechanism_study.experiments.robustness_rc1_run.verify",return_value={}), \
             patch("snn_mechanism_study.experiments.robustness_rc1_run.gate",side_effect=ValueError("not sealed")), \
             patch("snn_mechanism_study.experiments.robustness_rc1_run.gym.make") as make:
            with self.assertRaises(ValueError):draw_block(self.root,"B")
            make.assert_not_called()

    def test_seeds_disjoint_and_ancestry_retained(self):
        from .robustness_rc1_run import SEEDS,seed_for,nested_seeds
        values=SEEDS["A"]+SEEDS["B"]+[seed_for(b,i,j) for b in ("A","B") for i in range(8) for j in range(64)]
        self.assertEqual(len(set(values)),1152)
        self.assertEqual(nested_seeds({"sampling_seeds":{"A":[1,2],"B":[3]}}),{1,2,3})

    def test_freeze_cannot_follow_draw(self):
        from .robustness_rc1_run import freeze_rules
        from .e3c_formula_audit_v2.run import save_unit
        save_unit(self.root/"initial_states/A/b00",{"record.json":{}})
        with self.assertRaises(ValueError):freeze_rules(self.root)


if __name__=="__main__":unittest.main()
