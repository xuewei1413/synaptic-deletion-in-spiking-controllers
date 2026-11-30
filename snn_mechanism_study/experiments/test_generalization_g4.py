"""Pure G4 adapter/gate tests. No kernel, reset, step or real seed draw is run."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .generalization_g1_core import transformed_snapshot
from .generalization_g4_core import initial_snapshot,natural_run,base_arrays,suffix,history_context,history_identity,donor_equal
from .generalization_g4_budget import BranchBudget


def fixture(n=31):
    snapshot=dict(state=[.01,-.02,.03,-.04],observation=np.array([.01,-.02,.03,-.04],np.float32).tolist(),
        wrappers=[{"class":"TimeLimit","fields":{"_elapsed_steps":0,"_max_episode_steps":500}},
            {"class":"PassiveEnvChecker","fields":{"checked_step":False}}],environment_rng={"initialized":True,"state":{"fixture":1}})
    states=np.tile(np.array(snapshot["state"]),(n,1))
    raw=dict(actions=np.zeros(n,np.uint8),elapsed_steps=np.arange(n),terminated=np.zeros(n,bool),truncated=np.zeros(n,bool),
        environment_states=states,environment_state_after=states.copy(),observations=states.astype(np.float32),
        start_v=np.zeros((n,128)),window_final_v=np.zeros((n,128)),threshold_pre=np.zeros((n,20,128)),
        spikes_packed=np.zeros((n,20,16),np.uint8),counts=np.zeros((n,128),np.uint8),encoded_drive=np.zeros((n,8)),
        preclip_z=np.zeros((n,4)),clipped_coordinate_mask=np.zeros((n,4),bool))
    raw.update(uncompressed_start_v=raw["start_v"].copy(),uncompressed_final_v=raw["window_final_v"].copy())
    return snapshot,raw


class SamplingTests(unittest.TestCase):
    def test_existing_distributions_unchanged(self):
        s,_=fixture()
        for b in range(16):
            for d in ("D0","Dtheta","Domega","Dv"):
                self.assertEqual(initial_snapshot(s,b,d),transformed_snapshot(s,b,d))

    def test_combination_changes_all_three_not_position(self):
        s,_=fixture();r=initial_snapshot(s,0,"DC");v=np.array(r["state"])
        self.assertEqual(v[0],s["state"][0]);np.testing.assert_allclose(abs(v[1:]),.06+.8*abs(np.array(s["state"])[1:]),rtol=0,atol=0)
        self.assertTrue((v[1:]<0).all())

    def test_sign_strata_repeat_at_eight(self):
        s,_=fixture()
        for b in range(8):self.assertEqual(initial_snapshot(s,b,"DC"),initial_snapshot(s,b+8,"DC"))

    def test_f32_observation_and_rng_preserved(self):
        s,_=fixture();r=initial_snapshot(s,7,"DC")
        np.testing.assert_array_equal(np.array(r["observation"],np.float32),np.array(r["state"]).astype(np.float32))
        self.assertEqual(r["environment_rng"],s["environment_rng"]);self.assertEqual(r["wrappers"],s["wrappers"])

    def test_no_base_mutation(self):
        s,_=fixture();old=deepcopy(s);r=initial_snapshot(s,1,"DC");r["environment_rng"]["state"]["fixture"]=2
        self.assertEqual(s,old)

    def test_unknown_distribution(self):
        s,_=fixture()
        with self.assertRaises(ValueError):initial_snapshot(s,0,"noise")

    def test_invalid_native_support_or_index(self):
        s,_=fixture();s["state"][1]=.06
        with self.assertRaises(ValueError):initial_snapshot(s,0,"DC")
        s,_=fixture()
        with self.assertRaises(ValueError):initial_snapshot(s,16,"DC")

    def test_holdout_seeds_are_disjoint_reserved(self):
        from .generalization_g4_run import PARAMS
        from .e3c_formula_audit_v2.run import read
        p=read(PARAMS);a=p["sampling"]["holdout_episode_seeds"];b=p["sampling"]["development_episode_seeds"]
        self.assertEqual(a,list(range(61272001,61272017)));self.assertFalse(set(a)&set(b))


class AdapterTests(unittest.TestCase):
    def test_natural_delegates_without_running_a_kernel(self):
        _,data=fixture(1);data=base_arrays(data)
        with patch("snn_mechanism_study.experiments.generalization_g4_core.run_branch",return_value=(data,{"steps":1})) as fn:
            d,r=natural_run("w","snapshot","encoder",True,"callback")
            fn.assert_called_once_with("w","snapshot","encoder",True,"callback")
            self.assertTrue(r["full_uncompressed_reference_verified"])
            np.testing.assert_array_equal(d["uncompressed_start_v"],d["start_v"])

    def test_uncompressed_copy_does_not_alias(self):
        _,data=fixture(1);data=base_arrays(data)
        with patch("snn_mechanism_study.experiments.generalization_g4_core.run_branch",return_value=(data,{})):
            d,_=natural_run(None,None,None,False)
            d["uncompressed_start_v"][0,0]=1
            self.assertEqual(d["start_v"][0,0],0)

    def test_reference_fields_not_passed_to_g2_records(self):
        _,data=fixture();a=base_arrays(data)
        self.assertNotIn("uncompressed_start_v",a);self.assertIn("start_v",a)

    def test_fixed_suffix_truncates_and_has_no_environment(self):
        _,data=fixture(25);r=suffix(data,20,"fixed_input")
        self.assertEqual(len(r["actions"]),5);self.assertNotIn("environment_states",r)
        self.assertNotIn("uncompressed_start_v",r)

    def test_closed_suffix_preserves_original_clock(self):
        _,data=fixture();r=suffix(data,20,"closed_loop")
        self.assertEqual(r["elapsed_steps"].tolist(),list(range(20,31)))


class DonorTests(unittest.TestCase):
    def test_full_forecast_donor_and_clock(self):
        s,a=fixture();b=deepcopy(a);b["start_v"][20,9]=.13;b["uncompressed_start_v"][20,9]=.13
        meta,raw=history_context(s,s,a,b)
        self.assertTrue(meta["available"]);self.assertEqual(raw["vd"][9],.13)
        self.assertEqual(meta["snapshots"]["E0"]["wrappers"][0]["fields"]["_elapsed_steps"],20)

    def test_ended_donor_no_fallback(self):
        s,a=fixture(20);meta,raw=history_context(s,s,a,a)
        self.assertFalse(meta["available"]);self.assertIsNone(raw)

    def test_compressed_donor_rejected(self):
        s,a=fixture();a["uncompressed_start_v"][20,9]=.01
        with self.assertRaises(AssertionError):history_context(s,s,a,a)

    def test_bitwise_gate_not_numeric_tolerance(self):
        _,a=fixture();b=deepcopy(a);b["start_v"][20,9]=1e-16
        with self.assertRaises(ValueError):donor_equal(a,b)

    def test_signed_zero_donor_difference_rejected(self):
        _,a=fixture();b=deepcopy(a);b["start_v"][20,9]=-0.
        with self.assertRaises(ValueError):donor_equal(a,b)

    def test_unchanged_donor_accepted_without_forward(self):
        _,a=fixture();self.assertTrue(donor_equal(a,deepcopy(a)))

    def test_future_after_donor_not_needed_for_prefix_check(self):
        _,a=fixture();b=deepcopy(a);b["threshold_pre"][25,0,0]=1
        self.assertTrue(donor_equal(a,b))

    def test_identity_exact_copies_deduplicate(self):
        s,a=fixture();v=a["start_v"][20];obs=a["observations"][20:]
        self.assertEqual(history_identity(s,v,"fixed_input",obs),history_identity(deepcopy(s),v.copy(),"fixed_input",obs.copy()))

    def test_identity_sensitive_to_initial_voltage(self):
        s,a=fixture();v=a["start_v"][20].copy();obs=a["observations"][20:]
        x=history_identity(s,v,"closed_loop",obs);v[9]=.01
        self.assertNotEqual(x,history_identity(s,v,"closed_loop",obs))

    def test_closed_identity_does_not_use_future_stimuli(self):
        s,a=fixture();v=a["start_v"][20];obs=a["observations"][20:]
        self.assertEqual(history_identity(s,v,"closed_loop",obs),history_identity(s,v,"closed_loop",obs+1))

    def test_fixed_identity_does_use_prescribed_stimuli(self):
        s,a=fixture();v=a["start_v"][20];obs=a["observations"][20:]
        self.assertNotEqual(history_identity(s,v,"fixed_input",obs),history_identity(s,v,"fixed_input",obs+1))


class BudgetGateTests(unittest.TestCase):
    def setUp(self):
        self.parent=Path(__file__).resolve().parents[1]/"_test_scratch/generalization_g4";self.parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=self.parent);self.root=Path(self.temp.name).resolve()
        assert self.root.is_relative_to(self.parent.resolve())

    def tearDown(self):
        assert self.root.is_relative_to(self.parent.resolve());self.temp.cleanup()

    def test_attempt_caps(self):
        self.assertEqual(BranchBudget(self.root,"forecasts").counts()["cap"],1184)
        self.assertEqual(BranchBudget(self.root,"truth").counts()["cap"],1168)

    def test_counts_above_old_g3_cap(self):
        b=BranchBudget(self.root,"forecasts")
        b.records=[(None,dict(sequence=i,phase="forecasts",category="primary",charge=1)) for i in range(640)]
        self.assertEqual(b.counts()["primary"],640)

    def test_reload_above_old_g3_cap(self):
        records=[dict(sequence=i,phase="forecasts",category="primary",charge=1) for i in range(600)]
        paths=[self.root/f"r{i:04d}" for i in range(600)]
        with patch("pathlib.Path.glob",return_value=paths), \
             patch("snn_mechanism_study.experiments.generalization_g4_budget.complete",side_effect=lambda p:p/"attempt_fixture"), \
             patch("snn_mechanism_study.experiments.generalization_g4_budget.read",side_effect=records):
            b=BranchBudget(self.root,"forecasts")
        self.assertEqual(b.counts()["reserved"],600)

    def test_retry_is_charged(self):
        b=BranchBudget(self.root,"truth");b.reserve("x",{},"primary");b.reserve("x",{},"primary")
        self.assertEqual(b.counts()["retry"],1)

    def test_no_forecast_engineering(self):
        with self.assertRaises(ValueError):BranchBudget(self.root,"forecasts").reserve("x",{},"engineering")

    def test_identity_cannot_change(self):
        b=BranchBudget(self.root,"truth");b.reserve("x",{"a":1},"primary")
        with self.assertRaises(ValueError):b.reserve("x",{"a":2},"primary")

    def test_truth_requires_global_prediction_gate(self):
        from .generalization_g4_run import run_phase
        def gate(root,name):
            if name=="initial_gate":return {}
            raise ValueError("global prediction gate missing")
        with patch("snn_mechanism_study.experiments.generalization_g4_run.verify",return_value={}), \
             patch("snn_mechanism_study.experiments.generalization_g4_run.gate",side_effect=gate), \
             patch("snn_mechanism_study.experiments.generalization_g4_run.payload") as fn:
            with self.assertRaises(ValueError):run_phase(self.root,"truth")
            fn.assert_not_called()

    def test_specs_cannot_be_built_after_truth(self):
        from .generalization_g4_run import build_mechanisms
        from .e3c_formula_audit_v2.run import save_unit
        save_unit(self.root/"natural_forecast_gate",{"record.json":{"records":{}}})
        save_unit(self.root/"truth/N_fixture",{"record.json":{}})
        with self.assertRaises(ValueError):build_mechanisms(self.root,{"networks":{}})

    def test_verify_requires_predraw_freeze(self):
        from .generalization_g4_run import verify
        with self.assertRaises(ValueError):verify(self.root)


class StatisticsTests(unittest.TestCase):
    def test_primary_pairing_constant_difference(self):
        from .generalization_g4_review import bootstrap
        rows=[dict(network_seed=seed,base_index=b,distribution=d,completed=d!="DC",steps=500 if d!="DC" else 100)
            for seed in range(261300100,261300108) for b in range(16) for d in ("D0","Dtheta","Domega","Dv","DC")]
        r=bootstrap(rows)
        self.assertEqual(r["completion_count"],[128,128,128,128,0]);self.assertEqual(r["primary_DC_minus_D0"],-1)
        self.assertEqual(r["primary_DC_minus_D0_95"],[-1.,-1.])


if __name__=="__main__":unittest.main()
