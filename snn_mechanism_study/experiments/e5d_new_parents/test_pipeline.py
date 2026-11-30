"""New-cohort engineering fixtures; no formal new-network truth is generated."""

from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
import io
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from .storage import (STUDY,PRIOR,configuration,validate_config,read,sha,write_json,complete,
    save_unit,receipt,gym,count)
from . import predict,truth,setup
from .analysis import finalize,verdicts
from .run import next_phase
from ..e2_m1.environment import capture
from ..e6_new_networks.training import max_generations


def fixture(root):
    cfg = configuration()
    write_json(root/"config.json",cfg)
    (root/"normalization").mkdir()
    shutil.copy2(PRIOR/"normalization/encoder.json",root/"normalization/encoder.json")
    env = gym.make("CartPole-v1")
    try:
        env.reset(seed=726)
        env.unwrapped.state = np.array([0.,0.,.195,.2])
        env._elapsed_steps = 497
        snap = capture(env,np.asarray(env.unwrapped.state,np.float32))
    finally:
        env.close()
    w0,wd,initial = np.zeros((128,128)),np.zeros((128,128)),np.zeros(128)
    wd[127,8] = wd[127,10] = .6
    w0[:] = wd
    w0[9,8] = .6
    initial[8],initial[10] = .1,-.1
    groups = []
    for index in range(32):
        gid = f"s{index:02d}"
        u = save_unit(root/"inputs"/gid,{"environment.json":snap},{"w0":w0,"wd":wd,"initial_v":initial})
        groups.append({"id":gid,"network_seed":100+index//4,"source_anchor_id":gid,
            "elapsed_steps":497,"variant_id":gid,"holdout_type":"new_parent","targets":[],
            "input_reference":receipt(u,root)})
    config = {"groups":groups,"new_truth_authorized":True}
    write_json(root/"context_plan.json",config)
    write_json(root/"manifest.json",{"python":sys.version,"numpy":np.__version__,
        "scipy":__import__('scipy').__version__,"gymnasium":gym.__version__,"source_sha256":{},
        "historical_files":{},"registered_files":{p:sha(root/p) for p in ("config.json","normalization/encoder.json")}})
    return cfg,config


class PipelineTests(unittest.TestCase):
    def test_approved_budget_and_seed_isolation(self):
        cfg = configuration()
        validate_config(cfg,set())
        self.assertEqual(max_generations(cfg),166)
        self.assertEqual(max_generations(cfg)*120*12,239040)
        self.assertEqual(32*(1+8+3),384)
        self.assertEqual(32*64,2048)
        with self.assertRaises(AssertionError):
            validate_config(cfg,{cfg['record_seeds'][0]})
        bad = deepcopy(cfg)
        bad['prediction_refit'] = True
        with self.assertRaises(AssertionError):
            validate_config(bad,set())

    def test_forecasts_required_before_native(self):
        with tempfile.TemporaryDirectory(prefix="E5D_GATE_TEST_",dir=STUDY/"results") as name:
            root = Path(name).resolve()
            self.assertTrue(root.is_relative_to((STUDY/"results").resolve()))
            with self.assertRaises(AssertionError):
                truth.work(root,4)
            self.assertEqual(count(root,"truth"),0)

    def test_training_is_first_and_shortage_stops(self):
        with tempfile.TemporaryDirectory(prefix="E5D_PHASE_TEST_",dir=STUDY/"results") as name:
            root = Path(name).resolve()
            self.assertTrue(root.is_relative_to((STUDY/"results").resolve()))
            self.assertEqual(next_phase(root),"train")
            save_unit(root/"training_gate",{"gate.json":{"status":"insufficient_eligible_networks"}})
            self.assertEqual(next_phase(root),"insufficient")
            self.assertEqual(count(root,"truth"),0)

    def test_original_anchor_and_zero_kernel_contract(self):
        with tempfile.TemporaryDirectory(prefix="E5D_ORIGINAL_TEST_",dir=STUDY/"results") as name:
            root = Path(name).resolve()
            self.assertTrue(root.is_relative_to((STUDY/"results").resolve()))
            cfg,_ = fixture(root)
            u = save_unit(root/"fixture_network",{}, {"w0":np.zeros((128,128))})
            inv = {"originals":[{"id":"original_fixture","network_seed":123,"episode_seed":733,
                "requested_step":40,"network_reference":receipt(u,root)}]}
            setup.originals(root,inv,1)
            self.assertEqual(count(root,"zero_checks"),1)
            self.assertTrue(complete(root/"anchors/original_fixture"))
            self.assertEqual(count(root,"truth"),0)

    def test_inventory_has_16_originals_and_32_input_only_contexts(self):
        from ..e1_m1.common import scaffold
        from ..e1_m1 import search
        with tempfile.TemporaryDirectory(prefix="E5D_INVENTORY_TEST_",dir=STUDY/"results") as name:
            root = Path(name).resolve()
            self.assertTrue(root.is_relative_to((STUDY/"results").resolve()))
            cfg,_ = fixture(root)
            sc = scaffold(261299000)
            a0 = search.initialize(261299000,cfg)["population"][0]
            w0 = a0*(.6*np.where(sc.neuron_types==-1,-1.,1.))[None,:]
            raw = {"a0":a0.astype(np.uint8),"w0":w0,"types":sc.neuron_types,"modules":sc.module_labels}
            networks = []
            for seed in cfg["evolution_seeds"][:8]:
                u = save_unit(root/"fixture_networks"/str(seed),{},raw)
                networks.append({"network_seed":seed,"reference":receipt(u,root)})
            save_unit(root/"training_gate",{"gate.json":{"status":"eligible_networks_frozen"}})
            with patch.object(setup,"accepted",return_value=networks):
                inv = setup.inventory(root,cfg)
            self.assertEqual(len(inv["variants"]),16)
            self.assertEqual(len(inv["originals"]),16)
            sample = read(complete(root/"inputs/s00")/"environment.json")
            for o in inv["originals"]:
                save_unit(root/"anchors"/o["id"],{"environment.json":sample,"anchor.json":{
                    "actual_step":0,"fallback_used":True}},{"initial_v":np.zeros(128)})
            save_unit(root/"original_gate",{"gate.json":{"passed":True}})
            # Production cXX IDs remain distinct from the synthetic sXX inputs.
            setup.contexts(root,inv)
            content = read(root/"context_plan.json")
            self.assertEqual(len(content["groups"]),32)
            for g in content["groups"]:
                from .storage import arrays,check_ref
                self.assertEqual(set(arrays(check_ref(root,g["input_reference"]))),{"w0","wd","initial_v"})
            self.assertEqual(count(root,"truth"),0)

    def test_full_32_context_prediction_native_score_contract(self):
        with tempfile.TemporaryDirectory(prefix="E5D_PIPELINE_TEST_",dir=STUDY/"results") as name:
            root = Path(name).resolve()
            self.assertTrue(root.is_relative_to((STUDY/"results").resolve()))
            self.assertTrue(root.name.startswith("E5D_PIPELINE_TEST_"))
            cfg,config = fixture(root)
            predict.baselines(root,config,1000)
            predict.screening(root,config)
            plan = read(root/"plan.json")
            predict.probes_and_forecasts.probes(root,plan,4000)
            predict.select(root,plan)
            predict.probes_and_forecasts.forecasts(root,plan,1000)
            predict.choices(root,plan)
            frozen_choices = sha(complete(root/"choices")/"choices.json")
            predict.controls(root,plan,1000)
            predict.seal(root,plan)
            self.assertEqual(count(root,"truth"),0)
            request = predict.sealed_request(root)
            self.assertEqual(len(request["cases"]),160)
            truth.work(root,1000)
            finalize(root,cfg)
            summary = read(complete(root/"analysis")/"summary.json")
            self.assertEqual(summary["n"],160)
            self.assertEqual(summary["whole_actions_exact"],160)
            self.assertEqual(summary["rescued_groups"],32)
            self.assertEqual(summary["harmed_groups"],0)
            self.assertEqual(frozen_choices,sha(complete(root/"choices")/"choices.json"))
            self.assertTrue(complete(root/"delivery"))
            self.assertEqual(summary["verdicts"]["parent_count"],8)
            rows = read(complete(root/"analysis")/"conditions.json")
            decisions = read(complete(root/"analysis")/"decisions.json")
            modified = deepcopy(rows)
            target = [r for r in modified if r["network_seed"]==100]
            for row in target[:3]:
                row["full_actions_exact"] = False
            result = verdicts(modified,decisions,request["groups"],cfg)
            self.assertEqual(result["process_gate"],"not_passed")


def startup_checks():
    suite = unittest.TestSuite()
    for name in ("e5c_prospective.test_prospective","e5c_truth.test_native","e6_new_networks.test_new_networks",
        "e5d_new_parents.test_pipeline"):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName("snn_mechanism_study.experiments."+name))
    output = io.StringIO()
    with redirect_stdout(output):
        result = unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(output.getvalue())
    return {"passed":True,"tests":result.testsRun,"study_truth_generated":0,
        "synthetic_new_cohort_cases":160,"output":output.getvalue()}


if __name__=="__main__":
    print(startup_checks())
