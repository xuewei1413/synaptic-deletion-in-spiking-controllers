"""Batch bookkeeping and controlled recovery tests on known development inputs."""

from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from . import batch_campaign as campaign
from .campaign_process import process_identity, process_matches, status, launch_worker
from .full_io import read_json, sha256, write_json
from .full_plan import build_plan, smoke_groups
from .test_full_e0 import temporary_directory


class BatchCampaignTests(unittest.TestCase):
    def make(self,tmp):
        return campaign.create_campaign("2026-10-22",True,Path(tmp))

    def test_full_batch_ownership_matches_approved_counts(self):
        batches=campaign.expand_batches(build_plan(),read_json(campaign.SPEC))
        self.assertEqual([len(b["owned_ids"]) for b in batches],[48,40,40,24,44,44,32])
        self.assertEqual(sum(len(b["group_ids"]) for b in batches),136)
        self.assertEqual(len({t for b in batches for t in b["owned_ids"]}),272)

    def test_development_plan_is_not_full_scope(self):
        batches=campaign.expand_batches(build_plan(smoke_groups()),read_json(campaign.SPEC),True)
        self.assertEqual(sum(len(b["owned_ids"]) for b in batches),26)
        self.assertEqual(sum(len(b["group_ids"]) for b in batches),10)

    def test_changed_expected_count_is_rejected(self):
        spec=read_json(campaign.SPEC)
        spec["batches"][1]["groups"]+=1
        with self.assertRaises(ValueError):
            campaign.expand_batches(build_plan(),spec)

    def test_undeclared_control_dependency_is_rejected(self):
        spec=read_json(campaign.SPEC)
        spec["batches"][2]["depends_on"]=["B0"]
        with self.assertRaises(ValueError):
            campaign.expand_batches(build_plan(),spec)

    def test_created_campaign_sources_and_config_are_verified(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            manifest,plan,config=campaign.verify_campaign(root)
            self.assertEqual(manifest["mode"],"smoke")
            self.assertTrue(config["development"])
            self.assertEqual(plan["unique_trajectory_count"],26)

    def test_missing_ledger_completion_is_recovered_without_recalculation(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            _,plan,_=campaign.verify_campaign(root)
            tid,item=next(iter(plan["trajectories"].items()))
            entry,_=campaign.runner.execute_trajectory(root,item)
            self.assertEqual(campaign.recover_records(root,plan),1)
            self.assertEqual(read_json(root/"state.json")["trajectories"][tid],entry)
            self.assertEqual(campaign.recover_records(root,plan),0)

    def test_duplicate_valid_attempts_preserved_and_compared(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            _,plan,_=campaign.verify_campaign(root)
            item=next(iter(plan["trajectories"].values()))
            first,_=campaign.runner.execute_trajectory(root,item)
            second,_=campaign.runner.execute_trajectory(root,item)
            campaign.recover_records(root,plan)
            self.assertNotEqual(first["path"],second["path"])
            self.assertTrue((root/first["path"]).exists())
            self.assertTrue((root/second["path"]).exists())

    def test_incomplete_attempt_is_preserved_not_registered(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            _,plan,_=campaign.verify_campaign(root)
            tid=next(iter(plan["trajectories"]))
            folder=root/"trajectories"/tid/"attempt_incomplete"
            folder.mkdir(parents=True)
            write_json(folder/"input_spec.json",{"incomplete":True})
            self.assertEqual(campaign.recover_records(root,plan),0)
            self.assertTrue(folder.exists())

    def test_corrupt_completion_stops_recovery(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            _,plan,_=campaign.verify_campaign(root)
            entry,_=campaign.runner.execute_trajectory(root,next(iter(plan["trajectories"].values())))
            (root/entry["path"]/"measured.npz").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                campaign.recover_records(root,plan)

    def test_pause_is_acknowledged_once(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            state=read_json(root/"campaign_state.json")
            campaign.request_pause(root)
            self.assertTrue(campaign.pause_requested(root,state))
            self.assertFalse(campaign.pause_requested(root,state))

    def test_batch_pause_waits_until_batch_end(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            state=read_json(root/"campaign_state.json")
            campaign.request_pause(root,after_batch=True)
            self.assertFalse(campaign.pause_requested(root,state))
            self.assertTrue(campaign.pause_requested(root,state,True))

    def test_process_identity_detects_reused_pid_token(self):
        own=process_identity(os.getpid())
        self.assertTrue(process_matches(own))
        self.assertFalse(process_matches({**own,"creation_token":"not-the-same-process"}))
        self.assertIsNone(process_identity(2147483647))

    def test_duplicate_live_worker_is_not_launched(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            state=read_json(root/"campaign_state.json")
            state["process"]=process_identity(os.getpid())
            write_json(root/"campaign_state.json",state)
            self.assertTrue(status(root)["worker_alive"])
            with patch("subprocess.Popen") as spawn, self.assertRaises(RuntimeError):
                launch_worker(root)
            spawn.assert_not_called()

    def test_preflight_failure_blocks_response_execution(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            with patch.object(campaign,"preflight",side_effect=campaign.QualityBlocked("gate failed")), \
                 patch.object(campaign.runner,"execute_trajectory") as execute:
                self.assertEqual(campaign.worker(root),1)
                execute.assert_not_called()
            self.assertEqual(read_json(root/"campaign_state.json")["status"],"quality_blocked")

    def test_controlled_pause_and_analysis_failure_keep_completed_data(self):
        with temporary_directory() as tmp:
            root=self.make(tmp)
            campaign.request_pause(root,after_completed=2)
            with patch.object(campaign,"preflight",return_value={"passed":True}):
                self.assertEqual(campaign.worker(root),0)
            state=read_json(root/"state.json")
            self.assertEqual(len(state["trajectories"]),2)
            self.assertEqual(read_json(root/"campaign_state.json")["status"],"paused")
            previous=deepcopy(state)
            with patch.object(campaign,"preflight",return_value={"passed":True}), \
                 patch.object(campaign,"analyze_batch",side_effect=campaign.AnalysisFailed("test plot failure")):
                self.assertEqual(campaign.worker(root),1)
            self.assertEqual(read_json(root/"campaign_state.json")["status"],"analysis_failed")
            current=read_json(root/"state.json")
            for tid,entry in previous["trajectories"].items():
                self.assertEqual(entry,current["trajectories"][tid])
            self.assertGreater(len(current["trajectories"]),2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
