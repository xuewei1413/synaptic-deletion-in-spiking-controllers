"""Static full-grid checks and finite known examples, never an implicit full run."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from .checks import compare_results
from .full_analysis import analyze_group, interval, paired_differences, prediction_check, preparation_check, trace_summary
from .full_figures import Figure
from .full_io import STUDY, load_result, run_lock, verify_completion
from .full_plan import Group, all_groups, build_plan, events_for, make_probe, smoke_groups
from .full_predictions import predictions
from .reference import run_reference
from .simulator import run


@contextmanager
def temporary_directory():
    root = (STUDY / "results").resolve()
    with tempfile.TemporaryDirectory(prefix="e0_unit_", dir=root) as tmp:
        if not Path(tmp).resolve().is_relative_to(root):
            raise ValueError("Test temporary directory is outside study results")
        yield tmp


class FullResponseTests(unittest.TestCase):
    def test_full_condition_counts_and_unique_ids(self):
        groups = all_groups()
        self.assertEqual(Counter(g.experiment for g in groups),
                         {"E0.1":24,"E0.2":40,"E0.3":8,"E0.4":44,"E0.loop":20})
        plan = build_plan()
        self.assertEqual((plan["group_count"], plan["branch_record_count"]), (136,456))
        self.assertEqual(plan["unique_trajectory_count"],272)
        self.assertEqual(plan, build_plan())

    def test_every_planned_probe_is_legal_and_has_equal_analysis_length(self):
        for group in all_groups():
            for branch in group.branches:
                probe=make_probe(group,branch)
                self.assertEqual(len(range(group.start,group.stop+1)),100)
                self.assertEqual((group.start-1)%20+1,group.phase)
                self.assertEqual(probe.n_steps%20,0)
                self.assertGreaterEqual(probe.n_steps,group.stop)
                self.assertTrue(all(k<=group.stop for k in probe.input_events))
                self.assertFalse(probe.initial_v.any())

    def test_smoke_scope_is_strict_subset_of_approved_groups(self):
        full={g.key for g in all_groups()}
        self.assertEqual(len(smoke_groups()),10)
        self.assertTrue({g.key for g in smoke_groups()}<full)

    def test_sham_executes_independently_but_intact_duplicates_reuse(self):
        plan=build_plan([Group("E0.1","T5"),Group("E0.loop","T5"),
                         Group("E0.loop","T5",operation="sham")])
        one,two,sham=plan["groups"]
        self.assertEqual(one["branches"],two["branches"])
        self.assertNotEqual(two["branches"]["A"],sham["branches"]["A"])
        self.assertEqual(plan["trajectories"][two["branches"]["A"]]["content_sha256"],
                         plan["trajectories"][sham["branches"]["A"]]["content_sha256"])

    def test_preparation_is_real_continuous_input_not_synthetic_voltage(self):
        for phase in (1,18):
            group=Group("E0.2","T2","P",phase,gap=1,order="repeat")
            for branch in group.branches:
                result=run(make_probe(group,branch))
                self.assertTrue(preparation_check(group,result)["passed"])
                self.assertEqual(result.trace["spikes"][group.start-4,2],1)
                self.assertEqual(result.trace["spikes"][group.start-3,11],1)
                self.assertEqual(result.trace["v_after_reset"][group.start-2,10],-0.6)

    def test_temporal_single_branches_keep_their_actual_times(self):
        group=Group("E0.2","T2","P",gap=5,order="repeat")
        self.assertEqual(events_for(group,"F"),{18:(2,),21:(0,)})
        self.assertEqual(events_for(group,"S"),{18:(2,),26:(0,)})
        joint=run(make_probe(group,"FS"))
        singles={b:run(make_probe(group,b)) for b in group.branches}
        summary,_=analyze_group(group,singles)
        self.assertEqual(summary["combination_metrics"]["output_count_residual"],[0,0])
        self.assertTrue(prediction_check(group,joint,predictions(group,"FS"))["passed"])

    def test_reachable_history_creates_superadditive_counts(self):
        group=Group("E0.2","T2","P",gap=1,order="repeat")
        results={b:run(make_probe(group,b)) for b in group.branches}
        summary,_=analyze_group(group,results)
        self.assertEqual(summary["combination_metrics"]["output_count_residual"],[0,1])
        self.assertAlmostEqual(results["FS"].trace["v_pre_threshold"][23-1,10],0.7728)

    def test_voltage_reset_does_not_hide_spike_nonlinearity(self):
        group=Group("E0.3","T3",order="simultaneous")
        summary,arrays=analyze_group(group,{b:run(make_probe(group,b)) for b in group.branches})
        self.assertEqual(summary["combination_metrics"]["output_count_residual"],[0,-1])
        self.assertFalse(arrays["v_after_reset_residual"].any())
        self.assertEqual(arrays["spikes_additive"][2,10],2)

    def test_disjoint_routes_add_but_tie_action_is_not_additive(self):
        group=Group("E0.3","T3-S",order="simultaneous")
        results={b:run(make_probe(group,b)) for b in group.branches}
        summary,_=analyze_group(group,results)
        self.assertEqual(summary["branches"]["AB"]["output_counts_100"],[1,1])
        self.assertEqual(summary["combination_metrics"]["output_count_residual"],[0,0])
        self.assertEqual(results["AB"].window_actions[1],0)
        self.assertEqual(results["A"].window_actions[1],1)

    def test_order_uses_sources_not_first_second_branch_labels(self):
        group=Group("E0.4","T4",gap=1,order="BA")
        self.assertEqual(events_for(group,"A"),{22:(0,)})
        self.assertEqual(events_for(group,"B"),{21:(1,)})
        result=run(make_probe(group,"AB"))
        self.assertAlmostEqual(result.trace["v_pre_threshold"][23,10],0.12)
        self.assertEqual(int(result.trace["spikes"][:,127].sum()),0)

    def test_boundary_loss_differs_from_inhibitory_effect(self):
        group=Group("E0.2","T2","P",18,gap=1,order="repeat")
        left,right=run(make_probe(group,"FS")),run(make_probe(replace(group,boundary="continuous"),"FS"))
        self.assertTrue(left.trace["spikes"][39,10])
        self.assertFalse(left.trace["spikes"][40,127])
        self.assertTrue(right.trace["spikes"][40,127])
        self.assertIn({"global_step":41,"source":10},trace_summary(group,left)["cleared_events"])

    def test_analytic_schedules_and_scalar_reference_on_known_development_conditions(self):
        for group in smoke_groups():
            for branch in group.branches:
                with self.subTest(group=group.key,branch=branch):
                    probe=make_probe(group,branch)
                    measured=run(probe)
                    self.assertTrue(prediction_check(group,measured,predictions(group,branch))["passed"])
                    self.assertTrue(compare_results(measured,run_reference(probe))["passed"])

    def test_loop_readout_cut_keeps_hidden_dynamics(self):
        group=Group("E0.loop","T5",boundary="continuous")
        left,right=run(make_probe(group,"A")),run(make_probe(replace(group,operation="cut_output"),"A"))
        np.testing.assert_array_equal(left.trace["spikes"][:,8:10],right.trace["spikes"][:,8:10])
        self.assertFalse(right.trace["spikes"][:,127].any())
        self.assertTrue(left.trace["spikes"][group.stop-1,8:10].any())

    def test_analysis_excludes_padding_but_preserves_native_actions(self):
        group=Group("E0.loop","T5",phase=18,boundary="continuous")
        result=run(make_probe(group,"A"))
        summary=trace_summary(group,result)
        self.assertEqual(summary["output_counts_100"],[0,49])
        self.assertEqual(summary["native_windows"][-1]["analysis_overlap_steps"],17)
        self.assertEqual(summary["native_windows"][-1]["output_counts"],result.window_counts[-1,126:128].astype(int).tolist())
        self.assertEqual(len(result.trace["spikes"][interval(group)]),100)

    def test_preparation_and_prediction_failures_are_separate(self):
        group=Group("E0.2","T2","P",gap=1,order="repeat")
        result=run(make_probe(group,"FS"))
        result.trace["v_after_reset"][group.start-2,10]=0
        self.assertFalse(preparation_check(group,result)["passed"])
        self.assertTrue(prediction_check(group,result,predictions(group,"FS"))["passed"])

    def test_saved_result_roundtrip_and_corrupt_artifact_detection(self):
        from .run_full_responses import execute_trajectory
        group=Group("E0.1","T1")
        plan=build_plan([group])
        item=next(iter(plan["trajectories"].values()))
        with temporary_directory() as tmp:
            root=Path(tmp)
            entry,checks=execute_trajectory(root,item)
            folder,_=verify_completion(root,entry)
            self.assertTrue(checks["quality_passed"])
            loaded=load_result(folder/"measured.npz")
            self.assertTrue(compare_results(loaded,run(make_probe(group,item["branch"])))["passed"])
            (folder/"checks.json").write_text("{}",encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_completion(root,entry)

    def test_interrupted_attempt_is_not_overwritten(self):
        from .run_full_responses import execute_trajectory
        plan=build_plan([Group("E0.1","T1")])
        item=next(iter(plan["trajectories"].values()))
        with temporary_directory() as tmp:
            root=Path(tmp)
            first,_=execute_trajectory(root,item)
            second,_=execute_trajectory(root,item)
            self.assertNotEqual(first["path"],second["path"])
            verify_completion(root,first)
            verify_completion(root,second)

    def test_svg_missing_values_are_explicit_and_xml_is_valid(self):
        with temporary_directory() as tmp:
            figure=Figure("开发图件核验","非实验结果")
            figure.missing(figure.panel(0,"未测条件"))
            artifact=figure.finish(Path(tmp),"test")
            root=ET.parse(Path(tmp)/artifact["svg"]).getroot()
            self.assertEqual(root.attrib["width"],"1000")
            self.assertIn("未运行",(Path(tmp)/artifact["svg"]).read_text(encoding="utf-8"))

    def test_sham_pair_compares_all_states_in_both_branches(self):
        plan=build_plan([Group("E0.loop","T5"),Group("E0.loop","T5",operation="sham")])
        results={tid:run(make_probe(Group(**item["representative_group"]),item["branch"]))
                 for tid,item in plan["trajectories"].items()}
        rows=paired_differences(plan["groups"],results.__getitem__)
        self.assertEqual(len(rows),2)
        self.assertTrue(all(r["sham_full_state_exact"] for r in rows))
        tid=plan["groups"][1]["branches"]["0"]
        results[tid].trace["v_before"][0,8]=0.001
        self.assertFalse(paired_differences(plan["groups"],results.__getitem__)[0]["sham_full_state_exact"])

    def test_plan_default_does_not_execute_and_resume_rejects_changed_archive(self):
        from unittest.mock import patch
        from .run_full_responses import new_run, resume_run
        with temporary_directory() as tmp:
            with patch("snn_mechanism_study.experiments.e0_m1.run_full_responses.run",side_effect=AssertionError("Unexpected simulation")):
                directory,plan,manifest=new_run("plan","2026-10-22",Path(tmp))
            self.assertEqual(plan["branch_record_count"],456)
            self.assertFalse((directory/"trajectories").exists())
            with self.assertRaises(ValueError):
                resume_run(directory)
            directory,plan,manifest=new_run("smoke","2026-10-22",Path(tmp))
            resume_run(directory)
            relative=next(iter(manifest["source_sha256"]))
            (directory/"execution_sources"/relative).write_text("changed",encoding="utf-8")
            with self.assertRaises(ValueError):
                resume_run(directory)

    def test_concurrent_execution_is_blocked_and_lock_releases(self):
        with temporary_directory() as tmp:
            with run_lock(tmp):
                with self.assertRaises(RuntimeError):
                    with run_lock(tmp):
                        self.fail("Overlapping run lock")
            with run_lock(tmp):
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
