import unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import numpy as np
from . import final_mechanism_run as pipeline


class PipelineChecks(unittest.TestCase):
    def test_bounded_original_configuration(self):
        c=pipeline.configuration()
        self.assertEqual(c['target_networks'],8);self.assertEqual(len(c['evolution_seeds']),12)
        self.assertEqual(pipeline.training.max_generations(c),166)
        self.assertEqual(166*c['pop_size']*c['episodes_per_candidate'],19920)
        self.assertEqual((c['prediction_limit'],c['validation_truth_limit']),(208,208))
        self.assertFalse(c['normalization_refit']);self.assertFalse(c['prediction_refit'])
    def test_seed_purposes_do_not_overlap_each_other(self):
        c=pipeline.configuration();seen=set()
        for key in ('evolution_seeds','train_seeds','selection_seeds','screen_seeds','record_seeds','deletion_seeds'):
            group=set(c[key]);self.assertFalse(group&seen);seen|=group
    def test_truth_gate_requires_all_forecasts(self):
        with patch.object(pipeline,'complete',return_value=None):
            with self.assertRaises(ValueError):pipeline.require_prediction_gate(Path('uncreated'))
    def test_maximum_case_count_and_unique_ids(self):
        cases=[]
        for i in range(16):
            cid=f'n{i:02d}';cases.append(pipeline.case(cid,'O','closed_loop'))
            cases.extend(pipeline.case(cid,r,m) for r in ('B','R','M','L','RB','K') for m in ('fixed_input','closed_loop'))
        self.assertEqual(len(cases),208);self.assertEqual(len({c['id'] for c in cases}),208)
    def test_unreached_anchor_not_fabricated(self):
        d={'actions':np.zeros(2)}
        s={'anchor_window':3,'tick':1,'target':8,'output':126}
        self.assertEqual(pipeline.local_outcome(d,s),{'available':False,'reason':'branch_ended_before_frozen_anchor'})
    def test_no_formal_rollout_after_attempt_cap(self):
        root=MagicMock();folder=root.__truediv__.return_value.__truediv__.return_value
        folder.glob.return_value=[None]*208
        with patch.object(pipeline,'save_unit') as save:
            with self.assertRaises(RuntimeError):pipeline.reserve_branch(root,'truth','test_case')
            save.assert_not_called()
    def test_formal_reservation_precedes_calculation(self):
        root=MagicMock();folder=root.__truediv__.return_value.__truediv__.return_value;folder.glob.return_value=[]
        with patch.object(pipeline,'save_unit',return_value='reserved') as save:
            self.assertEqual(pipeline.reserve_branch(root,'forecasts','test_case'),'reserved')
            self.assertTrue(save.call_args.args[1]['reservation.json']['reserved_before_rollout'])
    def test_delivery_rejects_summary_mismatch_not_unfavorable_science(self):
        with (patch.object(pipeline,'verify',return_value={}),patch.object(pipeline,'complete',return_value=Path('review')),
              patch.object(pipeline,'read',return_value={'engineering_and_provenance_passed':True,'summary_conforms':False,'source_counters_conform':True})):
            with self.assertRaises(AssertionError):pipeline.deliver(Path('uncreated'))
    def test_report_template_all_fields_bound(self):
        template=(pipeline.STUDY/'protocols/M1_final_mechanism_report_template_zh.md').read_text(encoding='utf-8')
        fields=('available_cases','test_count','eligible','actions_exact','output_counts_exact','output_spikes_exact','closed_cases',
            'environment_exact','end_exact','interaction_correct','interaction_evaluated','behavior_table','summary_sha256','finished_at_utc')
        text=template.format(**{k:'synthetic' for k in fields})
        self.assertNotIn('{available_cases}',text)


if __name__=='__main__':unittest.main()
