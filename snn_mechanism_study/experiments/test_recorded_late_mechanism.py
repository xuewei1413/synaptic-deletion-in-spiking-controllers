"""Synthetic accounting tests; no task episodes or native model steps."""

import unittest
import numpy as np
from .recorded_late_mechanism_core import first,previous,common_prefix,readout_pressure,event_ledger


class AccountingTests(unittest.TestCase):
    def data(self):
        return {"actions":np.zeros(2,int),"observations":np.zeros((2,4)),"environment_states":np.zeros((2,4)),
            "elapsed_steps":np.arange(2),"start_v":np.zeros((2,128)),"dense_v_pre":np.zeros((2,20,128)),
            "dense_v_post":np.zeros((2,20,128)),"dense_spikes":np.zeros((2,20,128),bool)}

    def test_tie_and_both_flip_directions(self):
        a,b=np.array([[17,17],[16,18]]),np.array([[16,17],[17,17]])
        _,_,d,p=readout_pressure(a,b)
        np.testing.assert_array_equal(d,[1,2]); np.testing.assert_array_equal(p,[1,1])

    def test_away_from_boundary(self):
        *_,p=readout_pressure(np.array([[18,16]]),np.array([[19,15]]))
        self.assertLess(p[0],0)

    def test_no_changed_event(self): self.assertIsNone(first(np.zeros((2,20),bool)))

    def test_time_is_one_based(self):
        x=np.zeros((2,20),bool); x[1,3]=True
        self.assertEqual(first(x),{"window_one":2,"tick_one":4})

    def test_window_boundary_clears_spikes_not_voltage(self):
        d=self.data(); d["dense_spikes"][0,-1,8]=True; d["start_v"][1,8]=-.6
        v,s=previous(d,1,0); self.assertEqual(v[8],-.6); self.assertFalse(s.any())

    def test_alignment_stops_after_first_action(self):
        a,b=self.data(),self.data(); b["actions"][0]=1; b["observations"][1,0]=1
        self.assertEqual(common_prefix(a,b),(1,1))

    def test_no_mismatched_input_before_action(self):
        a,b=self.data(),self.data(); b["observations"][0,0]=1
        with self.assertRaises(AssertionError): common_prefix(a,b)

    def test_history_and_cross_window_carry(self):
        a,b=self.data(),self.data(); b["start_v"][1,8]=.25; b["dense_v_pre"][1,0,8]=.2
        x=event_ledger(a,b,np.zeros((128,128)),np.zeros((128,128)),1,0,8)
        self.assertAlmostEqual(x["history"],.2); self.assertAlmostEqual(x["window_start_carry_in_pre_fixed_event_gates"],.2)
        self.assertEqual(x["propagated_net"],0)

    def test_removed_edge_sign_and_matrix_orientation(self):
        a,b=self.data(),self.data(); w=np.zeros((128,128)); w[9,8]=-.6
        a["dense_spikes"][0,0,8]=b["dense_spikes"][0,0,8]=True
        a["dense_v_pre"][0,1,9]=-.6
        x=event_ledger(a,b,w,np.zeros_like(w),0,1,9)
        self.assertEqual(x["removed_net"],.6); self.assertEqual(x["incoming_events"][0]["source"],8)

    def test_cancelled_edges_have_nonzero_absolute_input(self):
        a,b=self.data(),self.data(); w=np.zeros((128,128)); w[9,8]=.6; w[9,10]=-.6
        for j in (8,10): a["dense_spikes"][0,0,j]=b["dense_spikes"][0,0,j]=True
        x=event_ledger(a,b,w,np.zeros_like(w),0,1,9)
        self.assertEqual(x["removed_net"],0); self.assertEqual(x["removed_edge_absolute_sum"],1.2)

    def test_threshold_equality_not_softened(self):
        a,b=self.data(),self.data(); a["dense_v_pre"][0,0,8]=b["dense_v_pre"][0,0,8]=.4
        a["dense_spikes"][0,0,8]=b["dense_spikes"][0,0,8]=True
        x=event_ledger(a,b,np.zeros((128,128)),np.zeros((128,128)),0,0,8)
        self.assertTrue(x["fixed_ledger_without_history_fires"])


if __name__=="__main__": unittest.main()
