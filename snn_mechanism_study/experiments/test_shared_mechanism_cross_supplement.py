import unittest
from .shared_mechanism_cross_mechanism_review import scoring


class SignedReviewTests(unittest.TestCase):
    def features(self,sign):
        parent={'spike_delta':sign,'dominant_terms':['history'],'term_signs':{'history':1}}
        output={'window_zero':0,'tick_zero':3,'neuron':126,'spike_delta':1,'dominant_terms':['propagation'],'term_signs':{'propagation':1},
            'incoming':[{'source':8,'parent':parent}]}
        return {'event_accounts':[output]}
    def test_opposite_parent_direction_fails_signed_identity(self):
        self.assertTrue(scoring(self.features(1),self.features(-1))['parent_event_set_exact'])
        self.assertFalse(scoring(self.features(1),self.features(-1),True)['parent_event_set_exact'])
    def test_matching_direction(self):
        self.assertTrue(all(scoring(self.features(-1),self.features(-1),True).values()))


if __name__=='__main__':unittest.main()
