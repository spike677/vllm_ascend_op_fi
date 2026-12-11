import unittest
from p3_observed_applicability import classify
class ApplicabilityTests(unittest.TestCase):
    def test_representative_not_applied_to_sibling_recipe(self):
        self.assertEqual(classify('CANDIDATE_SUPPORTED','026','qwen38','norm',[],None)[1],'UNVERIFIED_RECIPE')
        self.assertEqual(classify('CANDIDATE_SUPPORTED','026','qwen38','norm',[],{'result':'PASSED'})[1],'REPRESENTATIVE_RECIPE_DEVELOPMENT_PASS')
    def test_new_model_not_mistaken_for_new_image_observation(self):
        self.assertEqual(classify('CANDIDATE_SUPPORTED','qwen4','qwen4','vision',[{'result':'PASSED'}],{'result':'PASSED'})[1],'NOT_EXECUTED')
    def test_page_reset_does_not_grant_kv_injection(self):
        self.assertEqual(classify('CANDIDATE_SUPPORTED','qwen4','qwen38','attention.new_key_all_layers',[],None),('ADAPTER_REQUIRED_FOR_SELECTED_ENTRY','UNVERIFIED_RECIPE_ADAPTER_REQUIRED'))
        self.assertEqual(classify('CANDIDATE_SUPPORTED','qwen4','qwen38','attention.new_key_all_layers',[],{'result':'REFUSED'}),('ADAPTER_REQUIRED_FOR_SELECTED_ENTRY','REFUSED_ON_SELECTED_DEPLOYMENT'))
    def test_isolated_pass_does_not_erase_simultaneous_failure(self):
        observations=[dict(result='REFUSED',same_granularity=True),
            dict(result='PASSED',same_granularity=False,test='isolated_site_supplement')]
        result=classify('CANDIDATE_SUPPORTED','qwen4','qwen38','decoder.generic_activation',observations,None)
        self.assertEqual(result[1],'SIMULTANEOUS_REFUSED_ISOLATED_SITES_PASSED')
if __name__=='__main__':unittest.main()
