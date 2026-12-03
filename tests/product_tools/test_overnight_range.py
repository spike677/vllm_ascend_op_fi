import importlib.util,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/overnight_20261203'))
from range_plan import representatives,scenarios
from range_cases import sampling_settings,canary_settings

class RangePlan(unittest.TestCase):
    def setUp(self):
        self.doc=json.loads((ROOT/'releases/blue-q38-a2-v1-p5-b1-20261203/registration/formal-registry.json').read_bytes())
    def test_every_class_deployment_exactly_once_and_all49_referenced(self):
        rows=representatives(self.doc)
        expected={(r['l3']['class_id'],r['l3']['deployment_sha256']) for r in self.doc['records']}
        self.assertEqual({(r['class_id'],r['reference_deployment_sha256']) for r in rows},expected)
        self.assertEqual(len(rows),len(expected))
        names=[n for r in rows for n in r['covered_reference_names']]
        self.assertEqual(len(names),49);self.assertEqual(len(set(names)),49)
    def test_all_five_profiles_retained_and_no_qualification(self):
        rows=representatives(self.doc)
        self.assertEqual({r['profile'] for r in rows},{'text','b8','8k','vision','communication'})
        self.assertTrue(all(r['qualification_granted'] is False for r in rows))
    def test_long_generation_and_concurrency_are_independent(self):
        rows=scenarios()
        self.assertEqual([r['tokens'] for r in rows],[4,256,4])
        self.assertEqual([r['concurrency'] for r in rows],[1,1,2])
        self.assertEqual([r['long_prompt'] for r in rows],[True,False,False])
    def test_sampler_uses_published_positive_temperature_in_every_scenario(self):
        for scenario in scenarios():
            settings=sampling_settings('external.row24_exponential_noise',scenario)
            self.assertEqual(settings['temperature'],.8)
            self.assertEqual(settings['max_tokens'],scenario['tokens'])
            self.assertEqual(settings['min_tokens'],scenario['tokens'])
            self.assertEqual(settings['logprobs'],5)
        self.assertEqual(canary_settings('external.row24_exponential_noise'),{'temperature':.8})
    def test_other_mechanisms_and_unknown_names_keep_old_request_settings(self):
        names=[r['mechanism'] for r in representatives(self.doc) if r['mechanism']!='external.row24_exponential_noise']
        names.append('external.row24_exponential_noise_unknown')
        for name in names:
            for scenario in scenarios():
                self.assertEqual(sampling_settings(name,scenario),dict(max_tokens=scenario['tokens'],min_tokens=scenario['tokens'],ignore_eos=True,logprobs=5))
            self.assertEqual(canary_settings(name),{})

if __name__=='__main__':unittest.main()
