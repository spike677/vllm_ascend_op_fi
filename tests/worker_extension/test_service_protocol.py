import unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from tools.product_effect_probe import run
import test_product_effect_probe as fixture


class Protocol(unittest.TestCase):
    def exercise(self,cross):
        phases=[];scores=[];collectors=[]
        class Collector:
            def __init__(self,session):
                self.index=session.effect_cycle;self.replies={'baseline':fixture.response()};self.batch=False
                self.teacher_forcing_required=self.index==0 and not cross
            def install(self):pass
            def begin(self,phase):phases.append((self.index,phase))
            def end(self,*args):pass
            def score_reference(self,phase):scores.append((self.index,phase))
            def finish(self):return {'path':'fixture-only','sha256':'a'*64}
            def close(self):pass
        a=fixture.Adapter();a.consistency_contract=True;a.scalar_collector_factory=Collector
        service=N(cross=cross,reference={'path':'baseline','sha256':'b'*64},record={'implementation_sha256':'c'*64,'tool_manifest_sha256':'d'*64})
        with patch('tools.effect_service_session.ACTIVE',service):result=run(a,['prompt'])
        return result,phases,scores

    def test_only_first_cycle_forces_and_scores_no_cycle_recollects_baseline(self):
        result,phases,scores=self.exercise(False)
        self.assertEqual(phases,[(i,p) for i in range(3) for p in (['fault','fault_tf','off','health'] if i==0 else ['fault','off','health'])])
        self.assertEqual(scores,[(0,'fault')])
        self.assertEqual(len(result['scopes']),2)
        self.assertEqual(result['reopen_scope']['owner'],result['scopes'][1]['owner'])
        self.assertTrue(all('repeat1' not in s['outputs'] for s in result['scopes']))

    def test_cross_process_exactly_one_cycle_without_teacher_forcing(self):
        result,phases,scores=self.exercise(True)
        self.assertEqual(len(result['scopes']),1);self.assertNotIn('reopen_scope',result)
        self.assertEqual(phases,[(0,p) for p in ('fault','off','health')]);self.assertEqual(scores,[])

    def test_profile_subsets_keep_long_prompts_and_sampling_identity_separate(self):
        from service_profile_plan import plans
        p=plans(N(),'text_1024_tokens4',['18.api_half','22.wrong_row','external.row21_param_perturb',
            'external.row14_int8_token_post','28.fia.query_partition_proxy','external.row24_exponential_noise'])
        self.assertEqual(len(p),4)
        self.assertEqual(sorted(x['sampling']['temperature'] for x in p),[0,0,0,.8])
        self.assertEqual(len({x['questions']['sha256'] for x in p}),3)
