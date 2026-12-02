import unittest
import copy,tempfile
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
from tools.product_effect_probe import run
import test_product_effect_probe as fixture


class Protocol(unittest.TestCase):
    def test_no_enable_no_disable_for_readonly_product_attach(self):
        class Session(fixture.Session):
            attach_is_read_only=True
            def disable(self):raise AssertionError('disable before enable')
            def detach(self):raise AssertionError('detach without restoration')
        class Adapter(fixture.Adapter):
            def new_session(self):return Session(self,'unused')
            def scalar_collector_factory(self,session):raise ValueError('original capability refusal')
        with self.assertRaisesRegex(ValueError,'original capability refusal'):run(Adapter(),['prompt'])

    def test_optional_observer_cleanup_does_not_fabricate_finished_evidence(self):
        from effect_raw_control import control
        w=N(rank=1)
        self.assertEqual(control(w,'effect_raw_close_if_present',{})['status'],'EFFECT_OBSERVER_ABSENT_NO_ACTION')
        with self.assertRaisesRegex(ValueError,'NOT_INSTALLED'):control(w,'effect_raw_close',{})
        w._effect_raw=N(close=lambda:dict(actual='record'))
        self.assertEqual(control(w,'effect_raw_close_if_present',{})['observation'],dict(actual='record'))
        self.assertFalse(hasattr(w,'_effect_raw'))

    def test_failure_guard_requires_zero_resources_and_exact_all_rank_observations(self):
        from tools.effect_failure_guard import clean_ranks,same_observation,recover
        from test_service_baseline import ServiceBaseline
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);_,service,closing,_=ServiceBaseline().fixture(root)
            before=service['cases']['standard']['workers'];after=closing['cases']['standard']['workers']
            self.assertEqual(same_observation(before,after)['status'],'PASSED')
            independent=copy.deepcopy(after)
            for first,last in zip(before,independent):
                last['phases']=[copy.deepcopy(first['phases'][0])]
            self.assertEqual(same_observation(before,independent)['status'],'PASSED')
            for field in ('sha256','prefix_sha256','nonfinite'):
                broken=copy.deepcopy(independent);row=broken[1]['phases'][0]['logits'][0]
                row[field]='f'*64 if field!='nonfinite' else dict(elements=5,nan=1,posinf=0,neginf=0)
                with self.subTest(field=field),self.assertRaises(ValueError):same_observation(before,broken)
            bad=copy.deepcopy(after);bad[0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
            with self.assertRaises(ValueError):same_observation(before,bad)
            with self.assertRaises(ValueError):same_observation(before,after[:1])
            rows=[dict(rank=i,leases=0,owners=0,bindings=0,wrappers=0) for i in (0,1)]
            self.assertTrue(clean_ranks(rows))
            for field in ('leases','owners','bindings','wrappers'):
                dirty=copy.deepcopy(rows);dirty[1][field]=1
                with self.assertRaises(ValueError):clean_ranks(dirty)
            events=[]
            capture=N(checkpoint=lambda label:events.append(label) or {'fixture':'checked'})
            with patch('tools.effect_failure_guard.canary_capture',return_value=dict(workers=after)):
                ref=recover(suite=lambda action:rows,boot=lambda action:events.append(action),service=capture,
                    send_canary=lambda:None,canary_reference=dict(workers=before),root=root,index=1)
                self.assertTrue(Path(ref['path']).is_file());self.assertEqual(events,['remove_permit','failed-item-1'])
                with self.assertRaises(ValueError):
                    recover(suite=lambda action:dirty,boot=lambda action:events.append(action),service=capture,
                        send_canary=lambda:None,canary_reference=dict(workers=before),root=root,index=2)
                self.assertEqual(events,['remove_permit','failed-item-1'])
                import json
                failed=json.loads((root/'failure-recovery-2.json').read_text())
                self.assertFalse(failed['safe_to_continue']);self.assertEqual(failed['before'],dirty)
            with patch('tools.effect_failure_guard.canary_capture',return_value=dict(workers=bad)):
                with self.assertRaises(ValueError):
                    recover(suite=lambda action:rows,boot=lambda action:None,service=capture,
                        send_canary=lambda:None,canary_reference=dict(workers=before),root=root,index=3)
                failed=json.loads((root/'failure-recovery-3.json').read_text())
                self.assertEqual(failed['canary']['workers'],bad);self.assertFalse(failed['safe_to_continue'])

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
