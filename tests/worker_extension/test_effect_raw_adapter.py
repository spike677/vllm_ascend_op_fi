"""Collector failure recovery and explicit teacher-forcing boundaries."""
import unittest
import hashlib,tempfile
from pathlib import Path
from types import SimpleNamespace
import test_product_effect_probe as fixtures
import test_effect_raw_report as report_fixtures
from tools.effect_raw import canonical
from tools.effect_raw_adapter import ScalarCollector
from tools.product_effect_probe import run


class Collector:
    batch=True
    def __init__(self,session,events):self.owner=session.owner;self.events=events
    def install(self):self.events.append((self.owner,'install'))
    def begin(self,phase):self.events.append((self.owner,phase))
    def end(self,phase,reply):pass
    def finish(self):return {'path':'fixture-only'}
    def close(self):self.events.append((self.owner,'close'))


class AdapterTests(unittest.TestCase):
    def test_8k_api_scoring_is_never_requested_and_worker_metrics_use_real_long_positions(self):
        from tools.effect_8k_scoring import policy,validate,annotate,MECHANISM
        from tools.effect_service_session import ServiceCapture
        questions=dict(sha256='e'*64,generation_tokens=4,questions=[dict(prompt=[1]*4608)])
        session=SimpleNamespace(owner='owner',client=SimpleNamespace(capabilities=lambda:[dict(registration_sha256='b'*64,range=dict(max_context=8192))]*2))
        collector=ScalarCollector(None,session,mechanism=MECHANISM,implementation_sha256='a'*64,
            questions=questions,output=None,api_prompt_policy=policy())
        collector.score_reference('baseline');collector.score_reference('fault')
        self.assertIsNone(collector.prompt_sender);self.assertTrue(collector.teacher_forcing_required)
        with self.assertRaises(ValueError):validate(MECHANISM,8192,questions,lambda request:None)
        with self.assertRaises(ValueError):validate(MECHANISM,1024,questions,None)
        with self.assertRaises(ValueError):validate('18.api_half',8192,questions,None)
        calls=[]
        with tempfile.TemporaryDirectory() as tmp:
            capture=ServiceCapture(lambda *a,**k:[],root=tmp,identities={},worker_identity=[],profile='text_8192_tokens4')
            with self.assertRaises(ValueError):capture.prepare([dict(questions=questions,sampling={},max_context=8192,
                api_prompt_scoring=policy(),prompt_sender=calls.append,sender=lambda *a:None)])
        self.assertEqual(calls,[])
        record=dict(mechanism=MECHANISM,workers=[dict(rank=r,references={'q':dict(prompt_token_ids=[1]*4608)},phases=[dict(
            phase='fault_tf',teacher_forcing=True,logits=[dict(logical_request='q',position=i,
                statistics=dict(same_prefix=True,base_nll=1.,fault_nll=2.,kl_base_fault=.1)) for i in range(4)])]) for r in (0,1)])
        annotate(record);rows=record['reference_forced_long_position_metrics']
        self.assertEqual(len(rows),8);self.assertEqual([r['absolute_input_position'] for r in rows[:4]],[4607,4608,4609,4610])
        self.assertEqual([r['forward_kind'] for r in rows[:4]],['PREFILL_LAST_POSITION','DECODE','DECODE','DECODE'])
        record['workers'][0]['phases'][0]['logits'][0]['statistics']['same_prefix']=False
        with self.assertRaises(ValueError):annotate(record)

    def test_sampling_probe_does_not_replace_real_generated_tokens(self):
        events=[];a=fixtures.Adapter();a.consistency_contract=True
        class SamplingCollector(Collector):
            teacher_forcing_required=False
            batch=False
        a.scalar_collector_factory=lambda s:SamplingCollector(s,events)
        result=run(a,['prompt'],temperature=.8)
        self.assertEqual(result['sampling']['temperature'],.8)
        self.assertEqual(a.n,2)
        self.assertFalse(any(phase=='fault_tf' for owner,phase in events))
        for scope in result['scopes']+[result['reopen_scope']]:
            self.assertEqual(set(scope['outputs']),{'baseline','repeat1','fault','off','health'})

    def test_external_text_real_serial_requests_preserve_api_identity_and_tf_contract(self):
        from tools.effect_text_runner import send
        calls=[]
        def post(url,payload):
            calls.append((url,payload))
            return dict(id='api-'+str(len(calls)),choices=[dict(index=0,prompt_token_ids=[len(calls)],text='4')])
        ex=SimpleNamespace(post=post)
        result=send(ex,['question-a','question-b'],dict(max_tokens=4,temperature=0,seed=42))
        self.assertEqual([c['index'] for c in result['choices']],[0,1])
        self.assertEqual([c['prompt_token_ids'] for c in result['choices']],[[1],[2]])
        self.assertEqual([r['api_request_id'] for r in result['request_timings']],['api-1','api-2'])
        self.assertEqual([p['prompt'] for _,p in calls],['question-a','question-b'])
        self.assertTrue(all(p['return_token_ids'] and p['return_tokens_as_token_ids'] and 'logprobs' not in p for _,p in calls))
        with self.assertRaisesRegex(ValueError,'FOUR_TOKENS_REQUIRED'):send(ex,['q'],dict(max_tokens=16))
        self.assertEqual(len(calls),2)

    def test_proven_fault_api_limitation_uses_decode_without_sending_request(self):
        sent=[]
        session=SimpleNamespace(owner='owner',client=SimpleNamespace(capabilities=lambda:[dict(registration_sha256='b'*64,range=dict(max_context=1024))]*2))
        c=ScalarCollector(None,session,mechanism='18.api_half',implementation_sha256='a'*64,
            questions={},output=None,prompt_sender=sent.append,
            fault_prompt_limitation=dict(reason='observed second logits refusal',evidence_sha256='c'*64,runtime_source_sha256='d'*64))
        c.score_reference('fault');self.assertEqual(sent,[])
        c.fault_prompt_limitation.pop('evidence_sha256')
        with self.assertRaisesRegex(ValueError,'LIMITATION_EVIDENCE_REQUIRED'):c.score_reference('fault')

    def test_third_cycle_reuses_same_owner_without_private_lifecycle_reset(self):
        events=[];a=fixtures.Adapter();a.consistency_contract=True
        a.scalar_collector_factory=lambda s:Collector(s,events)
        raw=run(a,['prompt'])
        self.assertEqual(a.n,2)
        self.assertEqual(raw['reopen_scope']['owner'],raw['scopes'][1]['owner'])
        self.assertTrue(raw['reopen_scope']['reuse_existing_client'])
        actions=[raw['control_sequence'][i-1]['action'] for i in raw['reopen_scope']['controls']]
        self.assertEqual(actions,['enable','status','disable','detach'])

    def test_api_prompt_is_joined_to_real_worker_reference_not_reply_order(self):
        data=report_fixtures.Report().inputs();workers=data['workers']
        logical=hashlib.sha256(canonical(dict(prompt=[9,10],images=[]))).hexdigest()
        for worker in workers:
            worker['references'][logical]=worker['references'].pop('p1')
            for phase in worker['phases']:
                for row in phase['logits']+phase['samples']:row['logical_request']=logical
        with tempfile.TemporaryDirectory() as tmp:
            session=SimpleNamespace(owner='owner',worker_identity=[dict(rank=r,pid=r+1) for r in (0,1)],client=SimpleNamespace(capabilities=lambda:[dict(registration_sha256='b'*64,range=dict(max_context=1024))]*2))
            sent=[]
            def prompt_sender(request):
                sent.append(request)
                return dict(choices=[dict(prompt_token_ids=request['prompt'],prompt_logprobs=[None,None,{'4':dict(logprob=-.2)}])])
            c=ScalarCollector(lambda *a,**kw:workers,session,mechanism='18.api_half',implementation_sha256='a'*64,
                questions=dict(questions=[dict(id='P1',expected_answer='4')],generation_tokens=1),output=Path(tmp)/'EFFECT-RAW.json',prompt_sender=prompt_sender)
            c.install()
            reply=dict(choices=[dict(index=0,prompt_token_ids=[9,10],text='4',finish_reason='stop')])
            c.replies=dict(baseline=reply,fault=reply)
            c.phase_rows['baseline']=[dict(phase=w['phases'][0]) for w in workers]
            c.score_reference('baseline');c.score_reference('fault')
            self.assertEqual([s['prompt'] for s in sent],[[9,10,4]]*2)
            self.assertEqual(c.prompt_scores['fault'][0]['positions'][0]['nll'],.2)
            self.assertGreater(c.finish()['bytes'],0)
            import json
            saved=json.loads((Path(tmp)/'EFFECT-RAW.json').read_text())
            self.assertEqual(saved['product_capabilities'],session.client.capabilities())
            self.assertEqual(saved['deployment_sha256'],saved['product_capabilities'][0]['registration_sha256'])
            c.install();c.replies['fault']=dict(choices=[dict(index=0,prompt_token_ids=[9,11],text='4')])
            with self.assertRaisesRegex(ValueError,'FAULT_PROMPT_CHANGED'):c.finish()

    def test_real_lifecycle_keeps_two_owners_and_tf_excludes_sample_logprobs(self):
        events=[]
        class A(fixtures.Adapter):
            def infer(self,prompts,sampling):
                if events[-1][1]=='fault_tf':self_sampling.append(dict(sampling))
                return super().infer(prompts,sampling)
        self_sampling=[];a=A();a.scalar_collector_factory=lambda s:Collector(s,events)
        raw=run(a,['prompt'])
        for scope in raw['scopes']:
            self.assertEqual([x[1] for x in events if x[0]==scope['owner']],
                ['install','baseline','repeat1','repeat2','fault','fault_tf','off','health','close'])
            self.assertEqual(scope['detached']['status'],'detached')
        self.assertEqual(len(self_sampling),2)
        self.assertTrue(all('logprobs' not in s and s['max_tokens']==4 for s in self_sampling))

    def test_factory_error_still_disables_and_detaches(self):
        a=fixtures.Adapter();checks=[]
        def bad(_):raise ValueError('collector identity rejected')
        a.scalar_collector_factory=bad
        with self.assertRaisesRegex(ValueError,'collector identity'):
            run(a,['prompt'],checkpoint=lambda r:checks.append(r))
        self.assertEqual([r['action'] for r in checks[-1]['control_sequence']],['attach','disable','detach'])

    def test_detach_failure_does_not_leave_observer_hooks(self):
        events=[]
        class S(fixtures.Session):
            def detach(self):raise RuntimeError('detach transport failed')
        class A(fixtures.Adapter):
            def new_session(self):return S(self,'owner')
        a=A();a.scalar_collector_factory=lambda s:Collector(s,events)
        with self.assertRaisesRegex(RuntimeError,'detach transport'):
            run(a,['prompt'])
        self.assertEqual(events[-1],('owner','close'))
