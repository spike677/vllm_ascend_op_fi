import json,unittest
from types import SimpleNamespace as NS
import torch
from tools.effect_raw_observer import ModelEffectObserver


class Observer(unittest.TestCase):
    def test_sampling_events_are_read_after_real_sampler_not_one_step_early(self):
        o,r=self.setup_observer();calls=[]
        class Reader:
            capture_stage='sampler'
            def begin(self):pass
            def read(self,ids):calls.append(ids);return dict(status='ACTUAL_SITE_EVENTS',hits=[])
        o.hit_reader=Reader();o.begin('baseline');v=torch.tensor([[0.,1,2,3,4],[4.,3,2,1,0]])
        o.hidden(None,(),v);o.logits(None,(),v);self.assertEqual(calls,[])
        o.sample(None,(),NS(sampled_token_ids=v.argmax(-1).reshape(-1,1)))
        self.assertEqual(len(calls),1);self.assertEqual([r['request_id'] for r in calls[0]],['a','b'])
        self.assertEqual(len(o.end()['hit_observations']),1);o.close()

    def test_missing_baseline_identity_records_failure_without_killing_engine(self):
        o,r=self.setup_observer();o.begin('baseline')
        self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]]);o.end()
        r.requests['a'].prompt_token_ids=[99]
        o.begin('repeat1');out=self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        self.assertEqual(out.sampled_token_ids.tolist(),[[4],[0]])
        phase=o.end();self.assertEqual(phase['observation_errors'][0]['reason'],'EFFECT_BASELINE_POSITION_MISSING')
        self.assertIn('baseline_prompts',phase['observation_errors'][0])
        self.assertEqual(o.close()['retained_tensor_bytes'],0)

    def test_event_join_failure_is_evidence_failure_not_engine_failure(self):
        o,r=self.setup_observer()
        class BrokenReader:
            def begin(self):pass
            def read(self,ids):raise ValueError('EFFECT_SITE_REQUEST_JOIN_UNPROVEN')
        o.hit_reader=BrokenReader();o.begin('baseline')
        out=self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        self.assertEqual(out.sampled_token_ids.tolist(),[[4],[0]])
        phase=o.end()
        self.assertEqual(phase['hit_observations'][0]['status'],'SITE_EVENT_OBSERVATION_FAILED')
        self.assertEqual(o.close()['retained_tensor_bytes'],0)

    def setup_observer(self):
        requests={rid:NS(prompt_token_ids=[i+10],output_token_ids=[],mm_features=[],sampling_params=NS(logprobs=None)) for i,rid in enumerate(('a','b'))}
        runner=NS(input_batch=NS(req_ids=['a','b']),requests=requests)
        observer=ModelEffectObserver(runner,owner='owner1',rank=0)
        return observer,runner

    def forward(self,o,values):
        v=torch.tensor(values,dtype=torch.float32)
        o.hidden(None,(),v);o.logits(None,(),v)
        output=NS(sampled_token_ids=v.argmax(-1).reshape(-1,1))
        replacement=o.sample(None,(),output)
        return replacement or output

    def test_two_requests_reference_forcing_preserves_positions_with_rank_order_change(self):
        o,r=self.setup_observer();o.begin('baseline')
        self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        r.requests['a'].output_token_ids=[4];r.requests['b'].output_token_ids=[0]
        self.forward(o,[[0,4,2,3,1],[0,1,2,4,3]])
        o.end()
        r.requests['a'].output_token_ids=[];r.requests['b'].output_token_ids=[]
        r.input_batch.req_ids=['b','a'];o.begin('fault_tf',teacher_forcing=True)
        out=self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        self.assertEqual(out.sampled_token_ids.tolist(),[[0],[4]])
        r.requests['a'].output_token_ids=[4];r.requests['b'].output_token_ids=[0]
        out=self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        self.assertEqual(out.sampled_token_ids.tolist(),[[3],[1]])
        phase=o.end();self.assertTrue(all(x['statistics']['same_prefix'] for x in phase['logits']))
        result=o.close();self.assertEqual(result['retained_tensor_bytes'],0)
        self.assertNotIn('tensor(',json.dumps(result));self.assertFalse(result['full_logits_persisted'])

    def test_ambiguous_prompt_and_wrong_forced_prefix_fail_closed(self):
        o,r=self.setup_observer();r.requests['b'].prompt_token_ids=[10]
        o.begin('baseline')
        with self.assertRaisesRegex(ValueError,'AMBIGUOUS'):self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        o.close()
        o,r=self.setup_observer();o.begin('baseline');self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]]);o.end()
        r.requests['a'].output_token_ids=[1];o.begin('fault_tf',teacher_forcing=True)
        with self.assertRaisesRegex(ValueError,'PREFIX_MISMATCH'):self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        o.close()

    def test_api_logprobs_for_forced_sample_are_not_fabricated(self):
        o,r=self.setup_observer();o.begin('baseline');self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]]);o.end()
        r.requests['a'].sampling_params.logprobs=5;o.begin('fault_tf',teacher_forcing=True)
        with self.assertRaisesRegex(ValueError,'LOGPROBS_FORBIDDEN'):self.forward(o,[[0,1,2,3,4],[4,3,2,1,0]])
        o.close()
