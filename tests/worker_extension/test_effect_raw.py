import copy,json,math,unittest
import torch
from tools.effect_raw import (teacher_forcing_request,prompt_nll,distribution_statistics,
    generation_difference,classify_e0,WorkerStatistics,canonical)


class RawEffects(unittest.TestCase):
    def test_fixed_questions_b8_and_truncation_are_not_effect_grades(self):
        from tools.effect_raw_questions import manifest,answer_review
        self.assertEqual(len(manifest()['questions']),4)
        self.assertEqual(len(manifest(batch=True)['questions']),8)
        self.assertEqual(manifest(),manifest())
        self.assertEqual(answer_review('4.','4','length')['label'],'MATCHES_FIXED_ANSWER')
        self.assertEqual(answer_review('The answer','4','length')['label'],'TRUNCATED_REVIEW_REQUIRED')
        self.assertIsNone(answer_review('wrong','4','stop')['effect_grade'])
    def test_fp16_roundtrip_diagnostic_separates_tiny_and_overflow(self):
        from tools.fp16_roundtrip_evidence import summarize
        x=torch.tensor([1.,.125,1e-9,1e8],dtype=torch.bfloat16)
        s=summarize(x,x.to(torch.float16).to(x.dtype))
        self.assertTrue(s['cpu_roundtrip_exact']);self.assertEqual(s['changed_in_fp16_normal_range'],0)
        self.assertEqual(s['changed_below_fp16_normal'],1);self.assertEqual(s['produced_nonfinite'],1)
        canonical(s)
    def test_teacher_forcing_scores_the_reference_not_fault_generated_tokens(self):
        req=teacher_forcing_request([4,5],[6,7],max_context=8)
        self.assertEqual(req['prompt'],[4,5,6,7]);self.assertEqual(req['prompt_logprobs'],1)
        self.assertEqual(req['max_tokens'],1);self.assertFalse(req['stream'])
        choice=dict(prompt_token_ids=[4,5,6,7],prompt_logprobs=[None,{},
            {'6':{'logprob':-.2}},{'7':{'logprob':-.3}}])
        self.assertEqual([p['nll'] for p in prompt_nll(choice,[4,5],[6,7])['positions']],[.2,.3])
        choice['prompt_token_ids'][-1]=8
        with self.assertRaisesRegex(ValueError,'PREFIX_IDENTITY'):prompt_nll(choice,[4,5],[6,7])
        with self.assertRaisesRegex(ValueError,'OUTSIDE_VALIDATED'):teacher_forcing_request([4,5],[6,7],max_context=3)

    def test_full_vocab_statistics_match_independent_scalar_reference(self):
        b=[1.,2.,3.];f=[2.,1.,3.]
        softmax=lambda a:[math.exp(x)/sum(math.exp(v) for v in a) for x in a]
        p=softmax(b);q=softmax(f);m=[(x+y)/2 for x,y in zip(p,q)]
        kl=lambda a,c:sum(x*math.log(x/y) for x,y in zip(a,c))
        s=distribution_statistics(torch.tensor(b),torch.tensor(f),reference_token=2,topk=2)
        self.assertAlmostEqual(s['kl_base_fault'],kl(p,q),places=13)
        self.assertAlmostEqual(s['js'],(kl(p,m)+kl(q,m))/2,places=13)
        self.assertAlmostEqual(s['base_entropy'],-sum(x*math.log(x) for x in p),places=13)
        self.assertAlmostEqual(s['fault_nll'],-math.log(q[2]),places=13)
        self.assertAlmostEqual(s['relative_l2'],math.sqrt(2/14),places=13)
        self.assertEqual(s['max_abs_difference'],1);self.assertEqual(s['topk_overlap'],.5)
        self.assertTrue(s['top1_equal']);self.assertEqual(s['baseline_token_fault_rank'],1)

    def test_nonfinite_counts_are_json_safe_no_nll_or_kl(self):
        s=distribution_statistics(torch.ones(5),torch.tensor([float('nan'),float('inf'),-float('inf'),1.,2.]),reference_token=0)
        self.assertEqual(s['fault_nonfinite'],dict(nan=1,posinf=1,neginf=1,elements=5))
        self.assertIsNone(s['fault_nll']);self.assertIsNone(s['kl_base_fault'])
        self.assertEqual(s['fault_first_nonfinite_index'],0);canonical(s)

    def test_prefix_divergence_is_not_reported_as_teacher_forcing(self):
        s=distribution_statistics(torch.zeros(5),torch.arange(5.).float(),reference_token=0,same_prefix=False)
        self.assertIsNone(s['fault_nll']);self.assertIsNone(s['relative_l2'])
        self.assertEqual(s['relative_l2_reason'],'ZERO_BASE_NORM')
        self.assertEqual(generation_difference([1,2],[1,3],'ab','ac')['first_divergence'],1)

    def test_bounded_worker_storage_serializes_only_statistics_and_clears(self):
        w=WorkerStatistics(owner='real-owner',rank=0,maximum_bytes=20)
        w.baseline('request0.position0',torch.arange(5.).float(),prefix_sha256='a'*64,reference_token=4)
        with self.assertRaisesRegex(ValueError,'BUDGET'):w.baseline('other',torch.ones(5),prefix_sha256='b'*64,reference_token=0)
        w.compare('request0.position0',torch.arange(5.).float()+.25,phase='fault',prefix_sha256='a'*64)
        out=w.close();self.assertEqual(w.saved,{});self.assertEqual(w.bytes,0)
        encoded=canonical(out);self.assertNotIn(b'"logits":',encoded)
        self.assertFalse(out['full_logits_persisted']);self.assertEqual(out['retained_tensor_bytes'],0)

    def test_e0_requires_closed_injection_and_complete_hidden_and_logits(self):
        rows=[dict(rank=r,request='P1',position=p,hidden_sha256='a'*64,logits_sha256='b'*64,all_finite=True) for r in (0,1) for p in range(4)]
        self.assertEqual(classify_e0(injection_closed=True,baseline=rows,repeat=rows,fault=rows)['effect_status'],'E0')
        changed=copy.deepcopy(rows);changed[0]['hidden_sha256']='c'*64
        self.assertEqual(classify_e0(injection_closed=True,baseline=rows,repeat=changed,fault=changed)['effect_status'],'UNDETERMINED_BASELINE_NOISE')
        self.assertNotEqual(classify_e0(injection_closed=True,baseline=rows,repeat=rows,fault=changed)['effect_status'],'E0')
        self.assertNotEqual(classify_e0(injection_closed=False,baseline=rows,repeat=rows,fault=rows)['effect_status'],'E0')
        with self.assertRaisesRegex(ValueError,'ALL_RANKS'):classify_e0(injection_closed=True,baseline=rows[:4],repeat=rows[:4],fault=rows[:4])
