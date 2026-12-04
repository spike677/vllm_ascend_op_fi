import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from dcatpfi_tools.serving_start import BATCH_CANARY_PROMPTS,batch_canary_tokens,serial_canaries
from demoncat.runtime.vllm_ascend.worker_extension.qwen38 import bootstrap


class BatchServing(unittest.TestCase):
    def capture(self):
        return [[dict(id=f'request-{i}',tokens=[i+1,i+2]) for i in range(8)] for rank in (0,1)]

    def test_serial_canaries_complete_each_before_next(self):
        trace=[]
        def send(prompt):
            trace.append(('start',prompt));trace.append(('completed',prompt));return prompt
        self.assertEqual(serial_canaries(send,BATCH_CANARY_PROMPTS),list(BATCH_CANARY_PROMPTS))
        self.assertEqual(trace,[(event,p) for p in BATCH_CANARY_PROMPTS for event in ('start','completed')])

    def test_serial_failure_stops_before_next_prompt(self):
        seen=[]
        def send(prompt):
            seen.append(prompt)
            if len(seen)==2:raise RuntimeError('failed request')
        with self.assertRaisesRegex(RuntimeError,'failed request'):serial_canaries(send,BATCH_CANARY_PROMPTS)
        self.assertEqual(seen,list(BATCH_CANARY_PROMPTS[:2]))

    def test_http_prompt_list_is_not_a_serial_canary_tuple(self):
        with self.assertRaisesRegex(ValueError,'SERIAL_CANARY_GROUP_REQUIRED'):
            serial_canaries(lambda p:self.fail('must not submit'),list(BATCH_CANARY_PROMPTS))

    def test_capture_preserves_complete_group_order(self):
        captured=self.capture();before=copy.deepcopy(captured)
        tokens=batch_canary_tokens(captured,8)
        self.assertEqual(tokens,[r['tokens'] for r in captured[0]])
        self.assertEqual(captured,before)

    def test_tp4_inventory_checks_every_rank_without_granting_qualification(self):
        captured=self.capture()+self.capture()
        self.assertEqual(batch_canary_tokens(captured,8,ranks=4),[r['tokens'] for r in captured[0]])
        captured[3].reverse()
        with self.assertRaisesRegex(ValueError,'RANK_MISMATCH'):
            batch_canary_tokens(captured,8,ranks=4)

    def test_missing_rank_order_drift_and_invalid_tokens_refused(self):
        cases=[self.capture()[:1],self.capture()]
        cases[1][1].reverse()
        bad=self.capture();bad[0][0]['tokens']=[True,2];bad[1][0]['tokens']=[True,2];cases.append(bad)
        bad=self.capture();bad[1].pop();cases.append(bad)
        for captured in cases:
            with self.subTest(captured=captured),self.assertRaises(ValueError):batch_canary_tokens(captured,8)

    def test_batch_requires_group_but_other_profiles_stay_single(self):
        tokens=batch_canary_tokens(self.capture(),8)
        self.assertEqual(bootstrap.canary_group(['quant.batch_shared_scale'],tokens),tokens)
        self.assertEqual(bootstrap.canary_group(['18.api_half'],[1,2]),[[1,2]])
        for invalid in ([1,2],[[1,2]],[[1,2]]*8,[[1,2]]*9,[[1,True],[2,3]]):
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,'BATCH_PROCESSED'):
                bootstrap.canary_group(['quant.batch_shared_scale'],invalid)
        with self.assertRaisesRegex(ValueError,'ACTUAL_PROCESSED'):
            bootstrap.canary_group(['18.api_half'],tokens)

    def test_configure_passes_group_to_product_without_installing_permission(self):
        worker=NS(rank=0,model_runner=NS(model=object()),_suite_configured=False)
        tokens=batch_canary_tokens(self.capture(),8)
        state=NS(authority=object(),product_operator='trusted',persistent_operator='persistent')
        with patch.object(bootstrap,'authorized',return_value=state),patch.object(bootstrap,'idle'), \
             patch.object(bootstrap,'persistent_factories',return_value={}), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.deployment_acceptance.observe_deployment',return_value=dict(tp=2,eager=True,max_num_seqs=8)), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.formal_registration.state',return_value=object()), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.formal_registration.environment_assessment',return_value={'technical':{'applicable':True,'reasons':[]}}), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.qwen38.catalog.resolve',return_value=('public',None,None)), \
             patch('demoncat.runtime.vllm_ascend.worker_extension.product_binding.configure_product_profiles') as configure:
            bootstrap.configure(worker,dict(mechanisms=['quant.batch_shared_scale'],censuses=[],canary_tokens=tokens,native_library=None,native_sha256=None),operator='trusted')
        self.assertEqual(configure.call_args.kwargs['profiles']['quant.batch_shared_scale']['canary_prompts'],tokens)
        self.assertTrue(worker._suite_configured)

if __name__=='__main__':unittest.main()
