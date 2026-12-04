from types import SimpleNamespace as NS
from unittest.mock import Mock
import unittest

from demoncat.runtime.vllm_ascend.worker_extension.product_observer import AutomaticRequests
from demoncat.runtime.vllm_ascend.worker_extension.recovery_policy import MEASURED
from fault_injection.product_contract import summarize_request
from test_product_automatic import Session


class Runner:
    def execute_model(self,scheduler,intermediate=None):
        self.ids=list(scheduler.num_scheduled_tokens)
        return 'actual-execute'
    def sample_tokens(self):return NS(req_ids=self.ids)


class PrefixSession(Session):
    def collect(self):
        assert self.finished
        events=[dict(site='test',applied=True,consumed=True,restored=True,changed=1,
                     before_sha256='original',restored_sha256='original') for _ in range(self.samples)]
        result=summarize_request(self.ids[0],0,events,completed=True)
        result.update(observed_model_steps=self.samples,range_facts=self.range_facts)
        return result


class BusinessFrameTests(unittest.TestCase):
    def test_unsampled_cancel_only_allows_proven_unwritten_measured_skip(self):
        from demoncat.runtime.vllm_ascend.worker_extension.product_request import ProductRequest
        from demoncat.runtime.vllm_ascend.worker_extension.serving_context import ContextRefused
        for measured,skip,site,allowed in ((True,['chunk'],None,True),(False,['chunk'],None,False),
                (True,[],None,False),(True,['chunk'],object(),False)):
            binding=NS(worker=NS(model_runner=NS(model=object())),model=object(),mechanism='18.api_half',
                       product={'recovery_protocol':MEASURED} if measured else {},prompts=((1,2),),identity={'rank':0})
            request=ProductRequest(binding,['cancelled']);request.finished=True;request.skip=skip;request.site=site
            request.range_facts={};request.close=Mock()
            if allowed:
                report=request.collect()
                self.assertEqual(report['coverage']['applied'],0)
                self.assertEqual(report['observed_model_steps'],0)
                request.close.assert_called_once()
            else:
                with self.assertRaisesRegex(ContextRefused,'COMPLETION_REQUIRED'):request.collect()
                request.close.assert_not_called()
    def test_chunked_cached_and_other_visual_inputs_skip_before_site_installation(self):
        from demoncat.runtime.vllm_ascend.worker_extension.product_skipped_requests import unsupported_frame
        valid=dict(request_count=1,single_chunk=True,fresh_cache=True,image_count=1,image_size=[64,64])
        self.assertEqual(unsupported_frame(valid,visual=True),[])
        for key,value in (('request_count',2),('single_chunk',False),('fresh_cache',False),('image_size',[128,128])):
            self.assertTrue(unsupported_frame(dict(valid,**{key:value}),visual=True))
    def make(self):
        binding=NS(worker=NS(model_runner=Runner()),check=Mock(),identity={'rank':0},
                   product={'recovery_protocol':MEASURED},prompts=((1,2),),warmups=[])
        observer=AutomaticRequests(binding,factory=PrefixSession);observer.install()
        return observer
    def scheduler(self,ids,new=(),finished=()):
        return NS(num_scheduled_tokens={rid:1 for rid in ids},scheduled_new_reqs=[
            NS(req_id=rid,prompt_token_ids=[1,2],sampling_params=NS(max_tokens=4)) for rid in new],
            finished_req_ids=set(finished))
    def test_multi_frame_does_not_install_site_and_finishes_actual_ids(self):
        m=self.make()
        for i in range(4):
            m.runner.execute_model(self.scheduler(['a','b'],new=['a','b'] if i==0 else []))
            m.runner.sample_tokens()
        self.assertIsNone(m.session)
        self.assertEqual([r['request_id'] for r in m.records],['a','b'])
        self.assertTrue(all(r['coverage']['applied']==0 and r['bytes_restored'] and r['completed'] for r in m.records))
        self.assertTrue(all(r['observed_model_steps']==4 for r in m.records))
        m.close();self.assertEqual(m.snapshot()['owned_hooks'],0)
    def test_injected_prefix_is_preserved_but_remainder_is_not_claimed_injected(self):
        m=self.make();m.runner.execute_model(self.scheduler(['a'],new=['a']));m.runner.sample_tokens()
        m.runner.execute_model(self.scheduler(['a','b'],new=['b']));m.runner.sample_tokens()
        self.assertIsNone(m.session)
        for unused in range(2):
            m.runner.execute_model(self.scheduler(['a']));m.runner.sample_tokens()
        row=m.records[0]
        self.assertEqual(row['request_id'],'a');self.assertEqual(row['coverage']['applied'],1)
        self.assertEqual(row['observed_model_steps'],4);self.assertFalse(row['injection_complete'])
        self.assertEqual(row['status'],'PARTIALLY_INJECTED')
        m.close();self.assertFalse(m.records[1]['completed'])
    def test_actual_finished_event_handles_early_eos_or_cancel_without_extra_inference(self):
        m=self.make();m.runner.execute_model(self.scheduler(['a','b'],new=['a','b']));m.runner.sample_tokens()
        m.runner.execute_model(self.scheduler([],finished=['a','b']))
        self.assertEqual(len(m.records),2)
        self.assertTrue(all(r['observed_model_steps']==1 and r['completion_source']=='SCHEDULER_FINISHED_REQUEST' for r in m.records))
        m.close()
