import unittest
from types import SimpleNamespace
import torch
from fault_injection.sites.rope6_clip import clipped_positions
from fault_injection.product_contract import PRODUCT_CANDIDATES,request_range
from demoncat.runtime.vllm_ascend.worker_extension.external_context_range import context_limit,ROW6


def spec():
    d=dict(max_model_len=8192,max_num_batched_tokens=8192,max_num_seqs=1,tp=2,pp=1,dp=1,eager=True,
        dtype='torch.bfloat16',hardware_family='A2',vllm='0.26.0+empty',vllm_ascend='0.26.0rc1',cann=['9.1.0'],
        model_class='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration',live_config_matches_file=True,
        model_config_sha256='a'*64,quant_model_description_sha256='b'*64,safetensors_index_sha256={'model.safetensors.index.json':'c'*64})
    return SimpleNamespace(mechanism=ROW6,stage='model',region_kind='transient',max_generation_tokens=4,expected_deployment=d)


class ContextTests(unittest.TestCase):
    def test_reviewed_8k_only(self):self.assertEqual(context_limit(ROW6,spec()),8192)
    def test_old_capabilities_remain_bounded(self):
        for name in (*PRODUCT_CANDIDATES,'external.row38_entry_int8','external.unknown','external.row6_other'):
            self.assertEqual(context_limit(name,spec()),4096 if name=='33.paged_decode' else 1024)
    def test_missing_and_drifted_deployment_rejected(self):
        for key in spec().expected_deployment:
            item=spec();item.expected_deployment[key]=None
            with self.assertRaises(RuntimeError,msg=key):context_limit(ROW6,item)
        for key,value in [('tp',1),('max_model_len',16384),('max_num_batched_tokens',4096),('max_num_seqs',8),('cann',['9.2.1']),('hardware_family','A3')]:
            item=spec();item.expected_deployment[key]=value
            with self.assertRaises(RuntimeError,msg=key):context_limit(ROW6,item)
    def test_unknown_region_or_generation_cannot_borrow(self):
        for key,value in [('stage','vision'),('region_kind','persistent_kv'),('max_generation_tokens',16),('mechanism','external.other')]:
            item=spec();setattr(item,key,value)
            with self.assertRaises(RuntimeError):context_limit(ROW6,item)
        with self.assertRaises(RuntimeError):context_limit(ROW6,None)
    def test_request_boundary(self):
        facts=dict(request_count=1,single_chunk=True,fresh_cache=True,speculative=False,lora=False,prompt_embeds=False,
                   prompt_length=4608,max_tokens=4,image_count=0,video_count=0)
        self.assertFalse(request_range(facts)['eligible'])
        self.assertTrue(request_range(facts,max_context=context_limit(ROW6,spec()))['eligible'])
        facts['prompt_length']=8190
        self.assertFalse(request_range(facts,max_context=context_limit(ROW6,spec()))['eligible'])
    def test_threshold_and_prefix_exact(self):
        p=torch.tensor([[0,4095,4096,4097,8191]]*3,dtype=torch.int64);saved=p.clone()
        out=clipped_positions(p)
        self.assertTrue(torch.equal(p,saved))
        self.assertTrue(torch.equal(out,torch.tensor([[0,4095,4095,4095,4095]]*3)))
    def test_position_contract_negatives(self):
        for p in (torch.ones(3,4),torch.ones(4,dtype=torch.int64),torch.full((3,4),-1,dtype=torch.int64)):
            with self.assertRaises(RuntimeError):clipped_positions(p)
        with self.assertRaises(RuntimeError):clipped_positions(torch.zeros(3,4,dtype=torch.int64),512)


if __name__=='__main__':unittest.main()
